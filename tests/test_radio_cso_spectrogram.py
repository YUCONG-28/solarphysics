"""CSO overlays and full/lazy readers must agree on the source coordinates."""

import os
from contextlib import contextmanager
from datetime import datetime, timedelta

import numpy as np
import pytest
from astropy.io import fits

from solar_toolkit.radio import spectrogram
from solar_toolkit.radio._lazy_spectrogram import _find_range, read_cso_fits
from solar_toolkit.radio.cso import read_cso_spectrogram


def _write(
    path,
    label="R",
    levels=(7,),
    *,
    times=(0, 1, 2),
    freq=(100, 101, 102),
    time_unit=None,
    freq_unit=None,
    **timing,
):
    header = fits.Header({"DATE-OBS": "2000-01-01", **timing})
    if label is not None:
        header["POLARIZA"] = label
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="3D", unit=time_unit, array=[times]),
            fits.Column(name="FREQUENCY", format="3D", unit=freq_unit, array=[freq]),
        ]
    )
    data = np.stack([np.full((3, 3), value, dtype="f4") for value in levels])
    fits.HDUList([fits.PrimaryHDU(data, header), table]).writeto(path)
    return path


def _config(path, channel="RR"):
    return {
        "enable_spectrogram_panel": True,
        "spectrogram_file_path": str(path),
        "spectrogram_polarization": channel,
        "spectrogram_use_log10": False,
    }


@contextmanager
def _lazy(path):
    spectra, handle = read_cso_fits(str(path))
    try:
        yield spectra
    finally:
        handle.close()


def test_replacement_at_same_path_preserving_size_and_mtime_rechecks_channel(tmp_path):
    path = _write(tmp_path / "cached.fits")
    cfg = _config(path)
    try:
        cache = spectrogram.get_spectrogram_cache(cfg)
        assert spectrogram.get_spectrogram_cache(cfg) is cache
        replacement = _write(tmp_path / "new.fits", "LL", (13,))
        stat = path.stat()
        assert stat.st_size == replacement.stat().st_size
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(path)
        with pytest.raises(ValueError, match="missing channel RR"):
            spectrogram.get_spectrogram_cache(cfg)
    finally:
        spectrogram.clear_spectrogram_cache()


def test_table_units_and_hz_sampling_are_preserved(tmp_path):
    path = _write(
        tmp_path / "units.fits",
        times=(0, 100, 200),
        time_unit="ms",
        freq=(100000000, 100000001, 100000002),
        freq_unit="Hz",
    )
    expected = [100.0, 100.000001, 100.000002]
    with _lazy(path) as lazy:
        for spec in (*lazy, *read_cso_spectrogram(path)):
            assert spec.time.dtype == spec.freq.dtype == np.float64
            np.testing.assert_allclose(spec.time, [0, 0.1, 0.2], rtol=0, atol=1e-15)
            np.testing.assert_allclose(spec.freq, expected, rtol=0, atol=2e-14)
    cache = spectrogram.build_spectrogram_cache(_config(path))
    assert cache.freq.dtype == np.float64
    np.testing.assert_allclose(cache.freq, expected, rtol=0, atol=2e-14)
    assert cache.time_datetimes[-1] - cache.time_datetimes[0] == timedelta(seconds=0.2)


def test_khz_samples_do_not_cover_same_numeric_mhz_band(tmp_path):
    path = _write(tmp_path / "low.fits", freq_unit="kHz")
    with pytest.warns(UserWarning, match="No spectrogram frequency"):
        assert spectrogram.build_spectrogram_cache(_config(path)) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_unit": "K"},
        {"freq_unit": "s"},
        {"freq": (100, 900, 102)},
        {"times": (0, 1, 1)},
        {"times": (0, 0.0000009, 0.0000018)},
    ],
)
def test_invalid_coordinates_fail_before_lazy_selection(tmp_path, kwargs):
    path = _write(tmp_path / "invalid.fits", **kwargs)
    with pytest.raises(ValueError), _lazy(path):
        pass
    with pytest.raises(ValueError):
        spectrogram.build_spectrogram_cache(_config(path))


def test_lazy_reversed_axes_and_exposure_bounds(tmp_path):
    path = _write(
        tmp_path / "reverse.fits",
        times=(2, 1, 0),
        freq=(102, 101, 100),
        TIMEDEL=0.1,
        TIMEPIXR=0.5,
    )
    with _lazy(path) as (spec,):
        np.testing.assert_allclose(
            spec.sample_bounds_seconds, [[1.95, 2.05], [0.95, 1.05], [-0.05, 0.05]]
        )
        np.testing.assert_array_equal(spec.freq, [102, 101, 100])
    assert _find_range(np.array([0, 0.1 + 0.2]), 0, 0.3) == (0, 1)


@pytest.mark.parametrize("times", [(-1, 0, 1), (1, 0, -1)])
def test_negative_offsets_use_same_midnight_in_either_storage_order(tmp_path, times):
    path = _write(tmp_path / "midnight.fits", times=times)
    midnight = datetime(2000, 1, 2)
    with _lazy(path) as (spec,):
        assert spec.dt_base == midnight
        assert spec.dateobs == midnight.isoformat()
    (full,) = read_cso_spectrogram(path)
    assert full.dt_base == midnight
    assert full.dateobs == midnight.isoformat()
    cache = spectrogram.build_spectrogram_cache(_config(path))
    assert cache.time_datetimes == [
        midnight + timedelta(seconds=value) for value in (-1, 0, 1)
    ]


@pytest.mark.parametrize(
    "label,channels",
    [
        ("RR", ("RR",)),
        ("LCP", ("LL",)),
        ("LR", ("LL", "RR")),
        (" lcp   AND rcp ", ("LL", "RR")),
    ],
)
def test_planes_are_not_characters_in_the_header(tmp_path, label, channels):
    levels = [7 if channel == "RR" else 13 for channel in channels]
    path = _write(tmp_path / "polar.fits", label, levels)
    with _lazy(path) as lazy:
        full = read_cso_spectrogram(path)
        for index, channel in enumerate(channels):
            assert lazy[index].polar == full[index].polar == channel
            np.testing.assert_array_equal(lazy[index]._raw, levels[index])
            np.testing.assert_array_equal(full[index].data, levels[index])
            cache = spectrogram.build_spectrogram_cache(_config(path, channel))
            np.testing.assert_array_equal(cache.data, levels[index])


@pytest.mark.parametrize(
    "label,count", [(None, 2), ("RR", 2), ("RI", 2), ("RCP", 3), ("RL", 1)]
)
def test_ambiguous_plane_order_rejected_in_all_readers(tmp_path, label, count):
    path = _write(tmp_path / "ambiguous.fits", label, range(count))
    with pytest.raises(ValueError, match="POLARIZA"), _lazy(path):
        pass
    with pytest.raises(ValueError, match="POLARIZA"):
        read_cso_spectrogram(path)
    with pytest.raises(ValueError, match="POLARIZA"):
        spectrogram.build_spectrogram_cache(_config(path))
