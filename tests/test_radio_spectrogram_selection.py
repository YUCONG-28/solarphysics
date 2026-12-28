"""Observed CSO channels must support the requested spectrogram product."""

import numpy as np
import pytest
from astropy.io import fits

from solar_toolkit.radio.io import index_range_from_values
from solar_toolkit.radio.spectrogram import (
    build_spectrogram_cache,
    clear_spectrogram_cache,
    get_spectrogram_cache,
)

RR = np.array([[6, 3, 0], [2, 5, 8], [3, 4, 5]], dtype=np.float32)
LL = np.array([[2, 1, 0], [2, 3, 2], [1, 6, 5]], dtype=np.float32)


def _write(path, data, label, frequencies=(100, 101, 120), start=0):
    header = fits.Header({"DATE-OBS": "2000-01-01", "TIMESYS": "UTC"})
    if label is not None:
        header["POLARIZA"] = label
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="time", format="3D", unit="s", array=[start + np.arange(3)]
            ),
            fits.Column(name="frequency", format="3D", unit="MHz", array=[frequencies]),
        ]
    )
    fits.HDUList([fits.PrimaryHDU(data, header), table]).writeto(path)
    return path


def _cache(paths, product, lo=100, hi=120):
    return build_spectrogram_cache(
        {
            "spectrogram_file_paths": paths,
            "spectrogram_polarization": product,
            "spectrogram_f_start": lo,
            "spectrogram_f_end": hi,
            "spectrogram_use_log10": False,
        }
    )


def test_empty_band_does_not_select_full_axis_by_default():
    axis = np.array([100, 101, 120])
    assert index_range_from_values(axis, 250, 300) is None
    assert index_range_from_values(axis, 250, 300, allow_full_fallback=True) == (0, 2)
    assert index_range_from_values(axis, 101, 100) == (0, 1)
    assert index_range_from_values(axis[:0], 250, 300, allow_full_fallback=True) is None


def test_missing_frequency_band_disables_spectrogram(tmp_path):
    path = _write(tmp_path / "outside.fits", RR, "RR")
    with pytest.warns(UserWarning, match="250.*300.*MHz.*outside.fits"):
        assert _cache([path], "RR", 250, 300) is None


def test_each_selected_file_must_cover_the_requested_band(tmp_path):
    first = _write(tmp_path / "first.fits", RR, "RR")
    later = _write(tmp_path / "later.fits", RR, "RR", (250, 275, 300), start=3)
    with pytest.raises(ValueError, match="no frequency.*later.fits"):
        _cache([first, later], "RR")


@pytest.mark.parametrize("data,label", [(RR, "RR"), (RR[None], "RCP")])
@pytest.mark.parametrize(
    "product", ["LL", "sum", "RR+LL", "ratio", "polarization_ratio"]
)
def test_single_rr_cannot_supply_missing_channel(tmp_path, data, label, product):
    path = _write(tmp_path / "right.fits", data, label)
    with pytest.raises(ValueError, match="LL.*right.fits"):
        _cache([path], product)


@pytest.mark.parametrize(
    "data,label,product", [(RR, "R", "RCP"), (LL[None], "LCP", "LL")]
)
def test_matching_single_channel_and_partial_band(tmp_path, data, label, product):
    path = _write(tmp_path / "single.fits", data, label)
    original = path.read_bytes()
    cache = _cache([path], product, 101, 110)
    np.testing.assert_array_equal(cache.freq, [101])
    np.testing.assert_array_equal(cache.data, data.reshape(3, 3)[1:2])
    assert cache.title.endswith("RR" if product == "RCP" else "LL")
    assert cache.source_files == [str(path)]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "label,planes", [("RCP and LCP", [RR, LL]), ("RL", [RR, LL]), ("LR", [LL, RR])]
)
def test_dual_products_follow_the_declared_plane_order(tmp_path, label, planes):
    path = _write(tmp_path / "both.fits", np.stack(planes), label)
    np.testing.assert_array_equal(_cache([path], "RR").data, RR)
    np.testing.assert_array_equal(_cache([path], "LCP").data, LL)
    np.testing.assert_array_equal(_cache([path], "sum").data, RR + LL)
    ratio = _cache([path], "ratio")
    np.testing.assert_allclose(
        ratio.data, [[0.5, 0.5, np.nan], [0, 0.25, 0.6], [0.5, -0.2, 0]]
    )
    assert ratio.title.endswith("(RR-LL)/(RR+LL)")


@pytest.mark.parametrize("label", [None, "unknown", "RCP"])
def test_ambiguous_or_inconsistent_dual_header_is_rejected(tmp_path, label):
    path = _write(tmp_path / "ambiguous.fits", np.stack([RR, LL]), label)
    with pytest.raises(ValueError, match="POLARIZA.*ambiguous.fits"):
        _cache([path], "RR")


def test_unknown_product_is_not_the_first_plane(tmp_path):
    path = _write(tmp_path / "dual.fits", np.stack([RR, LL]), "RL")
    with pytest.raises(ValueError, match="mystery"):
        _cache([path], "mystery")


def test_masked_frequency_is_not_evidence_of_band_coverage():
    axis = np.ma.array([100, 250, 120], mask=[False, True, False])
    assert index_range_from_values(axis, 250, 300) is None


def test_missing_polarization_label_is_not_a_single_rr(tmp_path):
    path = _write(tmp_path / "unknown.fits", RR, None)
    with pytest.raises(ValueError, match="POLARIZA.*unknown.fits"):
        _cache([path], "RR")


def test_second_file_must_have_both_channels_for_a_ratio(tmp_path):
    first = _write(tmp_path / "first.fits", np.stack([RR, LL]), "RL")
    later = _write(tmp_path / "single.fits", RR, "RCP", start=3)
    with pytest.raises(ValueError, match="LL.*single.fits"):
        _cache([first, later], "ratio")


def test_ratio_has_no_intensity_units(tmp_path):
    path = _write(tmp_path / "dual.fits", np.stack([RR, LL]), "RL")
    cache = _cache([path], "polarization_ratio")
    assert "ratio" in cache.cbar_label.lower()


def test_cached_products_do_not_reuse_wrong_label_or_transform(tmp_path):
    path = _write(tmp_path / "both.fits", np.stack([RR, LL]), "RL")
    cfg = {
        "enable_spectrogram_panel": True,
        "spectrogram_file_path": str(path),
        "spectrogram_polarization": "ratio",
    }
    try:
        assert get_spectrogram_cache(cfg).cbar_label == "polarization ratio"
        cfg["spectrogram_colorbar_label"] = "Circular polarization"
        assert get_spectrogram_cache(cfg).cbar_label == "Circular polarization"
        cfg.pop("spectrogram_colorbar_label")
        cfg["spectrogram_polarization"] = "RR"
        assert get_spectrogram_cache(cfg).data[0, 0] == pytest.approx(np.log10(6))
        cfg["spectrogram_use_log10"] = False
        np.testing.assert_array_equal(get_spectrogram_cache(cfg).data, RR)
    finally:
        clear_spectrogram_cache()


def test_cached_spectrogram_rechecks_requested_time_window_and_display(tmp_path):
    path = _write(tmp_path / "dual.fits", np.stack([RR, LL]), "RL")
    cfg = {
        "enable_spectrogram_panel": True,
        "spectrogram_file_path": str(path),
        "spectrogram_polarization": "RR",
        "spectrogram_use_log10": False,
    }
    midpoint = "2000-01-01T00:00:01"
    try:
        full = get_spectrogram_cache(cfg)
        assert get_spectrogram_cache(dict(cfg)) is full
        tail = get_spectrogram_cache({**cfg, "spectrogram_time_start": midpoint})
        head = get_spectrogram_cache({**cfg, "spectrogram_time_end": midpoint})
        np.testing.assert_array_equal(tail.data, RR[:, 1:])
        np.testing.assert_array_equal(head.data, RR[:, :2])
        cfg.update(spectrogram_time_end=midpoint, spectrogram_time_display_mode="full")
        np.testing.assert_array_equal(get_spectrogram_cache(cfg).data, RR)
        cfg.update(
            spectrogram_title="Custom view",
            spectrogram_cmap="plasma",
            spectrogram_vmin=0.4,
            spectrogram_vmax=7.0,
        )
        custom = get_spectrogram_cache(cfg)
        assert (custom.cmap, custom.vmin, custom.vmax) == ("plasma", 0.4, 7.0)
        assert custom.title.startswith("Custom view")
        cfg.update(
            spectrogram_time_display_mode="auto_radio",
            spectrogram_time_margin_seconds=0,
        )
        window = full.time_datetimes[1:]
        np.testing.assert_array_equal(
            get_spectrogram_cache(cfg, window).data, RR[:, 1:]
        )
        cfg["spectrogram_time_margin_seconds"] = 1
        np.testing.assert_array_equal(get_spectrogram_cache(cfg, window).data, RR)
    finally:
        clear_spectrogram_cache()


def test_cached_view_cannot_bypass_stricter_time_coverage(tmp_path):
    path = _write(tmp_path / "single.fits", RR, "RR")
    cfg = {
        "enable_spectrogram_panel": True,
        "spectrogram_file_path": str(path),
        "spectrogram_polarization": "RR",
        "spectrogram_time_end": "2000-01-01T00:00:05",
        "spectrogram_disable_on_time_mismatch": False,
    }
    try:
        with pytest.warns(UserWarning, match="gaps"):
            assert get_spectrogram_cache(cfg) is not None
        cfg["spectrogram_disable_on_time_mismatch"] = True
        with pytest.warns(UserWarning):
            assert get_spectrogram_cache(cfg) is None
    finally:
        clear_spectrogram_cache()


@pytest.mark.parametrize("frequencies", [(100, 101, 120), (120, 101, 100)])
def test_lazy_reader_rejects_disjoint_bands_and_empty_intervals(tmp_path, frequencies):
    from datetime import timedelta

    from solar_toolkit.radio._lazy_spectrogram import read_cso_fits

    path = _write(tmp_path / "lazy.fits", RR, "RR", frequencies)
    spectra, handle = read_cso_fits(str(path))
    try:
        (spec,) = spectra
        start, end = spec.dt_base, spec.dt_base + timedelta(seconds=2)
        assert spec.polar == "RR"
        for lo, hi in [(250, 300), (50, 70), (102, 110)]:
            with pytest.raises(ValueError, match=rf"no .*samples.*{lo}.*{hi}"):
                spec.read_slice_rebinned(start, end, lo, hi, 1, 1)
        with pytest.raises(ValueError, match="no .*samples"):
            spec.read_slice_rebinned(
                start + timedelta(seconds=0.2),
                start + timedelta(seconds=0.7),
                100,
                120,
                1,
                1,
            )
        selected, times, freq = spec.read_slice_rebinned(start, end, 110, 101, 1, 1)
        np.testing.assert_array_equal(freq, [101])
        np.testing.assert_array_equal(times, [0, 1, 2])
        np.testing.assert_array_equal(selected, [RR[1]])
    finally:
        handle.close()
