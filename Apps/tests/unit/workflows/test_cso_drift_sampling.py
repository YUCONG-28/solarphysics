"""CSO drift overlays, PNG previews and picking share the observed samples."""

import json
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from matplotlib.colors import TwoSlopeNorm

from solar_apps.workflows.radio import cso_workflow as cso


@pytest.fixture
def cso_product(tmp_path):
    start = datetime(2000, 1, 1)
    path = tmp_path / "synthetic.fits"
    data = np.full((2, 3, 3), 100, dtype=np.float32)
    data[0, 1, 1] = 100_000
    data[:, 2, 1] = np.nan
    primary = fits.PrimaryHDU(data)
    primary.header["DATE-OBS"] = start.isoformat()
    primary.header["POLARIZA"] = "RCP and LCP"
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="D", array=[0, 1, 10]),
            fits.Column(name="frequency", format="E", array=[120, 101, 100]),
        ]
    )
    fits.HDUList([primary, table]).writeto(path)
    cfg = cso.PlotConfig(
        file_path=str(path),
        t_start=start,
        t_end=start + timedelta(seconds=10),
        max_workers=1,
        save_path=str(tmp_path / "result.png"),
        dpi=80,
        close_after_save=False,
        highlight_freqs=None,
        export_drift_selection_preview=True,
        drift_rate_mode="manual_json",
    )
    line = {
        "t_start": start.isoformat(),
        "t_end": (start + timedelta(seconds=1)).isoformat(),
        "f_start_mhz": 120,
        "f_end_mhz": 101,
    }
    (tmp_path / cfg.drift_rate_selection_json).write_text(json.dumps({"lines": [line]}))
    spectra, handle = cso.read_cso_fits(str(path))
    try:
        cso.process_and_plot(cfg, spectra)
        assert (tmp_path / "result.png").stat().st_size
        metadata = json.loads(
            (tmp_path / cfg.drift_rate_selection_metadata_json).read_text()
        )
        yield plt.gcf(), metadata
    finally:
        handle.close()
        plt.close(plt.gcf())


def test_cso_endpoints_and_export_use_measured_times_and_descending_frequencies(
    cso_product,
):
    figure, _ = cso_product
    base = mdates.date2num(datetime(2000, 1, 1))
    for ax in figure.axes[:2]:
        assert not ax.images
        mesh = ax.collections[0]
        cells = mesh.get_array().reshape(4, 4)
        assert cells[1, 1] == cells.max()
        assert cells.mask[2, :].all() and cells.mask[:, 2].all()
        assert cells.mask[0, 1] and not cells.mask[-1, 1]
        x, y = mesh.get_coordinates()[1:3, 1:3].mean(axis=(0, 1))
        assert (x - base) * 86400 == pytest.approx(1, abs=1e-6)
        assert y == 101
        line = ax.lines[0]
        assert line.get_xdata()[-1] == pytest.approx(x, abs=1e-11)
        assert line.get_ydata()[-1] == y
    assert isinstance(figure.axes[1].collections[0].norm, TwoSlopeNorm)


def test_cso_preview_click_and_selector_reject_missing_cells(tmp_path, cso_product):
    figure, meta = cso_product
    box = meta["axes_bbox_px"]

    def pixel(seconds, mhz):
        return (
            box["left"] + seconds * (box["right"] - box["left"]) / 10,
            box["bottom"] - (mhz - 100) * (box["bottom"] - box["top"]) / 20,
        )

    x, y = pixel(1.1, 101.1)
    point = cso._spectrogram_coord_from_pixel(meta, x, y)
    assert point["time_iso"] == "2000-01-01T00:00:01.000"
    assert point["frequency_mhz"] == 101
    for t, f in [(5, 101), (1, 110), (1, 100), (5, 110)]:
        with pytest.raises(ValueError):
            cso._spectrogram_coord_from_pixel(meta, *pixel(t, f))
    (preview,) = [p for p in tmp_path.glob("*.png") if p.name != "result.png"]
    image = plt.imread(preview)
    mesh = figure.axes[0].collections[0]
    expected = mesh.to_rgba(np.log10(100_100))
    np.testing.assert_allclose(image[int(y), int(x)], expected, atol=1 / 255)
    assert meta["cso"]
    page = cso._drift_selection_html(meta, {})
    for token in (
        "/preview.png",
        "/api/save",
        "/api/finish",
        "sample_grid",
        "t_start_num",
        "t_end_num",
    ):
        assert token in page


def test_cso_selected_iso_preserves_submicroseconds_with_legacy_date_numbers():
    start = mdates.date2num(datetime(2000, 1, 1))
    line = {
        "t_start": "2000-01-01T00:00:00.000",
        "t_end": "2000-01-01T00:00:00.000000010",
        "t_start_num": start,
        "t_end_num": start,
        "f_start_mhz": 120,
        "f_end_mhz": 101,
    }
    assert cso.calculate_drift_rate_from_line(line).duration_s == 1e-8
    # Older payloads carry a rounded millisecond string and a finer plot time.
    line.update(t_end="2000-01-01T00:00:00.001", t_end_num=start + 0.001123 / 86400)
    assert cso.calculate_drift_rate_from_line(line).duration_s == 0.001123


def test_cso_csv_preserves_microseconds_and_legacy_milliseconds(tmp_path):
    import csv

    cfg = cso.PlotConfig(save_path=str(tmp_path))
    line = {
        "t_start": "2000-01-01T00:00:00.001",
        "t_end": "2000-01-01T00:00:01.123456",
        "f_start_mhz": 120,
        "f_end_mhz": 101,
    }
    result = cso.calculate_drift_rate_from_line(line)
    cso.save_drift_rate_diagnostics_once([result], cfg, "synthetic.fits")
    with (tmp_path / cfg.drift_rate_diagnostics_csv).open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["t_start"] == line["t_start"]
    assert row["t_end"] == line["t_end"]


def test_cso_requested_rebin_must_not_hide_internal_gaps(tmp_path):
    start = datetime(2000, 1, 1)
    cfg = cso.PlotConfig(
        t_start=start,
        t_end=start + timedelta(seconds=10),
        rebin_t_target=1,
        rebin_f_target=1,
    )
    spec = cso.LazySpectrogram(
        np.eye(3),
        np.array([0, 1, 10]),
        np.array([120, 101, 100]),
        "RR",
        start.isoformat(),
        "SFU",
        start,
        str(tmp_path / "example.fits"),
    )
    assert cso.calc_bin_sizes(spec, cfg) == (1, 1)
    assert cso.calc_bin_sizes_for_specs([spec], cfg, cfg.t_start, cfg.t_end) == (1, 1)


def test_cropped_cso_retains_time_and_frequency_breaks(tmp_path):
    start = datetime(2000, 1, 1)
    cfg = cso.PlotConfig(
        t_start=start + timedelta(seconds=1),
        t_end=start + timedelta(seconds=14),
        f_start=101,
        f_end=112,
        rebin_t_target=1,
        rebin_f_target=1,
    )
    spec = cso.LazySpectrogram(
        np.arange(16).reshape(4, 4),
        np.array([15, 14, 1, 0]),
        np.array([113, 112, 101, 100]),
        "RR",
        start.isoformat(),
        "SFU",
        start,
        str(tmp_path / "spectra.fits"),
    )
    assert cso.calc_bin_sizes_for_specs([spec], cfg, cfg.t_start, cfg.t_end) == (1, 1)
    data, times, freq, tx, fy = cso._read_polarization_segments_rebinned(
        [spec], cfg, cfg.t_start, cfg.t_end, 1, 1, start, "RR"
    )
    np.testing.assert_array_equal(times, [1, 14])
    np.testing.assert_array_equal(data, [[6, 5], [10, 9]])
    np.testing.assert_array_equal(tx, [[0.5, 1.5], [13.5, 14.5]])
    np.testing.assert_array_equal(fy, [[111.5, 112.5], [100.5, 101.5]])


@pytest.mark.parametrize("end_us, count", [(500000, 5), (400003, 4)])
def test_fractional_last_sample_respects_requested_window(end_us, count):
    start = datetime(2000, 1, 1)
    end = start + timedelta(microseconds=end_us)
    cfg = cso.PlotConfig(t_start=start, t_end=end, rebin_t_target=1)
    times = np.arange(5) * 0.1000008  # Last sample is 0.2 us after 0.400003.
    spec = cso.LazySpectrogram(
        np.arange(10).reshape(2, 5),
        times,
        np.array([100, 101]),
        "RR",
        start.isoformat(),
        "SFU",
        start,
    )
    data, selected, _, bounds, _ = cso._read_polarization_segments_rebinned(
        [spec], cfg, start, end, 1, 1, start, "RR"
    )
    np.testing.assert_array_equal(selected, times[:count])
    np.testing.assert_array_equal(data[0], np.arange(count))
    assert bounds.shape == (count, 2)
    assert cso.calc_bin_sizes_for_specs([spec], cfg, start, end) == (count, 1)
    assert cso._estimate_raw_selection_mb([spec], cfg, start, end) == count * 8 / 2**20


@pytest.mark.parametrize("exposure, gaps", [(None, 0), (0.099995, 2)])
def test_fractional_cadence_only_draws_real_exposure_gaps(exposure, gaps):
    start = datetime(2000, 1, 1)
    times = np.arange(3) * 0.1000005
    bounds = None
    if exposure is not None:
        bounds = times[:, None] + np.array([-0.5, 0.5]) * exposure
    spectra = [
        cso.LazySpectrogram(
            np.ones((2, 3)),
            times,
            np.array([100, 101]),
            polar,
            start.isoformat(),
            "SFU",
            start,
            sample_bounds_seconds=bounds,
        )
        for polar in ("RR", "LL")
    ]
    cfg = cso.PlotConfig(
        t_start=start,
        t_end=start + timedelta(seconds=0.3),
        max_workers=1,
        enable_drift_rate_overlay=False,
        highlight_freqs=None,
        close_after_save=False,
    )
    cso.process_and_plot(cfg, spectra)
    fig = plt.gcf()
    try:
        for ax in fig.axes[:2]:
            cells = ax.collections[0].get_array().reshape(2, -1)
            assert cells.shape == (2, 3 + gaps)
            assert np.ma.getmaskarray(cells).all(axis=0).sum() == gaps
    finally:
        plt.close(fig)


@pytest.mark.parametrize("module", ["library", "selector", "source_map", "cso"])
def test_changed_drift_file_or_window_does_not_reuse_previous_results(tmp_path, module):
    from solar_toolkit.radio import drift_rate
    from solar_apps.workflows.radio import (
        _source_map_workflow_core,
        drift_selection_application,
    )
    from types import SimpleNamespace

    api = {
        "library": drift_rate,
        "selector": drift_selection_application,
        "source_map": _source_map_workflow_core,
        "cso": cso,
    }[module]
    file = tmp_path / "line.json"
    cache = SimpleNamespace(
        source_file="one",
        freq=np.array([100, 120]),
        display_time_nums=mdates.date2num(
            [datetime(2000, 1, 1), datetime(2000, 1, 1, 0, 1)]
        ),
    )
    cfg = dict(
        enable_drift_rate_overlay=True,
        drift_rate_mode="manual_json",
        drift_rate_selection_json=str(file),
        _drift_selection_cli_path=str(file),
    )
    for seconds in (1, 3):
        line = dict(
            t_start="2000-01-01T00:00:00",
            t_end=f"2000-01-01T00:00:0{seconds}",
            f_start_mhz=110,
            f_end_mhz=101,
        )
        other = tmp_path / "replacement.json"
        other.write_text(json.dumps([line]))
        other.replace(file)
        result = api.get_or_load_drift_rate_results(cache, cfg)[0]
        assert result.duration_s == seconds and "out_of_range" not in result.warning
    cache.display_time_nums += 1
    assert "out_of_range" in api.get_or_load_drift_rate_results(cache, cfg)[0].warning
