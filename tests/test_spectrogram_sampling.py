"""Synthetic observations with two well separated spectral and temporal runs."""

import json
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest

from solar_toolkit.radio.drift_products import (
    METADATA_JSON_NAME,
    save_drift_selection_artifacts,
)
from solar_toolkit.radio.drift_rate import _spectrogram_coord_from_pixel
from solar_toolkit.radio.spectrogram import SpectrogramCache, overlay_spectrogram_panel

START = datetime(2000, 1, 1)
TIMES = [START + timedelta(seconds=s) for s in (0, 1, 10)]


def _cache():
    nums = mdates.date2num(TIMES)
    values = np.ma.zeros((3, 3))
    values[1, 1] = 1
    values[0, 1] = np.ma.masked
    return SpectrogramCache(
        values,
        nums,
        (nums[0], nums[-1]),
        TIMES,
        np.array([120, 101, 100]),
        "Synthetic",
        "gray",
        0,
        1,
        "Intensity",
        "synthetic.fits",
    )


def test_overlay_peak_and_time_marker_match_actual_measurement():
    cache = _cache()
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        overlay_spectrogram_panel(
            ax, {"spectrogram_draw_colorbar": False}, TIMES[1], cache
        )
        assert ax.lines[0].get_xdata()[0] == cache.time_nums[1]
        ax.lines[0].set_visible(False)
        ax.grid(False)
        ax.set_facecolor("red")
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())

        def color(t, f):
            x, y = ax.transData.transform(
                (mdates.date2num(START + timedelta(seconds=t)), f)
            )
            return pixels[pixels.shape[0] - int(y), int(x), :3]

        assert np.all(color(1, 101) == 255)
        for sample in [(5, 101), (1, 110), (1, 119.8)]:
            np.testing.assert_array_equal(color(*sample), [255, 0, 0])
    finally:
        plt.close(fig)


def test_padding_and_internal_gaps_do_not_have_a_current_frame():
    cache = _cache()
    cache.display_time_nums = (cache.time_nums[0] - 5 / 86400, cache.time_nums[-1])
    cache.data[:, -1] = np.ma.masked
    for t in (-3, 5, 10):
        fig, ax = plt.subplots()
        try:
            overlay_spectrogram_panel(ax, {}, START + timedelta(seconds=t), cache)
            assert not ax.lines
        finally:
            plt.close(fig)


def test_drift_export_preserves_sample_support_and_peak(tmp_path):
    cache = _cache()
    selection = dict(t_start=TIMES[1], t_end=TIMES[2], f_start_mhz=101, f_end_mhz=100)
    save_drift_selection_artifacts(
        cache.data,
        TIMES,
        cache.freq,
        [selection],
        tmp_path,
        config={"dpi": 90, "cmap": "gray", "vmin": 0, "vmax": 1},
    )
    meta = json.loads((tmp_path / METADATA_JSON_NAME).read_text())
    box = meta["axes_bbox_px"]

    def pixel(seconds, mhz):
        return (
            box["left"] + seconds / 10 * (box["right"] - box["left"]),
            box["bottom"] - (mhz - 100) / 20 * (box["bottom"] - box["top"]),
        )

    image = plt.imread(tmp_path / meta["raw_preview_png"])
    x, y = pixel(1, 101)
    assert image[int(y), int(x), 0] > 0.99
    point = _spectrogram_coord_from_pixel(meta, *pixel(1.1, 101.2))
    assert point["frequency_mhz"] == meta["selections"][0]["f_start_mhz"] == 101
    assert (
        point["time_iso"]
        == meta["selections"][0]["t_start"]
        == "2000-01-01T00:00:01.000"
    )
    assert meta["selections"][0]["duration_s"] == 9
    assert (tmp_path / "cutouts" / meta["cutouts"][0]).is_file()
    for t, f in [(5, 101), (1, 110), (1, 120)]:
        with pytest.raises(ValueError):
            _spectrogram_coord_from_pixel(meta, *pixel(t, f))
    assert cache.data.mask[0, 1]


def test_rebin_cannot_average_across_gaps_or_drop_distinct_microseconds(tmp_path):
    from astropy.io import fits

    from solar_toolkit.radio.spectrogram import build_spectrogram_cache

    path = tmp_path / "sampling.fits"
    header = fits.Header({"DATE-OBS": "2000-01-01", "POLARIZA": "RR"})
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="3D", unit="s", array=[[0, 0.000004, 10]]),
            fits.Column(
                name="frequency", format="3D", unit="MHz", array=[[100, 101, 120]]
            ),
        ]
    )
    fits.HDUList([fits.PrimaryHDU(np.eye(3, dtype="f4"), header), table]).writeto(path)
    cfg = {
        "spectrogram_file_paths": [str(path)],
        "spectrogram_polarization": "RR",
        "spectrogram_use_log10": False,
    }
    native = build_spectrogram_cache(cfg)
    assert len(native.time_datetimes) == 3
    assert native.time_datetimes[1] - native.time_datetimes[0] == timedelta(
        microseconds=4
    )
    reduced = build_spectrogram_cache(
        dict(cfg, spectrogram_rebin_t_target=1, spectrogram_rebin_f_target=1)
    )
    assert reduced.freq[-1] == 120
    assert reduced.time_datetimes[-1] == TIMES[-1]
    assert reduced.data[-1, -1] == 1


def test_selected_endpoint_keeps_utc_precision_in_overlay_and_csv(tmp_path):
    import csv

    from astropy.time import Time

    from solar_toolkit.radio.drift_rate import (
        calculate_drift_rate_from_line,
        overlay_drift_rate_results,
        save_drift_rate_diagnostics_once,
    )

    # The two samples straddle a leap second. Their SI separation is 2 s.
    line = dict(
        t_start="2016-12-31T23:59:59.000123",
        t_end=Time("2017-01-01T00:00:37.000123", scale="tai"),
        f_start_mhz=101,
        f_end_mhz=100,
    )
    result = calculate_drift_rate_from_line(line)
    assert result.duration_s == 2 and result.drift_rate_mhz_s == -0.5
    fig, ax = plt.subplots()
    try:
        overlay_drift_rate_results(ax, [result], {})
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [101, 100])
        np.testing.assert_array_equal(
            ax.lines[0].get_xdata(),
            mdates.date2num(
                [
                    datetime(2016, 12, 31, 23, 59, 59, 123),
                    datetime(2017, 1, 1, microsecond=123),
                ]
            ),
        )
    finally:
        plt.close(fig)
    cfg = {"output_dir": str(tmp_path), "drift_rate_diagnostics_csv": "points.csv"}
    save_drift_rate_diagnostics_once([result], cfg, str(tmp_path / "synthetic.fits"))
    with next(tmp_path.rglob("points.csv")).open(
        newline="", encoding="utf-8"
    ) as handle:
        row = next(csv.DictReader(handle))
    assert row["t_start"] == line["t_start"]
    assert row["t_end"] == "2017-01-01T00:00:00.000123"


def _observation(tmp_path, times, freq=(100, 101, 119, 120), name="raw", **timing):
    from astropy.io import fits

    path = tmp_path / f"{name}.fits"
    header = fits.Header({"DATE-OBS": "2000-01-01", "POLARIZA": "RR", **timing})
    data = np.arange(len(freq) * len(times), dtype="f4").reshape(len(freq), -1) + 1
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=key, format=f"{len(x)}D", unit=unit, array=[x])
            for key, unit, x in (("time", "s", times), ("frequency", "MHz", freq))
        ]
    )
    fits.HDUList([fits.PrimaryHDU(data, header), table]).writeto(path)
    return str(path)


def _build(paths, **options):
    from solar_toolkit.radio.spectrogram import build_spectrogram_cache

    return build_spectrogram_cache(
        dict(
            spectrogram_file_paths=paths,
            spectrogram_polarization="RR",
            spectrogram_use_log10=False,
            **options,
        )
    )


def test_cropped_grid_uses_original_support_before_reduction(tmp_path):
    path = _observation(tmp_path, [20, 19, 1, 0], (120, 119, 101, 100))
    cache = _build(
        [path],
        spectrogram_time_start=TIMES[1],
        spectrogram_time_end=START + timedelta(seconds=19),
        spectrogram_f_start=101,
        spectrogram_f_end=119,
        spectrogram_rebin_f_target=1,
        spectrogram_rebin_t_target=1,
    )
    np.testing.assert_array_equal(cache.data, [[11, 10], [7, 6]])
    fig, ax = plt.subplots()
    try:
        mesh = overlay_spectrogram_panel(ax, {}, TIMES[-1], cache)
        assert not ax.lines
        cells = mesh.get_array().reshape(3, 3)
        assert cells.mask[1, :].all() and cells.mask[:, 1].all()
    finally:
        plt.close(fig)
    save_drift_selection_artifacts(
        cache.data,
        cache.time_datetimes,
        cache.freq,
        [],
        tmp_path,
        config={
            "time_bounds": cache.time_bounds,
            "frequency_bounds": cache.frequency_bounds,
        },
    )
    grid = json.loads((tmp_path / METADATA_JSON_NAME).read_text())["sample_grid"]
    assert grid["frequency_mhz"] == [101, None, 119]
    assert grid["time_iso"] == [
        "2000-01-01T00:00:01.000",
        None,
        "2000-01-01T00:00:19.000",
    ]


def test_reversed_utc_grid_and_threshold():
    from solar_toolkit.radio._spectrogram_grid import SpectrumGrid

    times = [START + timedelta(seconds=s) for s in [3.5, 2.5, 1, 0]]
    grid = SpectrumGrid([[4, 3, 2, 1]], mdates.date2num(times), [101])
    np.testing.assert_array_equal(grid.data, [[1, 2, 3, 4]])
    assert grid.metadata(times)["time_iso"][1] == "2000-01-01T00:00:01.000"


@pytest.mark.parametrize(
    "times,freq",
    [
        ([0, 1, 1, 2], [101, 102]),
        ([0, 3, 2], [101, 102]),
        ([0, 1], [101, 900, 102]),
        ([0, 1], [101, 101]),
        ([0, 0.0000009, 0.0000018], [101, 102]),
    ],
)
def test_invalid_coordinates_cannot_disappear_in_rebin(tmp_path, times, freq):
    path = _observation(tmp_path, times, freq)
    with pytest.raises(ValueError):
        _build([path], spectrogram_rebin_f_target=1, spectrogram_rebin_t_target=1)


def test_compare_original_frequencies_before_rebin(tmp_path):
    paths = [
        _observation(tmp_path, [0, 1], [131, 132, 133, 134]),
        _observation(tmp_path, [2, 3], [130, 132, 133, 135], "other"),
    ]
    with pytest.raises(ValueError, match="frequency axes"):
        _build(paths, spectrogram_rebin_f_target=1)


def test_single_sample_and_decimal_endpoint(tmp_path):
    one = _build([_observation(tmp_path, [1])])
    assert one.time_datetimes == [TIMES[1]]
    four = _build([_observation(tmp_path, [0, 0.1, 0.2, 0.1 + 0.2], name="decimal")])
    assert len(four.time_datetimes) == 4


def test_explicit_exposures_exclude_dead_time(tmp_path):
    path = _observation(tmp_path, [1, 2, 3], TIMEDEL=0.1, TIMEPIXR=0.5)
    cache = _build([path], spectrogram_rebin_t_target=1)
    assert cache.data.shape == (4, 3)
    fig, ax = plt.subplots()
    try:
        overlay_spectrogram_panel(ax, {}, START + timedelta(seconds=1.5), cache)
        assert not ax.lines
    finally:
        plt.close(fig)


@pytest.mark.parametrize("width", [0.25, 1.0])
def test_end_stamped_sample_not_assigned_to_next_bin(tmp_path, width):
    from solar_toolkit.radio._spectrogram_grid import SpectrumGrid, observed_cell

    path = _observation(tmp_path, [1, 2, 3], TIMEDEL=width, TIMEPIXR=1)
    cache = _build([path])
    grid = SpectrumGrid.from_cache(cache)
    metadata = grid.metadata(cache.time_datetimes)
    for center in cache.time_nums:
        assert grid.covers(center)
        assert observed_cell(metadata, center, 101)["time_num"] == center
    if width < 1:
        assert not grid.covers(cache.time_nums[0] + 0.01 / 86400)


@pytest.mark.parametrize("reverse", [False, True])
def test_fractional_cadence_retains_last_sample_and_shared_edges(tmp_path, reverse):
    from solar_toolkit.radio._spectrogram_grid import SpectrumGrid

    times = np.arange(5) * 0.1000008
    path = _observation(tmp_path, times[::-1] if reverse else times)
    for options in (
        {},
        {"spectrogram_time_display_mode": "full"},
        {"spectrogram_time_end": START + timedelta(seconds=0.5)},
    ):
        cache = _build([path], **options)
        grid = SpectrumGrid.from_cache(cache)
        np.testing.assert_array_equal(grid.cols, np.arange(5))
        np.testing.assert_array_equal(
            cache.time_bounds[1:, 0], cache.time_bounds[:-1, 1]
        )
    # A deliberately earlier end must not be broadened to include 0.4000032 s.
    crop = _build([path], spectrogram_time_end=START + timedelta(microseconds=400003))
    assert crop.data.shape[1] == 4


@pytest.mark.parametrize("exposure, gaps", [(None, 0), (0.099995, 2)])
def test_submicrosecond_cadence_distinguishes_dead_time(tmp_path, exposure, gaps):
    from solar_toolkit.radio._spectrogram_grid import SpectrumGrid

    timing = {} if exposure is None else {"TIMEDEL": exposure}
    path = _observation(tmp_path, np.arange(3) * 0.1000005, **timing)
    grid = SpectrumGrid.from_cache(_build([path]))
    assert np.count_nonzero(grid.cols == -1) == gaps


def test_plot_axis_respects_utc_jump_and_submicrosecond_origin():
    from solar_toolkit.radio._spectrogram_grid import plot_time_axis
    from solar_toolkit.time import normalize_time

    start = normalize_time("2016-12-31T23:59:59.000000800")
    stamps = [start, start.shift(2)]
    nums, bounds = plot_time_axis(stamps, np.array([0.0, 2.0]), None)
    assert bounds is None
    midnight = mdates.date2num(datetime(2017, 1, 1))
    assert (nums[1] - midnight) * 86400 == pytest.approx(8e-7, abs=2e-7)
    assert (nums[1] - nums[0]) * 86400 == pytest.approx(1, abs=4e-7)
    with pytest.raises(ValueError):
        plot_time_axis([start.shift(1)], np.array([1.0]), None)
