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
