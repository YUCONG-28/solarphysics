"""The selector and preview must address the same observed cells."""

import json
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest

from solar_apps.workflows.radio import drift_selection_application as selection
from solar_toolkit.radio.spectrogram import SpectrogramCache


def test_preview_click_recovers_observed_cell_and_rejects_gaps(tmp_path):
    times = [datetime(2000, 1, 1) + timedelta(seconds=s) for s in (0, 1, 10)]
    nums = mdates.date2num(times)
    values = np.zeros((3, 3))
    values[1, 1] = 1
    values[0, 1] = np.nan
    cache = SpectrogramCache(
        values,
        nums,
        (nums[0], nums[-1]),
        times,
        np.array([100, 101, 120]),
        "Synthetic",
        "gray",
        0,
        1,
        "Intensity",
        "synthetic.fits",
    )
    path, _ = selection.render_spectrogram_selection_preview(
        cache,
        {
            "output_dir": str(tmp_path),
            "dpi": 80,
            "drift_rate_selection_metadata_json": "meta.json",
        },
    )
    meta = json.loads((tmp_path / "radio_source_maps" / "meta.json").read_text())
    box = meta["axes_bbox_px"]
    width = box["right"] - box["left"]
    height = box["bottom"] - box["top"]

    def click(seconds, mhz):
        return selection._spectrogram_coord_from_pixel(
            meta,
            box["left"] + seconds * width / 10,
            box["bottom"] - (mhz - 100) * height / 20,
        )

    point = click(1.1, 101.1)
    assert point["time_iso"] == "2000-01-01T00:00:01.000"
    assert point["frequency_mhz"] == 101
    image = plt.imread(path)
    y = int(box["bottom"] - 0.05 * height)
    assert image[y, int(box["left"] + 0.1 * width), 0] > 0.99
    assert image[y, int(box["left"] + 0.01 * width), 0] < 0.01
    for t, f in [(5, 101), (1, 110), (1, 100), (5, 110)]:
        with pytest.raises(ValueError):
            click(t, f)


def test_preview_uses_saved_pixel_grid_on_high_dpi_displays(tmp_path, monkeypatch):
    original = plt.subplots

    def retina_figure(*args, **kwargs):
        fig, ax = original(*args, **kwargs)
        fig.canvas._set_device_pixel_ratio(2)
        return fig, ax

    monkeypatch.setattr(plt, "subplots", retina_figure)
    times = [datetime(2000, 1, 1) + timedelta(seconds=s) for s in (0, 1, 10)]
    nums = mdates.date2num(times)
    cache = SpectrogramCache(
        np.ones((3, 3)),
        nums,
        (nums[0], nums[-1]),
        times,
        np.array([100, 101, 120]),
        "Synthetic",
        "gray",
        0,
        1,
        "Intensity",
        "synthetic.fits",
    )
    path, meta = selection.render_spectrogram_selection_preview(
        cache,
        {
            "output_dir": str(tmp_path),
            "dpi": 65,
            "drift_rate_selection_metadata_json": "meta.json",
        },
    )
    assert plt.imread(path).shape[:2] == (meta["fig_height_px"], meta["fig_width_px"])
    box = meta["axes_bbox_px"]
    assert 0 < box["top"] < box["bottom"] < meta["fig_height_px"]
    assert 0 < box["left"] < box["right"] < meta["fig_width_px"]
