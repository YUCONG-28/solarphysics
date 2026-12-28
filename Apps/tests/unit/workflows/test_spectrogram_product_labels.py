"""Source-map colorbars describe the selected CSO product after processing."""

import numpy as np
import pytest
from astropy.io import fits

from solar_apps.workflows.radio import _source_map_workflow_core as core


@pytest.mark.parametrize(
    "product,use_log,label,expected,unit",
    [
        ("ratio", True, None, "polarization ratio", "1"),
        ("polarization_ratio", False, None, "polarization ratio", "1"),
        ("ratio", False, "Normalized V", "Normalized V", "1"),
        ("RR", False, None, "Intensity [SFU]", "SFU"),
        ("sum", True, None, "log10(I / 1 SFU)", "SFU"),
        ("LL", True, "Custom LL", "Custom LL", "SFU"),
    ],
)
def test_colorbar_labels_match_the_requested_product(
    tmp_path, product, use_log, label, expected, unit
):
    path = tmp_path / "dual.fits"
    header = fits.Header({"BUNIT": "SFU", "POLARIZA": "RL", "DATE-OBS": "2000-01-01"})
    axis = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="2D", unit="s", array=[[0, 1]]),
            fits.Column(name="frequency", format="2D", unit="MHz", array=[[100, 101]]),
        ]
    )
    data = np.array([[[3, 6], [6, 3]], [[1, 2], [2, 1]]], dtype=np.float32)
    fits.HDUList([fits.PrimaryHDU(data, header), axis]).writeto(path)
    spectrogram = {
        "file_paths": [str(path)],
        "polarization": product,
        "use_log10": use_log,
    }
    if label is not None:
        spectrogram["colorbar_label"] = label
    cfg = core.build_config({"spectrogram": spectrogram}, core.DEFAULT_CONFIG)
    resolution = core._prepare_spectrogram_colorbar_label(cfg)
    cache = core.build_spectrogram_cache(cfg)
    assert cache.cbar_label == expected
    assert resolution["unit"] == unit
    if unit == "1":
        np.testing.assert_array_equal(cache.data, np.full((2, 2), 0.5))


def test_source_map_preload_reuses_selected_window_but_never_wrong_channel(
    tmp_path, monkeypatch
):
    from solar_apps.workflows.radio import source_map_workflow as workflow

    source = tmp_path / "source"
    source.mkdir()
    for second in (1, 2):
        header = fits.Header(
            {"DATE-OBS": f"2000-01-01T00:00:0{second}Z", "POLAR": "RR"}
        )
        fits.PrimaryHDU(np.ones((2, 2)), header).writeto(source / f"frame{second}.fits")
    path = tmp_path / "single.fits"
    header = fits.Header({"POLARIZA": "RR", "DATE-OBS": "2000-01-01"})
    axis = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="4D", unit="s", array=[[0, 1, 2, 3]]),
            fits.Column(name="frequency", format="2D", unit="MHz", array=[[100, 101]]),
        ]
    )
    data = np.arange(8, dtype=np.float32).reshape(2, 4)
    fits.HDUList([fits.PrimaryHDU(data, header), axis]).writeto(path)
    cfg = dict(
        core.DEFAULT_CONFIG,
        mode="single_band",
        study_mode="exploratory",
        data_dir=str(source),
        single_file_path=None,
        start_idx=0,
        end_idx=None,
        combine_polarizations=False,
        polarization="RR",
        output_dir=str(tmp_path / "output"),
        enable_spectrogram_panel=True,
        spectrogram_file_paths=[str(path)],
        spectrogram_time_display_mode="auto_radio",
        spectrogram_time_margin_seconds=0.0,
        spectrogram_polarization="RR",
        spectrogram_use_log10=False,
        color_range_mode="auto",
        show_plot=False,
    )
    frames = []

    def capture(path, output, config, *args, **kwargs):
        frames.append((config, core.get_spectrogram_cache(config)))

    monkeypatch.setattr(core, "_SPECTROGRAM_CACHE", None)
    monkeypatch.setattr(core, "_SPECTROGRAM_CACHE_KEY", None)
    monkeypatch.setattr(core, "_estimate_safe_workers", lambda **kwargs: 1)
    monkeypatch.setattr(workflow, "plot_single_band", capture)
    with pytest.warns(UserWarning, match="BUNIT"):
        core._run_source_map_config(cfg, argv=[])
    assert len(frames) == 2
    config, cache = frames[0]
    assert cache is frames[1][1]
    assert "BUNIT" in config["_spectrogram_unit_warnings"][0]
    np.testing.assert_array_equal(cache.data, data[:, 1:3])
    with pytest.warns(UserWarning, match="BUNIT"):
        with pytest.raises(ValueError, match="LL.*single.fits"):
            core.get_spectrogram_cache(dict(config, spectrogram_polarization="LL"))
        full = core.get_spectrogram_cache(cfg)
    np.testing.assert_array_equal(full.data, data)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("RR+LL", []),
        ("UNKNOWN_RR", []),
        ("I", []),
        ("R", ["RR"]),
        ("RCP", ["RR"]),
        ("RR", ["RR"]),
        ("L", ["LL"]),
        ("LCP", ["LL"]),
        ("LL", ["LL"]),
    ],
)
def test_lazy_cso_single_plane_cannot_supply_both_channels(tmp_path, label, expected):
    from datetime import timedelta

    from solar_apps.workflows.radio import cso_workflow as cso

    path = tmp_path / "single.fits"
    header = fits.Header({"POLARIZA": label, "DATE-OBS": "2000-01-01"})
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="2D", array=[[0, 1]]),
            fits.Column(name="frequency", format="2D", array=[[100, 101]]),
        ]
    )
    fits.HDUList([fits.PrimaryHDU(np.ones((2, 2)), header), table]).writeto(path)
    spectra, handle = cso.read_cso_fits(str(path))
    try:
        start = spectra[0].dt_base
        end = start + timedelta(seconds=1)
        selected = [
            key
            for key in ("RR", "LL")
            if cso._select_overlapping_specs(spectra, key, start, end)
        ]
        assert selected == expected
    finally:
        handle.close()
