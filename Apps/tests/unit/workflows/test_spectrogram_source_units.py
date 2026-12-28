"""Source-map labels describe only the spectra contributing to this window."""

import numpy as np
import pytest
from astropy.io import fits

from solar_apps.workflows.radio import _source_map_workflow_core as core


def _write(path, start, unit, level):
    header = fits.Header({"DATE-OBS": "2000-01-01", "POLARIZA": "RR", "BUNIT": unit})
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="2D", array=[[start, start + 1]]),
            fits.Column(name="frequency", format="2D", array=[[100, 101]]),
        ]
    )
    data = np.full((2, 2), level, dtype="f4")
    fits.HDUList([fits.PrimaryHDU(data, header), table]).writeto(path)
    return path


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_SPECTROGRAM_CACHE", None)
    monkeypatch.setattr(core, "_SPECTROGRAM_CACHE_KEY", None)
    path = _write(tmp_path / "selected.fits", 0, "SFU", 7)
    return {
        "enable_spectrogram_panel": True,
        "spectrogram_file_paths": [path],
        "spectrogram_polarization": "RR",
        "spectrogram_use_log10": False,
        "spectrogram_time_end": "2000-01-01T00:00:01",
    }


def test_unselected_file_cannot_change_units(config, tmp_path):
    selected = config["spectrogram_file_paths"][0]
    config["spectrogram_file_paths"].append(_write(tmp_path / "other.fits", 8, "K", 9))
    cache = core.get_spectrogram_cache(config)
    assert cache.cbar_label == "Intensity [SFU]"
    assert cache.source_files == [str(selected)]
    assert config["_spectrogram_unit_warnings"] == []


def test_replacing_input_refreshes_samples_and_label(config, tmp_path):
    path = config["spectrogram_file_paths"][0]
    first = core.get_spectrogram_cache(config)
    assert core.get_spectrogram_cache(config) is first
    _write(tmp_path / "new.fits", 0, "K", 9).replace(path)
    current = core.get_spectrogram_cache(config)
    assert current.cbar_label == "Intensity [K]"
    np.testing.assert_array_equal(current.data, 9)
    assert first.cbar_label == "Intensity [SFU]"
    np.testing.assert_array_equal(first.data, 7)


def test_mixed_unit_warning_remains_associated_with_cached_window(config, tmp_path):
    config["spectrogram_file_paths"].append(_write(tmp_path / "later.fits", 2, "K", 9))
    full = dict(config, spectrogram_time_end="2000-01-01T00:00:03")
    fresh = dict(full)
    with pytest.warns(UserWarning, match="BUNIT"):
        cache = core.get_spectrogram_cache(full)
    assert cache.cbar_label == "Intensity [a.u.]"
    assert core.get_spectrogram_cache(fresh) is cache
    assert "BUNIT" in fresh["_spectrogram_unit_warnings"][0]
    assert core.get_spectrogram_cache(config).cbar_label == "Intensity [SFU]"
    assert config["_spectrogram_unit_warnings"] == []
