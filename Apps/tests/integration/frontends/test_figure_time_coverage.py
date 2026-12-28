"""Figure Studio must use observed UTC intervals throughout preview and export."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from astropy.io import fits
from flask import Flask
from PIL import Image

from solar_apps.frontends.workbench.radio_workspace.api import create_radio_blueprint
from solar_apps.frontends.workbench.radio_workspace.contracts import (
    FIGURE_SCHEMA_VERSION,
)
from solar_apps.frontends.workbench.radio_workspace.figure_time import (
    FIGURE_TIME_MODEL_VERSION,
    merge_coverage_segments,
    preflight_figure,
)
from solar_apps.frontends.workbench.radio_workspace.native_previews import (
    build_native_preview,
)
from solar_apps.frontends.workbench.radio_workspace.store import RadioWorkspaceStore


def _utc(seconds):
    return f"2000-01-01T00:00:{seconds:09.6f}Z"


def _segment(start, end):
    return {"start_time_iso": _utc(start), "end_time_iso": _utc(end)}


def _layer():
    return {
        "id": "spectrum",
        "temporal_binding": {
            "kind": "spectrogram",
            "coverage_segments": [_segment(0.9, 1.1), _segment(1.5, 1.7)],
        },
    }


@pytest.mark.parametrize("start", [1.5, 5.5])
def test_spectrogram_gap_blocks_still_and_recommends_real_boundary(start):
    layer = _layer()
    segments = layer["temporal_binding"]["coverage_segments"]
    segments[1] = _segment(start, start + 0.2)
    result = preflight_figure(
        {"timeline": {"selected_time_iso": _utc(1.3)}, "layers": [layer]}
    )
    report = result["layers"][0]
    match = report["matches"][0]
    assert not result["ready"]
    assert not match["strict_match"] and not match["cursor_visible"]
    assert match["reason"] == "outside_spectrogram_coverage"
    assert report["coverage_gaps"] == [_segment(1.1, start)]
    assert report["coverage_segments"] == result["common_valid_intervals"] == segments
    assert result["recommendation"]["selected_time_iso"] == _utc(1.1)
    assert result["common_valid_time_iso"] == _utc(1.1)


def test_display_merge_does_not_expand_sequence_coverage():
    layer = _layer()
    binding = layer["temporal_binding"]
    binding["merge_gap_s"] = 1
    assert merge_coverage_segments(binding["coverage_segments"]) == [_segment(0.9, 1.7)]
    result = preflight_figure(
        {
            "timeline": {
                "mode": "sequence",
                **_segment(0.9, 1.7),
                "sample_interval_s": 0.1,
            },
            "layers": [layer],
        }
    )
    matches = result["layers"][0]["matches"]
    observed = [True] * 3 + [False] * 3 + [True] * 3
    assert [match["strict_match"] for match in matches] == observed
    assert [match["cursor_visible"] for match in matches] == observed
    assert result["longest_common_interval"] == _segment(0.9, 1.1)
    assert result["recommendation"]["estimated_frame_count"] == 3


def _write_spectrum(path, times, frequencies, data):
    primary = fits.PrimaryHDU(data)
    primary.header.update({"DATE-OBS": "2000-01-01", "POLARIZA": "RL"})
    axes = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format=f"{len(times)}D", array=[times]),
            fits.Column(
                name="frequency", format=f"{len(frequencies)}D", array=[frequencies]
            ),
        ]
    )
    fits.HDUList([primary, axes]).writeto(path)


def test_preview_heatmap_uses_cell_edges_and_observed_hover_coordinates(tmp_path):
    path = tmp_path / "nonuniform.fits"
    data = np.ones((2, 3, 3), dtype=np.float32)
    data[:, 1, 1] = 100
    data[:, 0, 1] = np.nan
    _write_spectrum(path, [0, 1, 10], [100, 101, 120], data)
    preview = build_native_preview(
        "spectrogram-coverage",
        {"primary_file": path, "use_log10": False},
        validate_path=str,
    )
    first, isolated, marker = preview["figure"]["data"]
    assert first["x"] == ["2000-01-01T00:00:00Z", _utc(0.5), "2000-01-01T00:00:01Z"]
    assert first["y"] == [99.5, 100.5, 101.5, 119.5, 120.5]
    assert first["z"][1][1] == 200
    assert first["z"][0][1] is None
    assert first["z"][2] == [None, None]
    assert first["hoverongaps"] is False
    assert first["connectgaps"] is False
    assert "00:00:01Z" in first["text"][1][1]
    assert "101.000 MHz" in first["text"][1][1]
    assert isolated["x"] == ["2000-01-01T00:00:10Z"] * 2
    assert marker["x"] == ["2000-01-01T00:00:10Z"] * 3
    assert marker["y"] == [100, 101, 120]
    assert marker["hoverinfo"] == "skip"
    json.dumps(preview, allow_nan=False)


@pytest.mark.parametrize("split_files", [True, False])
def test_spectrogram_preview_does_not_merge_gap_into_binding(tmp_path, split_files):
    left, right = [0.9, 1.0, 1.1], [1.5, 1.6, 1.7]
    form = {}
    for index, times in enumerate([left, right] if split_files else [left + right]):
        path = tmp_path / f"spectrum-{index}.fits"
        form["adjacent_file" if index else "primary_file"] = path
        _write_spectrum(
            path, times, [100, 101], np.ones((2, 2, len(times)), dtype=np.float32)
        )
    preview = build_native_preview("spectrogram-coverage", form, validate_path=str)
    observed = [_segment(0.9, 1.1), _segment(1.5, 1.7)]
    assert (
        preview["coverage_segments"]
        == preview["metadata"]["coverage_segments"]
        == observed
    )
    assert preview["metadata"]["coverage_gaps"] == [_segment(1.1, 1.5)]
    traces = preview["figure"]["data"]
    assert len(traces) == 2
    assert [trace["x"][-1] for trace in traces] == [_utc(1.1), _utc(1.7)]


def _png():
    stream = io.BytesIO()
    Image.new("RGB", (64, 64)).save(stream, format="PNG")
    stream.seek(0)
    return stream


@pytest.mark.parametrize("fallback", ["none", "out_of_range_note"])
def test_gap_export_requires_explicit_fallback_and_records_real_coverage(
    tmp_path, fallback
):
    store = RadioWorkspaceStore(tmp_path)
    workspace = store.create_workspace()
    layer = _layer()
    binding = layer["temporal_binding"]
    layer["source"] = store.register_figure_preview(
        workspace.id,
        {
            "adapter": "spectrogram-coverage",
            "coverage_basis": "sample_centers",
            "figure_time_model_version": FIGURE_TIME_MODEL_VERSION,
            "temporal_binding": binding,
        },
        _png(),
    )
    binding["fallback_policy"] = fallback
    draft = {
        "workspace_id": workspace.id,
        "figure_schema_version": FIGURE_SCHEMA_VERSION,
        "canvas": {"width": 64, "height": 64},
        "timeline": {"selected_time_iso": _utc(1.3)},
        "layers": [layer],
    }
    app = Flask(__name__)
    app.register_blueprint(
        create_radio_blueprint(store=store, root_update_token="test")
    )
    client = app.test_client()
    base = f"/api/radio/workspaces/{workspace.id}/figures"
    response = client.post(f"{base}/preflight", json={"draft": draft})
    assert response.status_code == 200, response.json
    preflight = response.json["preflight"]
    match = preflight["layers"][0]["matches"][0]
    assert not match["strict_match"] and not match["cursor_visible"]
    assert preflight["global_strict_missing_count"] == 1
    assert preflight["ready"] == (fallback == "out_of_range_note")
    response = client.post(
        f"{base}/exports",
        headers={"X-Radio-Root-Token": "test"},
        data={
            "figure": json.dumps(draft),
            "preflight": json.dumps(preflight),
            "preflight_revision": preflight["preflight_revision"],
            "manifest": "{}",
            "file": (_png(), "figure.png"),
        },
    )
    if fallback == "none":
        assert response.status_code == 409
        return
    assert response.status_code == 201, response.json
    export_id = response.json["export"]["id"]
    manifest = client.get(f"{base}/exports/{export_id}").json["manifest"]
    decision = manifest["layer_decisions"][0]
    assert (
        manifest["preflight"]["figure_time_model_version"] == FIGURE_TIME_MODEL_VERSION
    )
    reference = decision["source_fingerprint"]["references"][0]
    assert reference["coverage_basis"] == "sample_centers"
    assert reference["figure_time_model_version"] == FIGURE_TIME_MODEL_VERSION
    assert decision["coverage_segments"] == binding["coverage_segments"]
    assert decision["coverage_gaps"] == [_segment(1.1, 1.5)]
    assert decision["matches"] == [match]
    assert match["annotation_required"] and match["fallback_applied"] == fallback


@pytest.mark.parametrize("missing", ["nonfinite", "ratio", "log"])
def test_coverage_requires_a_valid_selected_product_column(tmp_path, missing):
    path = tmp_path / "product.fits"
    data = np.ones((2, 3, 5), dtype=np.float32)
    if missing == "nonfinite":
        data[:, :2, 2] = np.nan
    elif missing == "ratio":
        data[1, :2, 2] = -1
    else:
        data[:, :2, 2] = -1
    _write_spectrum(path, [1.1, 1.2, 1.3, 1.4, 1.5], [110, 120, 130], data)
    preview = build_native_preview(
        "spectrogram-coverage",
        {
            "primary_file": path,
            "frequency_end": 125,
            "polarization": "ratio" if missing == "ratio" else "sum",
            "use_log10": missing == "log",
        },
        validate_path=str,
    )
    assert preview["coverage_segments"] == [_segment(1.1, 1.2), _segment(1.4, 1.5)]
    first, second = preview["figure"]["data"]
    assert first["x"][-1] == _utc(1.2)
    assert second["x"][0] == _utc(1.4)
    assert preview["metadata"]["coverage_basis"] == "sample_centers"


def test_declared_exposures_define_coverage_and_plot_limits(tmp_path):
    path = tmp_path / "exposures.fits"
    data = np.ones((2, 2, 3), dtype=np.float32)
    _write_spectrum(path, [1.1, 1.3, 1.5], [100, 101], data)
    with fits.open(path, mode="update") as hdus:
        hdus[0].header.update({"TIMEDEL": 0.1, "TIMEPIXR": 0.25, "TIMEUNIT": "s"})
    preview = build_native_preview(
        "spectrogram-coverage", {"primary_file": path}, validate_path=str
    )
    expected = [_segment(1.075, 1.175), _segment(1.275, 1.375), _segment(1.475, 1.575)]
    assert preview["coverage_segments"] == expected
    assert preview["metadata"]["coverage_basis"] == "declared_time_bins"
    assert preview["figure"]["layout"]["xaxis"]["range"] == [_utc(1.075), _utc(1.575)]
    for trace, segment in zip(preview["figure"]["data"], expected, strict=True):
        assert trace["x"] == list(segment.values())


def test_preview_rejects_all_missing_product(tmp_path):
    path = tmp_path / "empty.fits"
    _write_spectrum(path, [1, 2, 3], [100, 101], np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="finite"):
        build_native_preview(
            "spectrogram-coverage",
            {"primary_file": path, "polarization": "ratio"},
            validate_path=str,
        )


@pytest.mark.parametrize("change", ["merged", "timeless", "legacy"])
def test_preflight_cannot_expand_registered_spectrogram_coverage(tmp_path, change):
    store = RadioWorkspaceStore(tmp_path)
    workspace = store.create_workspace()
    layer = _layer()
    metadata = {"temporal_binding": layer["temporal_binding"]}
    if change == "legacy":
        # Older snapshots already bridged gaps before persisting their binding.
        layer["temporal_binding"]["coverage_segments"] = [_segment(0.9, 1.7)]
        metadata["adapter"] = "spectrogram-coverage"
    layer["source"] = store.register_figure_preview(workspace.id, metadata, _png())
    if change == "merged":
        layer["temporal_binding"]["coverage_segments"] = [_segment(0.9, 1.7)]
    elif change == "timeless":
        layer["temporal_binding"] = {"kind": "timeless"}
    draft = {
        "workspace_id": workspace.id,
        "figure_schema_version": FIGURE_SCHEMA_VERSION,
        "timeline": {"selected_time_iso": _utc(1.3)},
        "layers": [layer],
    }
    app = Flask(__name__)
    app.register_blueprint(
        create_radio_blueprint(store=store, root_update_token="test")
    )
    response = app.test_client().post(
        f"/api/radio/workspaces/{workspace.id}/figures/preflight", json={"draft": draft}
    )
    assert response.status_code == 409
    assert "rebuild" in response.json["error"].lower()


def test_fixed_tolerance_cannot_round_out_to_an_invalid_recommendation():
    layer = _layer()
    layer["temporal_binding"]["coverage_segments"] = [_segment(1.000002, 1.000006)]
    fixed = {
        "id": "camera",
        "temporal_binding": {
            "kind": "fixed",
            "time_iso": _utc(1),
            "tolerance_s": 1.6e-6,
        },
    }
    result = preflight_figure(
        {"timeline": {"selected_time_iso": _utc(1.000002)}, "layers": [layer, fixed]}
    )
    assert not result["ready"]
    assert not result["common_valid_intervals"]
    assert result["recommendation"]["action"] == "resolve_layers"


def test_microsecond_grid_does_not_collapse_display_edges(tmp_path):
    path = tmp_path / "microseconds.fits"
    times = [1.1, 1.100001, 1.100002, 1.100003]
    _write_spectrum(path, times, [100, 101], np.ones((2, 2, 4)))
    preview = build_native_preview(
        "spectrogram-coverage", {"primary_file": path}, validate_path=str
    )
    assert preview["coverage_segments"] == [_segment(times[0], times[-1])]
    assert preview["figure"]["data"][0]["x"] == [
        _utc(times[0]),
        "2000-01-01T00:00:01.1000005Z",
        "2000-01-01T00:00:01.1000015Z",
        "2000-01-01T00:00:01.1000025Z",
        _utc(times[-1]),
    ]


def test_submicrosecond_request_cannot_round_back_into_coverage():
    with pytest.raises(ValueError, match="microsecond"):
        preflight_figure(
            {
                "timeline": {"selected_time_iso": "2000-01-01T00:00:01.1000009Z"},
                "layers": [_layer()],
            }
        )


@pytest.mark.parametrize("offset", [0, 0.000002])
def test_adjacent_declared_time_bins_preserve_microsecond_gaps(tmp_path, offset):
    form = {}
    for key, start in (("primary_file", 1.1), ("adjacent_file", 1.3 + offset)):
        path = tmp_path / f"{key}.fits"
        _write_spectrum(path, [start, start + 0.1], [100, 101], np.ones((2, 2, 2)))
        with fits.open(path, mode="update") as hdus:
            hdus[1].header.update({"TIMEDEL": 0.1, "TIMEPIXR": 0.5})
        form[key] = path
    preview = build_native_preview("spectrogram-coverage", form, validate_path=str)
    expected = (
        [_segment(1.05, 1.25), _segment(1.250002, 1.450002)]
        if offset
        else [_segment(1.05, 1.45)]
    )
    assert preview["coverage_segments"] == expected
    assert len(preview["figure"]["data"]) == len(expected)
    layer = _layer()
    layer["temporal_binding"]["coverage_segments"] = expected
    result = preflight_figure(
        {"timeline": {"selected_time_iso": _utc(1.250001)}, "layers": [layer]}
    )
    assert result["ready"] == (offset == 0)
    if offset:
        assert result["recommendation"]["selected_time_iso"] == _utc(1.25)


def test_invalid_overlapping_column_cannot_hide_valid_exposure(tmp_path):
    path = tmp_path / "overlap.fits"
    data = np.ones((2, 2, 2))
    data[:, :, 1] = np.nan
    _write_spectrum(path, [1.1, 1.15], [100, 101], data)
    with fits.open(path, mode="update") as hdus:
        hdus[0].header.update({"TIMEDEL": 0.2, "TIMEPIXR": 0.5})
    preview = build_native_preview(
        "spectrogram-coverage",
        {"primary_file": path, "use_log10": False},
        validate_path=str,
    )
    (trace,) = preview["figure"]["data"]
    assert trace["x"] == ["2000-01-01T00:00:01Z", _utc(1.2)]
    assert trace["z"] == [[2], [2]]


def test_fractional_native_end_keeps_last_preview_column(tmp_path):
    path = tmp_path / "fractional.fits"
    times = 0.1 + np.arange(6) * 0.1000008
    times[-1] += 0.0000008
    _write_spectrum(path, times, [100, 101], np.ones((2, 2, 6)))
    preview = build_native_preview(
        "spectrogram-coverage", {"primary_file": path}, validate_path=str
    )
    # Studio binds times through its existing microsecond UTC view.
    assert preview["coverage_segments"] == [_segment(0.1, 0.600004)]
    traces = preview["figure"]["data"]
    assert len(traces) == 1
    assert np.shape(traces[0]["z"]) == (2, 6)
