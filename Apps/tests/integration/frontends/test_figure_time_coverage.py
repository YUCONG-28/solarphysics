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
    binding["fallback_policy"] = fallback
    layer["source"] = store.register_figure_preview(
        workspace.id, {"temporal_binding": binding}, _png()
    )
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
    assert decision["coverage_segments"] == binding["coverage_segments"]
    assert decision["coverage_gaps"] == [_segment(1.1, 1.5)]
    assert decision["matches"] == [match]
    assert match["annotation_required"] and match["fallback_applied"] == fallback
