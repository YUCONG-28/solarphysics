"""Display-only relative intensities and optional missing-column compaction.

Relative backgrounds preserve original UTC. Compaction is an independent,
explicitly requested display transform with a mapping back to original UTC.
"""

import hashlib
from datetime import datetime, timezone

import numpy as np

from solar_toolkit._utils.numeric import numeric_data

__all__ = ["relative_background_db", "compact_spectrum_time"]


def relative_background_db(data, time, max_gap_seconds=0.0, background_percentile=20.0):
    """Express a spectrum relative to its own per-frequency background.

    ``data`` is a 2-D frequency-by-time intensity array; ``time`` is its
    strictly increasing vector of finite, unmasked UTC Unix seconds.
    Values must be in a common linear unit. The returned copy is
    ``10 * log10(I / B(f))`` in relative dB, where ``B(f)`` is
    ``background_percentile`` (default 20) of the original
    finite, positive, unmasked samples in each row. The percentile is computed
    before gap estimation; it is not an absolute flux calibration.

    Explicitly masked cells stay NaN, even when estimation is enabled.
    Nonfinite and nonpositive samples are missing for this logarithmic display.
    A channel with no positive samples remains NaN. Optional gap estimation
    fills only bounded interior missing runs whose bracketing times differ by
    at most ``max_gap_seconds`` (plus the retained microsecond allowance),
    using linear intensity rather than dB. A zero configured gap retains only
    that numerical allowance. Leading/trailing gaps remain missing and the
    original UTC axis is retained.

    Returns ``(relative_db, metadata)`` with the original array shape. Metadata
    records the selected percentile, per-channel linear baselines, estimated
    cell/column counts and remaining missing cells. Inputs are not modified.
    Shape/time-order mismatches raise ``ValueError``; invalid percentile
    arguments follow NumPy percentile validation.
    """
    values = numeric_data(data)
    times = numeric_data(time)
    if (
        values.ndim != 2
        or times.shape != (values.shape[1],)
        or not np.isfinite(times).all()
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("Expected frequency x increasing time")
    if not 0 <= background_percentile <= 100:
        raise ValueError("Percentiles must be in the range [0, 100]")
    values[values <= 0] = np.nan
    # Explicit quality exclusions are barriers to gap estimation.
    excluded = getattr(data, "mask", None)
    if excluded is not None and not callable(excluded):
        excluded = np.broadcast_to(np.asarray(excluded, dtype=bool), values.shape)
    else:
        excluded = None
    baseline = np.full(values.shape[0], np.nan)
    estimated = np.zeros_like(values, dtype=bool)
    limits = np.finfo(np.float64)
    for i, row in enumerate(values):
        good = np.flatnonzero(np.isfinite(row))
        if not good.size:
            continue
        baseline[i] = np.percentile(row[good], background_percentile)
        for j in np.flatnonzero(np.diff(good) > 1):
            a, b = good[j], good[j + 1]
            gap = slice(a + 1, b)
            if excluded is not None and excluded[i, gap].any():
                continue
            span = times[b] - times[a]
            if span <= max_gap_seconds + 1e-6:
                # A short time interval can overflow the slope in np.interp.
                if span < 1 and abs(row[b] - row[a]) >= limits.max * span:
                    weight = (times[gap] - times[a]) / span
                    row[gap] = (1 - weight) * row[a] + weight * row[b]
                else:
                    row[gap] = np.interp(times[gap], times[[a, b]], row[[a, b]])
                estimated[i, gap] = True
    # Keep ordinary ratios unchanged. Subtract logarithms only where the
    # ratio overflows or falls below the normal float64 range.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        out = values / baseline[:, None]
        extreme = np.isinf(out) | (out < limits.tiny)
        np.log10(out, out=out)
    if extreme.any():
        rows, cols = np.nonzero(extreme)
        out[rows, cols] = np.log10(values[rows, cols]) - np.log10(baseline[rows])
    out *= 10
    return out, {
        "unit": "dB above per-frequency background",
        "definition": (
            "10 log10(I / B(f)); "
            f"B(f)=percentile {background_percentile:g} of positive original samples in displayed window"
        ),
        "background_percentile": background_percentile,
        "background_linear": baseline.tolist(),
        "max_bracketing_gap_seconds": max_gap_seconds,
        "estimated_cells": int(estimated.sum()),
        "estimated_time_indices": np.flatnonzero(estimated.any(axis=0)).tolist(),
        "remaining_missing_cells": int(np.isnan(out).sum()),
        "interpolation": "linear intensity, interior short gaps only; display-only; original UTC retained",
    }


def _utc(epoch):
    return (
        datetime.fromtimestamp(float(epoch), timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def compact_spectrum_time(
    arrays, target, *, allow_outside_window=False, allow_missing_time=False
):
    """Remove entirely missing columns from a display, retaining UTC provenance.

    ``arrays`` must provide a frequency-by-time ``intensity`` array and a
    strictly increasing, finite, unmasked ``time_edges_unix`` vector with one
    more element than the time dimension. Edges and ``target`` use absolute
    UTC Unix seconds. A column is retained if any unmasked value is finite,
    including zero or negative values. This function does not apply the
    positive-only logarithmic policy of :func:`relative_background_db`.

    Returns ``(field, display_edges, retained, marker, metadata)``. ``field``
    copies retained columns unchanged; ``retained`` maps them to original
    column indices. ``display_edges`` concatenates their original widths in
    elapsed seconds from zero, so it is not a continuous UTC axis. ``marker``
    is the target's position on that display axis. Metadata retains real UTC
    segments, removal counts, hashes and cursor-roundtrip diagnostics.

    An entirely missing spectrum, invalid edge shape/order or a target without
    retained data raises ``ValueError``. ``allow_outside_window`` and
    ``allow_missing_time`` permit their respective target cases with a ``None``
    marker and explicit status; they do not invent a position. A target equal
    to the final original edge belongs to the final bin. Source arrays and
    original UTC values are not modified or interpolated.
    """
    values = arrays["intensity"]
    real_edges = numeric_data(arrays["time_edges_unix"])
    if (
        real_edges.shape != (values.shape[1] + 1,)
        or not np.isfinite(real_edges).all()
        or np.any(np.diff(real_edges) <= 0)
    ):
        raise ValueError("Invalid spectrum time edges")
    valid = np.ma.filled(np.any(np.isfinite(values), axis=0), False)
    retained = np.flatnonzero(valid)
    if not retained.size:
        raise ValueError("No observed spectrum time columns")
    field = values[:, retained]
    widths = np.diff(real_edges)[retained]
    display_edges = np.r_[0.0, np.cumsum(widths)]
    original_column = int(np.searchsorted(real_edges, target, side="right") - 1)
    if target == real_edges[-1]:
        original_column = values.shape[1] - 1
    position = int(np.searchsorted(retained, original_column))
    outside = target < real_edges[0] or target > real_edges[-1]
    marker, error = None, None
    if outside and allow_outside_window:
        cursor_status = "image_time_outside_spectrum_window"
    else:
        missing_target = not outside and (
            position >= retained.size or retained[position] != original_column
        )
        if missing_target and allow_missing_time:
            cursor_status = "image_time_no_spectrum_data"
        elif outside or missing_target:
            raise ValueError("Preview cursor has no spectrum data")
        else:
            fraction = (target - real_edges[original_column]) / widths[position]
            marker = float(display_edges[position] + fraction * widths[position])
            recovered = real_edges[original_column] + (marker - display_edges[position])
            error = float(abs(recovered - target))
            if error > 1e-6:
                raise ValueError("Compacted cursor UTC roundtrip failed")
            cursor_status = "shown"
    runs = np.r_[0, np.flatnonzero(np.diff(retained) != 1) + 1, retained.size]
    segments = []
    for start, stop in zip(runs[:-1], runs[1:], strict=True):
        a, b = int(retained[start]), int(retained[stop - 1] + 1)
        segments.append(
            {
                "original_bin_start": a,
                "original_bin_stop_exclusive": b,
                "utc_start": _utc(real_edges[a]),
                "utc_end": _utc(real_edges[b]),
                "display_start_seconds": float(display_edges[start]),
                "display_end_seconds": float(display_edges[stop]),
            }
        )
    missing = ~valid
    leading, trailing = int(retained[0]), int(values.shape[1] - retained[-1] - 1)
    info = {
        "time_axis_policy": "all-empty time columns omitted; retained columns adjacent; tick labels and cursor retain original UTC",
        "time_axis_is_continuous_utc": False,
        "original_time_columns": int(values.shape[1]),
        "displayed_time_columns": int(retained.size),
        "removed_no_data_time_columns": int(missing.sum()),
        "trimmed_leading_time_columns": leading,
        "trimmed_trailing_time_columns": trailing,
        "removed_internal_time_columns": int(missing.sum()) - leading - trailing,
        "display_start_utc": _utc(real_edges[retained[0]]),
        "display_end_utc": _utc(real_edges[retained[-1] + 1]),
        "removed_time_seconds": float(np.diff(real_edges)[missing].sum()),
        "displayed_elapsed_seconds": float(display_edges[-1]),
        "retained_time_segments": segments,
        "retained_original_bin_indices_sha256": hashlib.sha256(
            retained.astype("<i8").tobytes()
        ).hexdigest(),
        "retained_values_sha256": hashlib.sha256(field.tobytes()).hexdigest(),
        "displayed_empty_time_columns": int(
            np.sum(~np.any(np.isfinite(field), axis=0))
        ),
        "cursor_original_utc": _utc(target),
        "cursor_display_seconds": marker,
        "cursor_visible": marker is not None,
        "cursor_display_status": cursor_status,
        "cursor_utc_roundtrip_error_seconds": error,
        "source_values_modified": False,
        "interpolation_applied": False,
    }
    return field, display_edges, retained, marker, info
