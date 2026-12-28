"""Dynamic spectrogram helpers for radio overlays.

English: This module owns CSO/dynamic-spectrogram caching, rebinning, and
overlay-panel drawing for radio source-map workflows.

中文：本模块负责射电源图工作流中的动态频谱缓存、重采样和叠加面板绘制。
"""

from __future__ import annotations

import datetime
import math
import os
import threading
import warnings
from dataclasses import dataclass

import matplotlib.dates as mdates
import numpy as np
from astropy.io import fits

from solar_toolkit.time import elapsed_seconds, normalize_time

from ._cso_spectrogram import polarization_order, read_cso_axes
from ._spectrogram_grid import (
    SpectrumGrid,
    exposure_bounds,
    plot_time_axis,
    sample_breaks,
    selected_bounds,
)
from ._time import shift_datetime
from .cso import cso_base_datetime
from .io import (
    index_range_from_time_values,
    index_range_from_values,
    parse_datetime_value,
)

__all__ = [
    "SpectrogramCache",
    "build_spectrogram_cache",
    "clear_spectrogram_cache",
    "get_spectrogram_cache",
    "overlay_spectrogram_panel",
    "resolve_spectrogram_time_window_multi",
]

_parse_datetime_value = parse_datetime_value
_index_range_from_values = index_range_from_values
_index_range_from_time_values = index_range_from_time_values

# Keyed cache: multiple radio events/configs can share one process without
# silently overwriting each other's rebinned dynamic spectrum.
_SPECTROGRAM_CACHE: dict[tuple, SpectrogramCache] = {}
_SPECTROGRAM_CACHE_LOCK = threading.Lock()
_SPECTROGRAM_CACHE_MAX_ITEMS = 8


@dataclass
class SpectrogramCache:
    """Cached, rebinned dynamic spectrum used by all radio-image frames."""

    data: np.ndarray
    time_nums: np.ndarray
    display_time_nums: tuple[float, float]
    time_datetimes: list[datetime.datetime]
    freq: np.ndarray
    title: str
    cmap: str
    vmin: float | None
    vmax: float | None
    cbar_label: str
    source_file: str
    source_files: list[str] | None = None
    time_bounds: np.ndarray | None = None
    frequency_bounds: np.ndarray | None = None
    explicit_time_bounds: np.ndarray | None = None


def _spectrogram_panel_enabled(cfg: dict) -> bool:
    return bool(cfg.get("enable_spectrogram_panel", False))


def _normalize_spectrogram_paths(cfg: dict) -> list[str]:
    """
    Return spectrogram FITS paths.

    Priority:
    1. cfg["spectrogram_file_paths"] if non-empty
    2. cfg["spectrogram_file_path"] as single-file fallback
    """
    raw_paths = cfg.get("spectrogram_file_paths")
    if isinstance(raw_paths, str):
        candidates = [raw_paths]
    elif isinstance(raw_paths, (list, tuple)):
        candidates = list(raw_paths)
    else:
        candidates = []

    candidates = [str(path).strip() for path in candidates if str(path).strip()]
    if not candidates:
        fallback = str(cfg.get("spectrogram_file_path") or "").strip()
        candidates = [fallback] if fallback else []

    paths = []
    for path in candidates:
        if os.path.isfile(path):
            paths.append(path)
        else:
            warnings.warn(
                f"Spectrogram FITS file does not exist and will be skipped: {path}",
                stacklevel=2,
            )
    return paths


def _read_spectrogram_file_metadata(path: str) -> dict:
    """
    Read only header/time/frequency metadata from one CSO spectrogram FITS.
    """
    with fits.open(path, memmap=True) as hdul:
        header = hdul[0].header
        time_arr, freq_arr = read_cso_axes(hdul[1], hdul[0].shape)
        dateobs = header.get("DATE-OBS") or header.get("DATE_OBS")
        if not dateobs:
            raise ValueError(f"Spectrogram FITS header lacks DATE-OBS/DATE_OBS: {path}")
        dt_base = cso_base_datetime(dateobs, time_arr)
        bounds = exposure_bounds(time_arr, hdul[1].header, header)

    finite_time = time_arr[np.isfinite(time_arr)]
    if finite_time.size == 0:
        raise ValueError(f"Spectrogram FITS time axis has no finite values: {path}")
    centers = np.unique(finite_time)
    coverage = [
        (
            shift_datetime(dt_base, float(run[0])),
            shift_datetime(dt_base, float(run[-1])),
        )
        for run in np.split(centers, sample_breaks(centers))
    ]
    file_start, file_end = coverage[0][0], coverage[-1][1]
    print(f"  - {path}")
    print(f"    file_start / file_end: {file_start} / {file_end}")
    return {
        "path": path,
        "dt_base": dt_base,
        "time_arr": time_arr,
        "sample_bounds_seconds": bounds,
        "freq_arr": freq_arr,
        "coverage_segments": coverage,
        "file_start": file_start,
        "file_end": file_end,
    }


def resolve_spectrogram_time_window_multi(cfg, radio_time_range, file_metas):
    """
    Resolve requested spectrogram time window for one or multiple FITS files.
    """
    global_file_start = min(meta["file_start"] for meta in file_metas)
    global_file_end = max(meta["file_end"] for meta in file_metas)
    mode = str(cfg.get("spectrogram_time_display_mode", "user") or "user").lower()
    if mode not in {"user", "auto_radio", "full"}:
        mode = "user"

    if mode == "full":
        t_start, t_end = global_file_start, global_file_end
    elif mode == "auto_radio":
        if radio_time_range is not None:
            margin = float(cfg.get("spectrogram_time_margin_seconds", 30.0))
            t_start = shift_datetime(radio_time_range[0], -margin)
            t_end = shift_datetime(radio_time_range[1], margin)
        else:
            t_start, t_end = global_file_start, global_file_end
    else:
        t_start = (
            _parse_datetime_value(cfg.get("spectrogram_time_start"))
            or global_file_start
        )
        t_end = (
            _parse_datetime_value(cfg.get("spectrogram_time_end")) or global_file_end
        )

    if t_start > t_end:
        t_start, t_end = t_end, t_start
    print(f"[Spectrogram time window] mode={mode}, start={t_start}, end={t_end}")
    return t_start, t_end, mode


def _spectrogram_overlap_segments(cfg, t_start, t_end, metas, *, native_end=False):
    segments = []
    for meta in metas:
        overlap_start = max(t_start, meta["file_start"])
        overlap_end = min(t_end, meta["file_end"])
        if overlap_start <= overlap_end:
            t1s = elapsed_seconds(meta["dt_base"], overlap_start)
            # The file's datetime view truncates fractional microseconds.
            # Slice by the requested end, or keep every finite native sample
            # when the request extends through the end of the file.
            t2s = np.inf if native_end else elapsed_seconds(meta["dt_base"], t_end)
            time_range = _index_range_from_time_values(
                meta["time_arr"], np.nextafter(t1s, -np.inf), np.nextafter(t2s, np.inf)
            )
            if time_range is None:
                continue
            ti0, ti1 = time_range
            actual_start = shift_datetime(meta["dt_base"], float(meta["time_arr"][ti0]))
            actual_end = shift_datetime(meta["dt_base"], float(meta["time_arr"][ti1]))
            print("  selected spectrogram segment:")
            print(f"    path: {meta['path']}")
            print(f"    overlap_start / overlap_end: {overlap_start} / {overlap_end}")
            print(f"    ti0 / ti1: {ti0} / {ti1}")
            print(f"    actual selected datetime range: {actual_start} / {actual_end}")
            segments.append(
                {
                    "meta": meta,
                    "overlap_start": overlap_start,
                    "overlap_end": overlap_end,
                    "ti0": ti0,
                    "ti1": ti1,
                }
            )

    segments.sort(key=lambda item: item["overlap_start"])
    gaps = []
    cursor = t_start
    for segment in segments:
        if elapsed_seconds(cursor, segment["overlap_start"]) > 1.0:
            gaps.append((cursor, segment["overlap_start"]))
        if segment["overlap_end"] > cursor:
            cursor = segment["overlap_end"]
    if elapsed_seconds(cursor, t_end) > 1.0:
        gaps.append((cursor, t_end))

    if gaps:
        msg = "Spectrogram files do not fully cover requested time window; gaps: " + (
            "; ".join(f"{start} -- {end}" for start, end in gaps)
        )
        warnings.warn(msg, stacklevel=2)
        if cfg.get("spectrogram_disable_on_time_mismatch", True):
            return []
    return segments


def _rebinned_axis_values(
    arr: np.ndarray, i0: int, i1: int, bin_size: int
) -> np.ndarray:
    n_raw = i1 - i0 + 1
    bin_eff = max(1, min(int(bin_size), n_raw))
    n_trim = (n_raw // bin_eff) * bin_eff
    if n_trim <= 0:
        raise ValueError("Cannot rebin an empty spectrogram axis slice")
    return arr[i0 : i0 + n_trim].reshape(-1, bin_eff).mean(axis=1)


def _read_rebinned_plane(
    plane,
    fi0: int,
    fi1: int,
    ti0: int,
    ti1: int,
    f_bin: int,
    t_bin: int,
    chunk_mem_mb: int,
) -> np.ndarray:
    """Read a frequency-time slice from FITS memmap and downsample immediately."""
    n_freq_raw = fi1 - fi0 + 1
    n_time_raw = ti1 - ti0 + 1
    if n_freq_raw <= 0 or n_time_raw <= 0:
        raise ValueError(
            f"Invalid spectrogram slice shape: n_freq={n_freq_raw}, n_time={n_time_raw}"
        )
    f_bin_eff = max(1, min(int(f_bin), n_freq_raw))
    t_bin_eff = max(1, min(int(t_bin), n_time_raw))
    n_freq_trim = (n_freq_raw // f_bin_eff) * f_bin_eff
    n_time_trim = (n_time_raw // t_bin_eff) * t_bin_eff
    if n_freq_trim <= 0 or n_time_trim <= 0:
        raise ValueError(
            f"Cannot rebin empty spectrogram slice: n_freq_trim={n_freq_trim}, "
            f"n_time_trim={n_time_trim}"
        )
    n_freq_out = n_freq_trim // f_bin_eff
    n_time_out = n_time_trim // t_bin_eff
    bytes_per_col = max(n_freq_trim * 4, 1)
    cols_per_chunk = max(
        t_bin_eff,
        (int(chunk_mem_mb * 1e6 / bytes_per_col) // t_bin_eff) * t_bin_eff,
    )
    out = np.empty((n_freq_out, n_time_out), dtype=np.float32)
    out_col = 0
    for col0 in range(0, n_time_trim, cols_per_chunk):
        col1 = min(col0 + cols_per_chunk, n_time_trim)
        n_cols = ((col1 - col0) // t_bin_eff) * t_bin_eff
        if n_cols <= 0:
            continue
        chunk = np.array(
            plane[fi0 : fi0 + n_freq_trim, ti0 + col0 : ti0 + col0 + n_cols],
            dtype=np.float32,
        )
        n_t_chunk = n_cols // t_bin_eff
        rb = chunk.reshape(n_freq_out, f_bin_eff, n_t_chunk, t_bin_eff).mean(
            axis=(1, 3), dtype=np.float32
        )
        out[:, out_col : out_col + n_t_chunk] = rb
        out_col += n_t_chunk
    return out


def _polarization_planes(raw, label, path):
    """Match FITS planes to explicitly identified circular polarizations."""
    if raw.ndim not in (2, 3):
        raise ValueError(f"Unsupported spectrogram raw ndim={raw.ndim}: {path}")
    planes = raw[None, ...] if raw.ndim == 2 else raw
    order = polarization_order(label, len(planes), path, circular_only=True)
    return dict(zip(order, planes, strict=True))


def build_spectrogram_cache(
    cfg: dict, radio_time_range=None
) -> SpectrogramCache | None:
    """Load and rebin CSO data on the requested UTC and MHz intervals.

    Return a frequency-by-time cache, warning and returning None if the
    first overlapping file has no samples in the requested band. Subsequent
    files must cover the same grid. Each FITS POLARIZA must identify the
    requested channel (LL or RR), or both channels for sum and dimensionless
    ratio. Missing or ambiguous channels, unsupported products and incompatible
    grids raise ValueError. A zero ratio denominator yields NaN. Axes with
    internal gaps retain their native samples, so the display may exceed
    the requested rebin target. Input files and configuration are unchanged.
    """
    paths = _normalize_spectrogram_paths(cfg)
    if not paths:
        warnings.warn(
            "Spectrogram panel enabled but no valid spectrogram FITS files were found.",
            stacklevel=2,
        )
        return None

    print("=" * 60)
    print("Loading dynamic spectrum once for all frames")
    print("Spectrogram files:")
    metas = [_read_spectrogram_file_metadata(path) for path in paths]
    metas.sort(key=lambda item: item["file_start"])

    t_start, t_end, mode_used = resolve_spectrogram_time_window_multi(
        cfg, radio_time_range, metas
    )
    if t_start is None or t_end is None:
        return None
    print(f"  radio_time_range: {radio_time_range}")
    print(f"  requested t_start / t_end: {t_start} / {t_end}")

    native_end = (
        mode_used == "full"
        or (mode_used == "auto_radio" and radio_time_range is None)
        or (mode_used == "user" and not cfg.get("spectrogram_time_end"))
    )
    segments = _spectrogram_overlap_segments(
        cfg, t_start, t_end, metas, native_end=native_end
    )
    if not segments:
        warnings.warn(
            "No spectrogram FITS file overlaps the requested time window; "
            "spectrogram panel disabled.",
            stacklevel=2,
        )
        return None

    paths = [segment["meta"]["path"] for segment in segments]
    f_lo = float(cfg.get("spectrogram_f_start", 80.0))
    f_hi = float(cfg.get("spectrogram_f_end", 340.0))
    if not np.isfinite([f_lo, f_hi]).all():
        raise ValueError("Spectrogram frequency limits must be finite")
    first_freq_range = _index_range_from_values(
        segments[0]["meta"]["freq_arr"], f_lo, f_hi
    )
    if first_freq_range is None:
        warnings.warn(
            f"No spectrogram frequency data in requested range {f_lo} -- {f_hi} MHz: "
            f"{segments[0]['meta']['path']}",
            stacklevel=2,
        )
        return None
    fi0_ref, fi1_ref = first_freq_range
    n_f = fi1_ref - fi0_ref + 1
    n_t_total = sum(segment["ti1"] - segment["ti0"] + 1 for segment in segments)
    t_target = int(cfg.get("spectrogram_rebin_t_target", 1000) or n_t_total)
    f_target = int(cfg.get("spectrogram_rebin_f_target", 700) or n_f)
    t_bin = max(1, n_t_total // max(t_target, 1))
    f_bin = max(1, n_f // max(f_target, 1))
    # Fixed-size block means cannot describe discontinuous bins. Keep the
    # native axis only where a block would hide a gap. The orthogonal axis
    # and contiguous files retain the configured chunked reduction.
    selected_freq = segments[0]["meta"]["freq_arr"][fi0_ref : fi1_ref + 1]
    f_bin, frequency_bounds = selected_bounds(
        segments[0]["meta"]["freq_arr"], fi0_ref, fi1_ref, f_bin
    )
    chunk_mem_mb = int(cfg.get("spectrogram_chunk_mem_mb", 64))
    requested_pol = str(cfg.get("spectrogram_polarization", "LL")).strip().lower()
    plot_kind = {
        "ll": "LL",
        "lcp": "LL",
        "rr": "RR",
        "rcp": "RR",
        "sum": "RR+LL",
        "rr+ll": "RR+LL",
        "ll+rr": "RR+LL",
        "ratio": "(RR-LL)/(RR+LL)",
        "polarization_ratio": "(RR-LL)/(RR+LL)",
    }.get(requested_pol)
    if plot_kind is None:
        raise ValueError(f"Unsupported spectrogram polarization: {requested_pol!r}")
    required = (plot_kind,) if plot_kind in {"RR", "LL"} else ("RR", "LL")

    print(f"  Frequency request: {f_lo:.1f} -- {f_hi:.1f} MHz")
    print(f"  Estimated raw slice: {n_f} x {n_t_total}; rebin f={f_bin}, t={t_bin}")

    data_parts = []
    time_num_parts = []
    time_datetime_parts = []
    support_parts = []
    explicit_parts = []
    freq_ref = None

    for segment in segments:
        meta = segment["meta"]
        path = meta["path"]
        time_arr = meta["time_arr"]
        freq_arr = meta["freq_arr"]
        fi_range = _index_range_from_values(freq_arr, f_lo, f_hi)
        if fi_range is None:
            raise ValueError(
                f"Spectrogram file has no frequency data in requested range "
                f"{f_lo} -- {f_hi} MHz: {path}"
            )
        fi0, fi1 = fi_range
        ti0, ti1 = segment["ti0"], segment["ti1"]
        native_freq = freq_arr[fi0 : fi1 + 1]
        if native_freq.shape != selected_freq.shape or not np.allclose(
            native_freq, selected_freq, rtol=0, atol=1e-3
        ):
            raise ValueError(
                f"Spectrogram frequency axes mismatch between files {paths[0]} and {path}"
            )
        exposure = meta["sample_bounds_seconds"]
        time_bin, support = selected_bounds(time_arr, ti0, ti1, t_bin, exposure)

        with fits.open(path, memmap=True) as hdul:
            planes = _polarization_planes(
                hdul[0].data, hdul[0].header.get("POLARIZA"), path
            )
            missing = [name for name in required if name not in planes]
            if missing:
                raise ValueError(
                    f"Spectrogram {plot_kind} requires missing channel "
                    f"{', '.join(missing)} in {path} (available: {', '.join(planes)})"
                )
            channels = {
                name: _read_rebinned_plane(
                    planes[name], fi0, fi1, ti0, ti1, f_bin, time_bin, chunk_mem_mb
                )
                for name in required
            }
            if plot_kind in channels:
                data_i = channels[plot_kind]
            elif plot_kind == "RR+LL":
                data_i = channels["RR"] + channels["LL"]
            else:
                rr, ll = channels["RR"], channels["LL"]
                denom = np.where(rr + ll == 0, np.nan, rr + ll)
                data_i = np.clip((rr - ll) / denom, -1.0, 1.0).astype(np.float32)

        freq_out_i = _rebinned_axis_values(freq_arr, fi0, fi1, f_bin)
        time_out_i = _rebinned_axis_values(time_arr, ti0, ti1, time_bin)
        origin = normalize_time(meta["dt_base"])
        stamps = [origin.shift(float(sec)) for sec in time_out_i]
        time_datetimes_i = [stamp.to_datetime() for stamp in stamps]
        time_nums_i, plot_bounds = plot_time_axis(
            stamps, time_out_i, support, dates=time_datetimes_i
        )

        freq_ref = freq_out_i
        support_parts.append(
            np.full((1, 2), np.nan) if plot_bounds is None else plot_bounds
        )
        explicit_parts.append(np.full(len(time_nums_i), exposure is not None))

        data_parts.append(data_i)
        time_num_parts.append(np.asarray(time_nums_i, dtype=np.float64))
        time_datetime_parts.extend(time_datetimes_i)

    data = np.concatenate(data_parts, axis=1)
    time_nums = np.concatenate(time_num_parts)
    order = np.argsort(time_nums, kind="stable")
    time_bounds = np.concatenate(support_parts)[order]
    explicit = np.concatenate(explicit_parts)[order]
    data = data[:, order]
    time_nums = time_nums[order]
    time_datetimes = [time_datetime_parts[int(idx)] for idx in order]

    keep = np.concatenate([[True], np.diff(time_nums) > 0])
    for i in np.flatnonzero(~keep):
        if not (
            np.array_equal(data[:, i], data[:, i - 1], equal_nan=True)
            and np.array_equal(time_bounds[i], time_bounds[i - 1], equal_nan=True)
            and explicit[i] == explicit[i - 1]
        ):
            raise ValueError(
                f"Conflicting spectrogram samples at {time_datetimes[i]} in {paths}"
            )
    keep_idx = np.flatnonzero(keep)
    data = data[:, keep]
    time_nums = time_nums[keep]
    time_datetimes = [time_datetimes[int(idx)] for idx in keep_idx]
    time_bounds = time_bounds[keep]
    explicit = explicit[keep]
    unknown = ~np.isfinite(time_bounds[:, 0])
    if unknown.all() and len(time_bounds) == 1:
        time_bounds = None
    elif unknown.any():
        # A single isolated frame has no known integration width.
        time_bounds[unknown] = (
            time_nums[unknown, None] + np.array([-0.5, 0.5]) / 86400e6
        )
    freq_out = np.asarray(freq_ref, dtype=float)

    if freq_out[0] > freq_out[-1]:
        freq_out = freq_out[::-1]
        frequency_bounds = frequency_bounds[::-1]
        data = data[::-1, :]

    print(f"  final concatenated shape: {data.shape}")
    print(
        f"  final concatenated time range: {time_datetimes[0]} / {time_datetimes[-1]}"
    )
    print(f"  final frequency range: {freq_out[0]:.3f} / {freq_out[-1]:.3f} MHz")

    is_ratio = requested_pol in {"ratio", "polarization_ratio"}
    use_log = bool(cfg.get("spectrogram_use_log10", True)) and not is_ratio
    if use_log:
        with np.errstate(divide="ignore", invalid="ignore"):
            data = np.log10(np.where(data > 0, data, np.nan))

    finite = data[np.isfinite(data)]
    vmin = cfg.get("spectrogram_vmin")
    vmax = cfg.get("spectrogram_vmax")
    if finite.size:
        if vmin is None:
            vmin = float(np.nanpercentile(finite, 1.0))
        if vmax is None:
            vmax = float(np.nanpercentile(finite, 99.5))
    title = cfg.get("spectrogram_title") or f"CSO dynamic spectrum {plot_kind}"
    default_label = "log10 intensity" if use_log else "intensity"
    cbar_label = cfg.get("spectrogram_colorbar_label") or (
        "polarization ratio" if is_ratio else default_label
    )
    print("  Spectrogram cache ready; subsequent frames reuse this cached array.")
    print("=" * 60)
    display_start, display_end = mdates.date2num([t_start, t_end])
    if native_end:
        display_end = max(display_end, time_nums[-1])
        if t_start == t_end and time_nums.size == 1:
            display_start = display_end
    return SpectrogramCache(
        data=np.asarray(data, dtype=np.float32),
        time_nums=np.asarray(time_nums, dtype=np.float64),
        display_time_nums=(display_start, display_end),
        time_datetimes=time_datetimes,
        freq=freq_out,
        time_bounds=time_bounds,
        explicit_time_bounds=explicit,
        frequency_bounds=frequency_bounds,
        title=f"{title} | {plot_kind}",
        cmap=cfg.get("spectrogram_cmap", "jet"),
        vmin=vmin,
        vmax=vmax,
        cbar_label=cbar_label,
        source_file=" | ".join(paths),
        source_files=paths,
    )


def _spectrogram_cache_key(cfg: dict, radio_time_range=None) -> tuple | None:
    """Key all choices that determine the cached samples, window and labels."""
    if not _spectrogram_panel_enabled(cfg):
        return None
    paths = _normalize_spectrogram_paths(cfg)
    if not paths:
        return None
    # Preserve the distinction between absent settings and explicit values
    # such as a zero rebin target, which requests the full native resolution.
    fields = (
        "spectrogram_f_start",
        "spectrogram_f_end",
        "spectrogram_rebin_t_target",
        "spectrogram_rebin_f_target",
        "spectrogram_polarization",
        "spectrogram_time_start",
        "spectrogram_time_end",
        "spectrogram_time_display_mode",
        "spectrogram_time_margin_seconds",
        "spectrogram_disable_on_time_mismatch",
        "spectrogram_use_log10",
        "spectrogram_vmin",
        "spectrogram_vmax",
        "spectrogram_title",
        "spectrogram_colorbar_label",
        "spectrogram_cmap",
    )
    options = tuple((name, repr(cfg[name])) for name in fields if name in cfg)
    return (
        tuple(_source_identity(path) for path in paths),
        options,
        repr(radio_time_range),
    )


def _source_identity(path):
    """Invalidate process-local caches when a source changes in place."""
    resolved = os.path.realpath(path)
    stat = os.stat(resolved)
    return (
        resolved,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def get_spectrogram_cache(cfg: dict, radio_time_range=None) -> SpectrogramCache | None:
    """Return a cached rebinned dynamic spectrum for one config, building if needed."""
    key = _spectrogram_cache_key(cfg, radio_time_range)
    if key is None:
        return None
    with _SPECTROGRAM_CACHE_LOCK:
        cached = _SPECTROGRAM_CACHE.get(key)
        if cached is not None:
            return cached
        cache = build_spectrogram_cache(cfg, radio_time_range)
        if cache is not None:
            if len(_SPECTROGRAM_CACHE) >= _SPECTROGRAM_CACHE_MAX_ITEMS:
                _SPECTROGRAM_CACHE.pop(next(iter(_SPECTROGRAM_CACHE)))
            _SPECTROGRAM_CACHE[key] = cache
        return cache


def clear_spectrogram_cache() -> None:
    """Drop all cached dynamic spectra, e.g. between independent events."""
    with _SPECTROGRAM_CACHE_LOCK:
        _SPECTROGRAM_CACHE.clear()


def _spectrogram_time_locator(cfg: dict, span_seconds: float):
    max_ticks = max(2, int(cfg.get("spectrogram_max_time_ticks", 8) or 8))
    if not cfg.get("spectrogram_auto_time_locator", True):
        interval = max(1, int(cfg.get("spectrogram_major_tick_seconds", 10) or 10))
        interval = max(interval, int(math.ceil(span_seconds / max_ticks)) or interval)
        return mdates.SecondLocator(interval=interval)
    if span_seconds <= 300:
        requested = max(1, int(cfg.get("spectrogram_major_tick_seconds", 10) or 10))
        interval = max(requested, int(math.ceil(span_seconds / max_ticks)) or 1)
        return mdates.SecondLocator(interval=interval)
    if span_seconds <= 3600:
        interval = max(1, int(math.ceil(span_seconds / 60.0 / max_ticks)))
        return mdates.MinuteLocator(interval=interval)
    if span_seconds <= 86400:
        interval = max(1, int(math.ceil(span_seconds / 3600.0 / max_ticks)))
        return mdates.HourLocator(interval=interval)
    return mdates.AutoDateLocator(minticks=3, maxticks=max_ticks)


def _date_num_to_datetime(value: float) -> datetime.datetime:
    return mdates.num2date(float(value)).replace(tzinfo=None)


def _spectrogram_display_data_extent(cache):
    f_min = float(np.nanmin(cache.freq))
    f_max = float(np.nanmax(cache.freq))
    data = cache.data
    if cache.freq.size >= 2 and float(cache.freq[0]) > float(cache.freq[-1]):
        data = np.flipud(data)
    x_start, x_end = cache.display_time_nums
    return data, [x_start, x_end, f_min, f_max], f_min, f_max


def overlay_spectrogram_panel(
    ax,
    cfg: dict,
    current_time: datetime.datetime | None,
    cache: SpectrogramCache | None = None,
):
    """Draw UTC versus MHz on the measured grid and return the color mesh.

    Missing cells and inferred gaps are transparent. A UTC time cursor needs
    at least one valid channel in its column. The input cache is not modified.
    Return None for unavailable data. Invalid axes raise ValueError.
    """
    if cache is None:
        cache = get_spectrogram_cache(cfg)
    if cache is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "Spectrogram unavailable", ha="center", va="center")
        return None
    grid = SpectrumGrid.from_cache(cache)
    x_start, x_end, f_min, f_max = grid.extent
    im = grid.draw(ax, cmap=cache.cmap, vmin=cache.vmin, vmax=cache.vmax)
    if cfg.get("enable_drift_rate_overlay", False):
        from .drift_rate import (
            get_or_load_drift_rate_results,
            overlay_drift_rate_results,
            save_drift_rate_diagnostics_once,
        )

        drift_results = get_or_load_drift_rate_results(cache, cfg)
        overlay_drift_rate_results(ax, drift_results, cfg)
        if cfg.get("save_drift_rate_diagnostics", False):
            save_drift_rate_diagnostics_once(drift_results, cfg, cache.source_file)
    if current_time is not None:
        current_num = mdates.date2num(current_time)
        in_range = x_start <= current_num <= x_end
        if grid.covers(current_num) and (
            in_range or not cfg.get("spectrogram_clip_current_time_line", True)
        ):
            ax.axvline(
                current_num,
                color=cfg.get("spectrogram_line_color", "white"),
                linestyle=cfg.get("spectrogram_line_style", "--"),
                linewidth=cfg.get("spectrogram_line_width", 1.6),
                alpha=cfg.get("spectrogram_line_alpha", 0.95),
                zorder=7,
            )
        elif cfg.get("spectrogram_show_out_of_range_time_note", True):
            ax.text(
                0.02,
                0.94,
                (
                    "No observed spectrum at current frame time"
                    if in_range
                    else "Current frame time outside displayed spectrum range"
                ),
                transform=ax.transAxes,
                fontsize=max(cfg.get("annotation_fontsize", 20) - 10, 8),
                color=cfg.get("tick_color", "black"),
                va="top",
                bbox=dict(facecolor="white", alpha=0.45, edgecolor="none"),
            )
    ax.set_title(cache.title, fontsize=max(cfg.get("title_fontsize", 24) - 8, 9), pad=4)
    ax.set_ylabel(
        "Frequency (MHz)", fontsize=max(cfg.get("label_fontsize", 28) - 12, 9)
    )
    ax.set_xlabel("Time (UT)", fontsize=max(cfg.get("label_fontsize", 28) - 12, 9))
    ax.xaxis_date()
    span_seconds = float((x_end - x_start) * 86400.0)
    if np.isfinite(span_seconds) and span_seconds > 0:
        ax.xaxis.set_major_locator(_spectrogram_time_locator(cfg, span_seconds))
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(cfg.get("spectrogram_xtick_format", "%H:%M:%S"))
    )
    ax.tick_params(
        labelsize=max(cfg.get("tick_fontsize", 22) - 10, 8),
        colors=cfg.get("tick_color", "black"),
    )
    ax.grid(True, linestyle=":", alpha=0.25)
    ax.set_xlim(x_start, x_end)
    ax.set_ylim(f_min, f_max)
    if cfg.get("spectrogram_draw_colorbar", True):
        cbar = ax.figure.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        cbar.set_label(
            cache.cbar_label, fontsize=max(cfg.get("tick_fontsize", 22) - 11, 8)
        )
        cbar.ax.tick_params(labelsize=max(cfg.get("tick_fontsize", 22) - 12, 8))
    return im
