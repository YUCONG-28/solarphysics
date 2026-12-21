"""Radio fit quality flags, measurements and tabular diagnostics."""

from __future__ import annotations

import math
import os
import warnings

import numpy as np

from .io import MULTI_GAUSSIAN_DIAGNOSTIC_FIELDS

__all__ = [
    "_fit_failure_warning",
    "_gaussian_fit_diag_defaults",
    "_attach_gaussian_fit_metadata",
    "_gaussian_fwhm_arcsec",
    "_center_peak_distance_arcsec",
    "_gaussian_quality_config",
    "_update_gaussian_quality",
    "_set_gaussian_failure_diag",
    "_gaussian_result_diagnostics_row",
    "multi_gaussian_diagnostics_rows",
]

_GAUSSIAN_WARNING_COUNTS = {}


def _fit_failure_warning(source_file, quality_flag, detail=""):
    key = str(quality_flag)
    _GAUSSIAN_WARNING_COUNTS[key] = _GAUSSIAN_WARNING_COUNTS.get(key, 0) + 1
    if _GAUSSIAN_WARNING_COUNTS[key] > 3:
        return
    name = os.path.basename(source_file) if source_file else "radio image"
    suffix = f" / {detail}" if detail else ""
    warnings.warn(
        f"Gaussian fit skipped for {name}: reason={quality_flag}{suffix}", stacklevel=2
    )


def _gaussian_fit_diag_defaults(cfg):
    return {
        "gaussian_fit_method": "skipped",
        "roi_used": False,
        "roi_shape": "",
        "fit_pixel_count_before_limit": 0,
        "fit_pixel_count_after_limit": 0,
        "maxfev": int(cfg.get("gaussian_fit_maxfev", 8000)),
        "initial_center_pixel": "",
        "initial_sigma_x_pixel": np.nan,
        "initial_sigma_y_pixel": np.nan,
        "normalization_scale": np.nan,
    }


def _attach_gaussian_fit_metadata(result, cfg, mask_diag, fit_input_type, fit_meta):
    result.fit_input_type = fit_input_type
    result.background_use_for_mask = bool(cfg.get("background_use_for_mask", True))
    result.background_use_for_fit = bool(cfg.get("background_use_for_fit", False))
    result.background_strategy = cfg.get("radio_background_strategy", "noise_map_only")
    result.source_snr_peak = mask_diag.get("source_snr_peak", np.nan)
    result.source_snr_mean = mask_diag.get("source_snr_mean", np.nan)
    result.background_rms_median = mask_diag.get("background_rms_median", np.nan)
    result.background_level_median = mask_diag.get("background_level_median", np.nan)
    result.mask_method = mask_diag.get("mask_method", "")
    result.peak = mask_diag.get("peak", np.nan)
    result.threshold = mask_diag.get("threshold", np.nan)
    result.fit_peak_fraction_threshold_used = mask_diag.get(
        "fit_peak_fraction_threshold_used", np.nan
    )
    result.fit_peak_fraction_candidate_counts = mask_diag.get(
        "fit_peak_fraction_candidate_counts", ""
    )
    for key, value in fit_meta.items():
        setattr(result, key, value)
    return result


def _gaussian_fwhm_arcsec(fit_result, extent, img_shape):
    if hasattr(fit_result, "wcs_fwhm_arcsec"):
        return tuple(float(value) for value in fit_result.wcs_fwhm_arcsec)
    ny, nx = img_shape
    dx = abs((extent[1] - extent[0]) / max(nx, 1))
    dy = abs((extent[3] - extent[2]) / max(ny, 1))
    width = 2.355 * fit_result.sigma_pixel[0] * dx
    height = 2.355 * fit_result.sigma_pixel[1] * dy
    return float(width), float(height)


def _center_peak_distance_arcsec(fit_result):
    raw_center = getattr(fit_result, "raw_center_arcsec", None)
    if raw_center is None:
        return np.nan
    cx, cy = fit_result.center_arcsec
    rx, ry = raw_center
    fit_result.center_peak_dx_arcsec = float(cx - rx)
    fit_result.center_peak_dy_arcsec = float(cy - ry)
    return float(math.sqrt((cx - rx) ** 2 + (cy - ry) ** 2))


def _gaussian_quality_config(cfg):
    quality_cfg = dict(cfg.get("gaussian_quality_requirements", {}) or {})
    quality_cfg.setdefault("require_quality_ok", True)
    quality_cfg.setdefault("max_fwhm_arcsec", cfg.get("max_fwhm_arcsec", 1800.0))
    quality_cfg.setdefault(
        "max_center_peak_distance_arcsec",
        cfg.get("max_center_peak_distance_arcsec", 300.0),
    )
    quality_cfg.setdefault("min_snr", cfg.get("fit_snr_threshold", 5.0))
    quality_cfg.setdefault("max_residual_rms_fraction", 0.8)
    return quality_cfg


def _update_gaussian_quality(fit_result, extent, img_shape, cfg):
    """Mark fits valid for display only when they satisfy compact-source criteria."""
    is_moment_fallback = fit_result.quality_flag == "moment_fallback"
    width, height = _gaussian_fwhm_arcsec(fit_result, extent, img_shape)
    fit_result.fwhm_width_arcsec = width
    fit_result.fwhm_height_arcsec = height
    fit_result.fwhm_major_arcsec = float(max(width, height))
    fit_result.fwhm_minor_arcsec = float(min(width, height))
    quality_cfg = _gaussian_quality_config(cfg)
    max_fwhm = float(
        quality_cfg.get("max_fwhm_arcsec", cfg.get("max_fwhm_arcsec", 1800.0))
    )
    fit_result.max_fwhm_arcsec = max_fwhm
    fit_result.fwhm_valid = bool(max(width, height) <= max_fwhm)
    fit_result.center_peak_distance_arcsec = _center_peak_distance_arcsec(fit_result)
    if not fit_result.fwhm_valid:
        fit_result.quality_flag = "unphysical_size"
        fit_result.quality_flag_detail = "skipped_large_fwhm"
        fit_result.overlay_valid = False
        fit_result.trajectory_valid = False
        return False
    max_dist = float(quality_cfg.get("max_center_peak_distance_arcsec", 300.0))
    max_dist = min(
        max_dist,
        float(cfg.get("gaussian_max_center_peak_distance_fraction_of_fwhm", 0.5))
        * fit_result.fwhm_minor_arcsec,
    )
    if (
        np.isfinite(fit_result.center_peak_distance_arcsec)
        and fit_result.center_peak_distance_arcsec > max_dist
    ):
        fit_result.quality_flag = "center_far_from_peak"
        fit_result.quality_flag_detail = "center_far_from_peak"
        fit_result.overlay_valid = False
        fit_result.trajectory_valid = False
        return False
    min_snr = float(quality_cfg.get("min_snr", cfg.get("fit_snr_threshold", 5.0)))
    if (
        fit_result.snr is not None
        and np.isfinite(fit_result.snr)
        and fit_result.snr < min_snr
    ):
        if is_moment_fallback:
            fit_result.quality_flag_detail = "low_snr"
            fit_result.overlay_valid = False
            fit_result.trajectory_valid = False
            return False
        fit_result.quality_flag = "low_snr"
        fit_result.quality_flag_detail = "low_snr"
        fit_result.overlay_valid = False
        fit_result.trajectory_valid = False
        return False
    max_resid = float(quality_cfg.get("max_residual_rms_fraction", 0.8))
    if (
        fit_result.residual_rms is not None
        and np.isfinite(fit_result.residual_rms)
        and np.isfinite(fit_result.amplitude)
        and abs(fit_result.amplitude) > 0
        and fit_result.residual_rms / abs(fit_result.amplitude) > max_resid
    ):
        fit_result.quality_flag = "high_residual"
        fit_result.quality_flag_detail = "high_residual"
        fit_result.overlay_valid = False
        fit_result.trajectory_valid = False
        return False
    if is_moment_fallback:
        fit_result.quality_flag_detail = getattr(
            fit_result, "quality_flag_detail", "moment_fallback"
        )
        overlay_valid = not quality_cfg.get("require_quality_ok", True)
        trajectory_valid = overlay_valid and bool(
            cfg.get("gaussian_allow_moment_fallback_for_trajectory", False)
        )
        fit_result.overlay_valid = (
            bool(overlay_valid)
            if cfg.get("gaussian_valid_only_for_overlay", True)
            else True
        )
        fit_result.trajectory_valid = (
            bool(trajectory_valid)
            if cfg.get("gaussian_valid_only_for_trajectory", True)
            else True
        )
        return bool(fit_result.overlay_valid)
    if quality_cfg.get("require_quality_ok", True) and fit_result.quality_flag != "ok":
        fit_result.overlay_valid = False
        fit_result.trajectory_valid = False
        return False
    valid = fit_result.quality_flag == "ok"
    fit_result.overlay_valid = (
        bool(valid) if cfg.get("gaussian_valid_only_for_overlay", True) else True
    )
    fit_result.trajectory_valid = (
        bool(valid) if cfg.get("gaussian_valid_only_for_trajectory", True) else True
    )
    return bool(fit_result.overlay_valid)


def _set_gaussian_failure_diag(
    cfg: dict, source_file, reason: str, mask_diag: dict | None = None, **extra
) -> None:
    mask_diag = mask_diag or {}
    diag = {
        "source_file": source_file or "",
        "reason": reason,
        "quality_flag": reason,
        "finite_pixel_count": extra.get("finite_pixel_count", ""),
        "mask_pixel_count": mask_diag.get(
            "mask_pixel_count", extra.get("mask_pixel_count", 0)
        ),
        "peak": mask_diag.get("peak", extra.get("peak", np.nan)),
        "background_level": mask_diag.get(
            "background_level", extra.get("background_level", np.nan)
        ),
        "noise_sigma": mask_diag.get("noise_sigma", extra.get("noise_sigma", np.nan)),
        "threshold": mask_diag.get("threshold", extra.get("threshold", np.nan)),
        "fit_input_type": extra.get(
            "fit_input_type", mask_diag.get("fit_input_type", "")
        ),
        "background_use_for_mask": extra.get(
            "background_use_for_mask", mask_diag.get("background_use_for_mask", "")
        ),
        "background_use_for_fit": extra.get(
            "background_use_for_fit", mask_diag.get("background_use_for_fit", "")
        ),
        "background_strategy": extra.get(
            "background_strategy", mask_diag.get("background_strategy", "")
        ),
        "source_snr_peak": mask_diag.get("source_snr_peak", np.nan),
        "source_snr_mean": mask_diag.get("source_snr_mean", np.nan),
        "background_rms_median": mask_diag.get("background_rms_median", np.nan),
        "background_level_median": mask_diag.get("background_level_median", np.nan),
        "mask_method": mask_diag.get("mask_method", ""),
        "fit_peak_fraction_threshold_used": mask_diag.get(
            "fit_peak_fraction_threshold_used",
            extra.get("fit_peak_fraction_threshold_used", np.nan),
        ),
        "fit_peak_fraction_candidate_counts": mask_diag.get(
            "fit_peak_fraction_candidate_counts",
            extra.get("fit_peak_fraction_candidate_counts", ""),
        ),
        "gaussian_fit_method": extra.get("gaussian_fit_method", "skipped"),
        "roi_used": extra.get("roi_used", False),
        "roi_shape": extra.get("roi_shape", ""),
        "fit_pixel_count_before_limit": extra.get("fit_pixel_count_before_limit", 0),
        "fit_pixel_count_after_limit": extra.get("fit_pixel_count_after_limit", 0),
        "maxfev": extra.get("maxfev", cfg.get("gaussian_fit_maxfev", 8000)),
        "initial_center_pixel": extra.get("initial_center_pixel", ""),
        "initial_sigma_x_pixel": extra.get("initial_sigma_x_pixel", np.nan),
        "initial_sigma_y_pixel": extra.get("initial_sigma_y_pixel", np.nan),
        "normalization_scale": extra.get("normalization_scale", np.nan),
    }
    cfg["_last_gaussian_failure_diag"] = diag


def _gaussian_result_diagnostics_row(
    fit_result, cfg, freq=None, time_str=None, polarization=None, bg_diag=None
):
    bg_diag = bg_diag or {}
    fit_input_type = getattr(
        fit_result,
        "fit_input_type",
        "background_subtracted" if cfg.get("background_use_for_fit", False) else "raw",
    )
    return {
        "source_file": fit_result.source_file,
        "time": time_str,
        "freq": freq,
        "polarization": polarization,
        "reason": getattr(fit_result, "reason", ""),
        "finite_pixel_count": "",
        "center_x_arcsec": fit_result.center_arcsec[0],
        "center_y_arcsec": fit_result.center_arcsec[1],
        "center_x_pixel": fit_result.center_pixel[0],
        "center_y_pixel": fit_result.center_pixel[1],
        "raw_peak_x_arcsec": getattr(fit_result, "raw_peak_x_arcsec", ""),
        "raw_peak_y_arcsec": getattr(fit_result, "raw_peak_y_arcsec", ""),
        "raw_peak_x_pixel": getattr(fit_result, "raw_peak_x_pixel", ""),
        "raw_peak_y_pixel": getattr(fit_result, "raw_peak_y_pixel", ""),
        "center_peak_dx_arcsec": getattr(fit_result, "center_peak_dx_arcsec", ""),
        "center_peak_dy_arcsec": getattr(fit_result, "center_peak_dy_arcsec", ""),
        "center_peak_distance_arcsec": getattr(
            fit_result, "center_peak_distance_arcsec", ""
        ),
        "sigma_x_pixel": fit_result.sigma_pixel[0],
        "sigma_y_pixel": fit_result.sigma_pixel[1],
        "fwhm_x_pixel": 2.355 * fit_result.sigma_pixel[0],
        "fwhm_y_pixel": 2.355 * fit_result.sigma_pixel[1],
        "fwhm_width_arcsec": getattr(fit_result, "fwhm_width_arcsec", ""),
        "fwhm_height_arcsec": getattr(fit_result, "fwhm_height_arcsec", ""),
        "fwhm_major_arcsec": getattr(fit_result, "fwhm_major_arcsec", ""),
        "fwhm_minor_arcsec": getattr(fit_result, "fwhm_minor_arcsec", ""),
        "max_fwhm_arcsec": getattr(
            fit_result, "max_fwhm_arcsec", cfg.get("max_fwhm_arcsec", "")
        ),
        "fwhm_valid": getattr(fit_result, "fwhm_valid", ""),
        "overlay_valid": getattr(fit_result, "overlay_valid", ""),
        "trajectory_valid": getattr(fit_result, "trajectory_valid", ""),
        "coordinate_roundtrip_error_pixel": getattr(
            fit_result, "coordinate_roundtrip_error_pixel", ""
        ),
        "theta_rad": fit_result.theta_rad,
        "amplitude": fit_result.amplitude,
        "background_level": fit_result.background_level,
        "noise_sigma": fit_result.noise_sigma,
        "snr": fit_result.snr,
        "residual_rms": fit_result.residual_rms,
        "mask_pixel_count": fit_result.mask_pixel_count,
        "quality_flag": fit_result.quality_flag,
        "quality_flag_detail": getattr(fit_result, "quality_flag_detail", ""),
        "background_strategy": getattr(
            fit_result, "background_strategy", cfg.get("radio_background_strategy", "")
        ),
        "background_use_for_mask": getattr(
            fit_result,
            "background_use_for_mask",
            cfg.get("background_use_for_mask", ""),
        ),
        "background_use_for_display": cfg.get("background_use_for_display", False),
        "background_use_for_fit": getattr(
            fit_result, "background_use_for_fit", cfg.get("background_use_for_fit", "")
        ),
        "display_input_type": cfg.get("display_input_type", "raw"),
        "background_mesh_size": cfg.get("background_mesh_size", ""),
        "background_rms_median": getattr(fit_result, "background_rms_median", ""),
        "background_level_median": getattr(fit_result, "background_level_median", ""),
        "source_snr_peak": getattr(fit_result, "source_snr_peak", ""),
        "source_snr_mean": getattr(fit_result, "source_snr_mean", ""),
        "mask_method": getattr(fit_result, "mask_method", ""),
        "fit_peak_fraction_threshold_used": getattr(
            fit_result, "fit_peak_fraction_threshold_used", ""
        ),
        "fit_peak_fraction_candidate_counts": getattr(
            fit_result, "fit_peak_fraction_candidate_counts", ""
        ),
        "background_enabled": bg_diag.get("background_enabled", False),
        "background_mode_requested": bg_diag.get("background_mode_requested", ""),
        "background_mode_used": bg_diag.get("background_mode_used", ""),
        "background_scale": bg_diag.get("background_scale", ""),
        "use_background_subtracted_for_gaussian_fit": cfg.get(
            "background_use_for_fit", False
        ),
        "fit_used_background_subtracted": cfg.get("background_use_for_fit", False),
        "fit_input_type": fit_input_type,
        "fit_background_model": cfg.get("fit_background_model", "constant"),
        "gaussian_fit_method": getattr(fit_result, "gaussian_fit_method", ""),
        "roi_used": getattr(fit_result, "roi_used", ""),
        "roi_shape": getattr(fit_result, "roi_shape", ""),
        "fit_pixel_count_before_limit": getattr(
            fit_result, "fit_pixel_count_before_limit", ""
        ),
        "fit_pixel_count_after_limit": getattr(
            fit_result, "fit_pixel_count_after_limit", ""
        ),
        "maxfev": getattr(fit_result, "maxfev", cfg.get("gaussian_fit_maxfev", "")),
        "initial_center_pixel": getattr(fit_result, "initial_center_pixel", ""),
        "initial_sigma_x_pixel": getattr(fit_result, "initial_sigma_x_pixel", ""),
        "initial_sigma_y_pixel": getattr(fit_result, "initial_sigma_y_pixel", ""),
        "normalization_scale": getattr(fit_result, "normalization_scale", ""),
        "peak": getattr(fit_result, "peak", ""),
        "threshold": getattr(fit_result, "threshold", ""),
    }


def multi_gaussian_diagnostics_rows(
    multi_fit_result,
    cfg,
    freq=None,
    time_str=None,
    polarization=None,
    bg_diag=None,
):
    if multi_fit_result is None:
        return []
    rows = []
    for fit_result in multi_fit_result.fit_results:
        row = _gaussian_result_diagnostics_row(
            fit_result, cfg, freq, time_str, polarization, bg_diag
        )
        row.update(
            {
                "source_id": getattr(fit_result, "source_id", ""),
                "source_rank": getattr(fit_result, "source_rank", ""),
                "source_is_primary": getattr(fit_result, "source_is_primary", ""),
                "source_count_mode": multi_fit_result.source_count_mode,
                "requested_source_count": (
                    multi_fit_result.requested_source_count
                    if multi_fit_result.requested_source_count is not None
                    else ""
                ),
                "detected_source_count": multi_fit_result.detected_source_count,
                "source_peak_x_pixel": getattr(fit_result, "source_peak_x_pixel", ""),
                "source_peak_y_pixel": getattr(fit_result, "source_peak_y_pixel", ""),
                "source_peak_x_arcsec": getattr(fit_result, "source_peak_x_arcsec", ""),
                "source_peak_y_arcsec": getattr(fit_result, "source_peak_y_arcsec", ""),
                "source_detection_snr": getattr(fit_result, "source_detection_snr", ""),
                "source_candidate_pixel_count": getattr(
                    fit_result, "source_candidate_pixel_count", ""
                ),
            }
        )
        rows.append(row)

    for fail in multi_fit_result.failure_rows:
        row = {field: "" for field in MULTI_GAUSSIAN_DIAGNOSTIC_FIELDS}
        row.update(
            {
                "source_file": fail.get("source_file", ""),
                "time": time_str,
                "freq": freq,
                "polarization": polarization,
                "reason": fail.get("reason", "fit_failed"),
                "quality_flag": fail.get("quality_flag", fail.get("reason", "")),
                "quality_flag_detail": fail.get("quality_flag_detail", ""),
                "finite_pixel_count": fail.get("finite_pixel_count", ""),
                "mask_pixel_count": fail.get("mask_pixel_count", ""),
                "background_level": fail.get("background_level", ""),
                "noise_sigma": fail.get("noise_sigma", ""),
                "threshold": fail.get("threshold", ""),
                "fit_input_type": fail.get("fit_input_type", ""),
                "gaussian_fit_method": fail.get("gaussian_fit_method", "skipped"),
                "source_id": fail.get("source_id", ""),
                "source_rank": fail.get("source_rank", ""),
                "source_is_primary": fail.get("source_is_primary", ""),
                "source_count_mode": multi_fit_result.source_count_mode,
                "requested_source_count": (
                    multi_fit_result.requested_source_count
                    if multi_fit_result.requested_source_count is not None
                    else ""
                ),
                "detected_source_count": multi_fit_result.detected_source_count,
                "source_peak_x_pixel": fail.get("source_peak_x_pixel", ""),
                "source_peak_y_pixel": fail.get("source_peak_y_pixel", ""),
                "source_peak_x_arcsec": fail.get("source_peak_x_arcsec", ""),
                "source_peak_y_arcsec": fail.get("source_peak_y_arcsec", ""),
                "source_detection_snr": fail.get("source_detection_snr", ""),
                "source_candidate_pixel_count": fail.get(
                    "source_candidate_pixel_count", ""
                ),
            }
        )
        rows.append(row)
    return rows
