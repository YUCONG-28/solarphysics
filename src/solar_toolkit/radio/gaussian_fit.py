"""Candidate selection and constrained single- and multi-source Gaussian fits."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.optimize import OptimizeWarning, curve_fit

from solar_toolkit.modeling.gaussian import elliptical_gaussian_2d

from . import gaussian_masks as _gaussian_mask_helpers
from .coordinates import (
    coordinate_roundtrip_error_pixel,
    pixel_to_data_coord,
    unravel_2d_index,
)
from .gaussian_background import _safe_rms_map, estimate_background_noise
from .gaussian_diagnostics import (
    _attach_gaussian_fit_metadata,
    _center_peak_distance_arcsec,
    _fit_failure_warning,
    _gaussian_fit_diag_defaults,
    _set_gaussian_failure_diag,
    _update_gaussian_quality,
)
from .gaussian_models import (
    elliptical_gaussian_2d_with_constant_bg,
    elliptical_gaussian_2d_with_plane_bg,
    gaussian_only_from_popt,
)

__all__ = [
    "_unravel_2d_index",
    "_select_peak_connected_mask",
    "create_source_mask",
    "GaussianFitResult",
    "GaussianSourceCandidate",
    "MultiGaussianFitResult",
    "_requested_multi_source_count",
    "_multi_source_limit",
    "_candidate_detection_masks",
    "_local_peak_coordinates",
    "_watershed_candidate_labels",
    "detect_gaussian_source_candidates",
    "_roi_slices_from_mask",
    "_weighted_moment_initial_guess",
    "_limit_fit_pixels",
    "fit_elliptical_gaussian_on_radio_image",
    "_attach_candidate_metadata",
    "_candidate_failure_row",
    "fit_multiple_gaussians_on_radio_image",
]

_unravel_2d_index = unravel_2d_index
_select_peak_connected_mask = _gaussian_mask_helpers._select_peak_connected_mask
create_source_mask = _gaussian_mask_helpers.create_source_mask


@dataclass
class GaussianFitResult:
    model: np.ndarray
    gaussian_only_model: np.ndarray
    center_pixel: tuple[float, float]
    center_arcsec: tuple[float, float]
    sigma_pixel: tuple[float, float]
    theta_rad: float
    amplitude: float
    background_level: float | None
    noise_sigma: float | None
    snr: float | None
    residual_rms: float | None
    quality_flag: str
    covariance: np.ndarray | None
    mask_pixel_count: int
    source_file: str | None = None


@dataclass
class GaussianSourceCandidate:
    source_id: int
    rank: int
    peak_pixel: tuple[float, float]
    peak_arcsec: tuple[float, float]
    peak_value: float
    detection_snr: float | None
    mask_pixel_count: int
    mask: np.ndarray


@dataclass
class MultiGaussianFitResult:
    candidates: list[GaussianSourceCandidate]
    fit_results: list[GaussianFitResult]
    primary_result: GaussianFitResult | None
    source_count_mode: str
    requested_source_count: int | None
    detected_source_count: int
    missing_source_count: int
    failure_rows: list[dict]


# Canonical models, background estimators, and masks are imported above.


def _requested_multi_source_count(cfg):
    raw = cfg.get("multi_gaussian_source_count")
    if raw in (None, ""):
        return None
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return None
    return max(count, 1)


def _multi_source_limit(cfg):
    requested = _requested_multi_source_count(cfg)
    if requested is not None:
        return requested
    return max(int(cfg.get("multi_gaussian_max_sources", 3)), 1)


def _candidate_detection_masks(work, cfg, background_map=None, rms_map=None):
    finite = np.isfinite(work)
    finite_data = work[finite]
    if finite_data.size == 0:
        return None

    peak = float(np.nanmax(finite_data))
    min_peak_fraction = float(cfg.get("multi_gaussian_min_peak_fraction", 0.30))
    grow_peak_fraction = float(cfg.get("fit_grow_peak_fraction_threshold", 0.20))
    intensity_threshold = min_peak_fraction * peak
    grow_intensity_threshold = min(grow_peak_fraction, min_peak_fraction) * peak

    bg = None
    rms = None
    use_snr = False
    if (
        cfg.get("background_use_for_mask", True)
        and background_map is not None
        and rms_map is not None
    ):
        bg = np.asarray(background_map, dtype=np.float64)
        rms = _safe_rms_map(rms_map)
        use_snr = bg.shape == work.shape and rms.shape == work.shape

    if use_snr:
        snr_map = (work - bg) / rms
        core_mask = (
            finite
            & np.isfinite(snr_map)
            & (snr_map >= float(cfg.get("fit_snr_threshold", 5.0)))
            & (work > intensity_threshold)
        )
        grow_mask = (
            finite
            & np.isfinite(snr_map)
            & (snr_map >= float(cfg.get("fit_grow_snr_threshold", 3.0)))
            & (work > grow_intensity_threshold)
        )
    else:
        _, noise_sigma = estimate_background_noise(work)
        if not np.isfinite(noise_sigma) or noise_sigma <= 0:
            noise_sigma = max(float(np.nanstd(finite_data)), 1e-12)
        snr_map = (work - float(np.nanmedian(finite_data))) / noise_sigma
        core_threshold = max(
            float(cfg.get("fit_snr_threshold", 5.0)) * noise_sigma,
            intensity_threshold,
        )
        grow_threshold = max(
            float(cfg.get("fit_grow_snr_threshold", 3.0)) * noise_sigma,
            grow_intensity_threshold,
        )
        core_mask = finite & (work > core_threshold)
        grow_mask = finite & (work > grow_threshold)

    if not np.any(core_mask):
        return None
    return {
        "peak": peak,
        "core_mask": np.asarray(core_mask, dtype=np.bool_),
        "grow_mask": np.asarray(grow_mask | core_mask, dtype=np.bool_),
        "snr_map": snr_map,
    }


def _local_peak_coordinates(work, core_mask, min_distance, max_sources):
    peak_image = np.where(core_mask & np.isfinite(work), work, -np.inf)
    coords = None
    try:
        from skimage.feature import peak_local_max

        coords = peak_local_max(
            peak_image,
            min_distance=max(int(min_distance), 1),
            exclude_border=False,
            labels=np.asarray(core_mask, dtype=np.uint8),
            num_peaks=max(int(max_sources), 1),
        )
    except Exception:
        size = max(2 * int(min_distance) + 1, 3)
        local_max = core_mask & (peak_image == maximum_filter(peak_image, size=size))
        coords = np.column_stack(np.nonzero(local_max))

    if coords is None or len(coords) == 0:
        if not np.any(core_mask):
            return []
        y, x = _unravel_2d_index(int(np.nanargmax(peak_image)), work.shape)
        coords = np.asarray([[y, x]], dtype=np.intp)

    coord_list = [
        (int(y), int(x), float(work[int(y), int(x)]))
        for y, x in np.asarray(coords, dtype=np.intp)
        if np.isfinite(work[int(y), int(x)])
    ]
    coord_list.sort(key=lambda item: item[2], reverse=True)

    min_dist2 = float(max(int(min_distance), 1) ** 2)
    selected = []
    for y, x, value in coord_list:
        if all(
            (y - kept[0]) ** 2 + (x - kept[1]) ** 2 >= min_dist2 for kept in selected
        ):
            selected.append((y, x, value))
        if len(selected) >= int(max_sources):
            break
    return selected


def _watershed_candidate_labels(work, grow_mask, peak_coords, use_watershed):
    if len(peak_coords) == 0:
        return None
    if use_watershed and len(peak_coords) > 1:
        try:
            from skimage.segmentation import watershed

            markers = np.zeros(work.shape, dtype=np.int32)
            for idx, (y, x, _) in enumerate(peak_coords, start=1):
                markers[int(y), int(x)] = idx
            finite_work = np.where(
                np.isfinite(work), work, np.nanmin(work[np.isfinite(work)])
            )
            return watershed(-finite_work, markers=markers, mask=grow_mask)
        except Exception:
            pass

    labeled, _ = label(grow_mask)
    labels_out = np.zeros(work.shape, dtype=np.int32)
    used_component_labels = set()
    out_label = 1
    for y, x, _ in peak_coords:
        component_label = int(labeled[int(y), int(x)])
        if component_label <= 0 or component_label in used_component_labels:
            continue
        labels_out[labeled == component_label] = out_label
        used_component_labels.add(component_label)
        out_label += 1
    return labels_out


def detect_gaussian_source_candidates(
    data,
    extent,
    cfg,
    background_map=None,
    rms_map=None,
    image_origin=None,
    coordinate_header=None,
):
    from solar_toolkit._utils.numeric import numeric_data

    work = numeric_data(data)
    if work.ndim != 2:
        return []
    image_origin = image_origin or cfg.get("_current_radio_image_origin", "upper")
    masks = _candidate_detection_masks(
        work, cfg, background_map=background_map, rms_map=rms_map
    )
    if masks is None:
        return []

    max_sources = _multi_source_limit(cfg)
    min_distance = int(cfg.get("multi_gaussian_min_peak_distance_pixels", 6))
    peak_coords = _local_peak_coordinates(
        work, masks["core_mask"], min_distance, max_sources
    )
    labels_map = _watershed_candidate_labels(
        work,
        masks["grow_mask"],
        peak_coords,
        bool(cfg.get("multi_gaussian_use_watershed", True)),
    )
    if labels_map is None:
        return []

    candidates = []
    min_candidate_pixels = int(cfg.get("fit_min_mask_pixels", 20))
    for rank, (peak_y, peak_x, peak_value) in enumerate(peak_coords, start=1):
        label_value = int(labels_map[int(peak_y), int(peak_x)])
        if label_value <= 0:
            candidate_mask = np.zeros(work.shape, dtype=np.bool_)
            candidate_mask[int(peak_y), int(peak_x)] = True
        else:
            candidate_mask = np.asarray(labels_map == label_value, dtype=np.bool_)
        candidate_mask &= np.isfinite(work)
        mask_count = int(np.count_nonzero(candidate_mask))
        if mask_count < min_candidate_pixels:
            continue
        snr_value = masks["snr_map"][int(peak_y), int(peak_x)]
        detection_snr = float(snr_value) if np.isfinite(snr_value) else None
        peak_arcsec = pixel_to_data_coord(
            float(peak_x), float(peak_y), extent, work.shape, origin=image_origin
        )
        if coordinate_header is not None:
            from solar_toolkit.map.coordinates import hpc_pixel_coordinates

            peak_arcsec = tuple(
                float(value)
                for value in hpc_pixel_coordinates(coordinate_header, peak_x, peak_y)
            )
        candidates.append(
            GaussianSourceCandidate(
                source_id=rank,
                rank=rank,
                peak_pixel=(float(peak_x), float(peak_y)),
                peak_arcsec=peak_arcsec,
                peak_value=float(peak_value),
                detection_snr=detection_snr,
                mask_pixel_count=mask_count,
                mask=candidate_mask,
            )
        )
        if len(candidates) >= max_sources:
            break

    candidates.sort(key=lambda item: item.peak_value, reverse=True)
    for rank, candidate in enumerate(candidates, start=1):
        candidate.rank = rank
        candidate.source_id = rank
    return candidates


def _roi_slices_from_mask(mask, shape, padding):
    if mask is None or not np.any(mask):
        return slice(0, shape[0]), slice(0, shape[1]), False
    ys, xs = np.nonzero(mask)
    if ys.size == 0 or xs.size == 0:
        return slice(0, shape[0]), slice(0, shape[1]), False
    pad = max(int(padding), 0)
    y0 = max(int(np.min(ys)) - pad, 0)
    y1 = min(int(np.max(ys)) + pad + 1, shape[0])
    x0 = max(int(np.min(xs)) - pad, 0)
    x1 = min(int(np.max(xs)) + pad + 1, shape[1])
    roi_used = (y0 > 0) or (x0 > 0) or (y1 < shape[0]) or (x1 < shape[1])
    return slice(y0, y1), slice(x0, x1), roi_used


def _weighted_moment_initial_guess(x, y, z, bg, nx, ny, peak_x, peak_y, cfg):
    weights = np.asarray(z, dtype=np.float64) - bg
    finite = np.isfinite(weights) & np.isfinite(x) & np.isfinite(y)
    weights = np.where(finite & (weights > 0), weights, 0.0)
    total = float(np.sum(weights))
    sigma_min = 1.0
    sigma_max = max(2.0, float(cfg.get("max_sigma_fraction", 0.5)) * max(nx, ny))
    if total > 0:
        cx = float(np.sum(x * weights) / total)
        cy = float(np.sum(y * weights) / total)
        var_x = float(np.sum(((x - cx) ** 2) * weights) / total)
        var_y = float(np.sum(((y - cy) ** 2) * weights) / total)
        sigma_x = math.sqrt(max(var_x, sigma_min**2))
        sigma_y = math.sqrt(max(var_y, sigma_min**2))
    else:
        cx, cy = float(peak_x), float(peak_y)
        sigma_x = max(min(nx, ny) / 12.0, sigma_min)
        sigma_y = sigma_x
    sigma_x = float(np.clip(sigma_x, sigma_min, sigma_max))
    sigma_y = float(np.clip(sigma_y, sigma_min, sigma_max))
    if not np.isfinite(cx) or not np.isfinite(cy):
        cx, cy = float(peak_x), float(peak_y)
    return cx, cy, sigma_x, sigma_y


def _limit_fit_pixels(x, y, z, peak_x, peak_y, max_pixels):
    count = int(z.size)
    max_pixels = int(max_pixels or 0)
    if max_pixels <= 0 or count <= max_pixels:
        return x, y, z, count, count
    intensity_rank = np.asarray(z, dtype=np.float64)
    finite_intensity = intensity_rank[np.isfinite(intensity_rank)]
    fill = float(np.nanmin(finite_intensity)) if finite_intensity.size else 0.0
    intensity_rank = np.where(np.isfinite(intensity_rank), intensity_rank, fill)
    dist2 = (x - peak_x) ** 2 + (y - peak_y) ** 2
    order = np.lexsort((dist2, -intensity_rank))
    keep = np.sort(order[:max_pixels])
    return x[keep], y[keep], z[keep], count, int(keep.size)


def fit_elliptical_gaussian_on_radio_image(
    data,
    extent,
    cfg,
    source_file=None,
    background_map=None,
    rms_map=None,
    fit_input_type="raw",
    image_origin=None,
    source_mask_override=None,
    coordinate_header=None,
):
    """Fit in native pixels, optionally calibrating output geometry with WCS.

    ``coordinate_header`` supplies FITS WCS for exact HPC centers/contours and
    local Jacobian-based angular widths. Without it, ``extent`` retains the
    historical affine coordinate convention. Masks are excluded; input data
    and headers are not modified. ``cfg`` receives fit diagnostics as before.
    """
    from solar_toolkit._utils.numeric import numeric_data

    work = numeric_data(data)
    image_origin = image_origin or cfg.get("_current_radio_image_origin", "upper")
    cfg.pop("_last_gaussian_failure_diag", None)
    fit_meta = _gaussian_fit_diag_defaults(cfg)
    if work.ndim != 2:
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_data",
            fit_input_type=fit_input_type,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_data", "non-2D data")
        return None
    finite_work = work[np.isfinite(work)]
    if finite_work.size == 0:
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_data",
            finite_pixel_count=0,
            fit_input_type=fit_input_type,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_data")
        return None
    peak = float(np.max(finite_work))

    ny, nx = work.shape
    y_pix = np.arange(ny, dtype=np.float64)
    x_pix = np.arange(nx, dtype=np.float64)
    X, Y = np.meshgrid(x_pix, y_pix)

    source_mask, mask_diag = create_source_mask(
        work, cfg, background_map=background_map, rms_map=rms_map
    )
    if source_mask_override is not None:
        override_mask = np.asarray(source_mask_override, dtype=np.bool_)
        if override_mask.shape != work.shape:
            raise ValueError(
                "source_mask_override shape must match the fitted radio image"
            )
        override_mask = np.asarray(override_mask & np.isfinite(work), dtype=np.bool_)
        override_count = int(np.count_nonzero(override_mask))
        source_mask = override_mask if override_count else None
        mask_diag["mask_pixel_count"] = override_count
        mask_diag["mask_method"] = (
            f"{mask_diag.get('mask_method', '')}+source_override"
            if mask_diag.get("mask_method")
            else "source_override"
        )
        if override_count:
            mask_values = work[override_mask]
            mask_diag["peak"] = float(np.nanmax(mask_values))
            if override_count >= int(cfg.get("fit_min_mask_pixels", 20)):
                mask_diag["quality_flag"] = "ok"
            else:
                mask_diag["quality_flag"] = "mask_too_small"
    mask_diag["finite_pixel_count"] = int(finite_work.size)
    mask_diag["fit_input_type"] = fit_input_type
    mask_diag["background_use_for_mask"] = bool(
        cfg.get("background_use_for_mask", True)
    )
    mask_diag["background_use_for_fit"] = bool(cfg.get("background_use_for_fit", False))
    mask_diag["background_strategy"] = cfg.get(
        "radio_background_strategy", "noise_map_only"
    )
    if cfg.get("fit_use_source_mask", True) and source_mask is None:
        if cfg.get("skip_low_quality_fit", True):
            reason = mask_diag.get("quality_flag", "mask_too_small")
            _set_gaussian_failure_diag(
                cfg,
                source_file,
                reason,
                mask_diag,
                finite_pixel_count=finite_work.size,
                **fit_meta,
            )
            _fit_failure_warning(source_file, reason)
            return None
        fit_mask = np.isfinite(work)
    elif cfg.get("fit_use_source_mask", True) and source_mask is not None:
        source_mask_bool = np.asarray(source_mask, dtype=np.bool_)
        fit_mask = source_mask_bool & np.isfinite(work)
    else:
        fit_mask = np.isfinite(work)

    if cfg.get("gaussian_fit_use_roi", True):
        roi_source = source_mask if source_mask is not None else fit_mask
        y_slice, x_slice, roi_used = _roi_slices_from_mask(
            roi_source, work.shape, cfg.get("gaussian_fit_roi_padding_pixels", 10)
        )
    else:
        y_slice, x_slice, roi_used = slice(0, ny), slice(0, nx), False
    x_offset = int(x_slice.start or 0)
    y_offset = int(y_slice.start or 0)
    roi_work = work[y_slice, x_slice]
    roi_fit_mask = fit_mask[y_slice, x_slice]
    roi_ny, roi_nx = roi_work.shape
    fit_meta["roi_used"] = bool(roi_used)
    fit_meta["roi_shape"] = f"{roi_ny}x{roi_nx}"

    y_roi = np.arange(roi_ny, dtype=np.float64)
    x_roi = np.arange(roi_nx, dtype=np.float64)
    X_roi, Y_roi = np.meshgrid(x_roi, y_roi)
    xy_fit = (X_roi[roi_fit_mask].ravel(), Y_roi[roi_fit_mask].ravel())
    z_fit = roi_work[roi_fit_mask].ravel()
    finite = np.isfinite(z_fit) & np.isfinite(xy_fit[0]) & np.isfinite(xy_fit[1])
    xy_fit = (xy_fit[0][finite], xy_fit[1][finite])
    z_fit = z_fit[finite]
    fit_meta["fit_pixel_count_before_limit"] = int(z_fit.size)
    mask_diag["mask_pixel_count"] = int(z_fit.size)
    if z_fit.size < int(cfg.get("fit_min_mask_pixels", 20)):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "mask_too_small",
            mask_diag,
            finite_pixel_count=finite_work.size,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "mask_too_small")
        return None

    local_peak = float(np.nanmax(z_fit))
    local_bg = float(mask_diag.get("background_level", np.nan))
    if not np.isfinite(local_bg):
        local_bg = float(np.nanmedian(z_fit))
    A0 = max(local_peak - local_bg, 1e-12)
    if not np.isfinite(A0):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_initial_guess",
            mask_diag,
            finite_pixel_count=finite_work.size,
            peak=peak,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_initial_guess")
        return None
    local_peak_idx = int(np.nanargmax(z_fit))
    peak_x = float(xy_fit[0][local_peak_idx])
    peak_y = float(xy_fit[1][local_peak_idx])
    xy_x, xy_y, z_fit, before_limit, after_limit = _limit_fit_pixels(
        xy_fit[0],
        xy_fit[1],
        z_fit,
        peak_x,
        peak_y,
        cfg.get("gaussian_fit_max_pixels", 5000),
    )
    xy_fit = (xy_x, xy_y)
    fit_meta["fit_pixel_count_before_limit"] = int(before_limit)
    fit_meta["fit_pixel_count_after_limit"] = int(after_limit)
    mask_diag["mask_pixel_count"] = int(after_limit)
    if z_fit.size < int(cfg.get("fit_min_mask_pixels", 20)):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "mask_too_small",
            mask_diag,
            finite_pixel_count=finite_work.size,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "mask_too_small")
        return None

    cx0, cy0, sigma_x0, sigma_y0 = _weighted_moment_initial_guess(
        xy_fit[0], xy_fit[1], z_fit, local_bg, roi_nx, roi_ny, peak_x, peak_y, cfg
    )
    fit_meta["initial_center_pixel"] = f"{cx0 + x_offset:.3f},{cy0 + y_offset:.3f}"
    fit_meta["initial_sigma_x_pixel"] = float(sigma_x0)
    fit_meta["initial_sigma_y_pixel"] = float(sigma_y0)

    if cfg.get("gaussian_fit_normalize_data", True):
        centered = z_fit - local_bg
        finite_centered = centered[np.isfinite(centered)]
        norm_scale = (
            float(np.nanpercentile(np.abs(finite_centered), 99))
            if finite_centered.size
            else np.nan
        )
        if not np.isfinite(norm_scale) or norm_scale <= 0:
            norm_scale = max(abs(A0), 1.0)
        z_curve = centered / norm_scale
        A0_curve = max(A0 / norm_scale, 1e-6)
        bg0_curve = 0.0
        bg_abs_limit = 10.0
    else:
        norm_scale = 1.0
        z_curve = z_fit
        A0_curve = A0
        bg0_curve = local_bg
        bg_abs_limit = max(abs(local_peak) * 10.0, abs(local_bg) * 10.0, 1.0)
    fit_meta["normalization_scale"] = float(norm_scale)

    background_model = cfg.get("fit_background_model", "constant")
    model_map = {
        "none": elliptical_gaussian_2d,
        "constant": elliptical_gaussian_2d_with_constant_bg,
        "plane": elliptical_gaussian_2d_with_plane_bg,
    }
    model_func = model_map.get(background_model, elliptical_gaussian_2d_with_plane_bg)
    if background_model not in model_map:
        background_model = "constant"
        model_func = model_map[background_model]

    sigma_upper = max(
        2.0, float(cfg.get("max_sigma_fraction", 0.5)) * max(roi_nx, roi_ny)
    )
    amp_upper = max(abs(A0_curve) * 10.0, 2.0)
    slope_limit = bg_abs_limit / max(roi_nx, roi_ny, 1)

    p0 = [A0_curve, float(cx0), float(cy0), sigma_x0, sigma_y0, 0.0]
    lower = [0.0, 0.0, 0.0, 0.5, 0.5, -np.pi / 2]
    upper = [amp_upper, roi_nx - 1, roi_ny - 1, sigma_upper, sigma_upper, np.pi / 2]
    if background_model == "constant":
        p0 += [bg0_curve]
        lower += [-bg_abs_limit]
        upper += [bg_abs_limit]
    elif background_model == "plane":
        p0 += [bg0_curve, 0.0, 0.0]
        lower += [-bg_abs_limit, -slope_limit, -slope_limit]
        upper += [bg_abs_limit, slope_limit, slope_limit]

    p0_arr = np.asarray(p0, dtype=float)
    lower_arr = np.asarray(lower, dtype=float)
    upper_arr = np.asarray(upper, dtype=float)
    p0_arr = np.minimum(np.maximum(p0_arr, lower_arr), upper_arr)
    if not np.all(np.isfinite(p0_arr)):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_initial_guess",
            mask_diag,
            finite_pixel_count=finite_work.size,
            peak=peak,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_initial_guess")
        return None
    initial_model = model_func(xy_fit, *p0_arr)
    if not np.all(np.isfinite(initial_model)):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_initial_residual",
            mask_diag,
            finite_pixel_count=finite_work.size,
            peak=peak,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_initial_residual")
        return None

    maxfev = int(cfg.get("gaussian_fit_maxfev", 8000))
    fit_meta["maxfev"] = maxfev
    fit_exception = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov = curve_fit(
                model_func,
                xy_fit,
                z_curve,
                p0=p0_arr,
                bounds=(lower_arr, upper_arr),
                maxfev=maxfev,
            )
    except Exception as exc:
        fit_exception = exc
        popt = None
        pcov = None
    if popt is None or not np.all(np.isfinite(popt)):
        if cfg.get("gaussian_fit_fallback_to_moment", True):
            popt = p0_arr.copy()
            pcov = None
            fit_meta["gaussian_fit_method"] = "moment_fallback"
            reason = "fit_failed_moment_fallback"
        else:
            reason = "fit_failed_no_fallback"
            _set_gaussian_failure_diag(
                cfg,
                source_file,
                reason,
                mask_diag,
                finite_pixel_count=finite_work.size,
                peak=peak,
                **fit_meta,
            )
            _fit_failure_warning(
                source_file, reason, str(fit_exception or "non-finite result")
            )
            return None
    else:
        fit_meta["gaussian_fit_method"] = "curve_fit"

    X_local_full = X - x_offset
    Y_local_full = Y - y_offset
    model_curve = model_func((X_local_full, Y_local_full), *popt).reshape(work.shape)
    model_total = (
        model_curve * norm_scale + local_bg
        if cfg.get("gaussian_fit_normalize_data", True)
        else model_curve
    )
    if not np.all(np.isfinite(model_total[fit_mask])):
        _set_gaussian_failure_diag(
            cfg,
            source_file,
            "non_finite_fit_result",
            mask_diag,
            finite_pixel_count=finite_work.size,
            peak=peak,
            **fit_meta,
        )
        _fit_failure_warning(source_file, "non_finite_fit_result")
        return None
    gaussian_curve = gaussian_only_from_popt(
        (X_local_full, Y_local_full), popt, background_model
    ).reshape(work.shape)
    gaussian_only_model = (
        gaussian_curve * norm_scale
        if cfg.get("gaussian_fit_normalize_data", True)
        else gaussian_curve
    )
    x0_fit, y0_fit = float(popt[1]) + x_offset, float(popt[2]) + y_offset
    sigma_x, sigma_y = abs(float(popt[3])), abs(float(popt[4]))
    center_arcsec = pixel_to_data_coord(
        x0_fit, y0_fit, extent, work.shape, origin=image_origin
    )
    residual = work[fit_mask] - model_total[fit_mask]
    residual_rms = float(np.sqrt(np.nanmean(residual**2))) if residual.size else np.nan
    if (
        cfg.get("background_use_for_mask", True)
        and rms_map is not None
        and np.asarray(rms_map).shape == work.shape
    ):
        safe_rms = _safe_rms_map(rms_map)
        noise_values = safe_rms[fit_mask & np.isfinite(safe_rms)]
        noise_sigma = float(np.nanmedian(noise_values)) if noise_values.size else np.nan
    else:
        _, noise_sigma = estimate_background_noise(work, fit_mask)
    if not np.isfinite(noise_sigma) or noise_sigma <= 0:
        noise_sigma = mask_diag.get("noise_sigma", np.nan)
    amplitude = float(popt[0])
    amplitude_original = (
        amplitude * norm_scale
        if cfg.get("gaussian_fit_normalize_data", True)
        else amplitude
    )
    snr = (
        float(amplitude_original / noise_sigma)
        if np.isfinite(noise_sigma) and noise_sigma > 0
        else np.nan
    )
    quality_flag = (
        "moment_fallback"
        if fit_meta["gaussian_fit_method"] == "moment_fallback"
        else "ok"
    )
    quality_flag_detail = ""
    if np.isfinite(snr) and snr < cfg.get("fit_snr_threshold", 5.0):
        if quality_flag == "moment_fallback":
            quality_flag_detail = "low_snr"
        else:
            quality_flag = "low_snr"
            quality_flag_detail = "low_snr"
    if sigma_x > cfg.get("max_sigma_fraction", 0.5) * max(nx, ny) or sigma_y > cfg.get(
        "max_sigma_fraction", 0.5
    ) * max(nx, ny):
        quality_flag = "unphysical_size"
        quality_flag_detail = "unphysical_size"

    result = GaussianFitResult(
        model=model_total,
        gaussian_only_model=gaussian_only_model,
        center_pixel=(x0_fit, y0_fit),
        center_arcsec=center_arcsec,
        sigma_pixel=(sigma_x, sigma_y),
        theta_rad=float(popt[5]),
        amplitude=amplitude_original,
        background_level=(
            float(local_bg + popt[6] * norm_scale)
            if len(popt) >= 7 and cfg.get("gaussian_fit_normalize_data", True)
            else (float(popt[6]) if len(popt) >= 7 else None)
        ),
        noise_sigma=float(noise_sigma) if np.isfinite(noise_sigma) else None,
        snr=snr if np.isfinite(snr) else None,
        residual_rms=residual_rms if np.isfinite(residual_rms) else None,
        quality_flag=quality_flag,
        covariance=pcov,
        mask_pixel_count=int(after_limit),
        source_file=source_file,
    )
    if quality_flag_detail:
        result.quality_flag_detail = quality_flag_detail
    result.source_mask = source_mask
    result.image_origin = image_origin
    result.image_extent = extent
    result.initial_center_pixel = fit_meta.get("initial_center_pixel", "")
    try:
        result.initial_center_pixel_tuple = (
            float(cx0 + x_offset),
            float(cy0 + y_offset),
        )
        result.initial_center_arcsec = pixel_to_data_coord(
            result.initial_center_pixel_tuple[0],
            result.initial_center_pixel_tuple[1],
            extent,
            work.shape,
            origin=image_origin,
        )
    except Exception:
        result.initial_center_pixel_tuple = None
        result.initial_center_arcsec = None
    result.coordinate_roundtrip_error_pixel = coordinate_roundtrip_error_pixel(
        x0_fit, y0_fit, extent, work.shape, origin=image_origin
    )
    if fit_meta["gaussian_fit_method"] == "moment_fallback":
        result.reason = "fit_failed_moment_fallback"
        if not getattr(result, "quality_flag_detail", ""):
            result.quality_flag_detail = str(fit_exception or "curve_fit_failed")
    result = _attach_gaussian_fit_metadata(
        result, cfg, mask_diag, fit_input_type, fit_meta
    )
    if coordinate_header is not None:
        from .gaussian_coordinates import attach_wcs_geometry

        peak_y, peak_x = np.unravel_index(np.nanargmax(work), work.shape)
        attach_wcs_geometry(result, coordinate_header, raw_peak_pixel=(peak_x, peak_y))
        _update_gaussian_quality(result, extent, work.shape, cfg)
    return result


def _attach_candidate_metadata(
    fit_result, candidate, source_count_mode, requested_count
):
    fit_result.source_id = candidate.source_id
    fit_result.source_rank = candidate.rank
    fit_result.source_is_primary = candidate.rank == 1
    fit_result.source_count_mode = source_count_mode
    fit_result.requested_source_count = requested_count
    fit_result.source_peak_x_pixel = candidate.peak_pixel[0]
    fit_result.source_peak_y_pixel = candidate.peak_pixel[1]
    fit_result.source_peak_x_arcsec = candidate.peak_arcsec[0]
    fit_result.source_peak_y_arcsec = candidate.peak_arcsec[1]
    fit_result.source_detection_snr = candidate.detection_snr
    fit_result.source_candidate_pixel_count = candidate.mask_pixel_count
    fit_result.raw_center_arcsec = candidate.peak_arcsec
    fit_result.raw_center_pixel = candidate.peak_pixel
    fit_result.raw_peak_x_pixel = candidate.peak_pixel[0]
    fit_result.raw_peak_y_pixel = candidate.peak_pixel[1]
    fit_result.raw_peak_x_arcsec = candidate.peak_arcsec[0]
    fit_result.raw_peak_y_arcsec = candidate.peak_arcsec[1]
    fit_result.center_peak_distance_arcsec = _center_peak_distance_arcsec(fit_result)
    return fit_result


def _candidate_failure_row(candidate, fit_cfg, reason=None):
    fail = dict(fit_cfg.get("_last_gaussian_failure_diag", {}) or {})
    fail.setdefault("reason", reason or fail.get("quality_flag", "fit_failed"))
    fail.setdefault("quality_flag", fail["reason"])
    fail.update(
        {
            "source_id": candidate.source_id,
            "source_rank": candidate.rank,
            "source_is_primary": candidate.rank == 1,
            "source_peak_x_pixel": candidate.peak_pixel[0],
            "source_peak_y_pixel": candidate.peak_pixel[1],
            "source_peak_x_arcsec": candidate.peak_arcsec[0],
            "source_peak_y_arcsec": candidate.peak_arcsec[1],
            "source_detection_snr": candidate.detection_snr,
            "source_candidate_pixel_count": candidate.mask_pixel_count,
        }
    )
    return fail


def fit_multiple_gaussians_on_radio_image(
    data,
    extent,
    cfg,
    source_file=None,
    background_map=None,
    rms_map=None,
    fit_input_type="raw",
    image_origin=None,
    coordinate_header=None,
):
    """Fit native-pixel components and optionally calibrate every result by WCS.

    ``coordinate_header`` follows the single-source fitter's exact center and
    local angular-width contract, including candidate peak annotations. The
    omitted-header path retains the historical affine extent convention.
    """
    requested_count = _requested_multi_source_count(cfg)
    source_count_mode = "requested" if requested_count is not None else "auto"
    image_origin = image_origin or cfg.get("_current_radio_image_origin", "upper")

    if requested_count == 1:
        single_result = fit_elliptical_gaussian_on_radio_image(
            data,
            extent,
            cfg,
            source_file=source_file,
            background_map=background_map,
            rms_map=rms_map,
            fit_input_type=fit_input_type,
            image_origin=image_origin,
            coordinate_header=coordinate_header,
        )
        candidates = detect_gaussian_source_candidates(
            data,
            extent,
            {**cfg, "multi_gaussian_max_sources": 1},
            background_map=background_map,
            rms_map=rms_map,
            image_origin=image_origin,
            coordinate_header=coordinate_header,
        )
        if single_result is not None and candidates:
            _attach_candidate_metadata(
                single_result, candidates[0], source_count_mode, requested_count
            )
        return MultiGaussianFitResult(
            candidates=candidates,
            fit_results=[single_result] if single_result is not None else [],
            primary_result=single_result,
            source_count_mode=source_count_mode,
            requested_source_count=requested_count,
            detected_source_count=1 if single_result is not None else 0,
            missing_source_count=0 if single_result is not None else 1,
            failure_rows=[],
        )

    candidates = detect_gaussian_source_candidates(
        data,
        extent,
        cfg,
        background_map=background_map,
        rms_map=rms_map,
        image_origin=image_origin,
        coordinate_header=coordinate_header,
    )
    detected_count = len(candidates)
    if requested_count is not None:
        candidates = candidates[:requested_count]

    if not candidates:
        cfg["_last_gaussian_failure_diag"] = {
            "source_file": source_file or "",
            "reason": "no_multi_source_candidates",
            "quality_flag": "no_multi_source_candidates",
            "fit_input_type": fit_input_type,
            "gaussian_fit_method": "skipped",
        }
        return MultiGaussianFitResult(
            candidates=[],
            fit_results=[],
            primary_result=None,
            source_count_mode=source_count_mode,
            requested_source_count=requested_count,
            detected_source_count=0,
            missing_source_count=requested_count or 0,
            failure_rows=[],
        )

    fit_results = []
    failure_rows = []
    for candidate in candidates:
        fit_cfg = dict(cfg)
        fit_result = fit_elliptical_gaussian_on_radio_image(
            data,
            extent,
            fit_cfg,
            source_file=source_file,
            background_map=background_map,
            rms_map=rms_map,
            fit_input_type=fit_input_type,
            image_origin=image_origin,
            source_mask_override=candidate.mask,
            coordinate_header=coordinate_header,
        )
        if fit_result is None:
            failure_rows.append(_candidate_failure_row(candidate, fit_cfg))
            continue
        fit_results.append(
            _attach_candidate_metadata(
                fit_result, candidate, source_count_mode, requested_count
            )
        )

    missing_count = 0
    if requested_count is not None and detected_count < requested_count:
        missing_count = requested_count - detected_count
        for rank in range(detected_count + 1, requested_count + 1):
            failure_rows.append(
                {
                    "source_file": source_file or "",
                    "reason": "missing_requested_source",
                    "quality_flag": "missing_requested_source",
                    "source_id": rank,
                    "source_rank": rank,
                    "source_is_primary": False,
                }
            )

    primary_result = fit_results[0] if fit_results else None
    if primary_result is None and failure_rows:
        cfg["_last_gaussian_failure_diag"] = failure_rows[0]

    return MultiGaussianFitResult(
        candidates=candidates,
        fit_results=fit_results,
        primary_result=primary_result,
        source_count_mode=source_count_mode,
        requested_source_count=requested_count,
        detected_source_count=detected_count,
        missing_source_count=missing_count,
        failure_rows=failure_rows,
    )
