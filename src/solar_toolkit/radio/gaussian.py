"""Stable imports for Gaussian fits, diagnostics, overlays and CSV output."""

from solar_toolkit.modeling.gaussian import elliptical_gaussian_2d

from .gaussian_background import _safe_rms_map, estimate_background_noise
from .gaussian_diagnostics import _GAUSSIAN_WARNING_COUNTS as _GAUSSIAN_WARNING_COUNTS
from .gaussian_diagnostics import (
    _attach_gaussian_fit_metadata,
    _center_peak_distance_arcsec,
    _fit_failure_warning,
    _gaussian_fit_diag_defaults,
    _gaussian_fwhm_arcsec,
    _gaussian_quality_config,
    _set_gaussian_failure_diag,
    _update_gaussian_quality,
    multi_gaussian_diagnostics_rows,
)
from .gaussian_diagnostics import (
    _gaussian_result_diagnostics_row as _gaussian_result_diagnostics_row,
)
from .gaussian_fit import (
    GaussianFitResult,
    GaussianSourceCandidate,
    MultiGaussianFitResult,
    _attach_candidate_metadata,
    _candidate_detection_masks,
    _candidate_failure_row,
    _limit_fit_pixels,
    _local_peak_coordinates,
    _multi_source_limit,
    _requested_multi_source_count,
    _roi_slices_from_mask,
    _select_peak_connected_mask,
    _unravel_2d_index,
    _watershed_candidate_labels,
    _weighted_moment_initial_guess,
    create_source_mask,
    detect_gaussian_source_candidates,
    fit_elliptical_gaussian_on_radio_image,
    fit_multiple_gaussians_on_radio_image,
)
from .gaussian_io import (
    _acquire_csv_lock,
    _release_csv_lock,
    save_gaussian_diagnostics_row,
    save_multi_gaussian_diagnostics_row,
)
from .gaussian_models import (
    elliptical_gaussian_2d_with_constant_bg,
    elliptical_gaussian_2d_with_plane_bg,
    gaussian_only_from_popt,
)
from .gaussian_plotting import (
    overlay_gaussian_fit_on_axis,
    overlay_multi_gaussian_fit_on_axis,
)

__all__ = [
    "GaussianFitResult",
    "GaussianSourceCandidate",
    "MultiGaussianFitResult",
    "_acquire_csv_lock",
    "_attach_candidate_metadata",
    "_attach_gaussian_fit_metadata",
    "_candidate_detection_masks",
    "_candidate_failure_row",
    "_center_peak_distance_arcsec",
    "_fit_failure_warning",
    "_gaussian_fit_diag_defaults",
    "_gaussian_fwhm_arcsec",
    "_gaussian_quality_config",
    "_limit_fit_pixels",
    "_local_peak_coordinates",
    "_multi_source_limit",
    "_release_csv_lock",
    "_requested_multi_source_count",
    "_roi_slices_from_mask",
    "_safe_rms_map",
    "_select_peak_connected_mask",
    "_set_gaussian_failure_diag",
    "_unravel_2d_index",
    "_update_gaussian_quality",
    "_watershed_candidate_labels",
    "_weighted_moment_initial_guess",
    "create_source_mask",
    "detect_gaussian_source_candidates",
    "elliptical_gaussian_2d",
    "elliptical_gaussian_2d_with_constant_bg",
    "elliptical_gaussian_2d_with_plane_bg",
    "estimate_background_noise",
    "fit_elliptical_gaussian_on_radio_image",
    "fit_multiple_gaussians_on_radio_image",
    "gaussian_only_from_popt",
    "multi_gaussian_diagnostics_rows",
    "overlay_gaussian_fit_on_axis",
    "overlay_multi_gaussian_fit_on_axis",
    "save_gaussian_diagnostics_row",
    "save_multi_gaussian_diagnostics_row",
]
