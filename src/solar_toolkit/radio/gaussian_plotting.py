"""Draw Gaussian components on radio images using their fitted coordinate frame."""

from __future__ import annotations

import matplotlib.patches as patches
import numpy as np

from .gaussian_diagnostics import _update_gaussian_quality

__all__ = ["overlay_gaussian_fit_on_axis", "overlay_multi_gaussian_fit_on_axis"]


def overlay_gaussian_fit_on_axis(ax, fit_result, extent, img_shape, cfg):
    if fit_result is None:
        return
    image_origin = getattr(
        fit_result, "image_origin", cfg.get("_current_radio_image_origin", "upper")
    )
    display_mode = cfg.get("gaussian_overlay_display_mode", "contours_and_fwhm")
    valid_modes = {
        "contours_and_fwhm",
        "contours_only",
        "fwhm_only",
        "center_only",
        "none",
    }
    if display_mode not in valid_modes:
        display_mode = "contours_and_fwhm"
    if display_mode == "none":
        return

    is_quality_ok = _update_gaussian_quality(fit_result, extent, img_shape, cfg)
    invalid_reason = (
        getattr(fit_result, "quality_flag_detail", "") or fit_result.quality_flag
    )
    if cfg.get("gaussian_hide_all_when_fit_invalid", True) and not is_quality_ok:
        message = (
            "Gaussian fit invalid: FWHM too large"
            if invalid_reason == "skipped_large_fwhm"
            else f"Gaussian fit invalid: {fit_result.quality_flag}"
        )
        ax.text(
            0.02,
            0.04,
            message,
            transform=ax.transAxes,
            fontsize=max(cfg.get("annotation_fontsize", 20) - 8, 8),
            color="yellow",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none"),
        )
        return

    allow_low_quality = bool(cfg.get("draw_low_quality_gaussian_contours", False))
    allow_shape_overlay = is_quality_ok or allow_low_quality
    draw_contours = (
        display_mode in {"contours_and_fwhm", "contours_only"}
        and cfg.get("draw_gaussian_contours", True)
        and allow_shape_overlay
    )
    draw_fwhm = (
        display_mode in {"contours_and_fwhm", "fwhm_only"}
        and cfg.get("draw_gaussian_fwhm_ellipse", True)
        and allow_shape_overlay
    )
    draw_center = (
        display_mode
        in {
            "contours_and_fwhm",
            "contours_only",
            "fwhm_only",
            "center_only",
        }
        and cfg.get("draw_gaussian_center", True)
        and is_quality_ok
    )
    if getattr(
        fit_result, "quality_flag_detail", ""
    ) == "skipped_large_fwhm" and cfg.get(
        "gaussian_hide_center_when_fwhm_too_large", True
    ):
        draw_center = False

    gaussian_model = fit_result.gaussian_only_model
    peak = (
        float(np.nanmax(gaussian_model))
        if np.any(np.isfinite(gaussian_model))
        else np.nan
    )
    if draw_contours and np.isfinite(peak) and peak > 0:
        levels = [level * peak for level in cfg.get("gaussian_contour_levels", [0.5])]
        levels = sorted({level for level in levels if np.isfinite(level) and level > 0})
        if levels:
            if hasattr(fit_result, "coordinate_header"):
                from solar_toolkit.map.coordinates import hpc_pixel_grid

                contour_args = (
                    *hpc_pixel_grid(fit_result.coordinate_header, img_shape),
                    gaussian_model,
                )
                contour_coordinates = {}
            else:
                contour_args = (gaussian_model,)
                contour_coordinates = {"extent": extent, "origin": image_origin}
            ax.contour(
                *contour_args,
                levels=levels,
                **contour_coordinates,
                colors=cfg.get("gaussian_contour_color", "white"),
                linewidths=cfg.get("gaussian_contour_linewidth", 2.0),
                alpha=cfg.get("gaussian_contour_alpha", 0.9),
            )

    if draw_center:
        cx, cy = fit_result.center_arcsec
        ax.scatter(
            [cx],
            [cy],
            marker=cfg.get("gaussian_center_marker", "x"),
            c=cfg.get("gaussian_center_color", "red"),
            s=cfg.get("gaussian_center_size", 100),
            linewidths=cfg.get("gaussian_center_linewidth", 2.5),
            zorder=8,
        )
        if cfg.get("label_gaussian_center", True):
            ax.annotate(
                "Gaussian center",
                xy=(cx, cy),
                xytext=(8, 8),
                textcoords="offset points",
                color=cfg.get("gaussian_center_color", "red"),
                fontsize=max(cfg.get("annotation_fontsize", 20) - 6, 8),
            )

    if draw_fwhm:
        if hasattr(fit_result, "coordinate_header"):
            from .gaussian_coordinates import wcs_fwhm_curve

            ax.plot(
                *wcs_fwhm_curve(fit_result),
                color=cfg.get("gaussian_fwhm_color", "lime"),
                linewidth=cfg.get("gaussian_fwhm_linewidth", 2.0),
                alpha=cfg.get("gaussian_fwhm_alpha", 0.9),
                zorder=7,
            )
            draw_fwhm = False
    if draw_fwhm:
        width = getattr(fit_result, "fwhm_width_arcsec", np.nan)
        height = getattr(fit_result, "fwhm_height_arcsec", np.nan)
        ellipse = patches.Ellipse(
            fit_result.center_arcsec,
            width=width,
            height=height,
            angle=np.degrees(fit_result.theta_rad),
            edgecolor=cfg.get("gaussian_fwhm_color", "lime"),
            facecolor="none",
            linewidth=cfg.get("gaussian_fwhm_linewidth", 2.0),
            alpha=cfg.get("gaussian_fwhm_alpha", 0.9),
            zorder=7,
        )
        ax.add_patch(ellipse)

    raw_center_arcsec = getattr(fit_result, "raw_center_arcsec", None)
    draw_peak_marker = cfg.get("draw_raw_peak_marker", False) or cfg.get(
        "draw_raw_vs_bg_center_shift", False
    )
    if draw_peak_marker and raw_center_arcsec is not None:
        cx, cy = fit_result.center_arcsec
        rx, ry = raw_center_arcsec
        ax.scatter([rx], [ry], marker="+", c="yellow", s=80, linewidths=2.0, zorder=8)
        if cfg.get("draw_fit_peak_distance", False) or cfg.get(
            "draw_raw_vs_bg_center_shift", False
        ):
            ax.plot(
                [rx, cx],
                [ry, cy],
                color="yellow",
                linestyle=":",
                linewidth=1.5,
                zorder=7,
            )

    if cfg.get("draw_coordinate_debug", False):
        initial_arcsec = getattr(fit_result, "initial_center_arcsec", None)
        if initial_arcsec is not None:
            ix, iy = initial_arcsec
            ax.scatter(
                [ix],
                [iy],
                marker="o",
                facecolors="none",
                edgecolors="cyan",
                s=90,
                linewidths=1.8,
                zorder=8,
            )
        source_mask = getattr(fit_result, "source_mask", None)
        if source_mask is not None and np.asarray(source_mask).shape == tuple(
            img_shape
        ):
            if hasattr(fit_result, "coordinate_header"):
                from solar_toolkit.map.coordinates import hpc_pixel_grid

                mask_args = (
                    *hpc_pixel_grid(fit_result.coordinate_header, img_shape),
                    np.asarray(source_mask, dtype=float),
                )
                mask_coordinates = {}
            else:
                mask_args = (np.asarray(source_mask, dtype=float),)
                mask_coordinates = {"extent": extent, "origin": image_origin}
            ax.contour(
                *mask_args,
                levels=[0.5],
                **mask_coordinates,
                colors="cyan",
                linewidths=1.0,
                alpha=0.8,
            )

    if fit_result.quality_flag != "ok" and display_mode != "none":
        ax.text(
            0.02,
            (
                0.10
                if getattr(fit_result, "quality_flag_detail", "")
                == "skipped_large_fwhm"
                else 0.04
            ),
            f"Gaussian fit: {fit_result.quality_flag}",
            transform=ax.transAxes,
            fontsize=max(cfg.get("annotation_fontsize", 20) - 8, 8),
            color="yellow",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none"),
        )


def overlay_multi_gaussian_fit_on_axis(ax, multi_fit_result, extent, img_shape, cfg):
    if multi_fit_result is None:
        return
    local_cfg = dict(cfg)
    local_cfg["label_gaussian_center"] = False
    for fit_result in multi_fit_result.fit_results:
        overlay_gaussian_fit_on_axis(ax, fit_result, extent, img_shape, local_cfg)
        if not cfg.get("draw_multi_gaussian_labels", True):
            continue
        if not getattr(fit_result, "overlay_valid", fit_result.quality_flag == "ok"):
            continue
        cx, cy = fit_result.center_arcsec
        ax.annotate(
            f"G{getattr(fit_result, 'source_rank', '')}",
            xy=(cx, cy),
            xytext=(8, 8),
            textcoords="offset points",
            color=cfg.get("gaussian_center_color", "red"),
            fontsize=max(cfg.get("annotation_fontsize", 20) - 6, 8),
            zorder=9,
        )
