"""Crop SDO/AIA helioprojective maps and convert detector values to rates."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sunpy.map

__all__ = ["create_aia_submap", "normalize_aia_exposure"]


def _submap_from_bounds(aia_map, roi_bounds):
    """Crop in the supplied frame, leaving propagation policy to the caller."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    tx1, tx2, ty1, ty2 = roi_bounds
    frame = aia_map.coordinate_frame
    bottom_left = SkyCoord(Tx=tx1 * u.arcsec, Ty=ty1 * u.arcsec, frame=frame)
    top_right = SkyCoord(Tx=tx2 * u.arcsec, Ty=ty2 * u.arcsec, frame=frame)
    return aia_map.submap(bottom_left, top_right=top_right)


def create_aia_submap(
    aia_map: sunpy.map.GenericMap,
    roi_bounds: tuple[float, float, float, float],
    *,
    legacy_roi: bool = False,
) -> sunpy.map.GenericMap:
    """Crop four finite arcsecond bounds ``(xmin, xmax, ymin, ymax)``.

    Return a submap in the input map's coordinate frame without modifying
    the original. Invalid or non-increasing bounds raise ValueError.
    SunPy includes pixels intersecting the requested boundary. Explicit
    ``legacy_roi=True`` uses ``ymin`` for both corners to reproduce the
    historical horizontal strip.
    """

    import numpy as np
    from sunpy.coordinates import propagate_with_solar_surface

    if not isinstance(legacy_roi, bool):
        raise TypeError("legacy_roi must be a boolean")
    try:
        bounds = np.asarray(roi_bounds, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "roi_bounds must contain four finite arcsecond values"
        ) from exc
    if bounds.shape != (4,) or not np.isfinite(bounds).all():
        raise ValueError("roi_bounds must contain four finite arcsecond values")
    tx1, tx2, ty1, ty2 = bounds
    if tx1 >= tx2 or ty1 >= ty2:
        raise ValueError("roi_bounds must increase strictly along both axes")

    with propagate_with_solar_surface():
        return _submap_from_bounds(aia_map, (tx1, tx2, ty1, ty1 if legacy_roi else ty2))


def normalize_aia_exposure(aia_map: sunpy.map.GenericMap) -> sunpy.map.GenericMap:
    """Convert integrated detector values to rates without losing the mask.

    Explicit DN, count or photon units (optionally per pixel) are required.
    Existing rates are not divided again; missing-value masks are merged.
    Integrated values require a finite positive exposure in seconds.
    Invalid units and exposure times raise
    ``ValueError``. Original exposure metadata retains the acquisition duration,
    while BUNIT and a history entry record the division. Inputs are not modified.
    """

    import astropy.units as u
    import numpy as np
    import sunpy.map
    from astropy.nddata import (
        CCDData,
        InverseVariance,
        StdDevUncertainty,
        VarianceUncertainty,
    )

    unit = aia_map.unit
    if unit is None:
        raise ValueError("AIA BUNIT must explicitly declare detector units")
    detector_units = tuple(
        base / pixel for base in (u.DN, u.ct, u.photon) for pixel in (u.one, u.pix)
    )
    raw = np.array(np.ma.getdata(aia_map.data), dtype=float, copy=True)
    mask = np.ma.getmaskarray(aia_map.data).copy() | ~np.isfinite(raw)
    explicit_mask = getattr(aia_map, "mask", None)
    if explicit_mask is not None:
        mask |= np.asarray(explicit_mask, dtype=bool)
    raw[~np.isfinite(raw)] = np.nan
    if any(unit.is_equivalent(base / u.s) for base in detector_units):
        previous = (
            np.zeros(raw.shape, dtype=bool)
            if explicit_mask is None
            else np.asarray(explicit_mask, dtype=bool)
        )
        if np.array_equal(mask, previous):
            return aia_map
        return sunpy.map.Map(
            raw,
            deepcopy(aia_map.meta),
            mask=mask,
            uncertainty=deepcopy(getattr(aia_map, "uncertainty", None)),
            plot_settings=deepcopy(aia_map.plot_settings),
        )
    if not any(unit.is_equivalent(base) for base in detector_units):
        raise ValueError("AIA BUNIT must declare integrated detector units or rates")
    exposure_time = aia_map.exposure_time
    try:
        exposure = float(exposure_time.to_value(u.s))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("AIA exposure must be finite and positive") from exc
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("AIA exposure must be finite and positive")
    uncertainty = getattr(aia_map, "uncertainty", None)
    if uncertainty is not None and not isinstance(
        uncertainty, (StdDevUncertainty, VarianceUncertainty, InverseVariance)
    ):
        raise ValueError("Unsupported exposure uncertainty type")
    if uncertainty is not None and uncertainty.array.shape != aia_map.data.shape:
        raise ValueError("Exposure uncertainty must match the image shape")
    detector = CCDData(
        raw,
        unit=unit,
        mask=mask,
        uncertainty=deepcopy(uncertainty),
    )
    rate = detector.divide(exposure * u.s)
    metadata = deepcopy(aia_map.meta)
    # Solar FITS commonly use DN, which is not in Astropy's strict FITS unit set.
    metadata["bunit"] = (unit / u.s).to_string()
    history = metadata.get("history", [])
    history = [history] if isinstance(history, str) else list(history)
    history.append(
        f"Exposure normalization: divided {unit} values by {exposure:g} s; original exposure retained"
    )
    metadata["history"] = history
    return sunpy.map.Map(
        rate.data,
        metadata,
        mask=rate.mask,
        uncertainty=rate.uncertainty,
        plot_settings=deepcopy(aia_map.plot_settings),
    )
