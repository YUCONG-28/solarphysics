"""Solar map alignment and compatibility exports for AIA map operations.

The functions import SunPy lazily so importing this module remains lightweight.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sunpy.map

    from ..aia.operations import create_aia_submap, normalize_aia_exposure


def __getattr__(name: str):
    """Resolve historical AIA imports only when requested."""
    if name in {"create_aia_submap", "normalize_aia_exposure"}:
        from ..aia import operations

        value = getattr(operations, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def align_maps_to_reference(
    source_map: sunpy.map.GenericMap,
    target_wcs,
    *,
    return_footprint: bool = False,
    uncertainty_policy: str = "raise",
):
    """Reproject a masked solar image while retaining acquisition metadata.

    The target WCS controls geometry, observer and reference time. Source
    observation time, units, exposure and instrument metadata remain attached
    to the sampled measurements. Invalid source pixels are NaN before
    interpolation; output mask and optional footprint mark unsupported pixels.

    Correlated interpolation uncertainties are not modeled: an input uncertainty
    raises by default. Explicit ``uncertainty_policy='drop'`` drops it and adds
    a history entry. Returns a Map, or ``(Map, footprint)`` when requested.
    Inputs are unchanged. Solar-surface propagation is the retained assumption.
    """

    import numpy as np
    import sunpy.map
    from astropy.time import Time
    from astropy.wcs import WCS
    from reproject import reproject_interp
    from sunpy.coordinates import propagate_with_solar_surface

    from .._utils.numeric import numeric_data
    from ..time import normalize_time
    from .metadata import _observation_stamp

    if not isinstance(return_footprint, bool):
        raise TypeError("return_footprint must be a boolean")
    if uncertainty_policy not in {"raise", "drop"}:
        raise ValueError("uncertainty_policy must be 'raise' or 'drop'")
    uncertainty = getattr(source_map, "uncertainty", None)
    if uncertainty is not None and uncertainty_policy == "raise":
        raise ValueError(
            "Reprojection uncertainty is unsupported; explicitly choose 'drop'"
        )
    observed = _observation_stamp(source_map)
    reference = deepcopy(target_wcs) if isinstance(target_wcs, WCS) else WCS(target_wcs)
    if reference.pixel_n_dim != 2 or reference.array_shape is None:
        raise ValueError("target_wcs must describe a two-dimensional output shape")
    data = numeric_data(source_map)
    with propagate_with_solar_surface():
        output, footprint = reproject_interp(
            (data, source_map.wcs),
            reference,
            shape_out=reference.array_shape,
            return_footprint=True,
        )
    output = np.array(output, copy=True)
    footprint = np.array(footprint, dtype=float, copy=True)
    invalid = ~np.isfinite(output) | ~np.isfinite(footprint) | (footprint <= 0)
    output[invalid] = np.nan
    footprint[invalid] = 0.0
    metadata = reference.to_header(relax=True)
    for key in (
        "bunit",
        "exptime",
        "exposure",
        "telescop",
        "instrume",
        "detector",
        "obsrvtry",
        "wavelnth",
        "waveunit",
        "content",
        "origin",
    ):
        if key in source_map.meta:
            metadata[key] = deepcopy(source_map.meta[key])
    target_time = metadata.get("DATE-AVG", metadata.get("DATE-OBS"))
    if target_time is not None:
        metadata["DATE-AVG"] = normalize_time(
            target_time, scale=metadata.get("TIMESYS")
        ).utc
        metadata["MJD-AVG"] = Time(metadata["DATE-AVG"], scale="utc").mjd
    # WCS serialization can retain the target's observation MJD. It must not
    # contradict the source acquisition timestamp after resampling.
    for key in ("DATE-BEG", "DATE-END", "MJD-BEG", "MJD-END"):
        metadata.pop(key, None)
    metadata["DATE-OBS"] = observed.utc
    metadata["MJD-OBS"] = Time(observed.utc, scale="utc").mjd
    metadata["TIMESYS"] = "UTC"
    history = source_map.meta.get("history", [])
    history = [history] if isinstance(history, str) else list(history)
    history.append("Reprojected to target WCS; masked source samples excluded")
    if uncertainty is not None:
        history.append(
            "Reprojection uncertainty explicitly dropped; no propagation model"
        )
    for entry in history:
        metadata.add_history(entry)
    result = sunpy.map.Map(
        output, metadata, mask=invalid, plot_settings=deepcopy(source_map.plot_settings)
    )
    return (result, footprint) if return_footprint else result


__all__ = ["align_maps_to_reference", "create_aia_submap", "normalize_aia_exposure"]
