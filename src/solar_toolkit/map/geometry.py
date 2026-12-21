"""Helioprojective rays shared by stereoscopic imaging and radio analysis.

Cartesian positions use solar radii in a common heliocentric frame. All
functions leave inputs unchanged. A direction or observer must be a finite,
nonzero three-vector. Degenerate bases raise ValueError.
"""

from __future__ import annotations

import numpy as np

__all__ = ["hpc_ray", "project_hpc", "triangulate_rays"]

ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    if (
        vector.shape != (3,)
        or not np.isfinite(vector).all()
        or np.linalg.norm(vector) == 0
    ):
        raise ValueError("Expected a finite, nonzero three-vector")
    return vector / np.linalg.norm(vector)


def hpc_ray(tx_arcsec, ty_arcsec, observer_rsun, north=(0, 0, 1)):
    """Return the observer in solar radii and a unit ray for Tx, Ty in arcsec.

    The projection uses Thompson's helioprojective angles and the supplied
    north direction to orient the sky plane. Nonfinite angles raise ValueError.
    """
    observer = np.asarray(observer_rsun, dtype=float)
    ez = _unit(observer)
    ex = _unit(np.cross(_unit(north), ez))
    ey = _unit(np.cross(ez, ex))
    tx, ty = np.asarray([tx_arcsec, ty_arcsec], dtype=float) / ARCSEC_PER_RAD
    ray = np.cos(ty) * np.sin(tx) * ex + np.sin(ty) * ey - np.cos(ty) * np.cos(tx) * ez
    return observer, _unit(ray)


def project_hpc(point_rsun, observer_rsun, north=(0, 0, 1)):
    """Project a point in solar radii to helioprojective (Tx, Ty) in arcsec.

    The observer and point must be distinct and use the same frame as north.
    """
    ez = _unit(observer_rsun)
    ex = _unit(np.cross(_unit(north), ez))
    ey = _unit(np.cross(ez, ex))
    direction = _unit(np.asarray(point_rsun) - np.asarray(observer_rsun))
    return (
        np.array(
            [
                np.arctan2(direction @ ex, -direction @ ez),
                np.arcsin(np.clip(direction @ ey, -1, 1)),
            ]
        )
        * ARCSEC_PER_RAD
    )


def triangulate_rays(origin_a, ray_a, origin_b, ray_b, *, min_angle_deg=1.0):
    """Return the closest points and midpoint of two sight lines in solar radii.

    A crossing angle below min_angle_deg yields weak_parallax and NaN
    positions. A solution behind either observer is flagged invalid. The
    closest-point separation is a residual, not a positional uncertainty.
    """
    a, b = np.asarray(origin_a, float), np.asarray(origin_b, float)
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (a, b)):
        raise ValueError("Expected finite three-vector origins")
    u, v = _unit(ray_a), _unit(ray_b)
    angle = np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1)))
    if angle < min_angle_deg:
        return dict(
            valid=False,
            reason="weak_parallax",
            angle_deg=angle,
            point_rsun=np.full(3, np.nan),
            separation_rsun=np.nan,
            closest_points_rsun=np.full((2, 3), np.nan),
            ray_distances_rsun=np.full(2, np.nan),
        )
    distances = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)[0]
    pa, pb = a + distances[0] * u, b + distances[1] * v
    valid = bool((distances >= 0).all())
    return dict(
        valid=valid,
        reason="ok" if valid else "behind_observer",
        angle_deg=angle,
        point_rsun=(pa + pb) / 2,
        separation_rsun=float(np.linalg.norm(pa - pb)),
        closest_points_rsun=np.array([pa, pb]),
        ray_distances_rsun=distances,
    )
