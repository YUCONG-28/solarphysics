"""Shared FITS coordinate and plane contracts for CSO spectrogram readers."""

import numpy as np
from astropy import units as u


def _coordinate(table, name, target):
    """Detach a FITS column and convert its declared units before selection."""
    columns = getattr(table, "columns", None)
    try:
        values = np.ravel(table.data[name]).astype(np.float64)
        unit = columns[name].unit if columns is not None else None
    except KeyError as exc:
        raise ValueError(f"CSO table has no {name!r} coordinate") from exc
    if unit:
        if name == "time" and unit.lower() in {"sec", "second", "seconds"}:
            unit = "s"
        try:
            values = u.Unit(unit).to(target, value=values)
        except ValueError as exc:
            raise ValueError(f"Invalid CSO {name} unit: {unit!r}") from exc
    steps = np.diff(values)
    if (
        not values.size
        or not np.isfinite(values).all()
        or not (np.all(steps > 0) or np.all(steps < 0))
    ):
        raise ValueError(f"CSO {name} must be finite and strictly monotonic")
    return values


def read_cso_axes(table, shape, *, datetime_view=True):
    """Read the time (s) and frequency (MHz) axes, assuming those units if absent."""
    times = _coordinate(table, "time", u.s)
    freq = _coordinate(table, "frequency", u.MHz)
    if shape[-2:] != (freq.size, times.size):
        raise ValueError("CSO table coordinates do not match image dimensions")
    # TimeStamp converts to the nearest nanosecond, then truncates to a
    # microsecond in its datetime view. Never merge two native samples there.
    if datetime_view and np.any(np.diff(np.rint(times * 1e9) // 1000) == 0):
        raise ValueError("CSO time samples coincide at datetime microsecond precision")
    return times, freq


def polarization_order(label, count, path, *, circular_only=False):
    """Identify planes by the complete POLARIZA value in storage order."""
    key = " ".join(str(label or "").upper().split())
    order = {
        "R": ("RR",),
        "RR": ("RR",),
        "RCP": ("RR",),
        "L": ("LL",),
        "LL": ("LL",),
        "LCP": ("LL",),
        "RL": ("RR", "LL"),
        "LR": ("LL", "RR"),
        "RCP AND LCP": ("RR", "LL"),
        "LCP AND RCP": ("LL", "RR"),
    }.get(key)
    # Full and lazy readers can expose a standalone product (e.g. I) by
    # its original name. It cannot supply either circular channel.
    if order is None and count == 1 and key and not circular_only:
        return (str(label),)
    if order is None or len(order) != count:
        raise ValueError(
            f"Unknown or inconsistent POLARIZA={label!r} for CSO channel count "
            f"{count}: {path}"
        )
    return order
