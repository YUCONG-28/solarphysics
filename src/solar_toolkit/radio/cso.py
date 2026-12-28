"""CSO spectrogram readers and on-demand windowed extraction.

The full-cube reader preserves the legacy data model. The two extraction
functions share their implementations with :mod:`solar_toolkit.radio.cso_extract`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._cso_spectrogram import polarization_order, read_cso_axes

if TYPE_CHECKING:
    from .cso_extract import extract_native_polarization, extract_spectrum

__all__ = [
    "CSOSpectrogram",
    "extract_native_polarization",
    "extract_spectrum",
    "cso_base_datetime",
    "cso_unit_from_header",
    "normalize_cso_polarization",
    "read_cso_spectrogram",
    "read_cso_spectrogram_hdul",
    "readcso_spectrofits",
]


def __getattr__(name: str):
    if name in {"extract_native_polarization", "extract_spectrum"}:
        from . import cso_extract

        value = getattr(cso_extract, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


@dataclass
class CSOSpectrogram:
    """Container matching the legacy CSO spectrogram attributes."""

    data: np.ndarray
    time: np.ndarray
    freq: np.ndarray
    polar: str
    dateobs: str
    unit: str | None = None
    obsdev: str | None = None
    dt_base: dt.datetime | None = None


def _dateobs_from_header(header: Any) -> str:
    dateobs = header.get("DATE-OBS") or header.get("DATE_OBS")
    if not dateobs:
        raise KeyError("Missing CSO FITS DATE-OBS/DATE_OBS keyword")
    return str(dateobs)


def _starts_before_midnight(time_values):
    """The first chronological sample can be at either end of a monotonic axis."""
    return len(time_values) > 0 and min(time_values[0], time_values[-1]) < 0


def cso_base_datetime(dateobs: str, time_values: np.ndarray) -> dt.datetime:
    """Use the next UTC midnight if the earliest offset in seconds is negative."""

    base = dt.datetime.fromisoformat(str(dateobs)[:10])
    if _starts_before_midnight(time_values):
        base = base + dt.timedelta(days=1)
    return base


def normalize_cso_polarization(polars: str, naxis: int) -> str:
    """Normalize CSO polarization labels using the legacy reader rule."""

    polars = str(polars)
    if int(naxis) == 3 and polars == "RCP and LCP":
        return "RL"
    return polars


def cso_unit_from_header(header: Any, default: str | None = None) -> str | None:
    """Return the common CSO unit keyword."""

    return header.get("BUNIT") or header.get("QUANTITY") or default


def read_cso_spectrogram_hdul(hdul) -> list[CSOSpectrogram]:
    """Read frequency-by-time planes in storage order without modifying the HDUs.

    Convert tabulated offsets from UTC midnight to seconds and frequencies
    to MHz, assuming those units if omitted. Require finite, strictly
    monotonic coordinates. Incompatible units, dimensions and inconsistent
    POLARIZA labels raise ValueError. A named standalone product retains
    its label unless it explicitly identifies a circular channel (RR/LL).
    """

    header = hdul[0].header
    data = np.asarray(hdul[0].data)
    if data.ndim not in (2, 3):
        raise ValueError("CSO spectrogram data must be 2D or 3D")
    time_values, freq_values = read_cso_axes(hdul[1], data.shape, datetime_view=False)

    dateobs = _dateobs_from_header(header)
    dt_base = cso_base_datetime(dateobs, time_values)
    if _starts_before_midnight(time_values):
        dateobs = dt_base.isoformat()

    planes = data[None, ...] if data.ndim == 2 else data
    polars = polarization_order(header.get("POLARIZA"), len(planes), "CSO primary HDU")
    unit = cso_unit_from_header(header)
    return [
        CSOSpectrogram(
            data=plane,
            time=time_values,
            freq=freq_values,
            polar=polar,
            dateobs=dateobs,
            unit=unit,
            dt_base=dt_base,
        )
        for plane, polar in zip(planes, polars, strict=True)
    ]


def read_cso_spectrogram(path: str | Path, *, cache_root=None) -> list[CSOSpectrogram]:
    """Read an entire CSO cube and its coordinates into detached memory.

    This legacy API returns the full cube. Use bounded extraction APIs for
    large compressed observations. An absent path may resolve to path+'.gz'.
    """

    from astropy.io import fits

    from solar_toolkit.io import materialize_fits

    with materialize_fits(path, cache_root=cache_root) as readable:
        # Image scaling can detach the cube while the table coordinates still
        # retain a file mapping. The path-based reader owns both lifetimes.
        with fits.open(readable, memmap=False) as hdul:
            return read_cso_spectrogram_hdul(hdul)


# Legacy spelling used by existing scripts.
readcso_spectrofits = read_cso_spectrogram
