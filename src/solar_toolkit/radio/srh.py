"""Plan SRH downloads, read raw scan metadata and pair polarizations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u
from astropy.io import fits

from solar_toolkit.io.fits import materialize_fits, resolve_fits_path
from solar_toolkit.time import TimeFrame, TimeStamp, monotone_one_to_one, normalize_time
from solar_toolkit.time.precision import seconds_to_ns

if TYPE_CHECKING:
    from solar_toolkit.net.srh import (
        SRHArchiveFile,
        SRHDownloadPlan,
        download_srh,
        plan_srh_download,
    )

_INSTRUMENTS = {"SRH0306", "SRH0612", "SRH1224"}
_FREQUENCY_TOLERANCE_MHZ = 1e-6

__all__ = [
    "SRHRawScans",
    "SRHScanPair",
    "pair_srh_scans",
    "read_srh_raw",
    "SRHArchiveFile",
    "SRHDownloadPlan",
    "download_srh",
    "plan_srh_download",
]


def __getattr__(name: str):
    """Share the archive client without loading network code for scan analysis."""
    if name in {
        "SRHArchiveFile",
        "SRHDownloadPlan",
        "download_srh",
        "plan_srh_download",
    }:
        from solar_toolkit.net import srh

        value = getattr(srh, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


@dataclass(frozen=True)
class SRHRawScans:
    """Raw-file scan grid with detached, read-only arrays in channel order.

    A scan clock is an elapsed second from UTC observation-date midnight.
    Invalid clocks and incomplete packet counts are retained for inspection.
    """

    path: Path
    instrument: str
    midnight: TimeStamp
    frequency_mhz: np.ndarray
    lcp_seconds: np.ndarray
    rcp_seconds: np.ndarray
    lcp_complete: np.ndarray
    rcp_complete: np.ndarray
    packets_per_scan: int
    declared_frequency_unit: str | None
    frequency_unit: str


@dataclass(frozen=True)
class SRHScanPair:
    """A complete circular-polarization pair with uncorrected UTC timestamps."""

    channel_index: int
    frequency_mhz: float
    lcp_index: int
    rcp_index: int
    lcp_time: TimeStamp
    rcp_time: TimeStamp

    @property
    def rcp_minus_lcp_seconds(self) -> float:
        return (self.rcp_time.tai_ns - self.lcp_time.tai_ns) / 1e9


def _array_column(hdu, name, *, ndim, shape=None):
    try:
        value = np.asarray(hdu.data[name])
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"SRH_DATA requires a {name} column") from exc
    if (
        value.dtype.kind not in "iuf"
        or value.ndim != ndim
        or not value.size
        or (shape is not None and value.shape != shape)
    ):
        raise ValueError(f"Invalid SRH_DATA {name} scan grid")
    return value


def _clock_seconds(hdu, name, shape):
    clock = _array_column(hdu, name, ndim=2, shape=shape)
    unit = hdu.columns[name].unit or "s"
    try:
        return u.Unit(unit).to(u.s, value=clock.astype(float))
    except ValueError as exc:
        raise ValueError(
            f"Invalid elapsed time unit for SRH_DATA {name}: {unit}"
        ) from exc


def read_srh_raw(path: str | Path, *, frequency_unit: str | None = None) -> SRHRawScans:
    """Read visibility scan metadata without loading visibility arrays into RAM.

    An explicit frequency-unit override handles archive files whose column
    label is inaccurate. Without it, a valid FITS frequency unit is required.
    SRH raw UTC clocks are elapsed seconds since the date in DATE-OBS.
    """
    source = resolve_fits_path(path).resolve()
    with (
        materialize_fits(source) as readable,
        fits.open(readable, memmap=True) as hdus,
    ):
        header = hdus[0].header
        instrument = str(header.get("INSTRUME", "")).strip().upper()
        if instrument not in _INSTRUMENTS:
            raise ValueError(f"Unsupported SRH instrument: {instrument!r}")
        scale = str(header.get("TIMESYS", "UTC")).strip().upper()
        if scale != "UTC":
            raise ValueError(f"Unsupported SRH scan time scale: {scale!r}")
        date = str(header.get("DATE-OBS", "")).strip().replace("/", "-")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            date = normalize_time(date, scale="utc", source="DATE-OBS").utc[:10]
        midnight = normalize_time(f"{date}T00:00:00Z", source="DATE-OBS")
        packets = str(header.get("SUBPACKS", "")).strip()
        if not re.fullmatch(r"[0-9]+", packets) or int(packets) < 1:
            raise ValueError("SRH SUBPACKS must be a positive integer packet count")
        packets_per_scan = int(packets)
        try:
            data = hdus["SRH_DATA"]
        except KeyError as exc:
            raise ValueError("A raw SRH visibility file requires SRH_DATA") from exc
        if not isinstance(data, fits.BinTableHDU) or data.data is None:
            raise ValueError("SRH_DATA must be a nonempty binary table")

        raw_frequency = _array_column(data, "frequency", ndim=1)
        declared_unit = data.columns["frequency"].unit
        effective_unit = frequency_unit if frequency_unit is not None else declared_unit
        if not effective_unit:
            raise ValueError("SRH frequency unit is missing. Supply frequency_unit.")
        try:
            unit = u.Unit(effective_unit)
            frequency = unit.to(u.MHz, value=raw_frequency.astype(float))
        except ValueError as exc:
            raise ValueError(f"Invalid SRH frequency unit: {effective_unit}") from exc
        if (
            not np.isfinite(frequency).all()
            or (frequency <= 0).any()
            or np.unique(frequency).size != frequency.size
        ):
            raise ValueError("SRH frequencies must be distinct, finite and positive")

        lcp_clock = _clock_seconds(data, "time_lcp", shape=None)
        if lcp_clock.shape[0] != frequency.size:
            raise ValueError("SRH polarization clocks must match frequency channels")
        rcp_clock = _clock_seconds(data, "time_rcp", shape=lcp_clock.shape)
        lcp_packets = _array_column(data, "spacket_lcp", ndim=2, shape=lcp_clock.shape)
        rcp_packets = _array_column(data, "spacket_rcp", ndim=2, shape=lcp_clock.shape)
        lcp_complete = lcp_packets == packets_per_scan
        rcp_complete = rcp_packets == packets_per_scan
    for array in (frequency, lcp_clock, rcp_clock, lcp_complete, rcp_complete):
        array.setflags(write=False)
    return SRHRawScans(
        source,
        instrument,
        midnight,
        frequency,
        lcp_clock,
        rcp_clock,
        lcp_complete,
        rcp_complete,
        packets_per_scan,
        declared_unit,
        unit.to_string(),
    )


def _scan_frames(clock, complete, midnight, label, *, delay_ns=0):
    frames = []
    for index, (seconds, valid) in enumerate(zip(clock, complete, strict=True)):
        if not valid or not np.isfinite(seconds) or seconds < 0:
            continue
        time = midnight.shift(seconds, source=f"time_{label}")
        match_time = TimeStamp.from_tai_ns(time.tai_ns + delay_ns) if delay_ns else None
        frames.append(TimeFrame(str(index), time, index, match_time))
    return frames


def pair_srh_scans(
    metadata: SRHRawScans,
    frequency_mhz: float,
    *,
    expected_delay_seconds: float,
    tolerance_seconds: float,
) -> tuple[SRHScanPair, ...]:
    """Match complete scans at one native channel using one-to-one UTC pairing.

    The tolerance bounds the residual from the expected RCP minus LCP delay.
    A channel is selected within one Hz without interpolating. Incomplete,
    invalid-clock and unmatched scans are omitted. Actual timestamps are kept
    even when a nonzero matching delay is specified.
    """
    frequency_mhz = float(frequency_mhz)
    if not np.isfinite(frequency_mhz) or frequency_mhz <= 0:
        raise ValueError("The requested SRH frequency must be finite and positive")
    channels = np.flatnonzero(
        np.isclose(
            metadata.frequency_mhz,
            frequency_mhz,
            rtol=0,
            atol=_FREQUENCY_TOLERANCE_MHZ,
        )
    )
    if len(channels) != 1:
        raise ValueError(
            f"Expected one native SRH channel near {frequency_mhz:g} MHz. "
            "Check the FITS frequency unit or supply an explicit override."
        )
    channel = int(channels[0])
    delay_ns = seconds_to_ns(expected_delay_seconds)
    left = _scan_frames(
        metadata.lcp_seconds[channel],
        metadata.lcp_complete[channel],
        metadata.midnight,
        "lcp",
        delay_ns=delay_ns,
    )
    right = _scan_frames(
        metadata.rcp_seconds[channel],
        metadata.rcp_complete[channel],
        metadata.midnight,
        "rcp",
    )
    return tuple(
        SRHScanPair(
            channel,
            float(metadata.frequency_mhz[channel]),
            match.left.payload,
            match.right.payload,
            match.left.time,
            match.right.time,
        )
        for match in monotone_one_to_one(
            left, right, tolerance_seconds=tolerance_seconds
        )
    )
