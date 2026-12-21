"""Time-paired SRH correlation responses in instrumental units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u

from solar_toolkit._utils.numeric import as_value
from solar_toolkit.time import TimeStamp

from .srh import SRHRawScans, SRHScanPair, pair_srh_scans

__all__ = ["SRHPairedResponses", "pair_srh_responses"]


@dataclass(frozen=True)
class SRHPairedResponses:
    """One native channel in original LCP column order.

    Each matched pair records both original indices and measured UTC times.
    Unmatched slots have no pair or midpoint. The boolean mask marks all
    invalid response slots, including pairs with a missing amplitude.
    """

    pairs: tuple[SRHScanPair | None, ...]
    midpoints: tuple[TimeStamp | None, ...]
    mean_response: np.ndarray
    half_difference: np.ndarray
    mask: np.ndarray


def _response_grid(values, shape, label):
    if np.shape(values) != shape or np.iscomplexobj(values):
        raise ValueError(f"{label} must be a real correlation grid with shape {shape}")
    return as_value(values, u.one, label)


def pair_srh_responses(
    metadata: SRHRawScans,
    frequency_mhz: float,
    lcp,
    rcp,
    *,
    expected_delay_seconds: float,
    tolerance_seconds: float,
) -> SRHPairedResponses:
    """Combine normalized LCP and RCP correlations at one native SRH frequency.

    Pass real, dimensionless arrays in the file's (frequency, scan) order,
    one per polarization. Bare frequencies are MHz, delays and tolerances
    are seconds. Matching uses the expected RCP minus LCP delay, but the
    midpoint averages measured TAI nanoseconds, rounding down. Inputs are
    unchanged. Ties use the deterministic ordering of pair_srh_scans.
    Invalid shapes and channel requests raise ValueError. Incompatible
    units raise UnitConversionError.

    The read-only float64 arrays hold (R + L)/2 and (R - L)/2 in response
    units, without absolute flux or brightness calibration. Unmatched,
    incomplete, masked or nonfinite samples yield NaN in both outputs.
    Missing amplitudes never cause reassignment to another time partner.
    """
    frequency = as_value(frequency_mhz, u.MHz, "frequency_mhz")
    if frequency.ndim or isinstance(frequency_mhz, (bool, np.bool_)):
        raise ValueError("frequency_mhz must be a scalar frequency")
    left = _response_grid(lcp, metadata.lcp_seconds.shape, "lcp")
    right = _response_grid(rcp, metadata.rcp_seconds.shape, "rcp")
    matches = pair_srh_scans(
        metadata,
        float(frequency),
        expected_delay_seconds=expected_delay_seconds,
        tolerance_seconds=tolerance_seconds,
    )
    count = left.shape[1]
    pairs: list[SRHScanPair | None] = [None] * count
    midpoints: list[TimeStamp | None] = [None] * count
    mean = np.full(count, np.nan)
    difference = np.full(count, np.nan)
    for pair in matches:
        index = pair.lcp_index
        pairs[index] = pair
        midpoints[index] = TimeStamp.from_tai_ns(
            (pair.lcp_time.tai_ns + pair.rcp_time.tai_ns) // 2,
            source="SRH pair midpoint",
        )
        l_value = left[pair.channel_index, index]
        r_value = right[pair.channel_index, pair.rcp_index]
        if np.isfinite(l_value) and np.isfinite(r_value):
            mean[index] = 0.5 * r_value + 0.5 * l_value
            difference[index] = 0.5 * r_value - 0.5 * l_value
    mask = ~np.isfinite(mean)
    for array in (mean, difference, mask):
        array.setflags(write=False)
    return SRHPairedResponses(tuple(pairs), tuple(midpoints), mean, difference, mask)
