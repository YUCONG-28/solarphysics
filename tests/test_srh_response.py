"""Synthetic instrumental correlations with a displaced RCP scan grid."""

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from solar_toolkit.radio import srh_response
from solar_toolkit.radio.srh import SRHRawScans
from solar_toolkit.time import normalize_time


@pytest.fixture
def scans():
    return SRHRawScans(
        Path("synthetic.fits"),
        "SRH0306",
        normalize_time("2000-01-01T00:00:00Z"),
        np.array([3000.0, 3100.0]),
        np.array([[1, 2, 3, 4], [4, 5, 6, 7]]),
        np.array([[1.1, 2.1, 3.1, 4.1], [0.1, 4.1, 5.1, 6.1]]),
        np.ones((2, 4), bool),
        np.array([[1, 1, 1, 1], [1, 1, 1, 0]], bool),
        1,
        "MHz",
        "MHz",
    )


def responses(scans, lcp, rcp, frequency=3.1 * u.GHz):
    return srh_response.pair_srh_responses(
        scans,
        frequency,
        lcp,
        rcp,
        expected_delay_seconds=100 * u.ms,
        tolerance_seconds=0,
    )


def test_displaced_clocks_choose_actual_partners_and_keep_unmatched_slots(scans):
    lcp = np.array([[1] * 4, [250, 10, 0, 0]], np.uint8)
    rcp = np.array([[1] * 4, [0, 150, 30, 0]], np.uint8)
    before = lcp.copy(), rcp.copy()
    result = responses(scans, lcp, rcp)
    np.testing.assert_equal(result.mean_response, [200, 20, np.nan, np.nan])
    np.testing.assert_equal(result.half_difference, [-50, 10, np.nan, np.nan])
    np.testing.assert_array_equal(result.mask, [False, False, True, True])
    first, second, incomplete, unmatched = result.pairs
    assert (first.lcp_index, first.rcp_index, second.rcp_index) == (0, 1, 2)
    assert first.lcp_time.utc == "2000-01-01T00:00:04.000000000"
    assert first.rcp_time.utc == "2000-01-01T00:00:04.100000000"
    assert result.midpoints[0].utc == "2000-01-01T00:00:04.050000000"
    assert incomplete is unmatched is None
    assert result.midpoints[2:] == (None, None)
    for values in (result.mask, result.mean_response, result.half_difference):
        assert not values.flags.writeable
    np.testing.assert_array_equal(lcp, before[0])
    np.testing.assert_array_equal(rcp, before[1])


def test_missing_correlations_preserve_pair_identity_and_mask_both_responses(scans):
    left = np.ma.array(np.ones((2, 4)), mask=False)
    left.mask[0, 0] = True
    right = np.array([[10, np.nan, np.inf, 50], [10] * 4]) * u.percent
    result = responses(scans, left, right, 3000)
    assert all(result.pairs)
    assert all(result.midpoints)
    np.testing.assert_array_equal(result.mask, [True, True, True, False])
    np.testing.assert_equal(result.mean_response, [np.nan, np.nan, np.nan, 0.75])
    np.testing.assert_equal(result.half_difference, [np.nan, np.nan, np.nan, -0.25])
    assert left.mask.sum() == 1


def test_invalid_axes_and_physical_units_are_rejected(scans):
    grid = np.ones((2, 4))
    with pytest.raises(ValueError, match="shape"):
        responses(scans, grid.T, grid)
    with pytest.raises(ValueError, match="real correlation"):
        responses(scans, grid, grid.astype(complex))
    with pytest.raises(u.UnitConversionError):
        responses(scans, grid, grid * u.Jy)
    with pytest.raises(u.UnitConversionError):
        responses(scans, grid, grid, frequency=3.1 * u.s)
