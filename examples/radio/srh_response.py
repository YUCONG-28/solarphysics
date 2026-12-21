"""Pair synthetic SRH responses by the measured times of the two channels."""

from pathlib import Path

import numpy as np
from astropy import units as u

from solar_toolkit.radio.srh import SRHRawScans
from solar_toolkit.radio.srh_response import pair_srh_responses
from solar_toolkit.time import normalize_time


def main(argv=None):
    """Show how an offset in the RCP scan grid affects a response series."""
    scans = SRHRawScans(
        Path("synthetic.fits"),
        "SRH0306",
        normalize_time("2000-01-01T00:00:00Z"),
        np.array([3100.0]),
        np.array([[4, 5, 6]]),
        np.array([[0.1, 4.1, 5.1]]),
        np.ones((1, 3), bool),
        np.ones((1, 3), bool),
        1,
        "MHz",
        "MHz",
    )
    result = pair_srh_responses(
        scans,
        3.1 * u.GHz,
        lcp=[[0.2, 0.6, 0.8]],
        rcp=[[0.9, 0.4, 0.2]],
        expected_delay_seconds=100 * u.ms,
        tolerance_seconds=0,
    )
    # The first RCP sample predates the requested LCP scans.
    np.testing.assert_allclose(result.mean_response, [0.3, 0.4, np.nan])
    np.testing.assert_allclose(result.half_difference, [0.1, -0.2, np.nan])
    print("Mean response", result.mean_response)
    print("Half difference", result.half_difference)
    print("Masked slots", result.mask)
    return 0


if __name__ == "__main__":
    main()
