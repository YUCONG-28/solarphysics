"""Shared physical coordinates for dynamic spectrum plots and selectors."""

from __future__ import annotations

import base64
from datetime import timezone

import matplotlib.dates as mdates
import numpy as np

from .._utils.numeric import as_value, numeric_data
from ..time import normalize_time


def _spacing(centers):
    """Estimate local sample widths without using a lone long step as cadence."""
    steps = np.diff(centers)
    if not np.all(np.isfinite(centers)) or np.any(steps <= 0):
        raise ValueError(
            "Spectrogram coordinates must be finite and strictly increasing"
        )
    if not steps.size:
        return np.empty(0)
    if steps.size == 1:
        return np.repeat(steps, 2)
    interior = np.minimum(steps[:-1], steps[1:])
    return np.r_[interior[0], interior, interior[-1]]


def sample_breaks(centers):
    """Return the first index after each inferred gap in ascending sample centers.

    Use the native CSO 1.5-cadence convention for display support. With only
    centers available, compare both local spacings so a sustained change in
    sampling rate alone does not imply missing data. No samples are filled.
    """
    widths = _spacing(centers)
    return (
        np.flatnonzero(np.diff(centers) > 1.5 * np.maximum(widths[:-1], widths[1:])) + 1
    )


def display_bin_size(centers, requested):
    """Keep native spacing when fixed-width means would hide a gap.

    Partitioning an irregular run into uniform blocks can average samples
    from opposite sides of a gap or trim an isolated final measurement.
    Only the affected display axis needs to bypass that reduction.
    """
    if requested > 1 and sample_breaks(np.unique(centers)).size:
        return 1
    return requested


def _axis(centers, singleton_width):
    widths = _spacing(centers)
    if len(centers) == 1:
        return centers[0] + np.array([-0.5, 0.5]) * singleton_width, np.array([0])
    # Midpoints inside a run, half a local interval at either side of a gap.
    # A -1 cell is transparent in the mesh and unavailable to hit testing.
    gaps = sample_breaks(centers)
    edges = np.r_[
        centers[0] - widths[0] / 2,
        centers[:-1] + np.diff(centers) / 2,
        centers[-1] + widths[-1] / 2,
    ]
    edges[gaps] = centers[gaps] - widths[gaps] / 2
    edges = np.insert(edges, gaps, centers[gaps - 1] + widths[gaps - 1] / 2)
    return edges, np.insert(np.arange(len(centers)), gaps, -1)


def _cell(edges, value):
    if not edges[0] <= value <= edges[-1]:
        return None
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def _sample_iso(stamp):
    # Retain the established millisecond spelling when no digits would be lost.
    if stamp.tai_ns % 1000:
        return stamp.utc
    return stamp.utc[:26] if stamp.tai_ns % 1_000_000 else stamp.utc[:23]


class SpectrumGrid:
    """Align a frequency-by-time image with UTC date numbers and MHz centers."""

    def __init__(self, data, time_nums, freq, window=None):
        times = numeric_data(time_nums).ravel()
        frequencies = as_value(freq, "MHz", "frequency").ravel()
        values = numeric_data(data)
        if (
            not times.size
            or not frequencies.size
            or values.shape != (frequencies.size, times.size)
        ):
            raise ValueError(
                "Spectrogram shape must match nonempty frequency and time axes"
            )
        if frequencies[0] > frequencies[-1]:
            frequencies, values = frequencies[::-1], values[::-1]
        start, end = window if window is not None else (times[0], times[-1])
        # A lone center has no measured cadence. Draw only a narrow marker
        # rather than claiming the full requested window as an integration.
        self.x, cols = _axis(times, (end - start) / 1024 if end > start else 1 / 86400)
        self.y, rows = _axis(frequencies, 1.0)
        if start == end:
            start, end = self.x[0], self.x[-1]
        low, high = (
            (frequencies[0], frequencies[-1])
            if frequencies.size > 1
            else (self.y[0], self.y[-1])
        )
        self.extent = [float(start), float(end), float(low), float(high)]
        self.times, self.freq = times, frequencies
        self.cols, self.rows = cols, rows
        self.data = values
        if cols.size != times.size or rows.size != frequencies.size:
            self.data = values[np.ix_(rows, cols)]
            self.data[rows < 0, :] = np.nan
            self.data[:, cols < 0] = np.nan

    def draw(self, ax, *, cmap, vmin=None, vmax=None, norm=None):
        """Draw measured cells without interpolation or stretching into gaps."""
        mesh = ax.pcolormesh(
            self.x,
            self.y,
            self.data,
            shading="flat",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
        )
        ax.set_xlim(*self.extent[:2])
        ax.set_ylim(*self.extent[2:])
        return mesh

    def covers(self, time_num):
        col = _cell(self.x, time_num)
        return col is not None and np.isfinite(self.data[:, col]).any()

    def metadata(self, time_values=None):
        """Encode exact UTC centers, TAI times and finite mesh cells for selectors."""
        if time_values is None or not len(time_values):
            time_values = mdates.num2date(self.times, tz=timezone.utc)
        stamps = [normalize_time(t) for t in time_values]
        valid = np.packbits(np.isfinite(self.data), bitorder="little")
        return {
            "x_edges": self.x.tolist(),
            "y_edges": self.y.tolist(),
            "time_nums": [float(self.times[i]) if i >= 0 else None for i in self.cols],
            "time_iso": [_sample_iso(stamps[i]) if i >= 0 else None for i in self.cols],
            "tai_ns": [str(stamps[i].tai_ns) if i >= 0 else None for i in self.cols],
            "frequency_mhz": [
                float(self.freq[i]) if i >= 0 else None for i in self.rows
            ],
            "valid_bits": base64.b64encode(valid).decode("ascii"),
        }


def observed_cell(grid, time_num, frequency):
    """Resolve a physical plot position to a finite cell or reject the gap."""
    col = _cell(grid["x_edges"], time_num)
    row = _cell(grid["y_edges"], frequency)
    if row is not None and col is not None:
        index = row * len(grid["time_nums"]) + col
        valid = base64.b64decode(grid["valid_bits"])
        if valid[index // 8] & (1 << (index % 8)):
            return {
                "time_num": grid["time_nums"][col],
                "time_iso": grid["time_iso"][col],
                "frequency_mhz": grid["frequency_mhz"][row],
            }
    raise ValueError("No observed spectrogram sample at this position")
