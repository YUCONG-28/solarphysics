"""Shared physical coordinates for dynamic spectrum plots and selectors."""

from __future__ import annotations

import base64
from datetime import timezone

import matplotlib.dates as mdates
import numpy as np
from astropy import units as u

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
    limit = 1.5 * np.maximum(widths[:-1], widths[1:])
    # Date numbers are large compared with the cadence. Subtraction can
    # move a step exactly on the threshold a few ulps above it.
    tolerance = 3 * np.spacing(np.max(np.abs(centers)))
    return np.flatnonzero(np.diff(centers) > limit + tolerance) + 1


def exposure_bounds(times, table, primary):
    """Read explicit FITS bin support in seconds, in storage order.

    TIMEPIXR gives the position of the tabulated instant in a TIMEDEL bin.
    An exposure for the whole file alone cannot identify per-column bins.
    """

    def keyword(key, default):
        return table.get(key, primary.get(key, default))

    width = keyword("TIMEDEL", None)
    if width is None:
        return None
    seconds = u.Quantity(float(width), keyword("TIMEUNIT", "s")).to_value(u.s)
    position = float(keyword("TIMEPIXR", 0.5))
    if not np.isfinite(seconds) or seconds <= 0 or not 0 <= position <= 1:
        raise ValueError("Invalid FITS TIMEDEL or TIMEPIXR")
    start = times - seconds * position
    return np.column_stack((start, start + seconds))


def sample_bounds(centers, singleton_width=None):
    """Infer display support on the original axis, before any crop or rebin."""
    centers = np.asarray(centers, dtype=float)
    if centers[0] > centers[-1]:
        return sample_bounds(centers[::-1])[::-1]
    widths = _spacing(centers)
    if len(centers) == 1:
        if singleton_width is None:
            return None
        return centers[0] + np.array([[-0.5, 0.5]]) * singleton_width
    mid = centers[:-1] + np.diff(centers) / 2
    bounds = np.column_stack(
        (
            np.r_[centers[0] - widths[0] / 2, mid],
            np.r_[mid, centers[-1] + widths[-1] / 2],
        )
    )
    gaps = sample_breaks(centers)
    bounds[gaps, 0] = centers[gaps] - widths[gaps] / 2
    bounds[gaps - 1, 1] = centers[gaps - 1] + widths[gaps - 1] / 2
    return bounds


def selected_bounds(centers, first, last, requested, explicit=None):
    """Return safe block size and physical edges for the retained blocks."""
    bounds = sample_bounds(centers) if explicit is None else explicit
    if bounds is None:
        return 1, None
    selected = bounds[first : last + 1]
    size = max(1, min(requested, len(selected)))
    if size > 1:
        ordered = selected if centers[first] < centers[last] else selected[::-1]
        if np.any(
            ordered[1:, 0] - ordered[:-1, 1] > 3 * np.spacing(np.max(np.abs(ordered)))
        ):
            return 1, selected
        blocks = selected[: len(selected) // size * size].reshape(-1, size, 2)
        selected = np.column_stack(
            (blocks[:, :, 0].min(axis=1), blocks[:, :, 1].max(axis=1))
        )
    return size, selected


def plot_time_axis(stamps, seconds, bounds, *, dates=None):
    """Project SI sample centers and optional bin edges onto UTC date numbers.

    Use a common origin so identical native edges remain identical. UTC day
    numbers omit leap seconds, so retain the whole-second UTC offset changes
    from the exact stamps. A center inside a leap second is not representable.
    """
    if dates is None:
        dates = [stamp.to_datetime() for stamp in stamps]
    anchor = dates[0].replace(microsecond=0)
    epoch = mdates.date2num(anchor)
    fraction = int(stamps[0].utc.split(".")[1]) / 1e9
    relative = np.asarray(seconds) - seconds[0] + fraction
    # Rounding here applies only to UTC minus SI, never to the sample times.
    correction = np.rint((mdates.date2num(dates) - epoch) * 86400 - relative)
    centers = epoch + (relative + correction) / 86400
    if bounds is None:
        return centers, None
    edges = bounds - seconds[0] + fraction + correction[:, None]
    return centers, epoch + edges / 86400


def _axis(centers, singleton_width, bounds):
    if bounds is None:
        bounds = sample_bounds(centers, singleton_width)
    else:
        _spacing(centers)
        bounds = np.asarray(bounds, dtype=float)
        if (
            bounds.shape != (len(centers), 2)
            or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
        ):
            raise ValueError("Invalid spectrogram sample bounds")
    # Clip overlapping exposures at a shared edge without opening a
    # fictitious hole. Disjoint supports get a transparent, unpickable cell.
    left, right = bounds[1:, 0], bounds[:-1, 1]
    mid = centers[:-1] + np.diff(centers) / 2
    gap = left - right > np.spacing(np.max(np.abs(bounds)))
    shared = np.clip(mid, np.minimum(left, right), np.maximum(left, right))
    edges = np.r_[bounds[0, 0], np.where(gap, left, shared), bounds[-1, 1]]
    gaps = np.flatnonzero(gap) + 1
    edges = np.insert(edges, gaps, right[gap])
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            "Spectrogram edges are indistinguishable at plotting precision"
        )
    return edges, np.insert(np.arange(len(centers)), gaps, -1)


def _cell(edges, value, stamps=None):
    if not edges[0] <= value <= edges[-1]:
        return None
    index = min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)
    # TIMEPIXR=1 labels a sample by its right edge. Give an exact
    # timestamp priority over the next bin (or a subsequent gap).
    if stamps is not None and index > 0 and stamps[index - 1] == value:
        return index - 1
    return index


def _sample_iso(stamp):
    # Retain the established millisecond spelling when no digits would be lost.
    if stamp.tai_ns % 1000:
        return stamp.utc
    return stamp.utc[:26] if stamp.tai_ns % 1_000_000 else stamp.utc[:23]


class SpectrumGrid:
    """Align a frequency-by-time image with UTC date numbers and MHz centers."""

    @classmethod
    def from_cache(cls, cache):
        """Reuse measured edges when available, including from cropped caches."""
        return cls(
            cache.data,
            cache.time_nums,
            cache.freq,
            cache.display_time_nums,
            time_bounds=getattr(cache, "time_bounds", None),
            frequency_bounds=getattr(cache, "frequency_bounds", None),
        )

    def __init__(
        self,
        data,
        time_nums,
        freq,
        window=None,
        *,
        time_bounds=None,
        frequency_bounds=None,
    ):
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
        self._reverse_times = times[0] > times[-1]
        if self._reverse_times:
            times, values = times[::-1], values[:, ::-1]
            if time_bounds is not None:
                time_bounds = time_bounds[::-1]
        if frequencies[0] > frequencies[-1]:
            if frequency_bounds is not None:
                frequency_bounds = frequency_bounds[::-1]
            frequencies, values = frequencies[::-1], values[::-1]
        start, end = sorted(window) if window is not None else (times[0], times[-1])
        # A lone center has no measured cadence. Draw only a narrow marker
        # rather than claiming the full requested window as an integration.
        self.x, cols = _axis(
            times, (end - start) / 1024 if end > start else 1 / 86400, time_bounds
        )
        self.y, rows = _axis(frequencies, 1.0, frequency_bounds)
        if start == end:
            start, end = self.x[0], self.x[-1]
        # With start- or end-labelled integrations, a center-to-center
        # viewport can clip an entire boundary sample.
        if start == times[0] and start == self.x[1]:
            start = self.x[0]
        if end == times[-1] and end == self.x[-2]:
            end = self.x[-1]
        low, high = (
            (frequencies[0], frequencies[-1])
            if frequencies.size > 1
            else (self.y[0], self.y[-1])
        )
        self.extent = [float(start), float(end), float(low), float(high)]
        self.times, self.freq = times, frequencies
        self.cols, self.rows = cols, rows
        self._column_times = np.where(cols >= 0, times[cols], np.nan)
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
        col = _cell(self.x, time_num, self._column_times)
        return col is not None and np.isfinite(self.data[:, col]).any()

    def metadata(self, time_values=None):
        """Encode exact UTC centers, TAI times and finite mesh cells for selectors."""
        if time_values is None or not len(time_values):
            time_values = mdates.num2date(self.times, tz=timezone.utc)
        elif self._reverse_times:
            time_values = time_values[::-1]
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
    col = _cell(grid["x_edges"], time_num, grid["time_nums"])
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
