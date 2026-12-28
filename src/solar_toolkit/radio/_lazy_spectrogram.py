"""Lazy FITS-memmap spectrogram container shared with Apps workflows.

Private module (no public-export contract). The reader keeps the opened
HDUList alive because the memmapped planes remain valid only while the file
handle is open; callers must close the returned handle.
"""

from __future__ import annotations

import datetime
import mmap
import shutil
from contextlib import ExitStack

import numpy as np
from astropy.io import fits
from tqdm import tqdm

from solar_toolkit._utils.logging import timing_decorator
from solar_toolkit.io import materialize_fits, resolve_fits_path
from solar_toolkit.time import elapsed_seconds

from ._cso_spectrogram import polarization_order, read_cso_axes
from ._spectrogram_grid import exposure_bounds
from .cso import _starts_before_midnight, cso_base_datetime, cso_unit_from_header
from .io import index_range_from_values


def _find_range(arr: np.ndarray, lo: float, hi: float) -> tuple[int, int]:
    """Select observed indices inclusively, without snapping to a distant edge."""
    if len(arr) == 0:
        raise ValueError("Cannot search an empty axis")
    if lo > hi:
        lo, hi = hi, lo
    # Include an endpoint that differs by one floating-point rounding step.
    selection = index_range_from_values(
        arr, np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)
    )
    if selection is None:
        raise ValueError(
            f"Requested interval has no observed samples between {lo} and {hi}"
        )
    return selection


class LazySpectrogram:
    """
    Container that holds FITS memmap references and metadata without loading
    the full array into memory. The read_slice_rebinned() method performs
    on-the-fly downsampling with minimal peak memory usage.
    """

    __slots__ = (
        "_raw",
        "time",
        "sample_bounds_seconds",
        "freq",
        "polar",
        "dateobs",
        "unit",
        "dt_base",
        "source_path",
        "_closed",
        "_bscale",
        "_bzero",
        "_blank",
    )

    def __init__(
        self,
        raw_memmap,
        time_arr,
        freq_arr,
        polar,
        dateobs,
        unit,
        dt_base,
        source_path="",
        *,
        bscale=1.0,
        bzero=0.0,
        blank=None,
        sample_bounds_seconds=None,
    ):
        self._closed = False
        self._bscale, self._bzero, self._blank = bscale, bzero, blank
        self._raw = raw_memmap
        self.time = time_arr.astype(np.float64)
        self.sample_bounds_seconds = sample_bounds_seconds
        self.freq = freq_arr.astype(np.float64)
        self.polar = polar
        self.dateobs = dateobs
        self.unit = unit
        self.dt_base = dt_base
        self.source_path = source_path

    def read_slice_rebinned(
        self,
        t1: datetime.datetime,
        t2: datetime.datetime,
        f1: float,
        f2: float,
        t_bin: int,
        f_bin: int,
        chunk_mem_mb: int = 64,
    ):
        """
        Read from memmap in chunks and immediately apply block-mean downsampling.
        Peak memory usage is approximately chunk_mem_mb.

        UTC time and MHz intervals must each include at least one observed
        sample; otherwise raise ValueError. Source data are not modified.

        Process:
          1. Calculate indices and align to bin multiples
          2. Read chunk_cols_raw columns per iteration (approx chunk_mem_mb / freq rows)
          3. Reshape+mean each chunk for downsampling, write to output array
        """
        if self._closed:
            raise RuntimeError("The CSO FITS handle is closed")
        t1s = elapsed_seconds(self.dt_base, t1)
        t2s = elapsed_seconds(self.dt_base, t2)

        ti0, ti1 = _find_range(self.time, t1s, t2s)
        fi0, fi1 = _find_range(self.freq, f1, f2)

        n_freq_raw = fi1 - fi0 + 1
        n_time_raw = ti1 - ti0 + 1

        # Align to bin multiples
        n_freq_trim = (n_freq_raw // f_bin) * f_bin
        n_time_trim = (n_time_raw // t_bin) * t_bin
        n_freq_out = n_freq_trim // f_bin
        n_time_out = n_time_trim // t_bin

        if n_freq_out <= 0 or n_time_out <= 0:
            raise ValueError(
                f"Selected range is too short after binning for {self.polar}: "
                f"raw={n_freq_raw}x{n_time_raw}, bin={f_bin}x{t_bin}, "
                f"file={self.source_path}"
            )

        raw_mb = n_freq_raw * n_time_raw * 4 / 1e6
        out_mb = n_freq_out * n_time_out * 4 / 1e6
        print(
            f"    [{self.polar}] Raw: {n_freq_raw}x{n_time_raw} "
            f"({raw_mb:.0f} MB)  ->  Output: {n_freq_out}x{n_time_out} "
            f"({out_mb:.1f} MB)"
        )

        # Columns per chunk: keep memory approx chunk_mem_mb, must be multiple of t_bin
        cols_per_chunk = max(
            t_bin, (int(chunk_mem_mb * 1e6 / (n_freq_trim * 8)) // t_bin) * t_bin
        )

        Z_out = np.empty((n_freq_out, n_time_out), dtype=np.float32)
        out_col = 0

        for col0 in tqdm(
            range(0, n_time_trim, cols_per_chunk),
            desc=f"    Reading {self.polar}",
            leave=False,
        ):
            col1 = min(col0 + cols_per_chunk, n_time_trim)
            n_cols = ((col1 - col0) // t_bin) * t_bin  # Alignment
            if n_cols == 0:
                continue

            # Decode a bounded chunk into physical values before averaging.
            chunk = np.array(
                self._raw[fi0 : fi0 + n_freq_trim, ti0 + col0 : ti0 + col0 + n_cols],
                dtype=np.float64,
            )  # (n_freq_trim, n_cols)
            invalid = chunk == self._blank if self._blank is not None else None
            chunk *= self._bscale
            chunk += self._bzero
            if invalid is not None:
                chunk[invalid] = np.nan

            # Perform block-mean for both frequency and time axes
            n_t_chunk = n_cols // t_bin
            chunk_rb = chunk.reshape(n_freq_out, f_bin, n_t_chunk, t_bin).mean(
                axis=(1, 3), dtype=np.float64
            )

            Z_out[:, out_col : out_col + n_t_chunk] = chunk_rb
            out_col += n_t_chunk

        freq_out = (
            self.freq[fi0 : fi0 + n_freq_trim].reshape(n_freq_out, f_bin).mean(axis=1)
        )
        time_out = (
            self.time[ti0 : ti0 + n_time_trim].reshape(n_time_out, t_bin).mean(axis=1)
        )

        return Z_out, time_out, freq_out


@timing_decorator
def read_cso_fits(fn: str, *, cache_root=None):
    """
    Open FITS file, read metadata, and return (list of LazySpectrogram, hdu handle).
    The hdu must remain open until all read_slice_rebinned() calls complete.
    Tabulated coordinates are converted to seconds and MHz, the defaults
    for unitless columns. Explicit TIMEDEL bounds are in seconds.
    """
    stack = ExitStack()
    source = resolve_fits_path(fn)
    readable = stack.enter_context(materialize_fits(source, cache_root=cache_root))
    try:
        hdu = fits.open(readable, memmap=True, do_not_scale_image_data=True)
    except BaseException:
        stack.close()
        raise
    results = []
    mapping = None
    try:
        header = hdu[0].header
        raw = hdu[0].data
        backing = raw
        while getattr(backing, "base", None) is not None:
            backing = backing.base
        if isinstance(backing, mmap.mmap):
            mapping = backing
        backing = None
        if raw is None or raw.ndim not in (2, 3):
            raise ValueError("CSO spectrogram data must be a 2D or 3D image")
        time_, freq_ = read_cso_axes(hdu[1], raw.shape)
        bounds = exposure_bounds(time_, hdu[1].header, header)

        dateobs = header.get("DATE-OBS") or header.get("DATE_OBS")
        dt_base = cso_base_datetime(dateobs, time_)

        if _starts_before_midnight(time_):
            dateobs = dt_base.isoformat()

        count = 1 if raw.ndim == 2 else raw.shape[0]
        polars = polarization_order(header.get("POLARIZA"), count, source)
        unit = cso_unit_from_header(header, default="K")
        scaling = {
            "bscale": float(header.get("BSCALE", 1)),
            "bzero": float(header.get("BZERO", 0)),
            "blank": header.get("BLANK") if header.get("BITPIX", -1) > 0 else None,
        }
        if not np.isfinite([scaling["bscale"], scaling["bzero"]]).all():
            raise ValueError("FITS scale and offset must be finite")

        for index, polar in enumerate(polars):
            results.append(
                LazySpectrogram(
                    raw if raw.ndim == 2 else raw[index],
                    time_,
                    freq_,
                    polar,
                    dateobs,
                    unit,
                    dt_base,
                    str(source),
                    sample_bounds_seconds=bounds,
                    **scaling,
                )
            )
        print(
            f"  Polarization: {', '.join(polars)}  Size: {raw.shape}  "
            f"({raw.nbytes/1e9:.2f} GB, not loaded into memory)"
        )

        original_close = hdu.close
        closed = False
        pending_cleanup = None

        def close(*args, **kwargs):
            nonlocal closed, pending_cleanup
            if closed:
                if pending_cleanup is not None:
                    try:
                        if pending_cleanup.exists():
                            shutil.rmtree(pending_cleanup)
                    except PermissionError as exc:
                        raise RuntimeError(
                            "Temporary CSO FITS is still in use: release external "
                            f"array views, then call handle.close() again ({pending_cleanup})"
                        ) from exc
                    pending_cleanup = None
                return
            closed = True
            try:
                for spectrum in results:
                    spectrum._closed = True
                    spectrum._raw = None
                for item in hdu:
                    if "data" in item.__dict__:
                        del item.data
                original_close(*args, **kwargs)
            finally:
                # The caller may retain hdu[0].data or views of it. Those
                # mappings belong to Astropy/NumPy after public exposure.
                try:
                    stack.close()
                except PermissionError as exc:
                    if readable != source:
                        pending_cleanup = readable.parent
                        raise RuntimeError(
                            "Temporary CSO FITS is still in use: release external "
                            f"array views, then call handle.close() again ({pending_cleanup})"
                        ) from exc
                    raise

        hdu.close = close
        return results, hdu

    except BaseException:
        raw = time_ = freq_ = None
        for spectrum in results:
            spectrum._closed = True
            spectrum._raw = None
        try:
            for item in hdu:
                if "data" in item.__dict__:
                    del item.data
            hdu.close()
        finally:
            if mapping is not None and not mapping.closed:
                mapping.close()
            stack.close()
        raise


__all__ = ["LazySpectrogram", "_find_range", "read_cso_fits"]
