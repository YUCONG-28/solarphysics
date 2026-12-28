"""AIA/HMI magnetic-contour overlay workflow.

English: Match AIA and HMI observations by time, reproject both instruments to
a shared AIA region of interest, and render HMI contours over AIA imagery.
Importing this module performs no file discovery or plotting.

中文：按时间匹配 AIA 与 HMI 观测，将两类数据重投影到共同的 AIA 感兴趣区域，并在
AIA 图像上绘制 HMI 磁场等值线。导入本模块不会发现文件或执行绘图。
"""

from __future__ import annotations

import time
import warnings
from bisect import bisect_left
from pathlib import Path

from solar_toolkit.io import observation_stamp, scan_fits
from solar_toolkit.io.fits import _read_solar_map as _load_fits_map
from solar_toolkit.time import TimeStamp, seconds_to_ns
from solar_toolkit.visualization.image_naming import (
    ImageFilenameSpec,
    build_image_filename,
)

DEFAULT_AIA_DIR = Path("data/aia/171")
DEFAULT_HMI_DIR = Path("data/hmi")
DEFAULT_OUTPUT_DIR = Path("outputs/aia_hmi")
DEFAULT_ROI_BOUNDS = (-700.0, -100.0, -100.0, 400.0)

# Several AIA frames can match the same nearest HMI file; cache the aligned
# (reprojected, copied) map so the expensive reprojection runs once per HMI.
_HMI_ALIGN_CACHE_MAX_ITEMS = 8
_HMI_ALIGN_CACHE: dict[tuple[str, str], object] = {}


def _timed_files(
    folder: Path, *, recursive: bool = False
) -> list[tuple[Path, TimeStamp]]:
    """Read the observation clock of the same image HDU as the map reader."""
    from astropy.io import fits

    files = []
    for path in scan_fits(folder, recursive=recursive):
        try:
            with fits.open(path, memmap=False) as hdus:
                for hdu in hdus:
                    if (
                        isinstance(
                            hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)
                        )
                        and hdu.shape
                        and all(hdu.shape)
                    ):
                        header = hdus[0].header.copy()
                        header.update(hdu.header)
                        break
                else:
                    raise ValueError("no image HDU")
            stamp = observation_stamp(header, path=path)
            if stamp.source != "T_OBS" and str(header.get("T_OBS", "")).strip():
                raise ValueError("invalid T_OBS")
        except (ValueError, OSError, EOFError) as exc:
            warnings.warn(
                f"Skipping {path.name}: invalid observation time ({exc})", stacklevel=2
            )
            continue
        files.append((path, stamp))
    return sorted(files, key=lambda item: item[1].tai_ns)


def run_overlay_workflow(
    input_dir_aia: str | Path = DEFAULT_AIA_DIR,
    input_dir_hmi: str | Path = DEFAULT_HMI_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    roi_bounds: tuple[float, float, float, float] | None = None,
    threshold_gauss: float = 0.0,
    gaussian_sigma: float = 3.0,
    vmin: float = 16.0,
    vmax: float = 6666.0,
    contour_level_gauss: float = 50.0,
    max_time_diff_seconds: float = 24.0,
    contour_colors: tuple[str, str] = ("b", "r"),
    contour_linewidths: tuple[float, float] = (1.0, 1.0),
    figure_size: tuple[float, float] = (10.0, 8.0),
    dpi: int = 300,
    show_plot: bool = False,
    show_progress: bool = True,
) -> list[Path]:
    """Render AIA/HMI overlays and return successfully generated image paths.

    ``roi_bounds`` is required as ``(xmin, ymin, xmax, ymax)`` in arcseconds.
    Match the nearest FITS T_OBS within max_time_diff_seconds (inclusive SI
    seconds). When absent, use DATE-OBS or DATE_OBS as recorded, with no
    inferred exposure offset. Skip invalid clocks with a warning. A record
    slot (T_REC) or a filename cannot substitute for an observation time.
    The exported historical ROI constant remains available for explicit legacy
    calls. Images use the shared scientific naming contract with observation UTC,
    wavelength and ``magnetic_contour_overlay`` product tokens.
    """

    if roi_bounds is None:
        raise ValueError(
            "roi_bounds must be supplied explicitly as (xmin, ymin, xmax, ymax)"
        )

    import astropy.units as u
    import matplotlib.colors as mpl_colors
    import matplotlib.pyplot as plt
    import sunpy.map
    from astropy.coordinates import SkyCoord
    from matplotlib.lines import Line2D
    from tqdm import tqdm

    from solar_toolkit._utils.memory import (
        monitor_memory_usage,
        optimized_gc_collect,
    )
    from solar_toolkit.aia.operations import normalize_aia_exposure
    from solar_toolkit.hmi.processing import (
        create_magnetic_contour_levels,
        process_hmi_magnetic_field,
    )
    from solar_toolkit.map.operations import align_maps_to_reference
    from solar_toolkit.time.formatting import (
        format_time_for_display,
    )
    from solar_toolkit.visualization.plotting import setup_chinese_font

    setup_chinese_font()

    aia_dir = Path(input_dir_aia)
    hmi_dir = Path(input_dir_hmi)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    threshold = threshold_gauss * u.Gauss
    norm = mpl_colors.LogNorm(vmin=vmin, vmax=vmax)

    print("Loading AIA files...")
    direct_aia_files = bool(scan_fits(aia_dir))
    default_wave_dir = aia_dir / "171"
    aia_search_dir = (
        default_wave_dir
        if not direct_aia_files and default_wave_dir.is_dir()
        else aia_dir
    )
    aia_files = _timed_files(
        aia_search_dir,
        recursive=not direct_aia_files and aia_search_dir == aia_dir,
    )
    print("Loading HMI files...")
    hmi_files = _timed_files(hmi_dir, recursive=True)
    if not aia_files:
        raise ValueError("No valid FITS files were found in the AIA directory")
    if not hmi_files:
        raise ValueError("No valid FITS files were found in the HMI directory")
    if len(aia_files) < 2:
        raise ValueError("At least two AIA files are required to define the target WCS")

    print(f"Found {len(aia_files)} AIA files and {len(hmi_files)} HMI files")

    reference_map = _load_fits_map(aia_files[1][0])
    x_min, y_min, x_max, y_max = roi_bounds
    roi_bottom_left = SkyCoord(
        Tx=x_min * u.arcsec,
        Ty=y_min * u.arcsec,
        frame=reference_map.coordinate_frame,
    )
    roi_top_right = SkyCoord(
        Tx=x_max * u.arcsec,
        Ty=y_max * u.arcsec,
        frame=reference_map.coordinate_frame,
    )
    cutout_map = reference_map.submap(
        roi_bottom_left,
        top_right=roi_top_right,
    )
    target_wcs = cutout_map.wcs
    del reference_map, cutout_map, roi_bottom_left, roi_top_right
    optimized_gc_collect()

    levels = create_magnetic_contour_levels(contour_level_gauss * u.Gauss)
    legend_elements = [
        Line2D(
            [0],
            [0],
            color=contour_colors[0],
            lw=contour_linewidths[0],
            alpha=0.8,
            label=f"-{contour_level_gauss:g} Gauss",
        ),
        Line2D(
            [0],
            [0],
            color=contour_colors[1],
            lw=contour_linewidths[1],
            alpha=0.8,
            label=f"{contour_level_gauss:g} Gauss",
        ),
    ]

    monitor_memory_usage("Memory before processing")
    hmi_clock = [stamp.tai_ns for _, stamp in hmi_files]
    limit_ns = seconds_to_ns(max_time_diff_seconds, nonnegative=True)
    processed_files = 0
    output_paths: list[Path] = []
    start_time = time.time()
    iterator = (
        tqdm(aia_files, desc="Processing", unit="file") if show_progress else aia_files
    )

    for sequence, (aia_path, aia_time) in enumerate(iterator, start=1):
        # A duplicate record must not hide a closer observation. On a tie,
        # choose the earlier instant and then the first file in natural order.
        pos = bisect_left(hmi_clock, aia_time.tai_ns)
        nearest = min(
            hmi_clock[max(0, pos - 1) : pos + 1],
            key=lambda instant: abs(instant - aia_time.tai_ns),
        )
        hmi_path, hmi_time = hmi_files[bisect_left(hmi_clock, nearest)]
        difference_ns = abs(nearest - aia_time.tai_ns)
        if difference_ns > limit_ns:
            print(
                f"Skipping {aia_path.name}: no HMI match within "
                f"{limit_ns / 1e9:.9f} s "
                f"(nearest difference {difference_ns / 1e9:.9f} s)"
            )
            processed_files += 1
            continue

        print(
            f"AIA {aia_path.name} ({aia_time.source} {aia_time.utc} UTC), "
            f"HMI {hmi_path.name} ({hmi_time.source} {hmi_time.utc} UTC)"
        )
        # The legacy title and filename require a representable UTC datetime.
        # Never replace a leap second with the wall clock or the next day.
        filename_time = aia_time.to_datetime()
        figure = None
        try:
            try:
                aia_map = _load_fits_map(aia_path)
                normalized_aia_map = normalize_aia_exposure(aia_map)
                aligned_aia_map = align_maps_to_reference(
                    normalized_aia_map,
                    target_wcs,
                )
            except Exception as exc:
                print(f"Could not read AIA file {aia_path}: {exc}")
                processed_files += 1
                continue

            cache_key = (
                str(hmi_path),
                target_wcs.to_header().tostring(),
            )
            aligned_hmi_map = _HMI_ALIGN_CACHE.get(cache_key)
            if aligned_hmi_map is None:
                try:
                    hmi_map = _load_fits_map(hmi_path)
                    aligned = align_maps_to_reference(hmi_map, target_wcs)
                    # Keep a private copy so later consumers never mutate the
                    # cached reprojected map.
                    aligned_hmi_map = sunpy.map.Map(
                        aligned.data.copy(),
                        aligned.meta.copy(),
                    )
                except Exception as exc:
                    print(f"Could not read HMI file {hmi_path}: {exc}")
                    processed_files += 1
                    continue
                if len(_HMI_ALIGN_CACHE) >= _HMI_ALIGN_CACHE_MAX_ITEMS:
                    _HMI_ALIGN_CACHE.pop(next(iter(_HMI_ALIGN_CACHE)))
                _HMI_ALIGN_CACHE[cache_key] = aligned_hmi_map

            hmi_smoothed = process_hmi_magnetic_field(
                aligned_hmi_map,
                threshold,
                gaussian_sigma,
            )

            figure = plt.figure(figsize=figure_size, facecolor="white")
            axes = figure.add_subplot(projection=aligned_aia_map)
            aligned_aia_map.plot(axes=axes, norm=norm)
            aligned_aia_map.draw_grid(axes=axes)
            hmi_smoothed.draw_contours(
                levels,
                axes=axes,
                colors=list(contour_colors),
                alpha=0.8,
                filled=False,
                linewidths=list(contour_linewidths),
            )
            axes.axis(axes.axis())
            axes.legend(
                handles=legend_elements,
                loc="upper right",
                bbox_to_anchor=(1, 1),
                frameon=True,
            )

            title_time = format_time_for_display(filename_time)
            axes.set_title(title_time, fontsize=16, pad=34)
            try:
                channel = f"{int(aligned_aia_map.wavelength.value)}a"
            except Exception:
                channel = "171a"
            output_path = destination / build_image_filename(
                ImageFilenameSpec(
                    sequence=sequence,
                    start_time=filename_time,
                    instrument="aia_hmi",
                    channel=channel,
                    product="magnetic_contour_overlay",
                    time_source="observation",
                )
            )
            plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
            output_paths.append(output_path)
            if show_plot:
                plt.show()
        except Exception as exc:
            print(f"Could not process {aia_path}: {exc}")
            plt.close("all")
            optimized_gc_collect()
        finally:
            if figure is not None:
                plt.close(figure)

        processed_files += 1
        if processed_files % 10 == 0:
            elapsed = time.time() - start_time
            files_per_second = processed_files / elapsed if elapsed > 0 else 0.0
            monitor_memory_usage(f"Processed {processed_files}/{len(aia_files)} files")
            print(f"Processing speed: {files_per_second:.2f} files/s")

    total_time = time.time() - start_time
    monitor_memory_usage("Memory after processing")
    average_speed = processed_files / total_time if total_time > 0 else 0.0
    print(f"Processed {processed_files} files in {total_time:.2f} s")
    print(f"Average processing speed: {average_speed:.2f} files/s")
    return output_paths


__all__ = [
    "DEFAULT_AIA_DIR",
    "DEFAULT_HMI_DIR",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_ROI_BOUNDS",
    "run_overlay_workflow",
]
