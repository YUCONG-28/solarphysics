"""Calibrate and reconstruct one SRH scan from local visibility FITS files."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import socket
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from solar_toolkit.io.fits import (
    materialize_fits,
    read_fits_data_header,
    resolve_fits_path,
)
from solar_toolkit.radio.srh import pair_srh_scans, read_srh_raw
from solar_toolkit.time import TimeStamp, normalize_time

REQUIRES_LOCAL_DATA = True


@contextmanager
def _offline():
    # Only the dedicated example process installs a hook. An inactive hook
    # leaves interactive Python callers and subsequent tests alone.
    active = True

    def reject_network(event, args):
        if not active:
            return
        if event in {
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.gethostbyaddr",
            "socket.getnameinfo",
        } or (
            event in {"socket.connect", "socket.sendto", "socket.sendmsg"}
            and args[0].family in {socket.AF_INET, socket.AF_INET6}
        ):
            raise OSError("The SRH single-frame example uses local FITS only")

    sys.addaudithook(reject_network)
    try:
        yield
    finally:
        active = False


def _require_backend():
    try:
        from srh_synth.interface.tasks import calibrate_frame, synth_image
    except ImportError as exc:
        raise RuntimeError(
            "SRH imaging needs a separately installed compatible srh_synth and "
            "srhimages. See the repository's SRH guide."
        ) from exc
    return calibrate_frame, synth_image


def _select(metadata, args, indices):
    if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("Select distinct, nonnegative LCP scan indices")
    pairs = {
        pair.lcp_index: pair
        for pair in pair_srh_scans(
            metadata,
            args.frequency_mhz,
            expected_delay_seconds=args.expected_rcp_delay_s,
            tolerance_seconds=args.pair_tolerance_s,
        )
    }
    missing = set(indices) - pairs.keys()
    if missing:
        raise ValueError(
            f"No complete polarization pair for LCP scans {sorted(missing)}"
        )
    return [pairs[index] for index in indices]


def _write_staged_input(metadata, pairs, destination):
    import numpy as np
    from astropy import units as u
    from astropy.io import fits

    with materialize_fits(metadata.path, cache_root=destination.parent) as readable:
        shutil.copyfile(readable, destination)
        with fits.open(destination, mode="update", memmap=False) as hdus:
            table = hdus["SRH_DATA"]
            shape = metadata.rcp_seconds.shape
            frequency = table.data["frequency"]
            khz = metadata.frequency_mhz * 1000
            if frequency.dtype.kind in "iu":
                khz = np.rint(khz)
                bounds = np.iinfo(frequency.dtype)
                if np.any((khz < bounds.min) | (khz > bounds.max)):
                    raise ValueError("SRH frequency cannot fit the backend FITS column")
            if not np.allclose(
                khz.astype(frequency.dtype),
                metadata.frequency_mhz * 1000,
                rtol=0,
                atol=1e-3,
            ):
                raise ValueError("SRH frequency cannot be represented in backend kHz")
            frequency[:] = khz
            table.columns["frequency"].unit = "kHz"
            # The backend uses SRH's nominal TIME for its internal data reader.
            # The frame clock passed below is derived from the selected LCP/RCP.
            nominal = table.data["time"]
            if nominal.shape != shape or nominal.dtype.kind != "f":
                raise ValueError("Invalid SRH_DATA time scan grid")
            nominal[:] = u.Unit(table.columns["time"].unit or "s").to(u.s, nominal)
            table.columns["time"].unit = "s"
            for name, seconds in (
                ("time_lcp", metadata.lcp_seconds),
                ("time_rcp", metadata.rcp_seconds),
            ):
                if table.data[name].dtype.kind != "f":
                    raise ValueError(f"Backend requires a floating-point {name} field")
                table.data[name][:] = seconds
                table.columns[name].unit = "s"

            channel = pairs[0].channel_index
            left, right = (
                [getattr(pair, field) for pair in pairs]
                for field in ("lcp_index", "rcp_index")
            )
            for name in ("vis_rcp", "amp_rcp", "amp_c_rcp", "time_rcp", "spacket_rcp"):
                try:
                    original = table.data[name]
                    shared = original.reshape(*shape, -1)
                except (KeyError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid SRH backend input column {name}"
                    ) from exc
                row = shared[channel].copy()
                row[left] = row[right]
                original[channel] = row.reshape(original[channel].shape)
            header = hdus[0].header
            header["DATE-OBS"] = metadata.midnight.utc[:10]
            header["INSTRUME"] = metadata.instrument
            # The backend checks DATE-OBS plus TIME-OBS even when its science
            # task uses actual scan clocks. Keep the nominal header time if set.
            if not header.get("TIME-OBS"):
                header["TIME-OBS"] = pairs[0].lcp_time.utc[11:]
            for hdu in hdus:
                if "CHECKSUM" in hdu.header or "DATASUM" in hdu.header:
                    hdu.add_checksum()


def _task(metadata, pairs, work, output, args):
    path = work / "input.fits"
    work.mkdir()
    _write_staged_input(metadata, pairs, path)
    total_ns = sum(p.lcp_time.tai_ns + p.rcp_time.tai_ns for p in pairs)
    stamp = TimeStamp.from_tai_ns(total_ns // (2 * len(pairs)))
    return (
        {
            "task": [
                {
                    "file_path": str(path),
                    "frequency_index": pairs[0].channel_index,
                    "scans": [pair.lcp_index for pair in pairs],
                }
            ],
            "params": {
                "array": metadata.instrument,
                "frequency": pairs[0].frequency_mhz,
                "time_mean": stamp.utc,
                "naxis": args.image_size,
                "cdelt": args.pixel_scale_arcsec,
                "clean_disk": True,
                "save_psf": True,
                "compressed": False,
                "output_polarizations": "IV",
                "outdir": str(output),
            },
        },
        stamp,
    )


def _inspect(path, product, metadata, pair, stamp, args):
    import numpy as np
    from astropy.wcs import WCS

    data, header = read_fits_data_header(path, hdu_index=None)
    size = 2 * args.image_size + 1 if product == "PSF" else args.image_size
    if (
        data.shape != (size, size)
        or not np.isfinite(data).all()
        or (product == "PSF" and not data.max() > 0)
    ):
        raise ValueError(f"Invalid dimensions or pixel values in backend {product}")
    if (
        str(header.get("POLARIZ", "")).strip().upper() != product.upper()
        or header.get("INSTRUME") != metadata.instrument
        or int(header.get("N_INT", 0)) != 1
        or not np.isclose(
            float(header["OBS-FREQ"]) * 1000, pair.frequency_mhz, rtol=0, atol=1e-6
        )
    ):
        raise ValueError(
            f"Frequency, instrument or polarization differs in backend {product}"
        )
    image_time = normalize_time(header["DATE-OBS"], scale="utc")
    # srh_synth writes DATE-OBS rounded to milliseconds.
    if abs(image_time.tai_ns - stamp.tai_ns) > 500_001:
        raise ValueError(f"Observation date differs in backend {product}")

    wcs = None
    round_trip = None
    if product != "PSF":
        if tuple(header.get(f"CTYPE{i}", "")[:4] for i in (1, 2)) != (
            "HPLN",
            "HPLT",
        ):
            raise ValueError(f"Missing helioprojective WCS in backend {product}")
        wcs = WCS(header, naxis=2)
        limits = size - 1
        pixels = np.array([[0, 0], [limits / 2, limits / 2], [limits, limits]])
        recovered = wcs.all_world2pix(wcs.all_pix2world(pixels, 0), 0)
        round_trip = float(np.max(np.abs(recovered - pixels)))
        if not np.isfinite(round_trip) or round_trip > 1e-6:
            raise ValueError(f"Invalid WCS round trip in backend {product}")
    return (
        data,
        header,
        wcs,
        {
            "file": path.name,
            "shape": list(data.shape),
            "observation_utc": image_time.utc,
            "frequency_mhz": float(header["OBS-FREQ"]) * 1000,
            "bunit": header.get("BUNIT"),
            "finite_fraction": 1.0,
            "minimum": float(data.min()),
            "maximum": float(data.max()),
            "wcs_round_trip_max_pixel": round_trip,
        },
    )


def _write_plot(products, path):
    import numpy as np
    from astropy import units as u
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(14, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    for index, product in enumerate(("I", "V"), start=1):
        data, _, wcs, _ = products[product]
        panel = figure.add_subplot(1, 3, index, projection=wcs)
        if product == "V":
            bound = max(float(np.max(np.abs(data))), np.finfo(float).eps)
            bounds = {"vmin": -bound, "vmax": bound, "cmap": "RdBu_r"}
        else:
            bounds = {"cmap": "inferno"}
        image = panel.imshow(data, origin="lower", **bounds)
        for axis, label in zip(
            panel.coords, ("Solar X (arcsec)", "Solar Y (arcsec)"), strict=True
        ):
            axis.set_format_unit(u.arcsec)
            axis.set_axislabel(label)
            axis.display_minor_ticks(True)
            axis.set_ticks(number=4)
        panel.set_title(f"Stokes {product}")
        figure.colorbar(image, ax=panel, label="Native value", shrink=0.85)

    psf, header, _, _ = products["PSF"]
    extent = []
    for axis, size in enumerate(psf.shape[::-1], start=1):
        scale = u.Unit(header[f"CUNIT{axis}"]).to(u.arcsec, header[f"CDELT{axis}"])
        reference = header[f"CRPIX{axis}"]
        if not np.isfinite([scale, reference]).all() or scale == 0:
            raise ValueError("Invalid native PSF offset coordinates")
        extent.extend([(0.5 - reference) * scale, (size + 0.5 - reference) * scale])
    panel = figure.add_subplot(1, 3, 3)
    ratio = psf / psf.max()
    bound = max(float(np.max(np.abs(ratio))), 1.0)
    image = panel.imshow(
        ratio, origin="lower", extent=extent, cmap="RdBu_r", vmin=-bound, vmax=bound
    )
    panel.set(xlabel="X offset (arcsec)", ylabel="Y offset (arcsec)", title="PSF")
    panel.xaxis.set_major_locator(MaxNLocator(5))
    panel.yaxis.set_major_locator(MaxNLocator(5))
    figure.colorbar(image, ax=panel, label="Relative response", shrink=0.85)
    figure.savefig(path, dpi=160)


def _source_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _pair_record(pair):
    return {
        "channel_index": pair.channel_index,
        "frequency_mhz": pair.frequency_mhz,
        "lcp_index": pair.lcp_index,
        "rcp_index": pair.rcp_index,
        "lcp_utc": pair.lcp_time.utc,
        "rcp_utc": pair.rcp_time.utc,
        "rcp_minus_lcp_seconds": pair.rcp_minus_lcp_seconds,
    }


def run_example(args) -> dict:
    """Validate explicit inputs and write one private I/V/PSF run."""
    from math import isfinite

    from astropy.utils import iers

    if args.image_size < 16 or args.image_size % 2 or args.image_size > 2048:
        raise ValueError("Image size must be even and between 16 and 2048")
    if not isfinite(args.pixel_scale_arcsec) or args.pixel_scale_arcsec <= 0:
        raise ValueError("Pixel scale must be finite and positive")
    if (args.calibration_input is None) != (args.calibration_scans is None):
        raise ValueError("Supply calibration input and calibration scans together")

    repository = Path(__file__).resolve().parents[3]
    output = args.output_dir.expanduser().resolve()
    local = repository / "Local"
    if (output.is_relative_to(repository) and not output.is_relative_to(local)) or (
        output == local
    ):
        raise ValueError("Output must be outside public source or below ignored Local")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    with iers.conf.set_temp("auto_download", False):
        target_path = resolve_fits_path(args.input).resolve()
        calibration_path = (
            resolve_fits_path(args.calibration_input).resolve()
            if args.calibration_input is not None
            else target_path
        )
        digests = {
            path: _source_digest(path) for path in {target_path, calibration_path}
        }
        target = read_srh_raw(target_path, frequency_unit=args.frequency_unit)
        target_pairs = _select(target, args, [args.scan_index])
        calibration, calibration_pairs = target, target_pairs
        if args.calibration_input is not None:
            calibration = (
                target
                if calibration_path == target_path
                else read_srh_raw(calibration_path, frequency_unit=args.frequency_unit)
            )
            calibration_pairs = _select(calibration, args, args.calibration_scans)
            if (
                calibration.instrument != target.instrument
                or abs(
                    calibration_pairs[0].frequency_mhz - target_pairs[0].frequency_mhz
                )
                > 1e-6
            ):
                raise ValueError("Calibration requires the same instrument and channel")
        calibrate_frame, synth_image = _require_backend()
        output.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory(prefix=".srh-work-", dir=output) as work_name:
            work = Path(work_name)
            generated = work / "images"
            generated.mkdir()
            calibration_task, calibration_stamp = _task(
                calibration, calibration_pairs, work / "calibration", generated, args
            )
            target_task, target_stamp = _task(
                target, target_pairs, work / "target", generated, args
            )
            gains = calibrate_frame(calibration_task)
            files = synth_image(target_task, calibration=gains)
            products = {}
            paths = {}
            for product in ("I", "V", "PSF"):
                path = Path(files[product]).resolve(strict=True)
                if not path.is_relative_to(generated):
                    raise ValueError(
                        f"Backend {product} path is outside its run directory"
                    )
                paths[product] = path
                products[product] = _inspect(
                    path, product, target, target_pairs[0], target_stamp, args
                )
            if len(set(paths.values())) != 3:
                raise ValueError(
                    "Backend products must refer to three distinct FITS files"
                )
            if any(_source_digest(path) != digest for path, digest in digests.items()):
                raise RuntimeError("An input FITS file changed during reconstruction")
            plot = work / "image_check.png"
            _write_plot(products, plot)
            receipt = {
                "backend": {name: version(name) for name in ("srh_synth", "srhimages")},
                "input_sha256": {
                    "target": digests[target.path],
                    "calibration": digests[calibration.path],
                },
                "declared_frequency_unit": {
                    "target": target.declared_frequency_unit,
                    "calibration": calibration.declared_frequency_unit,
                },
                "used_frequency_unit": {
                    "target": target.frequency_unit,
                    "calibration": calibration.frequency_unit,
                },
                "expected_rcp_delay_s": args.expected_rcp_delay_s,
                "pair_tolerance_s": args.pair_tolerance_s,
                "target": _pair_record(target_pairs[0]),
                "calibration": [_pair_record(pair) for pair in calibration_pairs],
                "frame_time_utc": target_stamp.utc,
                "calibration_time_utc": calibration_stamp.utc,
                "images": {key: value[3] for key, value in products.items()},
                "plot": plot.name,
                "absolute_photometric_calibration": False,
            }
            for path in [*paths.values(), plot]:
                path.rename(output / path.name)
            (output / "run_summary.json").write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Local raw SRH FITS")
    parser.add_argument("--frequency-mhz", required=True, type=float)
    parser.add_argument(
        "--frequency-unit", help="Override the input frequency column unit, e.g. kHz"
    )
    parser.add_argument(
        "--scan-index", type=int, required=True, help="Zero-based LCP scan"
    )
    parser.add_argument("--expected-rcp-delay-s", type=float, required=True)
    parser.add_argument("--pair-tolerance-s", type=float, required=True)
    parser.add_argument("--calibration-input", type=Path)
    parser.add_argument("--calibration-scans", type=int, nargs="+")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--pixel-scale-arcsec", type=float, default=4.9)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with _offline():
            result = run_example(args)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"SRH imaging failed: {exc}\n")
    print(
        f"Reconstructed {result['target']['frequency_mhz']:g} MHz at {result['frame_time_utc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
