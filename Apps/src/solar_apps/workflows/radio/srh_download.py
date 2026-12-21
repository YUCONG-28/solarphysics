"""Plan and fetch raw FITS files from the public SRH station archive."""

from __future__ import annotations

import argparse
import ftplib
import json
import socket
from dataclasses import asdict

from solar_apps.platform.layout import RuntimeLayout, validate_private_output_path
from solar_toolkit.net.srh import BANDS, download_srh, plan_srh_download


def main(argv: list[str] | None = None) -> int:
    """Print a download plan, optionally fetching it into a private directory."""
    parser = argparse.ArgumentParser(
        prog="solar-apps workflow radio srh-download", description=__doc__
    )
    parser.add_argument(
        "--start", required=True, help="Complete start timestamp in UTC"
    )
    parser.add_argument("--end", required=True, help="Complete end timestamp in UTC")
    parser.add_argument(
        "--band",
        choices=BANDS,
        action="append",
        help="Repeat to select multiple subarrays (default: all)",
    )
    parser.add_argument(
        "--end-overlap-seconds",
        type=float,
        default=0,
        help="Opt in to the first later filename per band within this interval",
    )
    parser.add_argument(
        "--output-dir", help="Directory inside Local/ or outside the checkout"
    )
    parser.add_argument(
        "--archive-address", help="Explicit public station IP when DNS is unavailable"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Query the archive and print JSON without writing local files",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is set")
    output = None
    if not args.dry_run:
        try:
            output = validate_private_output_path(
                args.output_dir, repo_root=RuntimeLayout.discover().source_root
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    try:
        plan = plan_srh_download(
            args.start,
            args.end,
            bands=tuple(args.band) if args.band else BANDS,
            end_overlap_seconds=args.end_overlap_seconds,
            archive_address=args.archive_address,
        )
        payload = asdict(plan)
        if output is not None:
            payload["downloads"] = [asdict(item) for item in download_srh(plan, output)]
    except socket.gaierror as exc:
        parser.exit(
            1,
            f"SRH archive address resolution failed: {exc}. "
            "Retry with --archive-address and a confirmed public station IP.\n",
        )
    except (EOFError, OSError, ValueError, RuntimeError, ftplib.Error) as exc:
        parser.exit(1, f"SRH download incomplete: {exc}\n")
    print(json.dumps(payload, indent=2, default=str))
    return 0 if args.dry_run or plan.files else 1
