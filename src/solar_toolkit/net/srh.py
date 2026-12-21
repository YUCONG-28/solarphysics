"""Plan and download raw FITS from the public Siberian Radioheliograph archive."""

from __future__ import annotations

import ftplib
import ipaddress
import os
import re
import socket
import time
from collections.abc import Iterable
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

from solar_toolkit.time import TimeStamp, normalize_time, seconds_to_ns

from .downloads import DownloadResult

ARCHIVE_HOST = "ftp.rao.istp.ac.ru"
BANDS = ("0306", "0612", "1224")
_FILENAME = re.compile(r"srh_(0306|0612|1224)_([0-9]{8})T([0-9]{6})\.fits?", re.I)
_FITS_START = b"SIMPLE  ="
_BLOCK_SIZE = 256 * 1024
_RETRYABLE = (
    ConnectionError,
    TimeoutError,
    socket.gaierror,
    ftplib.error_temp,
    EOFError,
)


@dataclass(frozen=True)
class SRHArchiveFile:
    """One raw FITS entry and the archive's filename time and size in bytes."""

    band: str
    name: str
    remote_path: str
    filename_utc: str
    size_bytes: int
    estimated_end_overlap: bool = False


@dataclass(frozen=True)
class SRHDownloadPlan:
    """Selected files and day directories the archive could not open."""

    start_utc: str
    end_utc: str
    bands: tuple[str, ...]
    files: tuple[SRHArchiveFile, ...]
    missing_directories: tuple[str, ...]
    archive_address: str | None = None


class _Station:
    """Reuse one anonymous connection and reconnect after transient errors."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.client = None

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def run(self, operation, *args):
        for attempt in range(3):
            try:
                if self.client is None:
                    self.client = ftplib.FTP(timeout=30)
                    self.client.connect(self.endpoint)
                    self.client.login()
                return operation(self.client, *args)
            except _RETRYABLE:
                self.close()
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))


def _directory(band: str, day: date) -> str:
    calendar = day.isoformat().replace("-", "/")
    return f"/SRH/SRH{band}/{calendar}"


def _explicit_address(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or "%" in value:
        raise ValueError("SRH archive address must be a global unicast IP literal")
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(
            "SRH archive address must be a global unicast IP literal"
        ) from exc
    if not address.is_global or address.is_multicast or address.is_reserved:
        raise ValueError("SRH archive address must be a global unicast IP literal")
    return str(address)


def _date_and_time(name: str):
    match = _FILENAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Unrecognized SRH raw filename: {name!r}")
    band, calendar, clock = match.groups()
    day = date.fromisoformat(calendar)
    timestamp = normalize_time(f"{day}T{clock[:2]}:{clock[2:4]}:{clock[4:]}Z")
    return band, day, timestamp


def _list_day(ftp, band: str, day: date):
    directory = _directory(band, day)
    rows = []
    try:
        ftp.cwd(directory)
        ftp.retrlines("LIST", rows.append)
    except ftplib.error_perm as exc:
        if not str(exc).startswith("550"):
            raise
        return None

    entries = {}
    for row in rows:
        fields = row.split(maxsplit=8)
        if len(fields) != 9 or not fields[0].startswith("-"):
            continue
        name = fields[-1]
        if _FILENAME.fullmatch(name) is None or not re.fullmatch("[0-9]+", fields[4]):
            continue
        size = int(fields[4])
        if size <= 0:
            continue
        try:
            file_band, file_day, stamp = _date_and_time(name)
        except ValueError:
            continue
        if (file_band, file_day) != (band, day):
            continue
        entry = SRHArchiveFile(band, name, f"{directory}/{name}", stamp.utc + "Z", size)
        previous = entries.get(name.casefold())
        if previous is not None and previous != (stamp.tai_ns, entry):
            raise ValueError(f"Conflicting SRH LIST entries for {entry.remote_path}")
        entries[name.casefold()] = (stamp.tai_ns, entry)
    return sorted(entries.values(), key=lambda item: (item[0], item[1].name))


def plan_srh_download(
    start,
    end,
    *,
    bands: Iterable[str] = BANDS,
    end_overlap_seconds=0,
    archive_address: str | None = None,
) -> SRHDownloadPlan:
    """List raw archive files by inclusive UTC filename time.

    Supply complete times accepted by the shared time parser. The end must
    follow the start, including for a cross-midnight query. A positive
    end_overlap_seconds opts into at most one candidate after the end per
    band, within that duration. Check actual FITS scan times for coverage.
    Missing or inaccessible day directories are returned separately. The
    function connects to the archive and writes no local files.

    archive_address can explicitly select a known global unicast IP when the
    archive hostname cannot be resolved. The default uses the station's
    hostname. Connections use anonymous FTP and never change endpoints
    automatically.
    """
    start = normalize_time(start)
    end = normalize_time(end)
    overlap_ns = seconds_to_ns(end_overlap_seconds, nonnegative=True)
    address = _explicit_address(archive_address)
    bands = tuple(bands)
    if end.tai_ns <= start.tai_ns:
        raise ValueError("SRH download end must follow the start")
    if (
        not bands
        or any(band not in BANDS for band in bands)
        or len(set(bands)) != len(bands)
    ):
        raise ValueError("Select one or more distinct SRH bands: 0306, 0612, 1224")

    start_day = date.fromisoformat(start.utc[:10])
    final_ns = end.tai_ns + overlap_ns
    final_time = TimeStamp.from_tai_ns(final_ns) if overlap_ns else end
    final_day = date.fromisoformat(final_time.utc[:10])
    files = []
    missing = []
    with closing(_Station(address or ARCHIVE_HOST)) as station:
        for band in bands:
            found_overlap = False
            for offset in range((final_day - start_day).days + 1):
                day = start_day + timedelta(days=offset)
                daily = station.run(_list_day, band, day)
                if daily is None:
                    missing.append(_directory(band, day))
                    continue
                for tai_ns, entry in daily:
                    if start.tai_ns <= tai_ns <= end.tai_ns:
                        files.append(entry)
                    elif end.tai_ns < tai_ns <= final_ns and not found_overlap:
                        files.append(replace(entry, estimated_end_overlap=True))
                        found_overlap = True
    return SRHDownloadPlan(
        start.utc + "Z", end.utc + "Z", bands, tuple(files), tuple(missing), address
    )


def _validate_entry(entry: SRHArchiveFile) -> date:
    band, day, stamp = _date_and_time(entry.name)
    if (
        entry.band != band
        or entry.remote_path != f"{_directory(band, day)}/{entry.name}"
        or entry.filename_utc != stamp.utc + "Z"
        or type(entry.size_bytes) is not int
        or entry.size_bytes <= 0
    ):
        raise ValueError(f"Invalid SRH archive entry: {entry.name!r}")
    return day


def _check_fits(path: Path, entry: SRHArchiveFile, day: date) -> None:
    from astropy.io import fits

    if path.stat().st_size != entry.size_bytes:
        raise ValueError(f"SRH FITS size differs from the archive listing: {path}")
    try:
        if entry.size_bytes % 2880:
            raise ValueError("FITS length is not a multiple of 2880 bytes")
        with fits.open(path, mode="readonly", memmap=False) as hdus:
            hdus.verify("exception")
            last = hdus.fileinfo(len(hdus) - 1)
            if last["datLoc"] + last["datSpan"] != entry.size_bytes:
                raise ValueError("FITS length does not match its HDU structure")
            header = hdus[0].header
            if (
                str(header.get("INSTRUME", "")).strip().upper() != f"SRH{entry.band}"
                or date.fromisoformat(str(header.get("DATE-OBS", "")).strip()[:10])
                != day
            ):
                raise ValueError("Raw SRH instrument or observation date differs")
            required = {
                "SRH_DATA": {"FREQUENCY", "TIME", "VIS_LCP", "VIS_RCP"},
                "SRH_ANT_PAIRS": {"ANT_A", "ANT_B"},
            }
            for ext, columns in required.items():
                table = hdus[ext]
                if (
                    not isinstance(table, fits.BinTableHDU)
                    or not table.header["NAXIS2"]
                    or not columns.issubset(
                        name.upper() for name in table.columns.names
                    )
                ):
                    raise ValueError(f"Invalid raw FITS table {ext}")
            for hdu in hdus:
                if "CHECKSUM" in hdu.header and hdu.verify_checksum() != 1:
                    raise ValueError(f"FITS CHECKSUM failed for {hdu.name}")
                if "DATASUM" in hdu.header and hdu.verify_datasum() != 1:
                    raise ValueError(f"FITS DATASUM failed for {hdu.name}")
    except (OSError, KeyError, ValueError, fits.VerifyError) as exc:
        raise ValueError(f"Invalid SRH FITS {path}: {exc}") from exc


def _require_regular(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular SRH download file: {path}")


@contextmanager
def _download_lock(directory: Path):
    lock = directory / ".srh-download.lock"
    _require_regular(lock)
    with lock.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot lock SRH download directory: {directory}"
            ) from exc
        # Closing the handle releases the lock, including on interruption.
        yield


def _receive(ftp, entry: SRHArchiveFile, partial: Path):
    size = entry.size_bytes
    with partial.open("r+b" if partial.exists() else "x+b") as handle:
        offset = handle.seek(0, os.SEEK_END)
        handle.seek(0)
        if offset > size or handle.read(len(_FITS_START)) != _FITS_START[:offset]:
            handle.seek(0)
            handle.truncate()
            offset = 0
        handle.seek(offset)

        def write(block):
            if handle.tell() + len(block) > size:
                raise ValueError(f"SRH transfer exceeds the listed size: {entry.name}")
            handle.write(block)

        command = f"RETR {entry.remote_path}"
        try:
            ftp.retrbinary(command, write, _BLOCK_SIZE, rest=offset or None)
        except ftplib.error_perm as exc:
            if not offset or str(exc)[:3] not in {"500", "501", "502", "504", "550"}:
                raise
            # When REST is unavailable, restart this transfer once from byte zero.
            handle.seek(0)
            handle.truncate()
            ftp.retrbinary(command, write, _BLOCK_SIZE)
        if handle.tell() != size:
            raise EOFError(f"Incomplete SRH FITS transfer: {entry.name}")


def _download_one(station, entry: SRHArchiveFile, day: date, target: Path):
    _require_regular(target)
    host = station.endpoint
    url_host = f"[{host}]" if ":" in host else host
    url = f"ftp://{url_host}{entry.remote_path}"
    if target.exists():
        _check_fits(target, entry, day)
        return DownloadResult(url, target, "skipped")

    partial = target.with_suffix(target.suffix + ".part")
    _require_regular(partial)
    reusable = partial.exists() and partial.stat().st_size == entry.size_bytes
    if reusable:
        try:
            _check_fits(partial, entry, day)
        except ValueError:
            with partial.open("r+b") as handle:
                handle.truncate(0)
            reusable = False
    if not reusable:
        station.run(_receive, entry, partial)
        _check_fits(partial, entry, day)
    # Publish the validated file atomically without replacing another writer's file.
    os.link(partial, target)
    partial.unlink()
    return DownloadResult(url, target, "downloaded")


def download_srh(
    plan: SRHDownloadPlan,
    output_dir: str | Path,
    *,
    archive_address: str | None = None,
) -> tuple[DownloadResult, ...]:
    """Fetch the selected files under output_dir/SRH<band>/.

    Resumable partial files use a .part suffix. The output filesystem must
    support hard links for atomic publication. An existing destination is
    preserved and returned as skipped if it passes the same size, raw identity,
    FITS structure and embedded-checksum checks as a new file. An invalid
    existing file raises. Concurrent runs cannot write one band directory
    simultaneously. An empty plan creates no directory and makes no transfer.

    The connection uses the IP recorded in the plan, if present, or the public
    archive hostname. An explicit archive_address cannot contradict a plan with
    an explicit address. Each result URL records the actual connection endpoint.
    """
    address = _explicit_address(archive_address)
    planned_address = _explicit_address(plan.archive_address)
    if address and planned_address and address != planned_address:
        raise ValueError("Explicit SRH archive address differs from the plan")
    entries = [(entry, _validate_entry(entry)) for entry in plan.files]
    keys = [(entry.band, entry.name.casefold()) for entry, _ in entries]
    if len(set(keys)) != len(keys):
        raise ValueError("The SRH plan repeats a destination")
    root = Path(output_dir).expanduser().resolve()
    results = []
    with closing(_Station(address or planned_address or ARCHIVE_HOST)) as station:
        for band in dict.fromkeys(entry.band for entry, _ in entries):
            directory = root / f"SRH{band}"
            if directory.is_symlink():
                raise ValueError(f"SRH band directory cannot be a symlink: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            with _download_lock(directory):
                for entry, day in entries:
                    if entry.band == band:
                        results.append(
                            _download_one(station, entry, day, directory / entry.name)
                        )
    return tuple(results)


__all__ = [
    "ARCHIVE_HOST",
    "BANDS",
    "SRHArchiveFile",
    "SRHDownloadPlan",
    "download_srh",
    "plan_srh_download",
]
