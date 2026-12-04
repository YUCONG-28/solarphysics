"""Offline contracts for the public SRH archive planner and FITS downloader."""

from __future__ import annotations

import ftplib
import socket
from dataclasses import replace
from io import BytesIO

import pytest
from astropy.io import fits

from solar_toolkit.net import srh

DAY_DIR = "/SRH/SRH0306/2000/01/01"
FILENAME = "srh_0306_20000101T010000.fit"
START = "2000-01-01T01:00:00Z"
END = "2000-01-01T01:01:00Z"


def raw_fits(*, instrument="SRH0306", day="2000-01-01", checksum=True):
    raw = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="frequency", format="D", array=[3_000_000.0]),
            fits.Column(name="time", format="D", array=[3600.0]),
            fits.Column(name="vis_lcp", format="C", array=[complex(1, 2)]),
            fits.Column(name="vis_rcp", format="C", array=[complex(2, 3)]),
        ],
        name="SRH_DATA",
    )
    pair = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ant_A", format="J", array=[1]),
            fits.Column(name="ant_B", format="J", array=[2]),
        ],
        name="SRH_ANT_PAIRS",
    )
    primary = fits.PrimaryHDU(
        header=fits.Header({"INSTRUME": instrument, "DATE-OBS": day})
    )
    buffer = BytesIO()
    with fits.HDUList([primary, raw, pair]) as hdus:
        hdus.writeto(buffer, checksum=checksum)
    return buffer.getvalue()


def listing(name, size=14400, mode="-rw-r--r--"):
    return f"{mode} 1 archive archive {size} Jan 01 01:00 {name}"


class FakeFTPArchive:
    def __init__(self):
        self.directories = {DAY_DIR: [listing(FILENAME)]}
        self.payloads = {}
        self.connections = []
        self.hosts = []
        self.requested_days = []
        self.transfers = []
        self.drop_after = None
        self.reject_rest = False
        self.dns_error = False

    def open(self, *, timeout):
        assert timeout > 0
        client = FakeFTPClient(self)
        self.connections.append(client)
        return client


class FakeFTPClient:
    def __init__(self, archive):
        self.archive = archive
        self.current = None
        self.closed = False

    def connect(self, host):
        self.archive.hosts.append(host)
        if self.archive.dns_error:
            raise socket.gaierror("offline")

    def login(self):
        assert not self.closed

    def close(self):
        self.closed = True

    def cwd(self, directory):
        self.archive.requested_days.append(directory)
        if directory not in self.archive.directories:
            raise ftplib.error_perm("550 no directory")
        self.current = directory

    def retrlines(self, command, callback):
        assert command == "LIST"
        for row in self.archive.directories[self.current]:
            callback(row)

    def retrbinary(self, command, callback, blocksize, rest=None):
        assert blocksize > 0
        assert command.startswith("RETR ")
        remote_path = command.removeprefix("RETR ")
        self.archive.transfers.append((remote_path, rest))
        if self.archive.reject_rest and rest is not None:
            raise ftplib.error_perm("502 REST unavailable")
        payload = self.archive.payloads[remote_path][rest or 0 :]
        if self.archive.drop_after is not None:
            callback(payload[: self.archive.drop_after])
            self.archive.drop_after = None
            raise ConnectionError("interrupted transfer")
        callback(payload)


@pytest.fixture
def archive(monkeypatch):
    archive = FakeFTPArchive()
    monkeypatch.setattr(srh.ftplib, "FTP", archive.open)
    monkeypatch.setattr(srh.time, "sleep", lambda duration: None)
    return archive


def test_plan_keeps_valid_rows_in_inclusive_window(archive, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    end_name = "srh_0306_20000101T010100.FITS"
    archive.directories[DAY_DIR] = [
        listing(end_name),
        listing("srh_0306_20000101T005959.fit"),
        listing("srh_0306_20000101T010101.fit"),
        listing("srh_0612_20000101T010010.fit"),
        listing("srh_0306_20000102T010020.fit"),
        listing("srh_0306_20000101T010061.fit"),
        listing("srh_0306_20000101T010010.fit", 0),
        listing("srh_0306_20000101T010015.fit", "bad-size"),
        listing("srh_0306_20000101T010025.fit", mode="drwxr-xr-x"),
        listing("../" + FILENAME),
        listing(FILENAME),
        listing(FILENAME),
        "total 24",
    ]
    plan = srh.plan_srh_download("2000-01-01T02:00:00+01:00", END, bands=("0306",))
    assert plan.start_utc == "2000-01-01T01:00:00.000000000Z"
    assert [entry.name for entry in plan.files] == [FILENAME, end_name]
    assert [entry.size_bytes for entry in plan.files] == [14400, 14400]
    assert all(not entry.estimated_end_overlap for entry in plan.files)
    assert plan.missing_directories == ()
    assert archive.transfers == []
    assert archive.connections[0].closed
    assert list(tmp_path.iterdir()) == []


def test_across_midnight_reports_a_missing_day_and_one_estimated_candidate(archive):
    day_two = "/SRH/SRH0306/2000/01/02"
    early = "srh_0306_20000101T235959.fit"
    midnight = "srh_0306_20000102T000000.fit"
    after = "srh_0306_20000102T000002.fit"
    archive.directories[DAY_DIR] = [listing(early)]
    archive.directories[day_two] = [
        listing("srh_0306_20000102T000003.fit"),
        listing(after),
        listing(midnight),
    ]
    plan = srh.plan_srh_download(
        "2000-01-01T23:59:59Z",
        "2000-01-02T00:00:00Z",
        bands=("0306", "0612"),
        end_overlap_seconds=3,
    )
    assert [entry.name for entry in plan.files] == [early, midnight, after]
    assert [entry.estimated_end_overlap for entry in plan.files] == [False, False, True]
    assert plan.missing_directories == (
        "/SRH/SRH0612/2000/01/01",
        "/SRH/SRH0612/2000/01/02",
    )


def test_next_day_is_listed_only_if_end_overlap_can_reach_it(archive):
    candidate = "srh_0306_20000102T000000.fit"
    day_two = "/SRH/SRH0306/2000/01/02"
    archive.directories[day_two] = [listing(candidate)]
    args = ("2000-01-01T23:59:55Z", "2000-01-01T23:59:59Z")
    absent = srh.plan_srh_download(*args, bands=("0306",))
    assert absent.files == ()
    assert archive.requested_days == [DAY_DIR]
    included = srh.plan_srh_download(*args, bands=("0306",), end_overlap_seconds=1)
    assert [entry.name for entry in included.files] == [candidate]
    assert included.files[0].estimated_end_overlap


@pytest.mark.parametrize(
    "options",
    [
        {"bands": ()},
        {"bands": ("0306", "0306")},
        {"bands": ("0000",)},
        {"end_overlap_seconds": -0.1},
        {"end_overlap_seconds": float("nan")},
    ],
)
def test_invalid_options_fail_before_connection(archive, options):
    with pytest.raises(ValueError):
        srh.plan_srh_download(START, END, **options)
    assert archive.connections == []


def test_reverse_or_equal_times_fail_before_connection(archive):
    for end in [START, "2000-01-01T00:59:59Z"]:
        with pytest.raises(ValueError, match="end must follow"):
            srh.plan_srh_download(START, end)
    assert archive.connections == []


def test_conflicting_repeated_listing_is_rejected(archive):
    archive.directories[DAY_DIR].append(listing(FILENAME, 28800))
    with pytest.raises(ValueError, match="Conflicting SRH LIST entries"):
        srh.plan_srh_download(START, END, bands=("0306",))


def test_dns_retries_are_bounded_and_do_not_switch_hosts(archive):
    archive.dns_error = True
    with pytest.raises(socket.gaierror):
        srh.plan_srh_download(START, END, bands=("0306",))
    assert len(archive.connections) == 3
    assert archive.hosts == [srh.ARCHIVE_HOST] * 3
    assert all(client.closed for client in archive.connections)


def make_plan(archive, payload, **options):
    remote = f"{DAY_DIR}/{FILENAME}"
    archive.directories[DAY_DIR] = [listing(FILENAME, len(payload))]
    archive.payloads[remote] = payload
    return srh.plan_srh_download(START, END, bands=("0306",), **options)


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "::1", "169.254.1.2", "224.0.0.1", "192.0.2.1", "ftp.example.org"],
)
def test_private_nonunicast_or_nonnumeric_endpoint_rejected(archive, address):
    with pytest.raises(ValueError, match="global unicast IP literal"):
        srh.plan_srh_download(START, END, archive_address=address)
    assert archive.connections == []


def test_explicit_address_is_retained_and_reported_for_transfer(archive, tmp_path):
    # The mock observes the address without opening a real connection.
    address = "2606:4700:4700::1111"
    plan = make_plan(archive, raw_fits(), archive_address=address)
    assert plan.archive_address == address
    assert archive.hosts == [address]
    with pytest.raises(ValueError, match="address differs from the plan"):
        srh.download_srh(plan, tmp_path, archive_address="1.1.1.1")
    assert archive.hosts == [address]
    (result,) = srh.download_srh(plan, tmp_path)
    assert archive.hosts == [address, address]
    assert result.url == f"ftp://[{address}]{plan.files[0].remote_path}"


def test_download_checks_raw_fits_and_skips_valid_existing(archive, tmp_path):
    payload = raw_fits()
    plan = make_plan(archive, payload)
    (result,) = srh.download_srh(plan, tmp_path)
    assert result.status == "downloaded"
    assert result.path == tmp_path / "SRH0306" / FILENAME
    assert result.path.read_bytes() == payload
    assert not result.path.with_suffix(".fit.part").exists()
    assert result.url.endswith(plan.files[0].remote_path)
    (again,) = srh.download_srh(plan, tmp_path)
    assert again.status == "skipped"
    assert len(archive.transfers) == 1


@pytest.mark.parametrize("reject_rest", [False, True])
def test_interrupted_download_reconnects_and_resumes(archive, tmp_path, reject_rest):
    payload = raw_fits(checksum=False)
    plan = make_plan(archive, payload)
    archive.drop_after = 500
    archive.reject_rest = reject_rest
    (result,) = srh.download_srh(plan, tmp_path)
    assert result.path.read_bytes() == payload
    assert [offset for _, offset in archive.transfers] == (
        [None, 500, None] if reject_rest else [None, 500]
    )
    assert len(archive.connections) == 3
    assert all(client.closed for client in archive.connections)


def test_short_transfer_never_publishes_a_final_file(archive, tmp_path):
    payload = raw_fits()
    plan = make_plan(archive, payload)
    archive.payloads[plan.files[0].remote_path] = payload[:-12]
    with pytest.raises(EOFError, match="Incomplete SRH FITS transfer"):
        srh.download_srh(plan, tmp_path)
    target = tmp_path / "SRH0306" / FILENAME
    assert not target.exists()
    assert target.with_suffix(".fit.part").stat().st_size == len(payload) - 12
    assert len(archive.transfers) == 3


@pytest.mark.parametrize("kind", ["date", "instrument", "length", "checksum"])
def test_invalid_raw_file_is_not_published(archive, tmp_path, kind):
    payload = raw_fits()
    if kind == "date":
        payload = raw_fits(day="2000-01-02")
    elif kind == "instrument":
        payload = raw_fits(instrument="SRH0612")
    elif kind == "length":
        payload = payload[:-10]
    else:
        with fits.open(BytesIO(payload)) as hdus:
            offset = hdus.fileinfo(1)["datLoc"]
        payload = (
            payload[:offset] + bytes([payload[offset] ^ 1]) + payload[offset + 1 :]
        )
    plan = make_plan(archive, payload)
    with pytest.raises(ValueError, match="Invalid SRH FITS"):
        srh.download_srh(plan, tmp_path)
    assert not (tmp_path / "SRH0306" / FILENAME).exists()


def test_invalid_existing_file_is_preserved_without_transferring(archive, tmp_path):
    plan = make_plan(archive, raw_fits())
    directory = tmp_path / "SRH0306"
    directory.mkdir()
    target = directory / FILENAME
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="size differs"):
        srh.download_srh(plan, tmp_path)
    assert target.read_bytes() == b"existing"
    assert archive.transfers == []


def test_valid_complete_partial_needs_no_transfer(archive, tmp_path):
    payload = raw_fits()
    plan = make_plan(archive, payload)
    directory = tmp_path / "SRH0306"
    directory.mkdir()
    partial = directory / (FILENAME + ".part")
    partial.write_bytes(payload)
    (result,) = srh.download_srh(plan, tmp_path)
    assert result.path.read_bytes() == payload
    assert not partial.exists()
    assert archive.transfers == []


@pytest.mark.parametrize("prefix", [b"bad", b"not a FITS header"])
def test_invalid_partial_prefix_restarts_from_zero(archive, tmp_path, prefix):
    payload = raw_fits()
    plan = make_plan(archive, payload)
    directory = tmp_path / "SRH0306"
    directory.mkdir()
    partial = directory / (FILENAME + ".part")
    partial.write_bytes(prefix)
    (result,) = srh.download_srh(plan, tmp_path)
    assert result.path.read_bytes() == payload
    assert archive.transfers == [(plan.files[0].remote_path, None)]


def test_publish_race_leaves_the_other_writers_file_and_the_partial(
    archive, tmp_path, monkeypatch
):
    payload = raw_fits()
    plan = make_plan(archive, payload)
    link = srh.os.link

    def add_competing_file(partial, target):
        target.write_bytes(b"external writer")
        return link(partial, target)

    monkeypatch.setattr(srh.os, "link", add_competing_file)
    with pytest.raises(FileExistsError):
        srh.download_srh(plan, tmp_path)
    target = tmp_path / "SRH0306" / FILENAME
    assert target.read_bytes() == b"external writer"
    assert target.with_suffix(".fit.part").read_bytes() == payload


def test_directory_lock_refuses_a_second_download_and_preserves_files(
    archive, tmp_path
):
    plan = make_plan(archive, raw_fits())
    directory = tmp_path / "SRH0306"
    directory.mkdir()
    with srh._download_lock(directory):
        with pytest.raises(RuntimeError, match="Cannot lock SRH download directory"):
            srh.download_srh(plan, tmp_path)
    assert archive.transfers == []
    assert not (directory / FILENAME).exists()


def test_manually_altered_plan_fails_before_creating_paths(archive, tmp_path):
    plan = make_plan(archive, raw_fits())
    malicious = replace(plan.files[0], remote_path="/other/directory/file.fit")
    with pytest.raises(ValueError, match="Invalid SRH archive entry"):
        srh.download_srh(replace(plan, files=(malicious,)), tmp_path / "out")
    assert archive.transfers == []
    assert not (tmp_path / "out").exists()


def test_empty_plan_noop_has_no_output_or_transfer(archive, tmp_path):
    archive.directories.clear()
    plan = srh.plan_srh_download(START, END, bands=("0306",))
    assert plan.missing_directories == (DAY_DIR,)
    assert srh.download_srh(plan, tmp_path / "out") == ()
    assert archive.transfers == []
    assert not (tmp_path / "out").exists()
