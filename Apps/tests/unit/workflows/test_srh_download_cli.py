import json
import socket
from dataclasses import dataclass

import pytest

from solar_apps.cli import router
from solar_apps.workflows.radio import srh_download
from solar_toolkit.net.downloads import DownloadResult

COMMAND = ["workflow", "radio", "srh-download"]
WINDOW = ["--start", "2000-01-01T23:59:00Z", "--end", "2000-01-02T00:01:00Z"]


@dataclass
class Plan:
    files: tuple = ("synthetic-observation",)
    missing_directories: tuple = ()


def test_srh_help_and_dry_run_never_initialize_output(monkeypatch, tmp_path, capsys):
    output = tmp_path / "never-created"

    def plan(start, end, *, bands, end_overlap_seconds, archive_address):
        assert [start, end] == [WINDOW[1], WINDOW[3]]
        assert bands == ("0306", "1224")
        assert end_overlap_seconds == 12
        assert archive_address == "1.1.1.1"
        return Plan(missing_directories=("mock-station-directory",))

    monkeypatch.setattr(srh_download, "plan_srh_download", plan)
    monkeypatch.setattr(
        srh_download,
        "download_srh",
        lambda *args: pytest.fail("dry run attempted a transfer"),
    )
    with pytest.raises(SystemExit) as error:
        router.main([*COMMAND, "--help"])
    assert error.value.code == 0
    assert "--end-overlap-seconds" in capsys.readouterr().out
    assert (
        router.main(
            [
                *COMMAND,
                *WINDOW,
                "--band",
                "0306",
                "--band",
                "1224",
                "--end-overlap-seconds",
                "12",
                "--archive-address",
                "1.1.1.1",
                "--dry-run",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert not output.exists()
    assert json.loads(capsys.readouterr().out)["missing_directories"] == [
        "mock-station-directory"
    ]


def test_srh_download_requires_private_destination_before_contact(monkeypatch, capsys):
    monkeypatch.setattr(
        srh_download,
        "plan_srh_download",
        lambda *args, **kwargs: pytest.fail("invalid output contacted archive"),
    )
    for bad_output in ([], ["--output-dir", "Apps/generated"]):
        with pytest.raises(SystemExit) as error:
            router.main([*COMMAND, *WINDOW, *bad_output])
        assert error.value.code == 2
        assert "output" in capsys.readouterr().err.lower()


def test_srh_download_reports_files_and_transfer_errors(monkeypatch, tmp_path, capsys):
    expected_plan = Plan()
    output = tmp_path / "destination"
    monkeypatch.setattr(
        srh_download, "plan_srh_download", lambda *_args, **_kwargs: expected_plan
    )

    def fetch(plan, directory):
        assert plan is expected_plan
        assert directory == output
        return (
            DownloadResult(
                "ftp://mock.invalid/example.fit", output / "example.fit", "downloaded"
            ),
        )

    monkeypatch.setattr(srh_download, "download_srh", fetch)
    command = [*COMMAND, *WINDOW, "--output-dir", str(output)]
    assert router.main(command) == 0
    assert json.loads(capsys.readouterr().out)["downloads"][0]["status"] == "downloaded"

    def interrupted(*args):
        raise TimeoutError("mock connection interrupted")

    monkeypatch.setattr(srh_download, "download_srh", interrupted)
    with pytest.raises(SystemExit) as error:
        router.main(command)
    assert error.value.code == 1
    assert "mock connection interrupted" in capsys.readouterr().err


def test_srh_dns_error_points_to_the_explicit_address_option(monkeypatch, capsys):
    def missing_dns(*args, **kwargs):
        raise socket.gaierror("mock archive hostname is unresolved")

    monkeypatch.setattr(srh_download, "plan_srh_download", missing_dns)
    with pytest.raises(SystemExit) as error:
        router.main([*COMMAND, *WINDOW, "--dry-run"])
    assert error.value.code == 1
    assert "--archive-address" in capsys.readouterr().err
