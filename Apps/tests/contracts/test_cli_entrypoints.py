"""Contracts for the canonical Miniforge application CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from solar_apps.cli import router
from solar_apps.frontends.image_composer import cli as image_composer_cli
from solar_apps.cli.admin import initialize_runtime
from solar_apps.cli.admin import _runtime_shims
from solar_apps.platform.environment import inspect_miniforge_runtime
from solar_apps.platform.environment import UnsupportedPythonEnvironment
from solar_apps.platform.layout import RuntimeLayout

APPS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = APPS_ROOT.parent
LAUNCHER = APPS_ROOT / "run.ps1"
SHELL_LAUNCHER = APPS_ROOT / "run.sh"


def test_canonical_cli_help_is_import_safe() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "solar_apps.cli", "--help"],
        cwd=APPS_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "frontend" in completed.stdout
    assert "workflow" in completed.stdout
    assert "admin" in completed.stdout
    expected_launcher = "Apps/run.ps1" if os.name == "nt" else "Apps/run.sh"
    assert completed.stdout.startswith(f"usage: {expected_launcher}")
    assert "python -m solar_apps" not in completed.stdout


def test_direct_cli_rejects_an_unsupported_python(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        router,
        "inspect_miniforge_runtime",
        lambda: (_ for _ in ()).throw(UnsupportedPythonEnvironment("not Miniforge")),
    )
    assert router.main(["--help"]) == 2
    assert "not Miniforge" in capsys.readouterr().err


def test_frontend_catalog_has_all_launchable_apps() -> None:
    from solar_apps.frontends.catalog import FRONTENDS

    assert router.FRONTEND_TARGETS == {item.id: item.entry_module for item in FRONTENDS}
    assert set(router.FRONTEND_TARGETS) == {
        "aia-radio-composite",
        "app-v1",
        "app-v1-preview",
        "bad-frame-review",
        "dart-spectrogram",
        "image-composer",
        "image-viewer",
        "jet-lab",
        "roi-lightcurve",
        "radio-composite",
        "source-map",
        "source-trajectory",
        "workbench",
    }


def test_image_composer_compatibility_cli_redirects_to_app_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[str] = []
    monkeypatch.setattr(
        "solar_apps.frontends.app_v1.cli.main",
        lambda arguments: forwarded.extend(arguments) or 0,
    )

    assert (
        image_composer_cli.main(
            [
                "--project",
                "/allowed/example.fic.json",
                "--allowed-roots",
                "/allowed",
            ]
        )
        == 0
    )
    assert forwarded == [
        "--module",
        "image-composer",
        "--composer-project",
        "/allowed/example.fic.json",
        "--allowed-roots",
        "/allowed",
    ]


@pytest.mark.parametrize(
    ("legacy", "target", "forwarded"),
    [
        (
            ["webapp", "--port", "9000"],
            router.FRONTEND_TARGETS["workbench"],
            ["--port", "9000"],
        ),
        (
            ["image_viewer", "--help"],
            router.FRONTEND_TARGETS["image-viewer"],
            ["--help"],
        ),
        (
            ["radio", "source-map-app", "--help"],
            router.FRONTEND_TARGETS["source-map"],
            ["--help"],
        ),
        (
            ["radio", "dart-spectrogram", "--help"],
            router.FRONTEND_TARGETS["dart-spectrogram"],
            ["--help"],
        ),
        (
            ["radio", "roi-lightcurve", "--help"],
            router.FRONTEND_TARGETS["roi-lightcurve"],
            ["--help"],
        ),
        (
            ["radio", "source-trajectory-app", "--help"],
            router.FRONTEND_TARGETS["source-trajectory"],
            ["--help"],
        ),
        (["bad_frame_ml", "models"], router.TOOL_TARGETS["bad-frame-ml"], ["models"]),
    ],
)
def test_legacy_aliases_resolve_to_canonical_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    legacy: list[str],
    target: str,
    forwarded: list[str],
) -> None:
    config = tmp_path / "runtime/configs/paths.local.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("apps:\n  allowed_roots: []\n", encoding="utf-8")
    monkeypatch.setenv("SOLAR_APPS_LOCAL_ROOT", str(config.parents[1]))
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        router,
        "forward_main",
        lambda module, arguments, **_kwargs: calls.append((module, list(arguments)))
        or 0,
    )
    assert router.main(legacy) == 0
    assert calls == [(target, forwarded)]


def test_admin_init_creates_only_private_runtime_contract(tmp_path: Path) -> None:
    repo = tmp_path / "workspace"
    template = repo / "Apps" / "configs" / "examples" / "paths.example.yaml"
    template.parent.mkdir(parents=True)
    template.write_text("apps:\n  allowed_roots: []\n", encoding="utf-8")
    (repo / "Python").mkdir()
    local = tmp_path / "private-runtime"
    layout = RuntimeLayout.discover(
        repo,
        environ={"SOLAR_APPS_LOCAL_ROOT": str(local)},
    )

    created = initialize_runtime(layout=layout)

    assert layout.config_path in created
    assert (local / "run.ps1") in created
    assert (local / "run.sh") in created
    assert layout.config_path.read_text(encoding="utf-8") == (
        APPS_ROOT / "src/solar_apps/configs/examples/paths.example.yaml"
    ).read_text(encoding="utf-8")
    for directory in (
        layout.state_dir,
        layout.workspaces_dir,
        layout.outputs_dir,
        layout.logs_dir,
        layout.tmp_dir,
    ):
        assert directory.is_dir()
    assert "Apps\\run.ps1" in (local / "run.ps1").read_text(encoding="utf-8")
    assert "Apps/run.sh" in (local / "run.sh").read_text(encoding="utf-8")
    assert os.access(local / "run.sh", os.X_OK)


def test_launcher_has_no_arbitrary_python_or_path_fallback() -> None:
    text = LAUNCHER.read_text(encoding="utf-8-sig")
    assert "PythonExecutable" not in text
    assert "solarphysics_backup" not in text
    assert ".venv" not in text
    assert "$sourceRoots" not in text
    assert "solarphysics_env_latest" in text
    assert "solarphysics_env" in text
    shell_text = SHELL_LAUNCHER.read_text(encoding="utf-8")
    assert "solarphysics_env_latest" in shell_text
    assert "solarphysics_backup" not in shell_text
    assert ".venv" not in shell_text
    probe = (
        APPS_ROOT / "src" / "solar_apps" / "platform" / "environment_probe.py"
    ).read_text(encoding="utf-8")
    assert "solarphysics-apps" in probe
    assert "solar-physics-toolkit" in probe
    assert "solar_apps.launcher" in text
    assert "solar_apps.launcher" in shell_text


@pytest.mark.parametrize("external", [False, True], ids=["local", "external"])
def test_runtime_shim_executes_after_workspace_move(
    tmp_path: Path, external: bool
) -> None:
    bundle = tmp_path / "original bundle"
    repo = bundle / "source 'code"
    local = bundle / "private 'runtime" if external else repo / "Local"
    template = repo / "Apps/configs/examples/paths.example.yaml"
    template.parent.mkdir(parents=True)
    template.write_text("apps:\n  allowed_roots: []\n", encoding="utf-8")
    (repo / "Python").mkdir()
    if os.name == "nt":
        launcher = repo / "Apps/run.ps1"
        launcher.write_text(
            "Write-Output $env:SOLAR_APPS_LOCAL_ROOT\n"
            "$args | ForEach-Object { Write-Output $_ }\n",
            encoding="utf-8",
        )
    else:
        launcher = repo / "Apps/run.sh"
        launcher.write_text(
            '#!/bin/sh\nprintf \'%s\\n\' "$SOLAR_APPS_LOCAL_ROOT" "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)
    layout = RuntimeLayout.discover(repo, environ={"SOLAR_APPS_LOCAL_ROOT": str(local)})
    initialize_runtime(layout=layout)
    created_again = initialize_runtime(layout=layout)
    assert local / "run.sh" not in created_again
    assert local / "run.ps1" not in created_again
    moved = tmp_path / "moved bundle"
    bundle.rename(moved)
    moved_local = moved / local.relative_to(bundle)
    arguments = ["two words", "literal $(token)", "quote's"]
    if os.name == "nt":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(moved_local / "run.ps1"),
            *arguments,
        ]
    else:
        command = [str(moved_local / "run.sh"), *arguments]
    completed = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr
    output = completed.stdout.splitlines()
    assert Path(output[0]).resolve() == moved_local.resolve()
    assert output[1:] == arguments


def test_runtime_shims_support_separate_windows_volumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RuntimeLayout.discover(tmp_path / "source", environ={})

    def separate_volumes(*_args: object) -> str:
        raise ValueError("path is on a different volume")

    monkeypatch.setattr("solar_apps.cli.admin.os.path.relpath", separate_volumes)
    powershell, shell = _runtime_shims(layout)
    assert "Join-Path $PSScriptRoot" not in powershell
    assert "__REPOSITORY_TARGET__" not in powershell + shell
    assert str(layout.repo_root).replace("'", "''") in powershell


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher is Windows-only")
def test_launcher_rejects_historical_backup_before_starting_python() -> None:
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCHER),
            "-EnvironmentName",
            "solarphysics_backup",
            "--help",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "Unsupported environment" in completed.stderr


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher is Windows-only")
@pytest.mark.parametrize(
    "working_directory",
    [REPO_ROOT, REPO_ROOT / "Python"],
    ids=["repository-root", "python-directory"],
)
def test_launcher_runs_from_the_current_supported_miniforge(
    working_directory: Path,
) -> None:
    runtime = inspect_miniforge_runtime(sys.executable)
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCHER),
            "-MiniforgeRoot",
            str(runtime.miniforge_root),
            "frontend",
            "--help",
        ],
        cwd=working_directory,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "workbench" in completed.stdout
