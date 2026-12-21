"""Exercise installed Apps without a checkout or an implicit data grant."""

from __future__ import annotations

import os
import sys
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from solar_apps import launcher
from solar_apps.cli import admin, quick_update, release
from solar_apps.platform import layout
from solar_apps.platform.paths.allowed_roots import configured_allowed_roots


def _checkout(root: Path) -> Path:
    (root / "src/solar_toolkit").mkdir(parents=True)
    (root / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    package = root / "Apps/src/solar_apps"
    (package / "platform").mkdir(parents=True)
    return package / "platform/layout.py"


@pytest.fixture
def installed(tmp_path, monkeypatch):
    module = tmp_path / "site-packages/solar_apps/platform/layout.py"
    monkeypatch.setattr(layout, "__file__", str(module))
    monkeypatch.delenv(layout.REPO_ROOT_ENV, raising=False)
    private = tmp_path / "user data/Local"
    monkeypatch.setenv(layout.LOCAL_ROOT_ENV, str(private))
    return private


def test_installed_runtime_uses_only_packaged_template(installed, monkeypatch):
    monkeypatch.setattr(
        admin,
        "migrate_legacy_state",
        lambda **kwargs: pytest.fail("unexpected import of legacy machine settings"),
    )
    runtime = layout.RuntimeLayout.discover()
    assert runtime.installed and runtime.source_root is None
    assert runtime.repo_root == installed.resolve()
    assert not installed.exists()
    assert admin.initialize_runtime() == (runtime.config_path,)
    template = files("solar_apps").joinpath("configs", "examples", "paths.example.yaml")
    assert runtime.config_path.read_bytes() == template.read_bytes()
    assert yaml.safe_load(template.read_bytes())["apps"]["allowed_roots"] == []
    assert not (installed / "run.sh").exists()
    assert not (installed / "run.ps1").exists()
    approved = installed / "observations"
    settings = yaml.safe_dump({"apps": {"allowed_roots": [str(approved)]}})
    runtime.config_path.write_text(settings, encoding="utf-8")
    assert admin.initialize_runtime() == ()
    assert runtime.config_path.read_text(encoding="utf-8") == settings
    assert configured_allowed_roots(environ={}, config_path=runtime.config_path) == (
        approved.resolve(),
    )
    assert admin.initialize_runtime(force_config=True) == (runtime.config_path,)
    assert configured_allowed_roots(environ={}, config_path=runtime.config_path) == ()


def test_installed_defaults_do_not_depend_on_cwd(installed, tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    _checkout(checkout)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    runtime = layout.RuntimeLayout.discover(environ={})
    assert runtime.installed and runtime.source_root is None
    assert runtime.local_root.parts[-2:] == ("solarphysics", "Local")
    assert not runtime.local_root.is_relative_to(checkout)
    assert not (checkout / "Local").exists()


def test_console_preserves_private_paths_and_isolates_children(
    installed, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    env = dict(os.environ)
    env[layout.LOCAL_ROOT_ENV] = "local"
    env[layout.REPO_ROOT_ENV] = "unrelated source"
    env["SOLAR_APPS_CONFIG"] = "config.yaml"
    env["PYTHONPATH"] = "unrelated package"
    monkeypatch.setattr(os, "environ", env)
    assert launcher.console_main(["--help"]) == 0
    assert "usage: solar-apps" in capsys.readouterr().out
    assert Path(env[layout.LOCAL_ROOT_ENV]) == tmp_path.resolve() / "local"
    assert Path(env["SOLAR_APPS_CONFIG"]) == tmp_path.resolve() / "config.yaml"
    assert Path(env["SOLAR_APPS_PYTHON_EXECUTABLE"]) == Path(sys.executable).resolve()
    assert env["PYTHONSAFEPATH"] == "1"
    assert layout.REPO_ROOT_ENV not in env and "PYTHONPATH" not in env
    assert launcher.console_main(["unknown"]) == 2
    assert not (tmp_path / "local").exists()
    assert not (tmp_path / "config.yaml").exists()


@pytest.mark.parametrize("tool", [quick_update, release])
def test_installed_tools_refuse_even_an_explicit_checkout(
    installed, tmp_path, monkeypatch, capsys, tool
):
    checkout = tmp_path / "checkout"
    _checkout(checkout)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv(layout.REPO_ROOT_ENV, str(checkout))
    monkeypatch.setattr(
        tool, "_git", lambda *args, **kwargs: pytest.fail("unexpected Git invocation")
    )
    assert tool.main(["check"]) == 2
    assert "development worktree" in capsys.readouterr().err
    assert not installed.exists()


def test_source_worktree_requires_matching_imports(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(layout, "__file__", str(_checkout(checkout)))
    monkeypatch.delenv(layout.REPO_ROOT_ENV, raising=False)
    runtime = layout.RuntimeLayout.discover(environ={})
    assert runtime.source_root == checkout.resolve()
    assert runtime.apps_package == checkout.resolve() / "Apps/src/solar_apps"
    assert runtime.python_root == checkout.resolve() / "src"
    assert layout.require_development_root() == checkout.resolve()
    monkeypatch.setenv(layout.REPO_ROOT_ENV, str(tmp_path / "other checkout"))
    with pytest.raises(RuntimeError, match="differs"):
        layout.require_development_root()


def test_installed_output_excludes_public_and_package_paths(installed, tmp_path):
    checkout = tmp_path / "checkout"
    _checkout(checkout)
    for root in (checkout / "src", tmp_path / "site-packages/solar_apps"):
        with pytest.raises(ValueError):
            layout.RuntimeLayout.discover(environ={layout.LOCAL_ROOT_ENV: str(root)})
    assert (
        layout.validate_private_output_path(installed / "outputs", repo_root=None)
        == installed.resolve() / "outputs"
    )


def test_installed_init_refuses_redirected_config(installed, tmp_path):
    runtime = layout.RuntimeLayout.discover().ensure()
    outside = tmp_path / "sensitive.yaml"
    outside.write_text("keep", encoding="utf-8")
    try:
        runtime.config_path.symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(ValueError, match="regular private"):
        admin.initialize_runtime(force_config=True)
    assert outside.read_text(encoding="utf-8") == "keep"
