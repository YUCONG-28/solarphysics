"""Portable repository and private-runtime path discovery."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

LOCAL_ROOT_ENV = "SOLAR_APPS_LOCAL_ROOT"
REPO_ROOT_ENV = "SOLAR_APPS_REPO_ROOT"


def toolkit_source_root(repository: Path) -> Path:
    """Locate the toolkit source in a current or pre-migration checkout."""
    if (repository / "src" / "solar_toolkit").is_dir():
        return repository / "src"
    return repository / "Python"


def _repository_for(path: Path) -> Path | None:
    """Find a checkout containing a resolved path, independent of the cwd."""
    for candidate in (path, *path.parents):
        if (candidate / "Apps").is_dir() and (
            toolkit_source_root(candidate) / "solar_toolkit"
        ).is_dir():
            return candidate
    return None


def source_checkout() -> Path | None:
    """Identify the checkout of the imported Apps package, if any."""
    module = Path(__file__).resolve()
    root = _repository_for(module)
    if root and any(
        module.is_relative_to(root / package)
        for package in ("Apps/src/solar_apps", "Apps/solar_apps")
    ):
        return root
    return None


def require_development_root() -> Path:
    """Only operate on Git state belonging to the imported source tree."""
    root = source_checkout()
    if root is None or not (root / ".git").exists():
        raise RuntimeError("This tool requires a solarphysics development worktree.")
    if RuntimeLayout.discover().repo_root != root:
        raise RuntimeError(
            "The configured repository differs from the imported worktree."
        )
    return root


def _user_runtime(env: Mapping[str, str]) -> Path:
    """Use a private, per-user data path without creating it during discovery."""
    if sys.platform == "win32":
        base = Path(env.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(env.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        if not base.is_absolute():
            base = Path.home() / ".local/share"
    return base / "solarphysics/Local"


def validate_private_output_path(
    path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None,
) -> Path:
    """Resolve a runtime destination inside Local/ or outside the repository."""

    resolved = Path(path).expanduser().resolve(strict=False)
    if any(
        part.casefold() in {"site-packages", "dist-packages"} for part in resolved.parts
    ):
        raise ValueError("Runtime outputs cannot be inside installed packages.")
    repository = (
        Path(repo_root).expanduser().resolve(strict=False) if repo_root else None
    )
    if repository is None or not resolved.is_relative_to(repository):
        repository = _repository_for(resolved)
    if repository is None:
        return resolved
    # Keep the allowed in-repository root lexical: resolving a Local symlink
    # into Apps/ must not make that public directory an allowed runtime root.
    local = repository / "Local"
    if resolved.is_relative_to(repository) and not resolved.is_relative_to(local):
        raise ValueError(
            "Runtime outputs must be inside Local/ or outside the repository: "
            f"{resolved}"
        )
    return resolved


@dataclass(frozen=True, slots=True)
class RuntimeLayout:
    """Private runtime and working directories for a checkout or installation.

    In a wheel installation, the working directories refer to the private
    runtime. They never point at an invented checkout under site-packages.
    """

    repo_root: Path
    apps_root: Path
    python_root: Path
    local_root: Path
    config_dir: Path
    state_dir: Path
    workspaces_dir: Path
    outputs_dir: Path
    observations_dir: Path
    logs_dir: Path
    tmp_dir: Path
    installed: bool = False

    @classmethod
    def discover(
        cls,
        repo_root: str | os.PathLike[str] | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> "RuntimeLayout":
        """Resolve the workspace and optional ``SOLAR_APPS_LOCAL_ROOT`` override."""

        env = os.environ if environ is None else environ
        checkout = source_checkout()
        repository_value = repo_root or env.get(REPO_ROOT_ENV)
        repository = (
            Path(repository_value).expanduser().resolve(strict=False)
            if repository_value is not None
            else checkout
        )
        local_value = env.get(LOCAL_ROOT_ENV)
        local = validate_private_output_path(
            local_value or (repository / "Local" if repository else _user_runtime(env)),
            repo_root=repository,
        )
        return cls(
            repo_root=repository or local,
            apps_root=repository / "Apps" if repository else local,
            python_root=toolkit_source_root(repository) if repository else local,
            local_root=local,
            config_dir=local / "configs",
            state_dir=local / "state",
            workspaces_dir=local / "workspaces",
            outputs_dir=local / "outputs",
            observations_dir=local / "observations",
            logs_dir=local / "logs",
            tmp_dir=local / "tmp",
            installed=checkout is None,
        ).validate()

    @property
    def source_root(self) -> Path | None:
        """Return the repository boundary, absent in standalone installations."""
        return None if self.installed else self.repo_root

    @property
    def apps_package(self) -> Path:
        """Resolve the package path when mapping legacy source references."""
        new = self.apps_root / "src/solar_apps"
        return new if new.is_dir() else self.apps_root / "solar_apps"

    @property
    def config_path(self) -> Path:
        """Default machine-local path configuration."""

        return self.config_dir / "paths.local.yaml"

    def _resolved_runtime_directories(self) -> tuple[Path, ...]:
        """Validate the entire layout before any directory can be created."""

        directories = tuple(
            validate_private_output_path(directory, repo_root=self.source_root)
            for directory in (
                self.local_root,
                self.config_dir,
                self.state_dir,
                self.workspaces_dir,
                self.outputs_dir,
                self.observations_dir,
                self.logs_dir,
                self.tmp_dir,
            )
        )
        if any(not path.is_relative_to(self.local_root) for path in directories):
            raise ValueError("Runtime subdirectories cannot escape the private root.")
        return directories

    def validate(self) -> "RuntimeLayout":
        """Check current resolved destinations without creating runtime files."""

        self._resolved_runtime_directories()
        return self

    def ensure(self) -> "RuntimeLayout":
        """Create the complete ignored runtime directory contract."""

        directories = self._resolved_runtime_directories()
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        return self


__all__ = [
    "LOCAL_ROOT_ENV",
    "REPO_ROOT_ENV",
    "RuntimeLayout",
    "require_development_root",
    "source_checkout",
    "toolkit_source_root",
    "validate_private_output_path",
]
