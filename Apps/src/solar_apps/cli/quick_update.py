"""Fast daily-save, verify, push, and PR commands.

These commands stay within the repository workflow documented in
``WORKFLOW_README.md``: selective staging, reviewed commits, feature branches,
and Pull Requests against ``main``. They never run ``git add .``, never
force-push, and refuse to commit when the staged set looks like it carries
private data, generated artifacts, or unrelated changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from solar_apps.platform.environment import inspect_miniforge_runtime, launcher_command
from solar_apps.platform.layout import require_development_root


def _repo_root() -> Path:
    return require_development_root()


def _python() -> str:
    return str(inspect_miniforge_runtime().executable)


def _run_checked(command: list[str], *, cwd: Path) -> int:
    print("$ " + " ".join(command))
    return subprocess.run(command, cwd=cwd, check=False).returncode


def _python_checks(repo_root: Path) -> int:
    python = _python()
    targets = (
        ["src/solar_toolkit", "tests"]
        if (repo_root / "src/solar_toolkit").is_dir()
        else ["Python/solar_toolkit", "Python/tests"]
    )
    checks = [
        [python, "-m", "pip", "check"],
        [python, "-m", "compileall", "-q", *targets],
        [python, "-m", "ruff", "check", *targets],
    ]
    for command in checks:
        if _run_checked(command, cwd=repo_root) != 0:
            return 1
    return 0


def _git(
    repo_root: Path, *args: str, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=False,
        capture_output=capture,
        text=True,
    )
    return completed


def _staged_has_private_content(repo_root: Path) -> list[str]:
    checker = repo_root / "tools" / "public_source_policy.py"
    completed = subprocess.run(
        [sys.executable, str(checker), "--repo", str(repo_root), "--staged"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 0:
        return []
    if completed.returncode != 1:
        return ["public-source inspection failed; staged content was not approved"]
    return completed.stdout.splitlines() or ["public-source inspection failed"]


def _require_clean_review(repo_root: Path) -> int:
    print("$ git status --short")
    completed = _git(repo_root, "status", "--short", capture=True)
    if completed.returncode != 0:
        return 1
    print(completed.stdout if completed.stdout.strip() else "(clean)")
    return 0


def _quick_check(repo_root: Path) -> int:
    return _python_checks(repo_root)


def _require_feature_branch(repo_root: Path) -> int:
    result = _git(repo_root, "symbolic-ref", "--quiet", "--short", "HEAD", capture=True)
    branch = result.stdout.strip() if result.returncode == 0 else ""
    if not branch or branch == "main":
        print(
            "quick: error: use a feature branch; main and detached HEAD are not writable",
            file=sys.stderr,
        )
        return 1
    return 0


def _save_preflight(repo_root: Path) -> int:
    if _require_feature_branch(repo_root):
        return 1
    staged = _git(repo_root, "diff", "--cached", "--name-only", "-z", capture=True)
    if staged.returncode or staged.stdout:
        print(
            "quick: error: the index must be empty; existing staging is unchanged",
            file=sys.stderr,
        )
        return 1
    return 0


def _unstage_selected(repo_root: Path, paths: list[str]) -> None:
    """Undo only this command's staging; the entry index was verified empty."""
    try:
        result = _git(repo_root, "restore", "--staged", "--", *paths)
        failed = result.returncode != 0
    except OSError:
        failed = True
    if failed:
        print(
            "quick-save: error: could not unstage selected paths; inspect the index before retrying",
            file=sys.stderr,
        )


def _quick_save(repo_root: Path, *, message: str, paths: list[str]) -> int:
    if not message.strip():
        print("quick-save: error: -m/--message is required", file=sys.stderr)
        return 2
    if not paths:
        print(
            "quick-save: error: no paths given; stage explicit paths after --",
            file=sys.stderr,
        )
        return 2
    if _save_preflight(repo_root):
        return 1
    committed = False
    try:
        if _git(repo_root, "add", "--", *paths).returncode != 0:
            return 1
        offenders = _staged_has_private_content(repo_root)
        if offenders:
            print(
                "quick-save: error: staged paths look private or generated:",
                file=sys.stderr,
            )
            for offender in offenders:
                print(f"  - {offender}", file=sys.stderr)
            return 1
        print("$ git diff --cached --stat")
        stat = _git(repo_root, "diff", "--cached", "--stat", capture=True)
        if stat.returncode:
            return 1
        print(stat.stdout if stat.stdout.strip() else "(nothing staged)")
        if _git(repo_root, "commit", "-m", message).returncode != 0:
            return 1
        committed = True
        print("committed.")
        return 0
    finally:
        if not committed:
            _unstage_selected(repo_root, paths)


def _quick_push(repo_root: Path) -> int:
    if _save_preflight(repo_root):
        return 1
    branch = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD", capture=True)
    branch_name = (branch.stdout or "").strip()
    if not branch_name:
        return 1
    if branch_name == "main":
        print(
            "quick-push: error: on main; create a feature branch first "
            "(see WORKFLOW_README.md section 2)",
            file=sys.stderr,
        )
        return 1
    if _git(repo_root, "push", "-u", "origin", branch_name).returncode != 0:
        return 1
    print("pushed. checking for an existing Pull Request against main...")
    import shutil

    gh = shutil.which("gh")
    if not gh:
        print("warning: gh CLI not found; open a PR on GitHub manually")
        return 0
    existing = subprocess.run(
        [
            gh,
            "pr",
            "list",
            "--head",
            branch_name,
            "--base",
            "main",
            "--state",
            "open",
            "--json",
            "url",
            "--limit",
            "1",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if existing.returncode:
        print(
            "quick-push: error: could not check existing Pull Requests; no new PR was created",
            file=sys.stderr,
        )
        return 1
    try:
        pulls = json.loads(existing.stdout)
        if not isinstance(pulls, list):
            raise ValueError("Expected a pull-request list")
        if pulls:
            print(f"Pull Request: {pulls[0]['url']}")
            return 0
    except (ValueError, KeyError, TypeError):
        print(
            "quick-push: error: invalid Pull Request response; no new PR was created",
            file=sys.stderr,
        )
        return 1
    return _run_checked(
        [gh, "pr", "create", "--base", "main", "--fill"],
        cwd=repo_root,
    )


def _quick_update(repo_root: Path, *, message: str, paths: list[str]) -> int:
    if _save_preflight(repo_root):
        return 1
    if _quick_check(repo_root) != 0:
        print("quick-update: checks failed; nothing committed", file=sys.stderr)
        return 1
    if _quick_save(repo_root, message=message, paths=paths) != 0:
        return 1
    return _quick_push(repo_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=launcher_command("tools quick"),
        description="Fast verify, commit, push, and PR commands.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check", help="Run pip check, compileall, and ruff for public Python."
    )
    check.set_defaults(handler=lambda args, repo: _quick_check(repo))

    save = subparsers.add_parser(
        "save", help="Stage explicit paths, review, and commit."
    )
    save.add_argument("-m", "--message", required=True)
    save.add_argument("paths", nargs="+")
    save.set_defaults(
        handler=lambda args, repo: _quick_save(
            repo, message=args.message, paths=args.paths
        )
    )

    push = subparsers.add_parser(
        "push", help="Push the feature branch and open a PR against main."
    )
    push.set_defaults(handler=lambda args, repo: _quick_push(repo))

    update = subparsers.add_parser("update", help="check + save + push in one pass.")
    update.add_argument("-m", "--message", required=True)
    update.add_argument("paths", nargs="+")
    update.set_defaults(
        handler=lambda args, repo: _quick_update(
            repo, message=args.message, paths=args.paths
        )
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        repo_root = _repo_root()
        return args.handler(args, repo_root)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"quick: error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
