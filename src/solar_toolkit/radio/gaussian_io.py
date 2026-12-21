"""Serialize radio fit diagnostics to CSV under an exclusive writer lock."""

from __future__ import annotations

import csv
import datetime
import os
import time

from .io import GAUSSIAN_DIAGNOSTIC_FIELDS, MULTI_GAUSSIAN_DIAGNOSTIC_FIELDS
from .io import plot_output_subdir as _plot_output_subdir

__all__ = [
    "_acquire_csv_lock",
    "_release_csv_lock",
    "save_gaussian_diagnostics_row",
    "save_multi_gaussian_diagnostics_row",
]


def _acquire_csv_lock(lock_path, timeout_seconds=60.0, stale_seconds=300.0):
    deadline = time.time() + float(timeout_seconds)
    fd = None
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
            return fd
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock_path) > float(stale_seconds):
                    os.remove(lock_path)
                    continue
            except OSError:
                pass
            if time.time() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for diagnostics lock: {lock_path}"
                ) from None
            time.sleep(0.05)


def _release_csv_lock(lock_path, fd):
    try:
        if fd is not None:
            os.close(fd)
    finally:
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            pass


def save_gaussian_diagnostics_row(row, output_dir, cfg):
    diagnostics_dir = os.path.join(output_dir, _plot_output_subdir(cfg))
    os.makedirs(diagnostics_dir, exist_ok=True)
    csv_path = os.path.join(
        diagnostics_dir,
        cfg.get("gaussian_diagnostics_csv", "radio_gaussian_fit_diagnostics.csv"),
    )
    fieldnames = GAUSSIAN_DIAGNOSTIC_FIELDS
    lock_path = f"{csv_path}.lock"
    lock_fd = _acquire_csv_lock(lock_path)
    try:
        if os.path.exists(csv_path):
            try:
                with open(csv_path, newline="", encoding="utf-8") as handle:
                    existing_header = next(csv.reader(handle), [])
            except OSError:
                existing_header = []
            if existing_header and existing_header != fieldnames:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                root, ext = os.path.splitext(csv_path)
                csv_path = f"{root}_{timestamp}{ext}"
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    finally:
        _release_csv_lock(lock_path, lock_fd)


def save_multi_gaussian_diagnostics_row(row, output_dir, cfg):
    diagnostics_dir = os.path.join(output_dir, _plot_output_subdir(cfg))
    os.makedirs(diagnostics_dir, exist_ok=True)
    csv_path = os.path.join(
        diagnostics_dir,
        cfg.get(
            "multi_gaussian_diagnostics_csv",
            "radio_multi_gaussian_fit_diagnostics.csv",
        ),
    )
    fieldnames = MULTI_GAUSSIAN_DIAGNOSTIC_FIELDS
    lock_path = f"{csv_path}.lock"
    lock_fd = _acquire_csv_lock(lock_path)
    try:
        if os.path.exists(csv_path):
            try:
                with open(csv_path, newline="", encoding="utf-8") as handle:
                    existing_header = next(csv.reader(handle), [])
            except OSError:
                existing_header = []
            if existing_header and existing_header != fieldnames:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                root, ext = os.path.splitext(csv_path)
                csv_path = f"{root}_{timestamp}{ext}"
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, extrasaction="ignore"
            )
            if write_header:
                writer.writeheader()
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    finally:
        _release_csv_lock(lock_path, lock_fd)
