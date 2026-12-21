"""Exercise the wheel smoke check's scientific oracle with the public CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from solar_apps.cli import router
from solar_toolkit.radio.cso_extract import extract_native_polarization

SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "installed_apps_smoke.py"
spec = importlib.util.spec_from_file_location("installed_apps_smoke", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_synthetic_products_match_python_and_tampered_receipts_fail(tmp_path):
    def launch(*args):
        assert router.main(list(args)) == 0

    smoke._check_cso(launch, tmp_path)
    source = tmp_path / "synthetic.fits"
    bundle = tmp_path / "bundle"
    arrays, metadata = extract_native_polarization(
        [source], smoke._WINDOW, (100, 108), frequency_bin_mhz=4, chunk_columns=2
    )
    changed = dict(metadata, unit="unknown")
    with pytest.raises(AssertionError, match="metadata"):
        smoke._verify_bundle(bundle, arrays, changed)
    receipt = bundle / "native_polarization.json"
    report = json.loads(receipt.read_text(encoding="utf-8"))
    report["outputs"]["native_polarization.png"]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(AssertionError, match="hash"):
        smoke._verify_bundle(bundle, arrays, metadata)


def test_synthetic_fixture_never_overwrites_an_existing_input(tmp_path):
    path = tmp_path / "synthetic.fits"
    path.write_bytes(b"original")
    with pytest.raises(OSError):
        smoke._synthetic_observation(path)
    assert path.read_bytes() == b"original"
