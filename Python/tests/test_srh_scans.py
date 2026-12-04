"""Synthetic coverage for native SRH scan pairing and single-frame orchestration."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from solar_toolkit.radio.srh import pair_srh_scans, read_srh_raw


def _write_raw(
    path, *, frequency_unit="Hz", packet_count="44", rc_packets=None, subarray="SRH0306"
):
    frequency = [2_800_000, 3_000_000]
    left = [[100.0, 101.0, 102.0], [100.0, 101.0, 102.0]]
    right = [[96.5, 100.11, 101.11], [100.11, 101.11, 102.11]]
    rc_packets = [[44, 44, 44], [44, 44, 44]] if rc_packets is None else rc_packets
    columns = [
        fits.Column(name="frequency", format="J", unit=frequency_unit, array=frequency),
        fits.Column(name="time", format="3D", unit="s", array=left),
        fits.Column(name="time_lcp", format="3D", unit="s", array=left),
        fits.Column(
            name="time_rcp", format="3D", unit="ms", array=np.asarray(right) * 1000
        ),
        fits.Column(name="spacket_lcp", format="3J", array=[[44] * 3] * 2),
        fits.Column(name="spacket_rcp", format="3J", array=rc_packets),
    ]
    for name in ("vis_rcp", "amp_rcp", "amp_c_rcp"):
        columns.append(
            fits.Column(
                name=name,
                format="6C" if name == "vis_rcp" else "6K",
                array=np.arange(12).reshape(2, 6),
            )
        )
    header = fits.Header(
        {
            "DATE-OBS": "2000/01/01",
            "TIME-OBS": "00:01:40",
            "INSTRUME": subarray,
            "SUBPACKS": packet_count,
        }
    )
    table = fits.BinTableHDU.from_columns(columns, name="SRH_DATA")
    fits.HDUList([fits.PrimaryHDU(header=header), table]).writeto(path, checksum=True)


def _pairs(path, requested=2800, **kwargs):
    return pair_srh_scans(
        read_srh_raw(path, frequency_unit=kwargs.get("frequency_unit", "kHz")),
        requested,
        expected_delay_seconds=kwargs.get("delay", 0.110),
        tolerance_seconds=kwargs.get("tolerance", 0.005),
    )


def _example():
    path = Path(__file__).resolve().parents[1] / "examples/radio/srh_single_frame.py"
    return runpy.run_path(str(path))["run_example"]


def _args(raw, output, **kwargs):
    defaults = dict(
        input=raw,
        calibration_input=None,
        calibration_scans=None,
        frequency_mhz=2800,
        frequency_unit="kHz",
        scan_index=0,
        expected_rcp_delay_s=0.110,
        pair_tolerance_s=0.005,
        image_size=16,
        pixel_scale_arcsec=4.9,
        output_dir=output,
    )
    return SimpleNamespace(**(defaults | kwargs))


def test_native_time_pairing_handles_shift_and_keeps_actual_clocks(tmp_path):
    raw = tmp_path / "input.fits"
    _write_raw(raw)
    metadata = read_srh_raw(raw, frequency_unit="kHz")
    assert metadata.declared_frequency_unit == "Hz"
    assert metadata.frequency_unit == "kHz"
    assert not metadata.lcp_seconds.flags.writeable
    np.testing.assert_equal(metadata.frequency_mhz, [2800.0, 3000.0])
    pairs = _pairs(raw)
    assert [(pair.lcp_index, pair.rcp_index) for pair in pairs] == [(0, 1), (1, 2)]
    assert pairs[0].lcp_time.utc == "2000-01-01T00:01:40.000000000"
    assert pairs[0].rcp_time.utc == "2000-01-01T00:01:40.110000000"
    assert pairs[0].rcp_minus_lcp_seconds == 0.110
    assert _pairs(raw, delay=0) == ()


def test_packet_filtering_drops_incomplete_partner(tmp_path):
    raw = tmp_path / "input.fits"
    _write_raw(raw, rc_packets=[[44, 43, 44], [44, 44, 44]])
    assert [(p.lcp_index, p.rcp_index) for p in _pairs(raw)] == [(1, 2)]


@pytest.mark.parametrize("unit", [None, "arcsec", ""])
def test_frequency_unit_is_required_or_explicitly_corrected(tmp_path, unit):
    raw = tmp_path / "input.fits"
    _write_raw(raw, frequency_unit=unit)
    with pytest.raises(ValueError, match="frequency unit"):
        read_srh_raw(raw)
    assert _pairs(raw)[0].frequency_mhz == 2800


@pytest.mark.parametrize("packet_count", [0, -1, "44.5", True])
def test_invalid_expected_packet_count_rejected(tmp_path, packet_count):
    raw = tmp_path / "input.fits"
    _write_raw(raw, packet_count=packet_count)
    with pytest.raises(ValueError, match="SUBPACKS"):
        read_srh_raw(raw, frequency_unit="kHz")


def test_missing_channel_cannot_silently_use_mislabeled_frequency_unit(tmp_path):
    raw = tmp_path / "input.fits"
    _write_raw(raw)
    with pytest.raises(ValueError, match="explicit override"):
        _pairs(raw, frequency_unit=None)
    with pytest.raises(ValueError, match="nonnegative"):
        _pairs(raw, tolerance=-0.01)


def test_staged_input_realigns_every_rcp_column_without_changing_source(tmp_path):
    raw = tmp_path / "input.fits"
    _write_raw(raw)
    before = raw.read_bytes()
    metadata = read_srh_raw(raw, frequency_unit="kHz")
    pairs = _pairs(raw)
    staged = tmp_path / "staged.fits"
    bridge = _example().__globals__["_write_staged_input"]
    bridge(metadata, pairs, staged)
    assert raw.read_bytes() == before
    with (
        fits.open(raw, checksum=True) as original,
        fits.open(staged, checksum=True) as aligned,
    ):
        table = aligned["SRH_DATA"]
        assert aligned[0].header["DATE-OBS"] == "2000-01-01"
        np.testing.assert_equal(table.data["frequency"], [2_800_000, 3_000_000])
        np.testing.assert_allclose(table.data["time_rcp"][0], [100.11, 101.11, 101.11])
        for field in ("vis_rcp", "amp_rcp", "amp_c_rcp", "spacket_rcp"):
            source = original["SRH_DATA"].data[field].reshape(2, 3, -1)
            actual = table.data[field].reshape(2, 3, -1)
            np.testing.assert_equal(actual[0, :2], source[0, 1:])
            np.testing.assert_equal(actual[1], source[1])
        assert table.verify_checksum() == 1


def _fake_products(task, calibration):
    assert calibration == {"known-gains": True}
    options = task["params"]
    out = Path(options["outdir"])
    files = {}
    for product in ("I", "V", "PSF"):
        size = options["naxis"]
        if product == "PSF":
            size = 2 * size + 1
        result = np.linspace(-1, 2, size * size).reshape(size, size)
        hdr = fits.Header(
            {
                "POLARIZ": product,
                "DATE-OBS": options["time_mean"],
                "INSTRUME": options["array"],
                "OBS-FREQ": options["frequency"] / 1000,
                "N_INT": 1,
                "CTYPE1": "HPLN-TAN",
                "CTYPE2": "HPLT-TAN",
                "CRPIX1": size / 2,
                "CRPIX2": size / 2,
                "CRVAL1": 0,
                "CRVAL2": 0,
                "CUNIT1": "arcsec",
                "CUNIT2": "arcsec",
                "CDELT1": options["cdelt"],
                "CDELT2": options["cdelt"],
            }
        )
        path = out / f"{product}.fits"
        fits.writeto(path, result, hdr)
        files[product] = path
    return files


def test_example_builds_plot_and_receipt_with_separate_gains(tmp_path, monkeypatch):
    target, background = tmp_path / "target.fits", tmp_path / "background.fits"
    _write_raw(target)
    _write_raw(background)
    run = _example()
    output = tmp_path / "frame"

    def _calibrate(task):
        assert task["task"][0]["scans"] == [0, 1]
        assert task["params"]["time_mean"] == "2000-01-01T00:01:40.555000000"
        return {"known-gains": True}

    monkeypatch.setitem(
        run.__globals__, "_require_backend", lambda: (_calibrate, _fake_products)
    )
    monkeypatch.setitem(run.__globals__, "version", lambda _: "test")
    payload = run(
        _args(target, output, calibration_input=background, calibration_scans=[0, 1])
    )
    assert (
        payload["input_sha256"]["target"]
        == hashlib.sha256(target.read_bytes()).hexdigest()
    )
    assert payload["target"]["rcp_index"] == 1
    assert payload["frame_time_utc"] == "2000-01-01T00:01:40.055000000"
    assert payload["images"]["PSF"]["shape"] == [33, 33]
    assert payload["images"]["I"]["wcs_round_trip_max_pixel"] < 1e-6
    assert not payload["absolute_photometric_calibration"]
    assert json.loads((output / "run_summary.json").read_text()) == payload
    assert (output / payload["plot"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert set(p.name for p in output.iterdir()) == {
        "I.fits",
        "V.fits",
        "PSF.fits",
        "image_check.png",
        "run_summary.json",
    }


def test_example_rejects_incompatible_calibration_before_creating_outputs(
    tmp_path, monkeypatch
):
    target, background = tmp_path / "target.fits", tmp_path / "background.fits"
    _write_raw(target)
    _write_raw(background, subarray="SRH0612")
    run = _example()
    monkeypatch.setitem(
        run.__globals__, "_require_backend", lambda: pytest.fail("backend was called")
    )
    output = tmp_path / "frame"
    with pytest.raises(ValueError, match="same instrument and channel"):
        run(_args(target, output, calibration_input=background, calibration_scans=[0]))
    assert not output.exists()


def test_example_preserves_existing_output_directory(tmp_path):
    destination = tmp_path / "prior-run"
    destination.mkdir()
    untouched = destination / "prior.txt"
    untouched.write_text("prior result")
    with pytest.raises(FileExistsError, match="already exists"):
        _example()(_args(tmp_path / "unused_input.fits", destination))
    assert untouched.read_text() == "prior result"


def test_example_rejects_local_redirected_to_public_source(tmp_path, monkeypatch):
    run = _example()
    fake_repo = tmp_path / "repo"
    public = fake_repo / "Apps"
    public.mkdir(parents=True)
    monkeypatch.setitem(
        run.__globals__,
        "__file__",
        str(fake_repo / "Python/examples/radio/srh_single_frame.py"),
    )
    try:
        (fake_repo / "Local").symlink_to(public, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    with pytest.raises(ValueError, match="outside public source"):
        run(_args(tmp_path / "unused_input.fits", fake_repo / "Local/attempt"))
    assert not (public / "attempt").exists()
