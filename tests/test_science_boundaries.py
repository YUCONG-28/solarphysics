"""Cross-instrument contracts for shared science and compatibility imports."""

import subprocess
import sys

import numpy as np
import pytest


def test_fits_observation_time_has_one_parser_and_explicit_fallback():
    from solar_toolkit.io import observation_stamp
    from solar_toolkit.radio import time_matching

    assert time_matching.observation_stamp is observation_stamp
    header = {
        "T_OBS": "2000-01-01T00:00:32.000000007",
        "DATE-OBS": "2000-01-02",
        "TIME-OBS": "00:00:32.000000003",
        "TIMESYS": "TAI",
    }
    original = header.copy()
    stamp = observation_stamp(header)
    assert stamp.source == "T_OBS"
    assert stamp.utc == "2000-01-01T00:00:00.000000007"
    assert header == original
    del header["T_OBS"]
    assert observation_stamp(header).utc == "2000-01-02T00:00:00.000000003"
    del header["TIME-OBS"]
    with pytest.raises(ValueError, match="No complete observation timestamp"):
        observation_stamp(header, path="undated.fits")
    recovered = observation_stamp(
        header, path="undated.fits", fallback_parser=lambda _: stamp
    )
    assert recovered.source == "filename"
    assert recovered.tai_ns == stamp.tai_ns


def test_jet_and_radio_geometry_share_one_projection():
    from solar_toolkit.map import geometry
    from solar_toolkit.radio import source_geometry

    for name in ("hpc_ray", "project_hpc", "triangulate_rays"):
        assert getattr(source_geometry, name) is getattr(geometry, name)
    observers = np.array([[100.0, 0, 0], [0, 100.0, 0]])
    original = observers.copy()
    point = np.array([1.0, 1.0, 0.5])
    rays = []
    for observer in observers:
        tx, ty = geometry.project_hpc(point, observer)
        origin, ray = geometry.hpc_ray(tx, ty, observer)
        np.testing.assert_allclose(origin, observer)
        rays.append(ray)
    result = geometry.triangulate_rays(observers[0], rays[0], observers[1], rays[1])
    assert result["valid"]
    np.testing.assert_allclose(result["point_rsun"], point, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(observers, original)
    weak = geometry.triangulate_rays(observers[0], rays[0], observers[1], rays[0])
    assert weak["reason"] == "weak_parallax"
    assert np.isnan(weak["point_rsun"]).all()


def test_map_compatibility_exports_use_the_aia_implementation():
    from solar_toolkit import aia
    from solar_toolkit.map import operations

    for name in ("create_aia_submap", "normalize_aia_exposure"):
        assert name in dir(operations)
        assert getattr(operations, name) is getattr(aia.operations, name)
        assert getattr(aia, name) is getattr(aia.operations, name)


def test_science_imports_do_not_initialize_other_instruments_or_apps():
    script = """
import sys
from solar_toolkit.aia import background
from solar_toolkit.map import jet_reconstruction, jet_timeline
from solar_toolkit.xray_dem import brightness_temperature

assert "solar_toolkit.radio" not in sys.modules
from solar_toolkit.radio import cso, srh
assert "solar_toolkit.radio.cso_extract" not in sys.modules
assert "solar_toolkit.net.srh" not in sys.modules
assert "extract_native_polarization" in dir(cso)
assert "plan_srh_download" in dir(srh)

from solar_toolkit.radio.cso import extract_native_polarization, extract_spectrum
from solar_toolkit.radio import cso_extract
assert extract_native_polarization is cso_extract.extract_native_polarization
assert extract_spectrum is cso_extract.extract_spectrum
assert "solar_toolkit.net.srh" not in sys.modules

from solar_toolkit.radio.srh import plan_srh_download
from solar_toolkit.net import srh as archive
assert plan_srh_download is archive.plan_srh_download
assert srh.download_srh is archive.download_srh
assert srh.SRHArchiveFile is archive.SRHArchiveFile
assert srh.SRHDownloadPlan is archive.SRHDownloadPlan
assert "solar_apps" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_gaussian_imports_share_result_types_and_implementations():
    from solar_toolkit.radio import (
        gaussian,
        gaussian_diagnostics,
        gaussian_fit,
        gaussian_io,
        gaussian_plotting,
    )

    for module, names in (
        (
            gaussian_fit,
            (
                "GaussianFitResult",
                "MultiGaussianFitResult",
                "fit_elliptical_gaussian_on_radio_image",
                "fit_multiple_gaussians_on_radio_image",
            ),
        ),
        (gaussian_diagnostics, ("multi_gaussian_diagnostics_rows",)),
        (gaussian_io, ("save_gaussian_diagnostics_row",)),
        (gaussian_plotting, ("overlay_multi_gaussian_fit_on_axis",)),
    ):
        for name in names:
            assert name in gaussian.__all__
            assert getattr(gaussian, name) is getattr(module, name)
