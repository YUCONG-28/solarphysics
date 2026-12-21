"""Check two installed wheels offline from outside the source checkout.

Run with python -I in the selected Miniforge environment. Supply a new
--output directory to retain the private runtime and synthetic products.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
from importlib import import_module, metadata, resources
from pathlib import Path

_PACKAGES = {
    "solar_apps": "solarphysics-apps",
    "solar_toolkit": "solar-physics-toolkit",
}
_WINDOW = ("1999-12-31T23:59:59", "2000-01-01T00:00:10")
_CSO = ("workflow", "radio", "cso")


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _installed_packages():
    """Reject editable installs and imports shadowing installed wheel files."""
    prefix = Path(sys.prefix).resolve()
    versions = {}
    for package, project in _PACKAGES.items():
        dist = metadata.distribution(project)
        url = json.loads(dist.read_text("direct_url.json") or "{}")
        _check(not url.get("dir_info", {}).get("editable"), f"Editable {project}")
        entry = f"{package}/__init__.py"
        record = {str(path) for path in dist.files or ()}
        _check(dist.read_text("WHEEL") and entry in record, f"Missing wheel: {entry}")
        expected = Path(dist.locate_file(entry)).resolve(strict=True)
        _check(expected.is_relative_to(prefix), f"{project} outside this environment")
        module = import_module(package)
        _check(Path(module.__file__).resolve() == expected, f"Shadowed {package}")
        _check(module.__version__ == dist.version, f"Version mismatch for {project}")
        versions[project] = dist.version
    return versions


def _check_child(environment, cwd):
    """Start a child through the same interpreter and environment policy as Apps."""
    from solar_apps.platform.processes import selected_python_executable

    probe = """
import json, os, sys, solar_apps, solar_toolkit
from pathlib import Path
print(json.dumps([
    str(Path(path).resolve()) for path in
    (sys.executable, sys.prefix, solar_apps.__file__, solar_toolkit.__file__)
] + [os.getenv("PYTHONPATH")]))
"""
    child = subprocess.run(
        [str(selected_python_executable(environment)), "-c", probe],
        cwd=cwd,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    expected = [
        sys.executable,
        sys.prefix,
        *(sys.modules[p].__file__ for p in _PACKAGES),
    ]
    _check(
        json.loads(child.stdout) == [str(Path(p).resolve()) for p in expected] + [None],
        "Apps child did not inherit the isolated interpreter and both packages",
    )


def _check_cli(launch, runtime, cwd):
    import yaml

    _check("workflow" in launch("--help"), "Missing workflow command")
    _check("--native-polarization" in launch(*_CSO, "--help"), "Missing CSO option")
    launch("admin", "init", "--unknown-option", expected=2)
    launch(*_CSO, "--native-polarization", expected=2)
    _check(not runtime.exists() and not any(cwd.iterdir()), "Unexpected CLI write")

    launch("admin", "init")
    package = resources.files("solar_apps")
    for resource in (
        "ui/theme_assets/theme.css",
        "frontends/workbench/templates/index.html",
    ):
        _check(package.joinpath(resource).read_bytes(), f"Empty {resource}")
    template = package.joinpath("configs/examples/paths.example.yaml").read_bytes()
    config = runtime / "configs/paths.local.yaml"
    _check(config.read_bytes() == template, "Installed template was not copied")
    _check(yaml.safe_load(template)["apps"]["allowed_roots"] == [], "Nonempty grants")
    _check(not any(runtime.glob("run.*")), "Unexpected source launcher shim")
    _check(not config.is_symlink() and config.stat().st_nlink == 1, "Linked config")
    marker = b"\n# Preserve this private setting.\n"
    with config.open("ab") as stream:
        stream.write(marker)
    launch("admin", "init")
    _check(config.read_bytes() == template + marker, "Repeated init overwrote config")


def _synthetic_observation(path):
    import numpy as np
    from astropy.io import fits

    # The first bin contains one unpaired sample and one wholly missing column.
    cube = np.repeat(
        np.array([[9, 1, 6, 6], [1, 9, 2, 2]], float)[:, :, None], 5, axis=2
    )
    cube[1, 0, 1] = np.nan
    cube[1, :2, 2] = np.nan
    image = fits.PrimaryHDU(cube)
    image.header.update(
        {
            "DATE-OBS": "2000-01-01T00:00:00",
            "DATE-END": "2000-01-01T00:00:08",
            "TIMESYS": "UTC",
            "BUNIT": "SFU",
            "POLARIZA": "RCP and LCP",
        }
    )
    axes = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="5D", unit="s", array=[[0, 1, 2, 7, 8]]),
            fits.Column(
                name="frequency", format="4D", unit="MHz", array=[[100, 102, 104, 106]]
            ),
        ]
    )
    fits.HDUList([image, axes]).writeto(path)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_bundle(bundle, arrays, metadata):
    import numpy as np
    from PIL import Image

    archive = bundle / "native_polarization.npz"
    image = bundle / "native_polarization.png"
    report = json.loads(
        (bundle / "native_polarization.json").read_text(encoding="utf-8")
    )
    outputs = report.pop("outputs")
    rendering = report.pop("rendering")
    _check(report == json.loads(json.dumps(metadata)), "CLI and Python metadata differ")
    _check(rendering["segments_drawn"] == len(report["segments"]) == 2, "Lost CSO gap")
    with np.load(archive, allow_pickle=False) as actual:
        _check(set(actual.files) == set(arrays), "Unexpected NPZ fields")
        for key, expected in arrays.items():
            np.testing.assert_array_equal(
                actual[key], expected, strict=True, err_msg=key
            )
        np.testing.assert_array_equal(actual["sample_count"][0], [2, 1, 0, 2, 2])
        np.testing.assert_allclose(
            actual["polarization_percent"][0], [0, -80, np.nan, 0, 0]
        )
        np.testing.assert_allclose(actual["intensity"][1], 8)
    for product in (archive, image):
        receipt = outputs[product.name]
        _check(
            receipt["size_bytes"] == product.stat().st_size, "Incorrect product size"
        )
        _check(receipt["sha256"] == _sha256(product), f"Wrong hash for {product.name}")
    with Image.open(image) as plot:
        plot.load()
        _check(plot.format == "PNG" and plot.width > plot.height, "Invalid CSO figure")
        _check(plot.convert("RGB").getcolors(maxcolors=16) is None, "Blank CSO figure")


def _check_cso(launch, output):
    from solar_toolkit.radio.cso_extract import extract_native_polarization

    source = output / "synthetic.fits"
    bundle = output / "bundle"
    _synthetic_observation(source)
    before = _sha256(source)
    arrays, metadata = extract_native_polarization(
        [source], _WINDOW, (100, 108), frequency_bin_mhz=4, chunk_columns=2
    )
    launch(
        *_CSO,
        "--native-polarization",
        "--file-path",
        str(source),
        "--time-start",
        _WINDOW[0],
        "--time-end",
        _WINDOW[1],
        "--frequency-start",
        "100",
        "--frequency-end",
        "108",
        "--frequency-bin-mhz",
        "4",
        "--chunk-columns",
        "2",
        "--output-dir",
        str(bundle),
    )
    _check(_sha256(source) == before, "CSO input changed")
    _verify_bundle(bundle, arrays, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not sys.flags.isolated:
        parser.error("Run with python -I")
    output = args.output.expanduser().absolute()
    checkout = Path(__file__).resolve().parents[1]
    if (checkout / "Apps/pyproject.toml").is_file() and any(
        p.resolve().is_relative_to(checkout) for p in (Path.cwd(), output)
    ):
        parser.error("Run outside the checkout with an external output directory")
    if output.exists() or output.is_symlink():
        parser.error("Choose an unused output directory")

    versions = _installed_packages()
    from solar_apps.platform.layout import RuntimeLayout
    from solar_apps.platform.processes import miniforge_subprocess_environment

    scripts = Path(sysconfig.get_path("scripts"))
    command = (
        scripts / ("solar-apps.exe" if os.name == "nt" else "solar-apps")
    ).resolve(strict=True)
    _check(command.is_relative_to(Path(sys.prefix).resolve()), "Foreign console script")
    runtime = output / "private runtime"
    cwd = output / "work"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SOLAR_APPS_")
        and k not in {"PYTHONHOME", "SOLAR_PHYSICS_CONFIG"}
    }
    env.update(
        SOLAR_APPS_LOCAL_ROOT=str(runtime),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(output / "plot-cache"),
        PYTHONUTF8="1",
    )
    env = miniforge_subprocess_environment(env)
    layout = RuntimeLayout.discover(environ=env)
    _check(
        layout.installed and layout.local_root == runtime.resolve(),
        "Unexpected runtime",
    )
    output.mkdir(mode=0o700)
    cwd.mkdir()
    _check_child(env, cwd)

    def launch(*arguments, expected=0):
        result = subprocess.run(
            [str(command), *arguments],
            cwd=cwd,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        _check(
            result.returncode == expected,
            f"{arguments}: {result.stdout}{result.stderr}",
        )
        if expected:
            _check("error:" in result.stderr, "Missing argument diagnostic")
        return result.stdout

    _check_cli(launch, runtime, cwd)
    _check_cso(launch, output)
    print(
        json.dumps(
            {"installed": versions, "child": "passed", "cli": "passed", "cso": "passed"}
        )
    )


if __name__ == "__main__":
    main()
