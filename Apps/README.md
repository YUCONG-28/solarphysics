# Solar Physics Applications

Purpose: own the application partition's installation, private configuration,
command surface and frontend behavior.

Reader: anyone installing, running or extending the application adapters. Shared
vocabulary is in [docs/terminology](../docs/terminology.md), document classes in
[docs/writing-standard](../docs/writing-standard.md), dependency directions in
[ARCHITECTURE.md](../ARCHITECTURE.md).

`Apps` contains application adapters and workflow orchestration for the reusable
[`solar_toolkit`](../docs/library.md) library. Use the library to compose your
own analysis; the interfaces demonstrate ways to connect those APIs. Supply
scientific inputs and parameters explicitly, and keep observations, configuration,
state and generated products in private storage.

## 1. Purpose and boundary

| Owned here | Belongs elsewhere |
| --- | --- |
| Application adapters, command routing and compatibility aliases (`src/solar_apps/cli`) | Reusable scientific calculations in the [library guide](../docs/library.md) |
| Composed AIA, HMI, radio, PFSS, visualization, data, net and X-ray workflows (`src/solar_apps/workflows`) | The partition map and dependency diagram in [ARCHITECTURE.md](../ARCHITECTURE.md) |
| Runtime layout, allowed roots, state and process supervision (`src/solar_apps/platform`) | Environment artifacts and replay evidence in the [environment guide](../environment/README.md) |
| Frontend interfaces, themes and framework adapters (`src/solar_apps/ui`, `src/solar_apps/frontends`) | Checks, builds, health reports and release stages in [Apps development](docs/development.md) |
| Installation commands, launcher options and the runtime failure modes of this partition | Scientific methods and their validity: [technical guides](../docs/README.md) |

## 2. Layout

| Path | Role |
| --- | --- |
| `Apps/run.ps1`, `Apps/run.sh` | Developer launchers for verified editable installs |
| `Apps/environment.miniforge.yml` | Source specification for the primary environment |
| `Apps/src/solar_apps/configs/examples/paths.example.yaml` | Packaged template with no authorized data roots |
| `Apps/src/solar_apps/` | `cli`, `platform`, `ui`, `frontends` and `workflows` packages |
| `Apps/examples/` | Deterministic synthetic examples |
| `Apps/tests/` | Contract, unit, integration, frontend and UI suites |
| `Apps/docs/` | The architecture and development guides |
| `Apps/LICENSE`, `Apps/LICENSES/` | License scope and third-party notices |
| `Local/` | Ignored private runtime tree created by `admin init` |

The native demonstration interface adapts existing workflows through typed forms
and supervised workers. Open a particular page with `--module`, for example
`frontend app-v1 --module image-composer`. The `app-v1-preview` ID is a
compatibility alias to the same implementation. Retained interfaces are listed
below; inspect their help for allowed-root, host, port and browser options.

| Command | Interface |
| --- | --- |
| `frontend workbench` | Workbench and Radio Workspace, Flask |
| `frontend image-viewer` | Sequence viewer and media export, Flask |
| `frontend image-composer` | Native Image Composer compatibility route |
| `frontend bad-frame-review` | Radio frame review, Flask |
| `frontend source-map` | Source Map preparation and ROI annotation, Flask |
| `frontend dart-spectrogram` | DART spectrum controls, Streamlit |
| `frontend roi-lightcurve` | Radio ROI light curves, Streamlit |
| `frontend radio-composite` | Multi-frequency composite display, Streamlit |
| `frontend aia-radio-composite` | AIA/radio/ROI/spectrum display, Streamlit |
| `frontend source-trajectory` | Radio trajectory inspection, Streamlit |

## 3. Dependency directions

The application layer depends on the library. The library runs independently.
Frontends reach shared behaviour through `solar_apps.ui`,
`solar_apps.workflows` and `solar_apps.platform`, and `solar_apps.platform`
never imports a concrete frontend or workflow. The diagram, and the two
`-X->` arrows that are forbidden, are owned by
[ARCHITECTURE.md](../ARCHITECTURE.md).

## 4. Run and verify

### Install

Apps require Python 3.14 in the Miniforge environment `solarphysics_env_latest`.
Reserve `solarphysics_env` for an explicitly selected compatibility check.
All launchers validate the interpreter and use it for child processes.
Choose one of the two installation modes per environment. If the named
environment already exists, inspect it first and skip the creation command.

#### Install from wheels

Use this mode to run the application without a source checkout. From a
Miniforge prompt on Windows or macOS, replace the two placeholders with
paths to compatible local wheel files for `solar-physics-toolkit` and
`solarphysics-apps`. Apps declares its library dependency including the
`quality-ml` extra. Pip resolves the remaining dependencies.

```bash
conda create -n solarphysics_env_latest -c conda-forge python=3.14 pip
conda run -n solarphysics_env_latest python -m pip install "<toolkit-wheel>" "<apps-wheel>"
conda run -n solarphysics_env_latest python -m pip check
conda run -n solarphysics_env_latest solar-apps --help
conda run -n solarphysics_env_latest solar-apps workflow radio cso --help
conda run -n solarphysics_env_latest solar-apps admin init
```

To verify dependency resolution, place one matching pair of wheels in a clean
directory. In a fresh environment, request only the Apps wheel and direct pip
to its companion using
`python -m pip install --find-links "<wheel-directory>" "<apps-wheel>"`.
Use `--no-index` for offline installation only when all third-party dependencies
are installed or available locally. Check `python -m pip show solar-physics-toolkit solarphysics-apps`
and the wheel hashes when comparing builds with an unchanged version.

With the environment activated, run `solar-apps frontend app-v1` to open
the native interface. Configure private paths before opening observations.
Use `solar-apps tools health --output "<private-directory>/health.json"`
for an offline report. The `tools quick` and `tools release` commands
require a development worktree.

#### Develop from a source checkout

Run the following commands from the repository root after replacing
`<miniforge-root>` with your Miniforge installation directory.

Windows:

```powershell
$env:SOLAR_MINIFORGE_ROOT = "<miniforge-root>"
$Conda = Join-Path $env:SOLAR_MINIFORGE_ROOT "Scripts\conda.exe"
& $Conda env create -n solarphysics_env_latest -f .\Apps\environment.miniforge.yml
& $Conda run -n solarphysics_env_latest python -m pip install -e ".[quality-ml]"
& $Conda run -n solarphysics_env_latest python -m pip install -e .\Apps
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Apps\run.ps1 admin init
```

macOS:

```bash
export SOLAR_MINIFORGE_ROOT="<miniforge-root>"
MINIFORGE_CONDA="$SOLAR_MINIFORGE_ROOT/bin/conda"
"$MINIFORGE_CONDA" env create -n solarphysics_env_latest -f Apps/environment.miniforge.yml
"$MINIFORGE_CONDA" run -n solarphysics_env_latest python -m pip install -e ".[quality-ml]"
"$MINIFORGE_CONDA" run -n solarphysics_env_latest python -m pip install -e ./Apps
./Apps/run.sh admin init
```

Keep both `.` and `./Apps` installed in editable mode from the same
worktree. The source launchers verify both imports. Use `env update` in place
of `env create` only when you intend to update an existing environment.

The installation commands resolve dependency ranges for development. For
hash-verified platform dependencies, follow the [environment guide](../environment/README.md).
An exploratory installation is not an exact environment replay.

If Miniforge is outside its default location, set `SOLAR_MINIFORGE_ROOT`, or
pass `-MiniforgeRoot "<miniforge-root>"` to the Windows launcher or
`--miniforge-root "<miniforge-root>"` to the macOS launcher before the command
group. Use `-EnvironmentName solarphysics_env` or
`--environment-name solarphysics_env` only for a compatibility check. Child
processes inherit the selected Miniforge interpreter.

### Private paths and scientific configuration

`admin init` creates a private runtime and copies the packaged
[`paths.example.yaml`](src/solar_apps/configs/examples/paths.example.yaml)
to `configs/paths.local.yaml` there. Running it again preserves existing files.
Only `admin init --force-config` explicitly resets the private configuration.
Set `SOLAR_APPS_LOCAL_ROOT` before initialization to override the defaults.

| Installation | Default runtime |
| --- | --- |
| Editable checkout | The ignored `Local/` at the repository root |
| Wheels on Windows | `%LOCALAPPDATA%\solarphysics\Local` |
| Wheels on macOS | `~/Library/Application Support/solarphysics/Local` |
| Wheels on Linux | `$XDG_DATA_HOME/solarphysics/Local`, defaulting to `~/.local/share/solarphysics/Local` |

The template has an empty `apps.allowed_roots` list. Add the absolute
directories this machine should allow.

```yaml
apps:
  runtime_layout_version: 2
  allowed_roots:
    - /absolute/path/to/data
    - /absolute/path/to/output
```

Use native absolute paths on Windows. Allowed roots resolve in this order:
explicit `--allowed-roots`, `SOLAR_APPS_ALLOWED_ROOTS`, then the private YAML
file. Multiple roots use the operating system's path separator: `;` on Windows
and `:` on macOS. The repository root, its ancestors and drive roots are
rejected. Paths and remembered directories are revalidated before access.

Keep runtime files under `Local/` or outside the repository. Set
`SOLAR_APPS_LOCAL_ROOT` to select an external private runtime directory.
`RuntimeLayout` and the [synthetic examples](examples/README.md) validate resolved
destinations before creating files, including symbolic links and each example's
derived output files.

In a source checkout, `admin init` also creates launchers in the selected runtime. These launchers
retain that runtime selection and resolve the source checkout relative to it,
so moving their containing workspace together preserves the entry points.
Windows runtimes on a different volume use an absolute checkout path instead.

Path authorization does not provide scientific configuration. Observation files,
UTC ranges, regions and analysis choices must come from the caller. Radio
workflow entry points accept a private JSON object with `--config-file`, an
importable caller-owned module with `--config`, or an explicit mapping supplied
by an application adapter. JSON is data-only; a module executes trusted Python
configuration code. These are separate from `paths.local.yaml`.

Inspect the chosen command's help before preparing its configuration:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Apps\run.ps1 workflow radio source-map --help
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Apps\run.ps1 workflow radio source-map --config-file "<private-config-dir>\radio.json"
```

```bash
./Apps/run.sh workflow radio cso --help
./Apps/run.sh workflow radio srh-download --help
./Apps/run.sh workflow radio source-map --help
./Apps/run.sh workflow radio source-map --config-file "<private-config-dir>/radio.json"
```

A JSON file may contain a `user` section and the model sections required by the
chosen workflow. There are no built-in observation presets; absent scientific
configuration raises an explicit error. Other domains expose their own input
options rather than a universal configuration format.

`workflow radio srh-download` accepts explicit UTC bounds and a destination.
Use the [SRH guide](../docs/srh-imaging.md) for archive preview and single-frame
imaging.

### Commands

The installed command supports four groups.

```text
solar-apps frontend <frontend-id> [arguments]
solar-apps workflow <domain> [command] [arguments]
solar-apps admin <command> [arguments]
solar-apps tools <command> [arguments]
```

For a checkout use `Apps/run.ps1` on Windows or `./Apps/run.sh` on macOS
with the same arguments. Workflow domains are
`aia`, `radio`, `hmi`, `net`, `data`, `visualization`, `xray-dem`, `pfss`
and `nlfff`.
Run a group or command with `--help` to inspect its options. In particular,
`workflow radio --help` lists the radio catalog. Help and invalid-command
handling do not initialize the private runtime.

The native demonstration interface starts with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Apps\run.ps1 frontend app-v1
```

```bash
./Apps/run.sh frontend app-v1
```

The browser interfaces are deprecated compatibility surfaces. Browser servers
bind to loopback by default; stop the supervising process with `Ctrl+C` when
finished. Close native interfaces through their application window. Current
interface ownership, formats and compatibility aliases are documented in
[Apps architecture](docs/architecture.md).

STEREO EUVI plotting uses `python-preprocess` by default. It preserves header
pointing and is not full instrument calibration. `legacy` remains accepted for
compatibility. The optional `secchi-prep` mode requires an explicitly configured
SolarSoft installation and IDL executable; it stops if calibration is unavailable
or fails. Those external dependencies are installed separately.

Use `workflow pfss bands` for completed PFSS bundles and `workflow nlfff
inspect-boundary` or `workflow nlfff inspect-result` to check local magnetic
inputs. See the [command and coordinate guide](../docs/magnetic_models.md).

The PFSS viewer opens with `frontend app-v1 --module pfss`. Computing a result
uses `workflow pfss` and separate optional dependencies. A visible-disk LOS
magnetogram is not a global radial boundary; follow the
[PFSS scientific contract](../src/solar_toolkit/modeling/pfss/README.md).
For composite input formats and controls, see the
[AIA/radio guide](../docs/aia_radio_composite.md).

### State and display

`StateStore` persists allow-listed current fields as versioned JSON. Corrupt or
incompatible state is ignored. `RecentPathMemory` restores a usable directory
only after checking current allowed roots. **Reset UI State** clears the saved
frontend snapshot. Neither store is a research record or operation history.

Auto, Light and Dark themes affect interface chrome. The native app also offers
Dark Dimmed. Scientific arrays, colormaps, normalization and exports retain their
own settings. Spatial radio panels use `SpatialRadioDisplay`; its effective
settings and cache signatures are described in the architecture guide.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| Miniforge cannot be found | Set `SOLAR_MINIFORGE_ROOT` or pass the launcher's Miniforge-root option. |
| Runtime has not been initialized | Run the launcher's explicit `admin init` step before starting a frontend. |
| A path control is disabled | Configure allowed roots and confirm that the requested path exists inside them. |
| Scientific configuration is missing | Supply the selected workflow's explicit inputs or private configuration. |
| An optional import fails | Check both package versions and inspect the selected command's optional dependencies. |
| A browser port remains occupied | Stop the previous supervising process before restarting. |

## 5. Rules that must not be violated

Build, checks, health reports and maintenance commands are documented in
[Apps development](docs/development.md). Only code, tests, synthetic examples,
technical documentation and required notices belong in the public tree; keep
observations, machine paths, state, logs, workspaces and generated products
private.

1. `solar-apps`, `Apps/run.ps1` and `Apps/run.sh` require Miniforge. They never
   fall back to system Python, a virtual environment or an arbitrary interpreter.
2. `solarphysics_env_latest` is the development environment. `solarphysics_env`
   exists only for an explicitly selected compatibility check.
3. Source launchers require both editable packages from the same worktree.
   Verify the two installed wheels outside that checkout in a separate environment.
4. `src/solar_apps/configs/examples/paths.example.yaml` is the only public configuration
   template, and it ships fail-closed with an empty allowed-root list.
5. Machine configuration and runtime files live in `Local/configs/paths.local.yaml`
   and below `Local/`, or in an explicitly configured external private runtime
   root. The repository root, its ancestors and drive roots are never allowed
   roots.
6. Path authorization never supplies scientific inputs. Callers provide
   observation files, UTC ranges, regions and analysis choices, and there are no
   built-in observation presets.
7. Remembered paths and resolved destinations are revalidated before access;
   memory is convenience state and never authorization.
8. Scientific arrays, colormaps, normalization and exports keep their own
   settings: theme state never enters a scientific sidecar or cache signature.

The complete [repository license scope](../LICENSING.md) lists component
exceptions. General Apps source is [MIT](LICENSE); App 1.0 source is
[GPL-3.0-only](src/solar_apps/frontends/app_v1/LICENSE.md). The bundled Mediabunny
asset is MPL-2.0 and includes its license and notice. PyQt6 is separately licensed
by its publisher. Preserve these component notices when redistributing code.

## 6. Related documents

- [Apps architecture](docs/architecture.md) — interface ownership, formats, display contracts and compatibility entry points.
- [Apps development](docs/development.md) — environment, checks, health reports and release stages.
- [Library guide](../docs/library.md) — the reusable `solar_toolkit` surface.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — partitions, dependency directions and the source/runtime boundary.
- [Environment guide](../environment/README.md) — platform locks and exact-environment replay.
- [Synthetic examples](examples/README.md) — deterministic examples that compose these services.
- [AIA/radio guide](../docs/aia_radio_composite.md) — composite input formats, controls and outputs.
- [Magnetic models](../docs/magnetic_models.md) — PFSS and NLFFF command guidance.
- [LICENSING.md](../LICENSING.md) — component license scope.
- [CONTRIBUTING.md](../CONTRIBUTING.md) — contribution procedure.
