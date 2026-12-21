# Apps working agreement

Purpose: the application partition's public-source boundary, its runtime
environment rule, and the verification expectation for an Apps change.

Reader: anyone editing `Apps`, including an agent delegated to work there. The
repository-wide rules in `../AGENTS.md` still apply; dependency directions and the
source/runtime boundary are owned by `../ARCHITECTURE.md`.

Precedence: this file is more specific than `../AGENTS.md` where the two differ,
and a direct instruction from the user wins over both.

These instructions apply to the public application partition.

## Source and installation paths

The original library path `../Python/solar_toolkit` below now maps to
`../src/solar_toolkit`. Install the library from the repository root.

The checkout rules below use paths relative to the application package.
`solar_apps` now lives in `src/solar_apps`, including its
`configs/examples/paths.example.yaml` resource. Public imports stay unchanged.
The source launchers require both editable packages in the same worktree.
Quick and Release operate only on that worktree.

Use `solar-apps` for installed wheels. The checkout's `../Local/` maps to
the [per-user runtime](README.md#private-paths-and-scientific-configuration)
in this mode. The same Miniforge, privacy and explicit-path rules apply.

## Boundaries

The runtime tree below defaults to `../Local/`. An explicitly configured
private root outside the checkout may replace it via `SOLAR_APPS_LOCAL_ROOT`.
For commands accepting an output directory, validate the resolved destination
with [the runtime path checks](src/solar_apps/platform/layout.py) before writing.
Within the checkout only the ignored `Local/` tree is eligible. Revalidate
allowed roots at application boundaries, including paths loaded from state.

- Keep reusable scientific calculations in `../Python/solar_toolkit`.
- Keep application code under `solar_apps` and preserve the dependency rules
  documented in `../ARCHITECTURE.md`.
- Keep machine configuration, UI state, workspaces, outputs, logs, and tests'
  generated files under the ignored `../Local` runtime tree.
- Never add observation data, personal paths, operation history, credentials,
  migration evidence, or generated scientific products to `Apps`.
- Keep `configs/examples/paths.example.yaml` as the only public configuration
  template and keep it fail-closed.

## Runtime and commands

- Use `run.ps1` on Windows and `run.sh` on macOS as the public entry points.
- Use `solarphysics_env_latest` by default. Use `solarphysics_env` only for an
  explicit compatibility check.
- Do not add a virtual-environment, system-Python, or arbitrary-interpreter
  fallback, and never select `solarphysics_backup`.
- Ensure subprocesses inherit the interpreter selected by the launcher.
- Register top-level commands and aliases in [the shared CLI router](src/solar_apps/cli/router.py).
  Add workflow subcommands to their dispatcher, such as the
  [radio dispatcher](src/solar_apps/workflows/radio/dispatcher.py).
  Keep parsing, presentation and orchestration in Apps. Delegate scientific
  validation and numerical work to the same library APIs used by Python callers.
- Keep help and invalid invocations free of configuration and output writes.
  For SRH downloads, distinguish a remote listing from a verified transfer.
  Accept an alternate station address only as explicit input. Keep personal
  paths, actual override addresses and download receipts out of public examples.

## Verification

- Compile changed Python files, run focused tests, and then run the Apps test
  suite when shared platform, UI, CLI, or workflow behavior changes.
- Use a unique writable pytest base-temporary directory.
- Exercise installed wheels away from the checkout in a separate Miniforge
  environment. Check imports, CLI help, packaged resources, initialization
  and subprocesses without a source path override.
- For frontend changes, verify Light, Dark, and Auto modes and shut down every
  supervised preview server before finishing.
- Do not update snapshots or generated artifacts merely to hide a regression.
- For command changes, exercise help, invalid arguments and private output
  handling. Use synthetic fixtures and simulated network responses for
  offline checks. Record live service checks separately when performed.
- Follow the [repository PR workflow](../AGENTS.md#pull-requests-and-authorization)
  for review, merge, branch retention and release permissions.

## Related documents

- [README.md](README.md) — installation, command hierarchy and frontend behavior.
- [docs/architecture.md](docs/architecture.md) — interface ownership, formats and dependency directions.
- [docs/development.md](docs/development.md) — environment, checks and delivery steps.
- [tests/fixtures/README.md](tests/fixtures/README.md) — what may be committed as a test fixture.
- [../ARCHITECTURE.md](../ARCHITECTURE.md) — repository partitions and the forbidden dependency directions.
- [../WORKFLOW_README.md](../WORKFLOW_README.md) — commit, review and release procedure.
