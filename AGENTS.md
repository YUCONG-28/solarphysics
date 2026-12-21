# Code repository instructions

Purpose: the public source boundary, the environment rule, and the verification
expectation for every change in this repository.

Reader: any agent or contributor working in this checkout.

Precedence: direct user instructions take priority. Apply the more specific
rules in `src/AGENTS.md` and `Apps/AGENTS.md` within their partitions. Apply the library rules to root-level `tests/`,
`examples/` and scientific build changes as well.

This repository contains composable scientific modules, a small number of
examples, and application adapters. Keep scientific calculations in `src/solar_toolkit`,
interfaces and workflow orchestration in `Apps`, and general maintenance
utilities in `tools`.

## Public source boundary

- Publish only reusable code, tests, synthetic examples and necessary technical
  documentation. Do not add research progress, personal literature catalogs,
  real event presets, observations, result reports, operation logs or screenshots
  from research work.
- Require explicit scientific inputs. Keep machine configuration, state,
  workspaces, generated files and validation receipts in ignored `Local` or an
  explicitly configured private runtime root.
- Keep scientific-library imports independent of `solar_apps` and free of
  data downloads, interface startup and analysis execution.
- Preserve public APIs and original licensing when moving code. Event-specific
  configuration belongs to the user, outside the public package.
- When generalizing a private workflow, document the input contract and
  reproduce edge cases with synthetic data. Keep private scripts, calibration
  files, credentials and machine paths out of Git, PR text and attachments.

## Environment and verification

- Use the Miniforge `solarphysics_env_latest` environment for development.
  Use `solarphysics_env` only for an explicitly requested compatibility check.
- Do not use system Python or recreate unsupported environments.
- Read the applicable `src/AGENTS.md` or `Apps/AGENTS.md` before editing.
- Run relevant tests, then broader suites when shared behavior changes.
  Use distinct private temporary directories for independent test runs.
- Review actual staged contents before committing. Never include private
  migration records or raw test output in public commits or PR descriptions.
- Do not merge or delete branches without explicit user confirmation.

For documentation changes, check relative links, anchors and the public
content boundary. For scientific changes, distinguish successful execution,
valid output files and independently verified physical conclusions. Report
skipped checks, missing inputs and unavailable backends separately.

## Pull requests and authorization

1. Inspect the checkout, branch and index. Start a task branch from a clean
   `main` verified against the remote. Preserve unrelated changes and use a
   separate checkout if necessary.
2. Stage only reviewed paths. Inspect `git diff --cached` and run
   `tools/public_source_policy.py --staged` through Miniforge. Check for
   sensitive content in the diff and PR description as well.
3. For GitHub delivery, open or reuse a PR against `main`. Review the file
   list and resolve regressions. Merge only after review and all required
   checks pass for the current head commit. Recheck after any head change.
4. Apply explicit authorization to the requested action and task only. Honor
   decisions already given. Approval to merge alone grants no permission to
   delete either branch or publish a release. Each of those actions needs
   its own approval.
5. After an authorized merge, verify the merged commit and fast-forward a
   clean local `main`. Report the PR, commit and branch state. Retain local
   and remote task branches unless their deletion was explicitly requested.

## Related documents

- [ARCHITECTURE.md](ARCHITECTURE.md) — partitions, dependency directions, source/runtime boundary.
- [src/AGENTS.md](src/AGENTS.md) — library partition rules.
- [Apps/AGENTS.md](Apps/AGENTS.md) — application partition rules.
- [WORKFLOW_README.md](WORKFLOW_README.md) — commit, review and release procedure.
- [docs/writing-standard.md](docs/writing-standard.md) — documentation classes and claim discipline.
