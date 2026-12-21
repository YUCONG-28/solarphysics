# Changelog

> **Record type:** date-ordered release history of the library partition
> **Effective version:** 0.3.0
> **Status:** current; earlier entries are retained unedited

## Unreleased

- Allow Source Map workers to import the renderer before the public workflow.
  A rendering error now fails the batch after all planned items are attempted.
  Successful frames remain available. The CLI skips success provenance and the
  pipeline stops before consuming incomplete diagnostics.

- Pair normalized SRH responses by measured scan times and preserve missing
  samples at their original LCP indices. No absolute flux scale is assumed.
- Share FITS timing, sight-line geometry and AIA operations across instruments.
  Gaussian fits, diagnostics, overlays and CSV output keep their existing imports.

- Install the scientific toolkit from the repository root and the optional
  Apps package from its separate project or a matching pair of wheels.
  The [migration guide](docs/migration.md#source-layout) lists source paths,
  unchanged imports, private runtime locations and development launchers.

- Plan and resume SRH raw FITS downloads, match packet-complete circular
  polarization scans by actual UTC, and run an optional local single-frame
  synthesis example. See the [SRH guide](docs/srh-imaging.md).

- Read SHARP CEA vector boundaries and explicitly specified local magnetic NPZ
  grids. Analyze model radio frequency bands along PFSS field lines, with
  opt-in field-strength sampling and compatibility for older bundles.

- Added read-only gzip FITS discovery and staging for random access, including
  compressed inputs to AIA, HMI and CSO workflows.
- Added native-time CSO spectra of total intensity and circular polarization
  with paired sample counts, gap coverage and duplicate-record validation.

- Raised the scientific-library Python floor to 3.12 and adopted Astropy 8,
  SunPy 8 and NumPy 2 contracts. Added CI that installs and verifies declared
  direct runtime floors; Apps retain Python 3.14.
- Corrected leap-second durations, timestamp consumers, unit conversions,
  masked statistics, integer polarization arithmetic and missing single-sample
  derivatives. Scientific calculations retain precise times and invalid values.
- Added explicit reprojection fallback, footprint and uncertainty policies,
  exposure uncertainty propagation, WCS transforms and detached FITS reads.
  See [scientific data contracts](docs/foundations.md).
- Made the English home and contribution guide canonical, added full Chinese
  counterparts, and retained the previous English paths and section anchors.
- Added fresh Miniforge setup, deterministic installation output, a connected
  documentation index and migration guidance. Clarified editable Apps installs
  and the scope of scientific image naming.
- Added repository citation metadata and MIT terms for self-owned root,
  maintenance, documentation and environment files while preserving component
  GPL/MPL licenses and historical attribution. Current author metadata is Y. Li,
  Shandong University.
- Corrected AIA ROI bounds, exposure-unit handling and TAI-to-UTC conversion;
  retained explicit legacy ROI selection. Preserved negative unsigned-input differences
  and HMI masks, rejected masked PFSS boundaries, and tightened derivative axes
  and spacing while preserving derivative modes and decreasing Gaussian axes.
- Hardened radio quality, UTC and finite-input handling. Invalid Newkirk
  frequencies retain missing values and reasons where row preservation applies;
  HMI overlays require a caller-selected ROI. See the migration guide for details.
- Routed AIA single-image, mosaic and differencing inputs through the shared
  exposure normalizer. Multi-band index slots remain explicitly unsynchronized.
- Corrected generic manifest links, safe YAML configuration roundtrips,
  finite frequency/derivative validation and unit-equivalent archive wavelengths.
  Malformed download-index structures are ignored rather than causing crashes.
- Unified nearest-time lookup across UTC, timezone-aware and TAI inputs, and
  validate Newkirk model settings even when no observations are accepted.
- Normalized HXI epoch/interval times and validated four-channel input shape;
  removed implicit machine paths and event ROI from the legacy config adapter.
- Made quick saves reject protected branch/index states before mutation and
  reuse existing pull requests. Help and invalid commands leave runtime state
  uninitialized.
- Split release preparation from publication: `release prepare` (also `run`)
  changes only version files and changelog for a pull request; `release publish`
  validates an explicit merged commit and its CI before tag/Release publication.
  Both stages preview by default.

## 0.3.0

- Moved CLI, Web/GUI, browser and orchestration code out of the reusable library
  into `solar_apps`. Scientific configuration types remain public; real event
  parameters and machine paths are caller-supplied private inputs.
- Removed public console scripts and implicit workstation path/event discovery.
- Added pure radio computation modules for reprojection, CSO processing and
  physical diagnostics.
- Re-rooted the package under the unified `solarphysics` monorepository.

## 0.2.0

- Reorganized standalone workflows under `scripts/` by scientific task and
  moved reusable implementations into `solar_toolkit/`.
- Added package-owned commands: `solar-aia`, `solar-radio`,
  `solar-image-viewer`, and `solar-webapp`.
- Expanded `solar-radio` into eight package-owned subcommands: `centers`,
  `pipeline`, `source-map`, `overlay`, `quicklook`, `raw-quality`,
  `roi-lightcurve`, and `trajectory`.
- Added the integrated `/radio` workspace in the local webapp for explicit
  Preview, Run, and Cancel actions over selected radio modules.
- Added path-only local configuration support through `solar_toolkit.path_config`,
  `configs/paths.example.yaml`, and ignored `configs/paths.local.yaml`.
- Split data-independent tests into `tests/` and local-data examples into
  `examples/`.
- Added GitHub Actions lightweight CI, citation metadata, contribution guidance,
  pre-commit/Gitleaks checks, and architecture documentation.
