# Apps architecture

Purpose: own the application partition's internal structure, interface
ownership, private formats and the contracts its interfaces present.

Reader: anyone adding or reviewing a frontend, workflow or shared service under
`solar_apps`. Repository-level partitions and dependency rules are in
[ARCHITECTURE.md](../../ARCHITECTURE.md); installation and the command surface in
the [Apps guide](../README.md).

`solar_apps` adapts the reusable `solar_toolkit` library into interfaces and
composed workflows. The [repository architecture](../../ARCHITECTURE.md) defines
the dependency direction and public-source boundary.

## 1. Purpose and boundary

| Owned here | Belongs elsewhere |
| --- | --- |
| Which APIs each native page and retained interface adapts | Command syntax, launcher options and installation: [Apps guide](../README.md) |
| The native execution model, shared services and parameter catalogs | Reusable calculations and their validity: [library guide](../../Python/README.md) |
| Private persistence formats and the `Local/` runtime layout | Repository partitions and the forbidden dependency directions: [ARCHITECTURE.md](../../ARCHITECTURE.md) |
| Display contracts and compatibility aliases | Environment locks and exact replay: [environment guide](../../environment/README.md) |
| Workflow maintenance boundaries | Checks, health reports and release stages: [Apps development](development.md) |

## 2. Layout

The `solar_apps` import maps to the following source tree.

```text
Apps/src/solar_apps/
|-- cli/          command routing and compatibility aliases
|-- configs/      packaged empty-root template
|-- platform/     runtime layout, configuration, state, paths, processes
|-- ui/           theme and Web, Streamlit, Qt, and media adapters
|-- frontends/    native demonstration and retained compatibility interfaces
`-- workflows/    AIA, HMI, radio, PFSS, visualization, data, net and X-ray flows
```

Frontends translate user input into workflow or library calls. Workflows
coordinate operations while reusable calculations remain in `solar_toolkit`.
Platform services are domain-neutral; UI services handle framework-specific
interaction. The library remains independently importable.

### Interface ownership

The native App 1.0 pages adapt existing implementations:

| Page | Owning APIs and adapter responsibility |
| --- | --- |
| Workbench | Workflow launchers, navigation, project context and task aggregation |
| Data Download | `solar_toolkit.net` provider clients; search, explicit selection, cancellation, retry and checksum receipts |
| Radio Workspace | Existing radio workflows; grouped navigation and time broadcast |
| Image Viewer | Image Viewer, AIA and HMI workflows; image discovery, rendering and supervised execution |
| Image Composer | Composer model, frame matching and export; native canvas and `.fic.json` persistence |
| Bad Frame Review | Radio quality/review APIs; review selection and all-scanned-frame browsing |
| Source Map | Source-map workflow; preparation, display, ROI selection, Gaussian products and manifests |
| DART Spectrogram | DART/CSO and drift APIs; bounded spectra, narrow bands and diagnostics |
| ROI Light Curve | Library extraction APIs; multi-region import and confirmed one-ROI analysis |
| Radio Composite Figure | Existing composite and sequence exporters; multi-frequency images and media |
| Source Trajectory | Trajectory and DEM/radio workflows; parameter selection and product inspection |
| Global PFSS | `solar_toolkit.modeling.pfss`; bundle verification, filtering, field-line display and export |

Interface availability describes how code is reached. Scientific equivalence
requires validation of the selected inputs, parameters and outputs. PFSS solver
execution and optional backends are separate from viewer availability.

### Private formats

`RuntimeLayout` identifies an editable checkout from the imported package.
The checkout uses `Local/` by default. An installed wheel uses a
[per-user runtime](../README.md#private-paths-and-scientific-configuration)
as its working directory. Both accept an explicit `SOLAR_APPS_LOCAL_ROOT`.
Directory validation precedes creation and rejects resolved destinations
in public source and installed packages. Machine path authorization and private
scientific configuration are separate inputs. Production code must not inject
paths into `sys.path` or discover roots using fixed parent indexes.

| Format | Contract |
| --- | --- |
| `paths.local.yaml` | Machine-local allowed roots; `apps.runtime_layout_version: 2` identifies the configuration layout. |
| `StateStore` JSON | Versioned, allow-listed latest fields; no scientific arrays or operation timeline. |
| `.fic.json`, schema 1 | Image Composer project; existing projects remain importable. |
| `.spapp.json`, schema 1 | Modules, parameters, time synchronization, window layout and safe relative manifest references; `layout.active_flow_id` identifies the active workflow. |
| `.spflow.json`, schema 1 | Function/variant IDs, typed parameters, connections, concurrency, disabled/group state and visual layout. |
| Parameter presets | Versioned, module-scoped files written atomically. |

Project and flow files reference observations without embedding their bytes or
implicitly reusing earlier calculations. Configuration-layout versions are
independent of frontend state schemas. Project writes, workflow manifests and
composer exports use atomic replacement or staging contracts. Downloads stay in
private observations directories; task manifests and receipts stay in private
outputs directories.

`RecentPathMemory` tries the current field, then matching field/operation/dialog,
operation, frontend and global entries, then an allowed root. Files remember
their parent; directory selectors remember the selected directory. Memory is
re-resolved against current allowed roots and never grants access.

### Compatibility entry points

Use canonical IDs in new scripts. Retained aliases dispatch to the same
implementation:

| Retained form | Canonical form |
| --- | --- |
| `frontend app-v1-preview` | `frontend app-v1` |
| `webapp` | `frontend workbench` |
| `image_viewer` | `frontend image-viewer` |
| `image_composer` | `frontend image-composer` |
| `bad_frame_review` | `frontend bad-frame-review` |
| `bad_frame_ml` | `tools bad-frame-ml` |
| `aia ...` | `workflow aia ...` |
| `radio source-map-app ...` | `frontend source-map ...` |
| `radio dart-spectrogram ...` | `frontend dart-spectrogram ...` |
| `radio roi-lightcurve ...` | `frontend roi-lightcurve ...` |
| `radio source-trajectory-app ...` | `frontend source-trajectory ...` |
| Other `radio ...` commands | `workflow radio ...` |

The Image Composer compatibility launcher selects the native page. Deprecated
Flask/Streamlit interfaces remain explicit compatibility surfaces. Native pages
with a predecessor expose it through **More → Open legacy interface**, with a
separate confirmation and no automatic fallback. Data Download and Image
Composer are native-only.

### Workflow maintenance boundaries

Keep public workflow modules as compatibility entry points. Internal modules
divide application responsibilities:

| Entry point | Internal responsibilities |
| --- | --- |
| `workflows.radio.source_map_workflow` | `_source_map_selection` verifies inputs; `_source_map_ranges` resolves display limits; `_source_map_layout` owns axes and colorbar geometry. The core owns execution and the shared spectrogram cache. |
| `workflows.radio.pipeline_workflow` | `_pipeline_products` builds diagnostic tables and provenance; `_pipeline_plotting` presents products. Scientific dependencies load when needed. |
| `workflows.radio.overlay_workflow` | `_overlay_context` holds configuration; `_overlay_selection` pairs inputs; `_overlay_science` adapts library operations; `_overlay_render` renders outputs. The core coordinates the stages. |
| `frontends.app_v1.phase4_page` | `phase4_canvas` handles canvas controls; `phase4_project` owns persistence and dirty state; `phase4_export` handles output controls and confirmation. |
| `frontends.radio.roi_lightcurve.roi_lightcurve_app` | `_roi_app_files`, `_roi_app_regions`, `_roi_app_analysis`, `_roi_app_display`, `_roi_app_page` and `_roi_app_state` separate file planning, regions, analysis, display, page construction and state. |

## 3. Dependency directions

```text
solar_apps/frontends --> solar_apps/ui --------> solar_apps/platform
solar_apps/frontends --> solar_apps/workflows --> solar_apps/platform
solar_apps/frontends --> solar_toolkit
solar_toolkit        -X-> solar_apps
solar_apps/platform  -X-> frontends or workflows
```

Frontends adapt user actions to shared UI, platform, workflow and library APIs.
Workflows orchestrate library functions and platform services and never import a
concrete frontend. Platform services stay domain-neutral. The two `-X->` arrows
are the forbidden directions: the library never imports the application layer,
and the platform layer never imports a frontend or a workflow. The
repository-level diagram is owned by [ARCHITECTURE.md](../../ARCHITECTURE.md).

## 4. Run and verify

Apps run in the Miniforge `solarphysics_env_latest` environment with Python 3.14;
`solarphysics_env` is reserved for an explicitly selected compatibility check.
Installation, the launchers and the command hierarchy are documented once in the
[Apps guide](../README.md#install). Validation commands and contribution rules are
in [Apps development](development.md). The offline health matrix described there
exercises a catalog-driven subset of this behaviour.

### Native execution and shared services

The native interface runs PyQt6 in a dedicated process and rejects an already
loaded foreign Qt binding. Normal actions use supervised `QProcess` workers.
The application queue is FIFO; typed workflows use 1–4 process lanes for
same-level nodes. A failed node blocks its descendants while independent
branches may continue. Tasks and flows support cancellation and retry.

`ParameterSpec` and `FunctionSpec` provide one catalog for forms, validation,
argv/config construction, confirmations, presets, migration and typed artifact
ports. Unknown legacy arguments block execution and remain visible in the
migration report. `VariantFamilySpec` represents choices that change scientific
meaning; style choices remain data in `PlotSpec`.

Shared services cover path fields, image canvases, ROI import/export, playback,
artifact preview and export. `ScientificPlotRenderer` uses Matplotlib Agg in
workers. Real loads, calculations, exports and cross-module transfers retain
input/parameter/output/workload confirmation.

Workers may emit `APP_V1_EVENT` schema-1 records for progress, logs, previews,
artifacts and terminal results. Legacy line output remains accepted. UTC is
exchanged through one coordinator and a rebuildable private SQLite index.

## 5. Rules that must not be violated

1. Dependency direction is one-way: `solar_toolkit` never imports `solar_apps`,
   and `solar_apps/platform` imports neither a frontend nor a workflow.
2. `RuntimeLayout` resolves and validates each private destination before
   creation. Inside a checkout, only `Local/` is eligible. An installed
   command must work without the checkout or its launchers.
3. Machine path authorization and private scientific configuration remain
   separate inputs. Neither one supplies the other.
4. Production code must not inject paths into `sys.path` or discover roots using
   fixed parent indexes.
5. Project and flow files reference observations without embedding their bytes or
   implicitly reusing earlier calculations.
6. Configuration-layout versions are independent of frontend state schemas.
7. Project writes, workflow manifests and composer exports use atomic replacement
   or staging contracts.
8. Downloads stay in private observations directories; task manifests and
   receipts stay in private outputs directories.
9. `RecentPathMemory` is re-resolved against current allowed roots and never
   grants access.
10. Auto, Light, Dark and the native Dark Dimmed theme change application chrome.
    Scientific arrays, WCS, normalization, sidecars, exports and scientific cache
    signatures are theme-invariant. Auto follows the system Light/Dark setting.
    Spectra, residuals, light curves, trajectories and multi-instrument overlays
    retain their own display and analysis contracts.
11. `SpatialRadioDisplay` defines colormap, invalid-value color, linear/log10
    transform, percentile/fixed range, range scope, units, field of view and
    preview/export profile. It applies to spatial source maps, Gaussian main
    panels, pipeline map products, ROI references and RR/LL comparisons.
12. Effective display values resolve from scientific constraints, explicit
    current CLI/UI overrides, private scientific configuration or saved settings,
    then Source Map defaults. The optional schema-1 sidecar `display` object
    records the effective values. Scientific display settings participate in
    preview/export cache signatures.
13. Use canonical IDs in new scripts; retained aliases dispatch to the same
    implementation, and public workflow modules remain compatibility entry
    points.

## 6. Related documents

- [Apps guide](../README.md) — installation, command hierarchy, themes and troubleshooting.
- [Apps development](development.md) — environment, checks, health reports and release stages.
- [ARCHITECTURE.md](../../ARCHITECTURE.md) — repository partitions and the dependency diagram.
- [Library guide](../../Python/README.md) — `solar_toolkit` boundary and API surface.
- [Environment guide](../../environment/README.md) — platform locks and exact replay.
- [AIA/radio guide](../../docs/aia_radio_composite.md) — composite inputs, controls and output files.
- [Technical guides](../../docs/README.md) — methods and scientific contracts.
