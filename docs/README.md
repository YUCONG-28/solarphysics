# Documentation

[English home](../README.md) | [中文首页](../README.zh-CN.md)

The English home and contribution guide are canonical; Chinese counterparts
provide the same navigation. Detailed technical guides have one canonical
version linked below. Guides written in Chinese are marked in the table.

| Task | Entry point |
| --- | --- |
| Select and compose scientific modules | [Library guide](../Python/README.md), [public API map](../Python/docs/FUNCTION_MAP.md) |
| Run deterministic API examples | [Public API examples](../Python/examples/public_api/README.md) |
| Read local EUVI FITS files | [STEREO example](../Python/examples/stereo/README.md) |
| Read, match and display synthetic radio data | [Radio example](../Python/examples/radio/README.md) |
| Download SRH observations and reconstruct a microwave image | [SRH guide (中文)](srh-imaging.md) |
| Match complete chronological image sequences | [Time matching (中文)](time_matching.md) |
| Analyze PFSS frequency bands and read local magnetic fields | [Magnetic models](magnetic_models.md) |
| Compare original radio/AIA images and localize sources | [Radio comparison](radio_comparison.md) |
| Plot a supplied SXR dataset | [SXR example](../Python/examples/sxr/README.md) |
| Run the application demonstration | [Application guide](../Apps/README.md) |
| Develop application adapters | [Apps development](../Apps/docs/development.md) |
| Inspect interface ownership and compatibility | [Apps architecture](../Apps/docs/architecture.md) |
| Understand package and runtime boundaries | [Architecture](../ARCHITECTURE.md) |
| Verify and contribute code | [Contribution guide](../CONTRIBUTING.md), [中文对照](../CONTRIBUTING.zh-CN.md), [library development](../Python/CONTRIBUTING.md), [maintenance workflow](../WORKFLOW_README.md) |
| Recreate platform dependencies | [Environment guide](../environment/README.md) |
| Understand time, units, masks and WCS | [Scientific data contracts](foundations.md) |
| Compose AIA/radio displays | [Composite guide (中文)](aia_radio_composite.md) |
| Update an existing checkout or integration | [Migration guide](migration.md), [changelog](../Python/CHANGELOG.md) |
| Check redistribution and citation metadata | [License scope](../LICENSING.md), [repository citation](../CITATION.cff), [library citation](../Python/CITATION.cff) |

The library supports Python 3.12 and later. Apps require Python 3.14.
An environment lock applies to its named platform; compatibility testing and
hash-verified dependency replay are separate checks.

Documentation describes interfaces, units, algorithm conditions and software
behavior. Observations, event parameters, research records and generated results
remain outside public source.

## Document standard

| Document | Answers |
| --- | --- |
| [writing-standard](writing-standard.md) | Document classes, required skeletons, evidence tags, and the headings, anchors and contract strings that must not move |
| [terminology](terminology.md) | English form, Chinese form, and the document that owns each definition |

## Documents in this directory

| Document | Class | Answers |
| --- | --- | --- |
| [time_matching.md](time_matching.md) | S | How one shared observation timeline is built across independent image streams, and what a match does not prove |
| [foundations.md](foundations.md) | S | Time, units, masks, coordinates and dependency evidence shared by every module |
| [magnetic_models.md](magnetic_models.md) | S | PFSS frequency bands, global radial boundaries, and local magnetic grids |
| [radio_comparison.md](radio_comparison.md) | S | Original-image comparison and source localization, with its review flags and uncertainty |
| [srh-imaging.md](srh-imaging.md) | S | SRH file selection, circular-polarization pairing, and single-frame synthesis (中文) |
| [gaussian-fitting.md](gaussian-fitting.md) | S | The rotated Gaussian model, its initialization, quality control, centroid validation, and what its covariance does not cover |
| [muser_preview.md](muser_preview.md) | S | How the MUSER contour preview and its synchronized movie are assembled, and what they do not calibrate |
| [aia_radio_composite.md](aia_radio_composite.md) | S | How to operate the AIA/radio composite frontend and what its outputs retain (中文) |
| [migration.md](migration.md) | P | How to move an existing checkout, import or configuration onto the current layout |

## How these documents are written

A guide opens with purpose, reader and the definitions it relies on; a scientific
guide then states its notation, method, assumptions, failure modes, uncertainty,
verification and code anchors. Claims about data carry `[observed]`, claims about
behavior `[implemented]`, and interpretations `[inferred]` — see the
[writing standard](writing-standard.md).
