# sonium-speaker-contract

Portable speaker documents shared by Workbench and native workers. The crate
uses Serde/serde_json and has no renderer, FEM/BEM, backend, or filesystem API.

`evidence::EvidenceArchive` compares two to four validated radiation report
bundles, retaining original artifacts, exact changed-input paths, signed SPL and
complex-pressure differences. It checks controlled fixed-polygon refinement and
declared empirical criteria separately from hardware qualification. Archive
validation replays all calculations; missing measurements stay not tested. The
native [Evidence workspace](../../../apps/speaker-workbench/EVIDENCE.md) and
headless replay share this calculation.

`sensitivity::SensitivityArchive` adds a controlled four-case circuit/driver
assumption experiment, target/weight-aware scoring, observed preferences and
sampled response envelopes. Canonical input controls and saved numerical gates
are checked before assessment; export validation replays every derived value.
Observed preferences remain separate from numerical uncertainty and hardware
qualification. The native [sensitivity workflow](../../../apps/speaker-workbench/SENSITIVITY.md)
uses the same implementation as the headless replay.

`document::ProjectDocument` is the v2 scientific input envelope. It contains
identified drivers, chambers, ports, optional known cabinet geometry, and typed
study settings. It preserves original import bytes, leaves unknown geometry
absent, and rejects unsupported versions, unmapped scientific fields, bad
references/dimensions, and incompatible study settings. The native UI submits
this document without dashboard history; both workers decode the same type.

The `legacy` module preserves the v1 single-driver execution payload.
`ProjectDocument::legacy_study` explicitly lowers only representable studies.
It refuses unsupported fidelity and physical compositions rather than silently
collapsing multiple drivers or paired ports. The independent v1 port-analysis
volume is retained as a typed standalone study input, not inserted into the
speaker cabinet. Legacy excursion extrapolation is explicitly distinguished
from nonlinear large-signal physics.

`circuit::PassiveCircuit` supplies component-level R/L/C/parasitic laws,
exact wire connections, identified driver terminals, and explicit switch
positions. `StudyInputs::PassiveSystem` is executed directly by the canonical
worker rather than lowered to a legacy driver. `passive_result` defines the
shared typed result (currents, voltages, motion, flow, residuals and power).

`StudyInputs::PassiveRadiation` references an enabled lumped passive-system
study, with explicit receiver/reporting distances, cabinet impedance and
triangle budget. An optional mesh frequency permits refinement without changing
the solved frequency grid. `mesh_subdivision_levels` instead refines the same
planar polygons, preserving aperture area and shape; triangle budgets still
apply before refinement allocation. `radiation_result` retains the exact mesh, physical
source identities/areas, complex RMS total and optional contribution fields,
angular aggregate curves, beamwidth estimates and exact solver provenance.
It describes a one-way network-to-exterior solve, not closed exterior feedback.

Material provenance, detailed assembly geometry, optimization settings, and
other study/result families remain further work under the full speaker plan.
The older modeling `WorkbenchProject` prototype remains a compatibility surface;
its incomplete recognizer/importer is not used by the native execution path.
Speaker Lab, Studio and Driver Lab importers still require implementation.

Check with `cargo check -p sonium-speaker-contract` and
`cargo clippy -p sonium-speaker-contract -- -D warnings` in the Sonium workspace.
Cross-workspace migration/serialization and process-lock tests run from the outer
workspace with `cargo test --manifest-path tests/speaker-contract/Cargo.toml`.

Canonical radiation requests exact uncompressed residual checks for every
H-matrix solve. The result retains their count; this algebraic check remains
separate from mesh, shape, angular and physical qualification.

`job` owns portable execution states (including `cancelling`) and measured
progress. Connection/reconnection state is separate from persisted execution.
Missing progress remains absent rather than implying percent completion.

`job` also defines versioned local-service status and worker capabilities.
Service connection phases are independent of scientific job lifecycle. Worker
roles, cancellation support and supervision support are negotiated explicitly;
`ProjectDocument::execution_worker` checks fidelity and representability before
admission. Process ownership, queue persistence and transport live in the native
modeling service, keeping this contract portable.

`passive_result::ExteriorAcousticLoadSweep` carries every identified driver/port
pressure-to-volume-flow impedance on the selected network grid and explicit
internal port end corrections. The modeling full-load API retains these mutual
terms, exact input loads and per-aperture pressure/work. The canonical native
radiation study still uses one-way loading until the exterior maps pass their
separate physical gates; see the product crate's `EXTERIOR.md`.

`phase_result` carries on-axis local unwrapped phase and group-delay estimates
with retained/removed nominal propagation references, the exact sampling policy,
explicit exclusions and separate connected index ranges. Canonical radiation
results add this as optional `on_axis_phase`, preserving older result decoding.
Values are in radians and seconds; the native view alone converts to degrees
and milliseconds. The 1/f data is a comparison line, not an audibility claim.

## Standalone Driver Lab migration

The `lab` module owns the original renderer-independent Lab wire contracts.
`driver_lab` owns the original bounded Driver Lab catalog and dedicated reader.
The original app/worker and Workbench use the same definitions; no UI/solver
or filesystem dependency is introduced into this crate.

`ProjectDocument::from_driver_lab_json` retains every original project setting
as `StudyInputs::DriverLab` and preserves exact source bytes in import evidence.
`decode` recognizes the explicit `simulator: driver` envelope before legacy
Workbench-v1 decoding. The new `DriverThermal` kind distinguishes steady-state
thermal compression from linear excursion extrapolation.

A document consisting only of these standalone studies can have an empty
physical product. It cannot contain physical assembly fields that the original
model would ignore. Other study families still require their identified drivers
and chambers. Unknown/missing input, unavailable fidelity and invalid catalog
settings fail before admission. The original model presets remain original model
presets, with their existing diagnostics/provenance; migration does not make them
measured geometry or distributed physics.

JSON decoding enables `serde_json/float_roundtrip`. Correctly rounded f64 parsing
is required for preserving scientific inputs across load/save and property edits;
regression evidence includes actual switched-circuit resistor values. This also
keeps different native consumers consistent when their other dependency features
differ. Canonical numeric storage may print `0.0` for an input `0`; their numerical
value is unchanged. Import records still retain exact original source bytes.

`sensitivity_campaign::SensitivityCampaignPlan` freezes a baseline, active circuit
parameter, driver assumption, four generated documents and scoring protocol.
Native [campaign execution](../../../apps/speaker-workbench/CAMPAIGNS.md) uses the
existing job service with stable case IDs and a durable client-side journal.

### Resolved guide component studies

`StudyInputs::ResolvedGuide` carries `guide::GuideStudy` and requires distributed
fidelity and the product worker. It is currently a standalone component: a
canonical document containing these studies must leave physical cabinet/driver/
chamber/port/circuit assembly fields empty, so those inputs cannot be silently
ignored. The product-owned guide executor remains authoritative for conforming
geometry, clearance and numerical admission; the portable contract validates
explicit geometry, medium/source/grid, degree and resource policies first.

The canonical wire records default degree, solver and mouth choices explicitly.
The numerical component's older standalone JSON representation remains unchanged.
`GuideRun` binds the exact admitted snapshot hash, compact canonical-document hash
and study identity to all saved complex pressure arrays, original mesh metadata,
observables, RMS powers, solver diagnostics and optional complete duct basis.
Result validation checks finite arrays/connectivity, affine P2 midpoints, declared
node budgets, retained modal/algebraic gates and independently recomputed closure
of the retained RMS powers. These are artifact/algebraic checks, not physical
qualification or a mesh-error bound.

The portable result is consumable without linking a numerical solver into the
native UI. Native local/duct comparisons additionally require identical snapshot,
geometry and all study controls except the explicitly different mouth model.
