# sonium-sim-speaker-modeling

Application-level speaker-driver study specifications inspired by detailed finite-element speaker workflows.

This crate is deliberately a layer above `sonium-fem`: it captures geometry, physics, coupling, symmetry, and study choices for electrovibroacoustic driver examples, then exposes adapters into existing FEM transducer and lumped-circuit APIs where Sonium already has them.

It owns the driver unit—motor, moving assembly, enclosure, and FEM golden
models. Product-level cabinet, waveguide, exterior BEM radiation, CEA-2034,
and optimisation remain in `sonium-sim-speaker`, which consumes the typed
`DriverModel` handoff (T/S, BL(x), Le(f), and complex velocity transfer).

The response table is **not yet an end-to-end FEM result**. It uses the configured lumped electrical and mechanical parameters, loaded by the analytical radiation impedance of a rigid circular piston in an infinite baffle. Reports carry an explicit `response_provenance`, and representative magnetic quantities are labeled as such. Complex drive and response phasors use RMS amplitudes, so average power is `Re(Z) |v_rms|^2`.

## Examples

```bash
cargo run -p sonium-sim-speaker-modeling --example detailed_driver
cargo run -p sonium-sim-speaker-modeling --example axisymmetric_vs_3d
cargo run -p sonium-sim-speaker-modeling --example frequency_response
cargo run -p sonium-sim-speaker-modeling --example dual_coil_assembly
cargo run -p sonium-sim-speaker-modeling --bin motor-extract --release -- [options]
```

## What It Covers

The `dual_coil` module solves two reciprocal coils on one rigid mechanical
coordinate, with separate winding/gap signs, explicit series/parallel wiring,
signed mutual inductance, prescribed winding temperatures and per-coil Joule
power. `dual_coil_assembly` writes a JSON demonstration with six cases: additive
force, incorrect wiring and unequal temperatures for both connection types.
Every parameter is assumed. The wrong-wiring cases retain heating despite
cancelled motion. An independent dense network audit and source snapshots are
retained in [dual-coil-assembly-v1](../../../reference/speaker/validation/dual-coil-assembly-v1/README.md).
The Workbench adapter now exposes these inputs, per-coil plots and the
opposite-wiring comparison through the shared worker, editor and job service.
See [native assembly workflow](../../../apps/speaker-workbench/DRIVER-ASSEMBLY.md).
It does not extend the single-coil field extractor, identify the JBL motor,
solve cooling or model the two spiders. Run its core checks with
`cargo test -p sonium-sim-speaker-modeling --test dual_coil`.

The `dual_gap_motor` API now resolves a shared axisymmetric magnetic domain with
explicit remanence sources and two independent winding references. It extracts
both signed BL values and the full inductance matrix, then can construct a fresh
reduced assembly with declared resistances, temperatures and mechanics. The
`dual_gap_motor` example exports original nodal fields and reference fixtures.
[Retained field qualification and limits](../../../reference/speaker/validation/dual-gap-field-qa-v1/README.md)
include failed mesh/residual attempts, six-level refinement, independent air
references, true-residual histories and resource costs. These linear-material
gates do not establish constitutive or hardware accuracy: the assumed steel
produces 14.8 T centroid samples and needs nonlinear validation. Native field-source
workflow and large-field transport remain open.

`dual_gap_motor::nonlinear::extract` adds explicit named monotone B–H overrides,
linear remanent magnets, declared DC currents and bounded continuation/Newton
solves using the existing FEM APIs. It computes the full anisotropic differential
winding matrix at that bias, with separate constitutive energy/coenergy, work
closure and incremental-energy diagnostics. Final quadrature samples beyond the
supplied table range are refused; supplied tables may still contain declared
assumed tails. Lorentz BL excludes moving-geometry reluctance forces. The
`dual_gap_nonlinear --input <project.json>` example exports original fields;
this headless capability has no implicit reduced-model or native promotion.
[Nonlinear component evidence](../../../reference/speaker/validation/dual-gap-nonlinear-qa-v1/README.md)
retains passing independent weak-form/current-derivative checks and failed mesh
(BL3.18%, self-L2.27%) and domain-M(4.72%) criteria at the unchanged1% limit.
The assumed high-field tail is reached; no measured material accuracy is claimed.

Nonlinear `Config` now accepts optional `exterior_grading_length_m` and
`bias_initialization_subdivisions`. Grading changes only complete air strips
outside the physical assembly's bounding box; its material/winding mesh remains
exact. Fresh coarse results are retained, P1-interpolated with their actual
triangle diagonals, and used only as the initial guess for full-source fine
Newton. Fine residual/work checks and both winding derivative solves remain
mandatory. Omitting both settings preserves the old uniform behavior and output
configuration; a frozen legacy replay is byte-identical. Grading sensitivity,
spatial/domain convergence and quadrature still need separate evidence.
[Retained graded-field checks](../../../reference/speaker/validation/dual-gap-nonlinear-graded-qa-v1/README.md)
pass the separate comparisons, preserving earlier failed intermediate cases.
Joint numerical qualification at one final domain remains open. Constitutive
H0/work diagnostics keep remanence as a separate source; physical magnet H
requires subtracting nu Br. Sampled local peaks and material calibration remain
unqualified even when global BL/inductance change criteria pass.

- Stationary magnetic bias followed by small-signal frequency-domain perturbation.
- Time-domain studies for pulses, higher harmonics, and nonlinear large-signal motion.
- 2D axisymmetric, 3D sector, and full 3D modeling choices.
- Voice-coil Lorentz coupling, acoustic-structure coupling, shell/solid part representation, and thermoviscous-loss recommendations.
- FEM bridge objects for magnetic perturbation workflow, representative magnetic bias, distributed Lorentz assembly, acoustic-structure coefficients, sweep points, and response extraction.
- Frequency-dependent viscous/thermal penetration depths and conservative broadband gap-model selection.
- Exact baffled-piston radiation resistance, numerically checked radiation reactance, passive acoustic loading, and RMS power-balance validation.
- Passive lumped sealed and vented rear-enclosure loads, including explicit port end correction, leakage, porous loss, and port radiation resistance.
- Infinite-baffle piston far-field pressure and directivity with explicit angle, range, medium, and RMS-phasor conventions.
- Executable nonlinear lumped Newmark studies with `BL(x)`, `Le(x)`, cubic suspension stiffness, bounded sampling, and harmonic-distortion diagnostics.
- Self-consistent steady-state copper heating and thermal-compression response using the full complex electromechanical load.
- Fallible validation for user/deserialized requirements plus safe frequency-grid generation.
- Typed `DriverModel` export for product simulation, including interpolated
  diaphragm velocity boundary data.

The new enclosure and large-signal paths are application-level lumped models. The nonlinear transient currently runs without an acoustic load and rejects enclosed studies instead of silently ignoring their load. These paths do not turn the report into a distributed FEM field solution: finite-baffle diffraction, breakup, cavity modes, transient thermal feedback, and spatial motor/structure/acoustic assembly remain outside their validity range.

Missing FEM assembly features are tracked in [`reviews/fem-for-speaker-modelling.md`](../../reviews/fem-for-speaker-modelling.md), and the correctness audit is in [`reviews/speaker-modeling-correctness-audit.md`](../../reviews/speaker-modeling-correctness-audit.md).

## Deterministic gallery

Render the validated quick whole-speaker artifact set without interactive
ParaView or PyVista:

```bash
cargo run -p sonium-sim-speaker-modeling --bin whole-speaker -- --quick --gallery target/whole-speaker-gallery
```

The command emits the existing VTU/PVD and CSV/report sources, fixed PNG field
views, SVG engineering curves, and `gallery.json` with per-figure source and
output checksums.


The [joint final-setting audit](../../../reference/speaker/validation/dual-gap-nonlinear-final-qa-v1/README.md)
now passes the1% empirical-change criteria for each BL and every raw inductance
entry, with spatial/domain/grading/quadrature checks bound to one adopted setting.
It preserves the earlier failures and refuses a correctly hashed wrong-domain
adopted result. This qualifies bounded static numerical parameters on assumed
inputs; material data, local maxima, hardware agreement, full motion and native
field integration remain open.


`motor_field::execute` now resolves canonical `MotorField` studies against
`product.motors` and lowers every physical/numerical setting explicitly into the
existing shared-field API. The portable `sonium-speaker-contract::motor_field`
module does not link FEM or GPUI. It validates physical definitions and predicts
actual fine/coarse grid admission counts. Other winding counts remain explicit
physical definitions; this executor currently admits exactly two without
truncation or dummy windings. A material choice may use region permeabilities
while retaining inactive B–H tables for a deliberate same-source comparison.

The result carries CPU/f64 identity, reported signed parameters/closure checks,
source/study hashes and exact original field JSON/SHA-256, including all nodal
and fresh-coarse data. `validate_binding` checks source/header/scalar consistency;
it does not independently recompute FEM equations or qualify convergence/materials.
Large fields are not discarded to meet the native viewer's size bound; bounded
native artifact transport remains separate work.

```bash
cargo run -p sonium-sim-speaker-modeling --example motor_field_workbench > /tmp/motor-project.json
cargo run -p sonium-sim-speaker-modeling --bin workbench-worker -- \
  --jobs-root /tmp/motor-jobs run --project /tmp/motor-project.json --study motor-bh
```

[Worker evidence and limits](../../../reference/speaker/validation/canonical-motor-worker-qa-v1/README.md)
retain three real jobs,18 field states, independent recovery and exact replay.
A linked motor in a three-driver product reproduces the isolated field bytes;
this remains a local magnetic component study. Native field controls/view/export
and complete moving-force/thermal/spider/hardware qualification remain open.

## Resolved outgoing radiation

`resolved_radiation::ExteriorRadiationTrace` checks a closed physical/PML surface
and uses geometric normals with an outgoing exterior Green representation.
`build_variational` reuses the native physical-domain Helmholtz assembler for
normal flux. Analytic complex monopole/dipole pressure and RMS power tests cover
phase, work and refinement; the protected FEM helper remains unchanged.

Resolved enclosure geometry now has an independent finite bottom-panel thickness.
Cabinet lowering maps material thickness and places the lower PML beyond it.
Whole-speaker schema 4 records `radial_pml_metric: stretched_radius` and
independent outgoing-sphere/reaction diagnostics. A model-owned cylindrical PML
form stretches the radial volume metric as well as both gradients. The native
quick/normal paths use 36/40 PML layers. Both two-frequency service fixtures now
pass outgoing-work and signed-power checks; scalar-transfer consistency remains
unmet. The separate physical 14/20/28 ladder still fails its declared 1% complex
pressure/load criterion. Bare coarse defaults remain unqualified and can yield
negative power. No physical or L150 qualification follows from these checks.

The corrected operator now lives in the foundation
`sonium_fem::physics::acoustics::pressure::resolved::AxisymmetricPmlHelmholtzForm`
(and its prebaked four-component assembler), which this crate consumes through
`ResolvedAcousticConfig::exterior_pml_regions`. Independent complex-coordinate
monopole weak-form tests converge on radial and upper/lower corner patches; the
previous real-radius metric does not.

The shared `sonium_speaker_contract::resolved_convergence` assessor keeps physical
mesh, PML layers, attenuation and fixed-cell-width thickness ladders separate.
`resolved_pml_convergence` executes a version-bound synthetic prescribed-velocity
template from an exact specification. `tests/speaker-contract/run_resolved_convergence.py`
requires an explicit address-space cap and records child RSS separately. Completed
events/receipt can be packed with the contract example `pack_resolved_refinement`
for read-only native inspection; this archive contains scalar observations, not
full PDE fields. Native campaign execution remains open.

[Current evidence and reproduction](../../../reference/speaker/validation/resolved-convergence-qa-v1/README.md)
retain the failed old operator, successful PML checks, unresolved physical mesh
and near low-frequency failure. [Earlier radiation evidence](../../../reference/speaker/validation/resolved-power-qa-v1/README.md)
remains a historical source-bound receipt. Foundation follow-up is recorded in
[the modeling gap ledger](../../review/fem-for-speaker-modelling.md).


## Explicit physical mesh spacing and sparse references

`ResolvedAcousticConfig::physical_mesh_spacing` defaults to `Uniform`, preserving
historical coordinate arithmetic and mesh fingerprints. `Cosine` concentrates
physical cells at geometry endpoints while preserving region volumes, drive
areas, connectivity and uniform normal PML layers. It is an explicit option;
the native whole-speaker default is unchanged.

`ResolvedLinearSystem::jacobi_sparse_lu_initial_guess` solves a diagonally
congruent copy through existing strict native sparse LU and recovers the original
field. Return that seed to `solve_assembled_with_external_guess` for the unchanged
native acceptance checks. The original matrix and RHS are untouched; zero or
nonfinite scaling is rejected without perturbing a pivot. The diagnostic runner
binds spacing and initialization in the shared specification and producer source.
[The retained investigation](../../../reference/speaker/validation/resolved-mesh-qa-v1/README.md)
separates iterative/pivot/scaling limitations from the unresolved coarse mesh
criterion. Full-band, domain, production-budget and measured qualification remain
open even when an individual reference solve passes.

`CosineExterior` grades only the long homogeneous exterior intervals, preserving
uniform short geometry intervals. This avoids the thin PML tangential strips
created by grading every interval. The measured PML shape ratio falls5.70× at14
cells with unchanged topology; source-bound reference studies keep both families
and their failed criteria separate. `solve_initialization` explicitly distinguishes
native, sparse, matching/equilibrated and Jacobi-scaled reference seeds. The last
uses a copy of the exact native matrix and returns through its unchanged gate.
