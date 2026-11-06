# Canonical chamber meshes and native inspection

`canonical_interior_mesh` lowers the existing canonical spatial-input contract
into separate conforming meshes for every chamber. Each result uses the existing
`ProductInteriorMesh` and typed boundary registry, with stable driver/port IDs,
indexed additional port mouths/walls and named solid exclusions. No new project
format or FEM implementation is introduced.

The bounded family covers axis-aligned box envelopes/exclusions, front/back
driver interfaces and straight circular front ports. It requires disjoint
planar feature projections; other layouts return a named unsupported-lowering
error. The older product geometry families remain available through their own
APIs. They cannot silently accept these meshes as a single-cavity/single-port
model: coupling constructors and reference-evidence binding reject that mix.

A shared constrained planar partition uses Sonium's polygon triangulator.
Extrusion includes every physical solid-depth plane, tube inner end, cavity
front plane and exterior mouth. Consistent edge diagonals split the prisms
into tetrahedra. The full front-wall passage remains in each bore; the outer
mouth stays at z=0 while the supplied driver rear interfaces stay at their
actual cavity faces. Named exclusions remain excluded fluid regions.

The builder checks full-face fluid connectivity, closed boundary incidence,
outward winding, positive tetrahedral volumes, source planes/centroids/areas
and total volume against the independently predictable polygonal geometry.
Twenty-four-sided circles have a reported 1.1384% area deficit. Actual source
areas are retained; no volume-equivalent cylinder, single equivalent port,
missing-face repair, nominal-area substitution or pressure field is invented.
Minimum tetrahedral volume and actual maximum edge length are reported.

`uniform_refinement_levels` subdivides planar triangles and depth intervals
while preserving the original aperture polygons. This gives a fixed-domain
three-dimensional mesh sequence. Increasing `circle_segments` instead changes
the circular-geometry approximation; these two effects must be reported
separately. Rectangle edge/depth policies are feature controls, not a guarantee
that every interior edge meets a wavelength target. Frequency/mesh convergence
and physical applicability still require qualification.

The assumed reference has 835/99/58 nodes and 2988/336/156 tetrahedra in its
bass/mid/HF domains. Uniform refinement gives 5303/605/327 nodes and exactly
eight times as many tetrahedra, preserving polygonal air volumes and source
areas. A separate 48-sided geometry sequence reduces circular faceting error.
These are actual reference outputs, not universal size estimates.

The existing lossless interior operator now admits 1024 nodes to cover the
835-node paired-port reference; one dense complex matrix at the cap is 16 MiB.
Its residual/continuity/reciprocity gates are unchanged. At 30/42.4264/60 Hz it
returns all three chambers' full mutual loads and retained unit-inward-flow
nodal fields. These are component reference maps, not the loaded crossover
response. Undamped cavity poles and dense reference limits still apply.

Reproduce from the outer worktree:

```sh
cd sonium
cargo build -p sonium-sim-speaker --example canonical_interior_mesh --bin speaker-product-worker
cargo test -p sonium-sim-speaker --lib canonical_interior_mesh::tests
cargo test -p sonium-mesher --lib
cd ..
python3 tests/speaker-contract/validate_canonical_interiors.py --example sonium/target/debug/examples/canonical_interior_mesh --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/interior-geometry-demo.json --output reference/speaker/validation/canonical-interiors.json
```

The replay independently clips complete projected tetrahedra against the
declared solid/port polygons, verifies physical depth planes and topology,
integrates volumes and aperture coverage, then rebuilds the baseline P1 FEM
with NumPy. All mutual matrix entries and unit-flow nodal fields are checked
at all nine chamber/frequency cases. The refined meshes establish geometry
preservation; refined acoustic convergence is not claimed. Raw meshes, fields,
operator checks, measured component build times and hashes are retained.

Workbench's **Show interior fluid** control invokes the real product worker
`preview --interior` path. It shows actual fluid-mesh boundaries with named
parts in canonical coordinates and retains normal camera, wireframe, picking
and display clipping. The view selector belongs to viewer state; it does not
change the scientific project or selected study's physics. Responses bind
both the exact input hash and requested view. The preview opens no job store
and does not solve pressure. The inspected Linux capture and executable/input
identities are in `native-canonical-interiors.json`/`.png`.

The original shared polygon triangulator exposed an eager `then_some` indexing
bug when edge recovery encountered a one-owner boundary edge. Lazy return-value
construction fixes the panic without changing recovery criteria. Its regression
and the full mesher library suite pass.

## Loaded rear-fluid circuit and pressure reference

`interior_system::PreparedCanonicalInteriors` now prepares the complete rear
FEM maps and unit fields on a passive study's grid, then reuses them across
matching switch studies. Product hash, exact driver/port and chamber order,
actual patch areas, mesh fingerprints, full fluid volumes, medium and grid
remain in the returned load. At most 64 frequencies and existing per-chamber
dense limits are admitted. Native `ResolvedInterior` studies now call this
library path through the product worker. Selecting an existing lumped study in Workbench still runs its
original lumped rear model.

The circuit adapter uses `Qin = −Qout` and adds the full raw rear impedance
matrix to the mechanical/acoustic equations. It replaces **all** chamber
compliance and complete port physical-length/internal-end inertance. The
FEM includes the bores through the outer baffle plane. Default exterior loads
are full complex baffled-piston self impedances, including port outer-mouth
reactance. Optional full exterior feedback uses the unchanged strict exterior
admission gates and requires zero inner end corrections. No bore or junction
mass is added twice. The known lossless rear map has a separate strict
reciprocity/skew-Hermitian identity check; it does not relax exterior resistance
passivity. Raw roundoff work is retained in the power ledger without clipping.

Aperture pressures remain interface averages; `chamber_pressure_rms_pa` is the
actual volume mean of the computed FEM field. Port velocity uses actual
modeled mouth area, reported as `outlet_area_m2`; diaphragm mechanics retain
physical Sd. Coupled nodal fields use the circuit's solved coherent flows,
not independently prescribed driver velocities. The retained data binds each
field to the exact prepared mesh and source order.

`interior-system-demo.json` is an explicitly assumed, bounded 30/60/120 Hz
version of the fifteen-switch recipe. Independent sparse monolithic equations
retain every cavity pressure DOF, aperture flow, driver current, circuit node
voltage, ideal wire and amplifier branch. All 45 cases match the condensed
Rust solve: maximum flow error 7.35e-13, current error 6.32e-13, pressure field
error 3.35e-11 and independent equation residual 2.64e-12. Independent power
closure is below 4.43e-14 W. These values qualify this component comparison,
not the physical geometry, LF acoustic refinement or a hardware replica.

Reproduce from the outer worktree:

```sh
cd sonium
cargo build -p sonium-sim-speaker --example canonical_interior_system
cargo test -p sonium-sim-speaker-modeling --lib passive_system::tests
cd ..
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_interior_system.py --example sonium/target/debug/examples/canonical_interior_system --project reference/speaker/l150/interior-system-demo.json --output reference/speaker/validation/interior-system.json
```

The JSON report retains all 45 comparisons and hashes of its raw coupled
fields/maps/mesh, project, source, executed binary and reproducer. The full
monolithic NumPy/SciPy reference assembles its own P1 matrices and aperture
weights from raw tetrahedra/faces, evaluates independent Bessel/Struve exterior
self loads, and checks pressure/flow phase, actual area, port pressure matching
and physical work. It does not consume the condensed Rust matrix as a model.

## Native resolved studies and saved pressure sections

The portable `ResolvedInterior { system_study_id, mesh }` study requires
`distributed` enclosure fidelity and an enabled lumped passive-circuit
dependency. It requires all explicit chamber/rear-interface/tube geometry and
2..=64 frequencies; cyclic, missing, disabled or incompatible dependencies are
rejected. The schema routes it to the product worker and rejects legacy
single-driver lowering. The existing job supervisor admits its exact immutable
snapshot, owns cancellation and terminal publication, and persists progress
for actual completed chamber-frequency solves and field reconstruction.

`evaluate_canonical_interior_study` retains the exact named boundary mesh,
positive volume tetrahedra, contiguous chamber node ranges, raw nodal fields,
full network and rear loads, source/volume/mesh identities and basis residual/
continuity/reciprocity checks. The portable result validator checks resource
bounds, point/mesh identities, finite fields, positive tetrahedra and matching
fluid volumes. Cancellation is checked before preparation and between bounded
chamber/frequency work; no partial valid result is published.

Native Workbench offers **Run resolved interior**, mesh settings alongside the
dependency's drive/grid/switch editor, saved boundary or X/Y/Z volume sections,
frequency selection, RMS magnitude/instantaneous phase, a shared physical Pa
range, phase steps, plane position, camera fit and picking. Sections interpolate
complex pressure at actual tetrahedral edge intersections. Their P1 centroid
values use `abs(P_rms)` or `sqrt(2) Re(P_rms exp(i phase))`. Shared tetrahedral
face sections are deduplicated. Plotting runs no FEM solve, and pending edits
hide old fields. Reopening completed results preserves the scientific data.

The native recipe `native-interior-system-demo.json` includes all fifteen
resolved switch studies. `native-interior-system.json` retains their actual
worker executions and 45 independent full monolithic comparisons, with the
same numerical bounds as the library reference above. `native-interior-pressure`
JSON/PNG/result/status/input snapshot artifacts retain actual native button
admission, 30 Hz RMS, 60 Hz instantaneous phases 45/225 degrees and reopen
without a new job or result rewrite. This is initial Linux native evidence,
not a cross-platform or broad parity qualification.

A robust solver near undamped cavity poles, refined acoustic convergence,
full-band resolution, wall motion, flares, distributed diaphragms, strict
five-source exterior feedback and measured-speaker validation remain open.
All original paper example gates remain pending.


## Sparse scaling and unresolved acoustic convergence

The current interior path uses real supernodal sparse LU with strict pivoting;
the earlier dense caps above describe historical component evidence. Current
bounds admit 50,000 pressure nodes/250,000 tetrahedra per chamber and the actual
43,403-node uniformly refined three-chamber study. See
[INTERIOR_REFINEMENT.md](INTERIOR_REFINEMENT.md) for the exact equations,
resource bounds, backend measurements and 85 independent monolithic checks.
The fixed-polygon and circle/mesh 1% convergence comparisons **fail**, including
port-flow and rear-pressure differences within the LF band. Those failures
remain visible in the data and exported figures; no acoustic or paper gate is
promoted. Local/higher-order refinement and pole-robust coupling remain open.
