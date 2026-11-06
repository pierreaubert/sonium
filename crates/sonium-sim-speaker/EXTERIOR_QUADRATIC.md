# Continuous quadratic exterior reference

`GalerkinExteriorOperator::build_radiation_consistent_quadratic` adds continuous
quadratic pressure and auxiliary traces to the bounded exterior reference.
Geometry remains affine Tri3: source polygons, surface normals, areas and volume
do not change merely because the trace order changes. This extends the
[shared-radiation formulation](EXTERIOR_RADIATION.md) and composes with
[conforming feature grading](EXTERIOR_REFINEMENT.md).

This is an opt-in numerical reference, not the native product executor.
An optional [separated-pair quadrature policy](EXTERIOR_SEPARATED_QUADRATURE.md)
can reduce real-kernel work while retaining requested near/radiation orders;
fixed-order requests remain available for independent comparison.
Rigid surfaces, low-band evidence, single-layer interior resonances, dense
scaling and receivers outside the surface bounding box remain limitations.
Neither trace order nor a successful conservation check establishes full-band
accuracy or agreement with an actual L150.

## Trace, mass and source work

Each panel has six trace addresses ordered `0, 1, 2, 01, 12, 20`. Original
vertices retain their coordinates and addresses; each shared geometric edge
gets one shared midpoint trace address. These midpoint coordinates describe
the trace interpolation, not additional geometric triangles.

For barycentric coordinates lambda, the shape functions are

```
phi_i = lambda_i (2 lambda_i - 1), i = 0, 1, 2
phi_ij = 4 lambda_i lambda_j, ij = 01, 12, 20
```

Use the consistent polynomial mass in `C = M/2 - K`. A positive tensor
Gauss rule integrates the degree-four mass polynomial exactly on each affine
triangle. Uniform-source integration is also exact: vertex shape integrals
vanish, and each edge shape integrates to `panel_area/3`. Thus the source map
uses zero vertex weights and `panel_area/(3 * source_area)` edge weights.
Its transpose returns the same work-conjugate aperture-average pressure.
Equal weighting of six nodes or a lumped mass would change this problem.

The core V/K/H operators use the same quadratic shapes for both pressure and
auxiliary traces. Real kernels share one unordered panel-pair sweep. Quadratic
surface curls are linear; their single-layer moments are obtained by the exact
restriction of the already computed quadratic moments, avoiding another Green
kernel sweep. Imaginary kernels retain the positive shared radiation Gram
construction. The reciprocal Schur solve and field representation remain

```
t = inverse(V) C p
S = -H + C^T inverse(V) C
S p = -i omega rho B Q
p(receiver) = Double(p) + Single(t)
```

The BEM convention is exp(-i omega t); public product pressure/flow use RMS
exp(+i omega t), through conjugation without a sqrt(2) conversion.

## Basis consistency and self quadrature

Continuous linear shapes are barycentric coordinates. The older generic TBEM
`mesh::basis_values` linear branch uses shifted discontinuous shapes
`2 lambda_i - 1/3`. Those are different bases. The new
`continuous_triangle_trace_values` helper explicitly evaluates continuous P0,
P1 or P2 shapes and is used by radiation moments and receiver reconstruction.
It returns a fixed stack array; inactive entries are zero.

The original exterior builder now reconstructs its continuous P1 pressure with
these shapes too. Its prescribed flux remains panelwise constant; it is not
replaced by an auxiliary nodal trace. A static linear-harmonic Green-identity
test checks that field reconstruction independently of the coupled circuit.
Historical reports retain their original build identities.

On a self panel, directed singular quadrature is not automatically symmetric
at finite order. Taking its upper triangle separately in different bases broke
the exact P1-to-P2 restriction check. The shared-radiation path now evaluates
the reciprocal product

```
(phi_i(x) phi_j(y) + phi_j(x) phi_i(y)) / 2
```

inside self-panel quadrature, before matrix assembly. This defines one
symmetric bilinear quadrature consistently across the bases. The existing
directed primitive remains available to its other users. No assembled load
is symmetrized, and no negative resistance eigenvalue is clipped.

Tests prolong P1 nodal functions exactly into P2, checking `P^T A_P2 P = A_P1`
for V, K and H; compare the quadratic imaginary kernels with direct integration;
check exact simplex mass moments, source weights and shared-edge admission;
and retain the independent outgoing-work and sphere limits.

## Admission and reproduction

The limit remains 600 trace DOFs, not 600 geometric vertices. Closed genus-zero
triangulations have `N_P2 = N_vertices + N_edges = 4 N_vertices - 6`.
Admission counts the actual mesh rather than assuming this topology. Geometry
validation precedes trace construction, and excessive trace count is rejected
before allocating midpoint coordinates. The 1200-panel limit is unchanged.

Triangle order is 2–10 and angular order 2–24. Fixed-order real-pair work is
`T(T+1)/2 * triangle_order^4 * 4` for P2, reflecting 36 versus nine local
basis products. Its limit remains 200 million, as does the radiation Gram
work limit. No request silently changes order or reverts to P1. Diagnostics
identify geometric vertices, trace DOFs, pressure degree and actual work.

From the outer implementation worktree:

```sh
cargo build --offline --manifest-path sonium/Cargo.toml \
  -p sonium-sim-speaker --example graded_exterior_mesh \
  --example galerkin_sphere_reference --example galerkin_passive_reference
python3 tests/speaker-contract/validate_quadratic_exterior.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/quadratic-exterior.json
python3 tests/speaker-contract/export_quadratic_exterior.py \
  /tmp/quadratic-exterior.json
```

The output directory must be new. Raw stdout/stderr, executable and producer
source identities, inputs, timings and independent auditor identities are
retained. The campaign checks geometry and shared-edge trace layout, independently
reconstructs `B^T p`, evaluates every LF/HF state, and compares all resistance
eigenmodes against independent 200/400 m outgoing pressure integrals. It also
records failed finer geometry and quadrature requests. Refinement comparisons
include load, aperture-average loading pressure, port flow, driver velocity and terminal
impedance, rather than relying on electrical impedance alone.

The retained report is `reference/speaker/validation/quadratic-exterior.json`;
CSV, SVG, PNG and a deterministic export manifest accompany it. Its actual
refinement gates determine the reported status. Original paper-example
acceptance, native full-feedback promotion, scalable/full-band exterior
solving and measured-replica validation remain separate requirements.

## Retained results and next numerical requirement

Twelve accepted assembly settings pass all fifteen switch combinations over
30, 42.4264 and 60 Hz: 180 state evaluations and 540 independent frequency/state
checks. The minimum sampled resistance eigenvalue is 7.9556e-6 Pa s/m³;
the largest independent coupled equation residual is below 1.02e-15.
All 360 eigenmode/sphere work comparisons pass, with a maximum difference
of 0.0273%. Independently reconstructed quadratic source work agrees within
2.31e-16 relative to the retained load. These are consistency observations,
not complete acoustic error bounds.

Quadratic graded meshes have 322, 406, 438, 474, 534 and 578 trace DOFs.
They preserve the original source polygons. The canonical base geometry has
274 quadratic DOFs. At matched 274 DOFs, the P1 uniformly refined and P2 base
cases differ by 6.15% in the largest checked channel; their geometric meshes
and quadrature orders differ, so neither supplies an absolute error estimate.

Observed local-refinement changes are nonmonotonic. The 474→534 DOF comparison
changes the tweeter self-load by 2.39%, even though the coupled pressure changes
only 0.0335%. The 534→578 comparison changes its largest load entry by 0.526%
but aperture-average loading pressure by 1.68%. Both fail the provisional 1% all-channel target.
Refining the global geometry with the same local policy changes checked
channels by only 0.0292%; that does not resolve the failed local comparisons.
Matched-mesh quadrature changes are 0.363% for base order 6→8 and 0.0929%
for 534 DOFs at order 5→6.

The finest completed mesh needs 215,737,344 basis-weighted work units at
order six and is rejected against the unchanged 200-million cap. A still
finer feature policy exhausts its geometric budget. Uniform refinement of
the base quadratic trace would require 1090 DOFs and is rejected before
frequency solving. Raw failures retain all fifteen rejected states.

Sphere refinement reduces P2 impedance error from 19.02% to 5.07%, similar
to P1 on the same faceted geometries (18.71% to 5.01%). Raising trace degree
alone does not cure the geometry error in that test. The next requirement
is an affordable, independently qualified refinement/scaling strategy that
resolves every source-load and receiver channel, rather than another trace
order increase or promotion based only on conservation. All original paper
examples remain pending.

## Observable-label correction

The historical comparison key `front_pressure` is the network’s aperture-average
loading pressure (`Z Q`), not remote microphone pressure. Earlier prose called
that channel receiver pressure; the 1.68% comparison above is an aperture-load
comparison. Historical JSON and producer identities remain unchanged. Actual
receiver transfer (`H Q`) and cancellation diagnostics are documented separately
in [EXTERIOR_COHERENT_RECEIVERS.md](EXTERIOR_COHERENT_RECEIVERS.md). This correction
does not remove the failed aperture gate or qualify overall convergence.
