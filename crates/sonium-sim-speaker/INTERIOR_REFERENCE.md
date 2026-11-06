# Finite reference coupling at bare-cavity poles

The resolved speaker path now has an optional finite reference-effort basis.
It closes the same passive circuit and physical front loads without first
inverting the bare Neumann cavity. Reference resistance is canceled
algebraically; it is not lining, physical damping or a shifted Helmholtz matrix.
The original raw inward-flow basis remains the default for compatibility.
Neither representation establishes mesh accuracy.

## Sonium

Let A = K − k²M, B contain the normalized actual patch basis integrals, and Q
be **outward** source volume flow. Prepare the augmented block

```
A p + iωρ B Q = 0
R Q − Bᵀp = h
```

R is a positive diagonal reference resistance, defaulting to ρc/Apatch. Solve
once per unit reference pressure effort h to retain outward mobility G, full
nodal pressure and volume-average pressure. The extra unknown count is the
number of source patches, not another pressure mesh. Actual P1/P2 integration,
source areas, complete bores and source identities come from the shared existing
geometry/assembly validation. The reference acts on patch-average pressure and
uniform patch flow; it is not a pointwise Robin boundary assumption.

The physical acoustic/mechanical system obeys `T Q − Bᵀp = g`, where T includes
actual front radiation and mechanical impedance and g is motor force divided by
nominal diaphragm area. Eliminating only the small reference interface gives

```
h = g − (T − R) Q
[I + G (T − R)] Q = G g
p = P_reference h
```

No inverse of bare A or of G is required. G can have zero eigenvalues at a
bare-cavity pole. The circuit still solves its original loaded MNA equations.
The reference formulation composes with a full exterior matrix when that matrix
passes the unchanged reciprocity/passivity checks. It does not bypass the
unresolved negative mode in the current five-source exterior BEM candidate.

The portable load point explicitly selects `reference_mobility` and leaves bare
impedance/pressure-per-inward-flow arrays empty. Empty impedance means that
representation is unavailable, not zero cavity loading. The new handoff records
positive reference resistances, outward mobility and pressure-per-effort maps.
A point cannot declare both representations. Legacy points omit the optional
field. `CanonicalInteriorMeshConfig.reference_mobility` defaults to false and is
omitted when false, preserving old project serialization.

### Checks and bounded work

For H = sqrt(R) G sqrt(R), a lossless cavity obeys
`H + H† = 2 H†H`. Reciprocity is checked on `S = I − 2H`, whose natural power-wave
scale is unity even when the entire mobility vanishes. Dividing a reciprocity
error by a near-zero G would create an artificial failure at a fully coupled
multiple pole. Both scattering reciprocity and the reference energy identity
retain a 1e-8 gate, without projection, symmetrization or clipping.

Integrated continuity uses `iω∫p/(ρc²) = −sum(Q)` and normalizes by actual flows
plus the declared unit-effort characteristic flow 1/R. This remains meaningful
when Q vanishes at a pole. Coherent interface pressure is `R Q − h`; volume mean
pressure uses the actual signed P1/P2 integrals. Reference resistance does not
appear as a physical loss in the power ledger. Circuit KCL/coupling, source power,
physical boundary work and closure gates remain unchanged.

Existing strict-pivot complex supernodal LU with nested-dissection ordering
solves the augmented sparse block. Pressure limits remain 50,000 nodes and
250,000 cells per chamber, up to 32 local sources and 2.5 million solved-matrix
nonzeros. The 50-million-entry factor-fill check still occurs after factorization;
these are not universal peak-memory or latency guarantees. Diagnostics declare
`unit_reference_effort_pa`; their operator nonzero count includes the augmented
flow rows/columns. Raw inward-flow diagnostics retain their old input meaning.

This is a rigid, lossless, uniform-source-patch tier. A truly undamped mode
orthogonal to every source can still make the complete physical problem
nonunique. The reference does not add distributed absorption to conceal that
condition. Calibrated lining, wall motion/loss, spatial driver motion and broader
scale/runtime qualification remain separate work.

### Evidence

Two independent analytic element tests cover actual poles. The right P1
tetrahedron has a coupled eigenvalue k²=80; its unit-effort pressure is exactly
[3,−1,−1,−1] Pa with zero flow. A regular P1 tetrahedron has a threefold k²=5 pole;
three source faces span that eigenspace. Its whole mobility is zero while every
independent pressure effort has a unique finite pressure field. Tests check
reference-choice invariance near/at poles. A separate full mutual-exterior/circuit
test checks resistance factors 0.01, 1 and 100, and rejects invalid references,
energy and continuity. No physical source/load is replaced with a reference loss.

Actual retained worker evidence includes:

- 51 full independent FEM/circuit comparisons over seventeen frequencies,
  30–510 Hz: raw P1, finite-reference P1, and finite-reference P2. Raw/reference
  P1 complex observables agree within 3.027e-12. P2 enrichment differences remain
  visible and do not pass the original 1% approximation gate.
- 45 additional coarse-P2 reference checks across all fifteen switch settings at
  30/60/120 Hz, with all nodal fields and circuit unknowns independently checked.
- A source-coupled bass mode computed independently from the actual coarse K/M
  pair: eigenvalue 8.14654974455 m⁻², frequency 155.812074035 Hz, normalized eigen
  residual below 5.257e-14. The finite-reference worker passes all three full
  monolithic comparisons at that frequency and its neighbors. The matched raw
  inverse job fails with a zero pivot at pressure column 834. That failure payload
  is retained rather than suppressed. The numerical target has finite precision;
  the analytic element tests separately establish known exact pole limits.

Across these 99 comparisons, maximum flow disagreement is 1.595e-12, full field
error 3.134e-11, monolithic equation residual 7.539e-12 and power closure below
6.834e-14 W. The eigenproblem uses a declared deterministic start seed. Raw source,
input, result, failed-job diagnostics and actual executor identities are retained
under `interior-reference-system`, `interior-reference-poles` and
`interior-reference-switches`. Independent checks build full equations from raw
geometry and do not use the condensed reference map as their reference solution.

All seventeen original paper-example statuses remain pending. This fixes an
artificial elimination singularity in the checked scope; it does not qualify the
mesh, the full exterior load, physical loss models or measured-speaker agreement.

## Native app

The same resolved-interior study has a transactional **Reference mobility
coupling** property. The saved field viewer and phase controls consume the same
portable nodal pressure data. The caption identifies reference cancellation;
physical pressure units, phase convention and fixed cross-frequency Pa scale
are preserved. Existing projects keep their default raw basis.

Two explicit assumed-product recipes are supplied:

- `native-interior-reference-demo.json`: seventeen frequencies, 992 pressure
  nodes, three chambers and two bores, completing 68/68 work units.
- `native-interior-reference-pole-demo.json`: the targeted coarse bass mode and
  its two neighboring frequencies, completing 12/12 work units. Recompute the
  eigenfrequency when changing geometry or mesh settings; this number is not a
  measured L150 resonance or a paper comparison target.

Reviewed real native captures retain the reference setting, RMS/phase views,
opposite phases and reopening without another solve or result rewrite. Both
captures' full pressure arrays and impedance match the independently checked
worker results exactly. The pole view shows a finite standing-wave pressure field
near 155.812 Hz, not a divergent bare-cavity unit-flow map. These are initial Linux
workflow checks, not complete cross-platform or three-app-merger qualification.

## Reproduce

Build matching worker binaries in the nested `sonium` workspace and the native
app in `apps/speaker-workbench`. From the outer worktree:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_reference_interior.py --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/native-interior-fine-demo.json --baseline reference/speaker/validation/interior-refinement-real.json --output reference/speaker/validation/interior-reference-system.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_reference_poles.py --worker sonium/target/debug/speaker-product-worker --seed-result reference/speaker/validation/interior-reference-system-raw/reference-linear.result.json --project reference/speaker/l150/native-interior-fine-demo.json --output reference/speaker/validation/interior-reference-poles.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_reference_switch_states.py --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/native-interior-system-demo.json --output reference/speaker/validation/interior-reference-switches.json
```

The exporter creates complete curves/difference CSV and PNG/SVG/PDF.
`audit_reference_evidence.py` checks current producers, raw files, 82 independent
reference-energy identities, switch coverage, reviewed native field bindings and
exports. Visual-review flags require inspecting the actual captured images; a
successful capture process alone is not a rendering review. Cached Cargo
dependencies permit the harness checks with `--offline` when registry DNS fails.
