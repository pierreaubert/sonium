# Sparse interior FEM and measured refinement limits

The linear native resolved-interior path uses Sonium's existing real supernodal
sparse LU with COLAMD ordering and strict partial pivoting. It no longer
allocates a dense pressure matrix. This enables actual uniformly refined
canonical chamber/bore meshes; it does **not** establish acoustic convergence
or remove bare-cavity poles.

Affine quadratic pressure, its exact source integration and native field
retention are documented in [INTERIOR_QUADRATIC.md](INTERIOR_QUADRATIC.md).
P2 uses existing nested-dissection ordering to stay inside the same fill bound.

## Equations and bounded work

The rigid lossless P1 Helmholtz matrix `K - k²M` is exactly real. For unit real
inward volume flow, the RMS pressure response is purely imaginary under
`exp(+iωt)`. The implementation checks that the assembled matrix is exactly
real, solves its real system, restores the imaginary pressure, then evaluates
the residual using the original complex CSR matrix. It does not discard
nonzero imaginary coefficients, add a diagonal shift/damping, symmetrize the
raw maps or clip work. Up to three residual corrections target 1e-11 when
attainable; the unchanged 1e-8 true residual, continuity and reciprocity gates
decide admission.

Per connected chamber, input bounds are 50,000 pressure nodes, 250,000
tetrahedra, 2.5 million CSR nonzeros and 32 source patches. Factor fill is checked
**after** factorization against 50 million stored entries. These bounds do not
promise universal peak memory, cancellation latency or desktop throughput.
The native result retains at most four million complex pressure samples and
60,000 combined geometry nodes. Interior boundary previews allow 100,000
triangles; the existing exterior 20,000-triangle limit is unchanged.

The backend comparison uses the actual 37,093-node, 191,232-tetrahedron bass
cavity at 120 Hz with all three source right-hand sides. Local factor timings
were about 76 s for complex simplicial LU, 45 s for complex supernodal LU and
9 s for real supernodal LU. Residuals and within-family field comparisons pass
1e-8 by wide margins. The runs overlapped other local work, so these are
backend-selection measurements rather than general speedup or release claims.
See `reference/speaker/validation/interior-sparse-backends.json` and its raw
configurations/data. Both CLI examples remain direct uses of existing solver
APIs; no solver-core implementation was changed.

## Actual refinement evidence

`interior-refinement-real.json` retains five actual native jobs over the same
17 linear frequencies, 30–510 Hz. Each point is independently checked against
full sparse monolithic P1 FEM/circuit equations, including every nodal pressure,
source flow, driver current, node voltage, wire and source branch. The reference
assembles P1 matrices from raw tetrahedra and source weights from raw faces.
Sparse COO insertion avoids SciPy LIL block assignment's dense conversion.

| Family | Pressure nodes | Tetrahedra |
| --- | ---: | ---: |
| 24-sided circles, refinement 0 | 992 | 3,480 |
| 24-sided circles, refinement 1 | 6,235 | 27,840 |
| 24-sided circles, refinement 2 | 43,403 | 222,720 |
| 48-sided circles, refinement 1 | 11,227 | 50,880 |
| 96-sided circles, refinement 1 | 21,211 | 96,960 |

The fixed-polygon sequence preserves fluid volumes and all interface areas
while halving the maximum tetrahedral edge at each step. The circle sequence
changes both polygon geometry **and** its corresponding FEM discretization;
it cannot isolate geometric error while fixed-shape acoustic convergence is
incomplete. The report keeps these sequences separate.

All 85 independent equation/field comparisons pass: maximum flow disagreement
is 4.204e-12, pressure-field disagreement 2.011e-10, full equation residual
1.082e-11 and independent power closure below 7.544e-14 W. This establishes
implementation agreement on each supplied mesh, not mesh accuracy.

**The all-observable/all-frequency 1% convergence gates fail.** At 120 Hz,
refinement 1→2 changes left-port volume flow by 5.764e-6 m³/s (7.207%) and
woofer rear pressure by 0.544 Pa (16.686%), although terminal impedance changes
only 0.00229 Ω (0.0673%). Larger differences occur elsewhere, including near
response zeros. Pointwise relative errors use the fine sample as denominator;
the report also retains absolute differences. A smooth terminal-impedance
curve does not qualify the port or interior fields.

The CSV/SVG/PNG/PDF and hashed export manifest retain these failures. The plots
join saved samples; they do not establish frequency interpolation or resolve
every resonance. Further interface/junction resolution through local or
higher-order refinement, and pole-robust coupling, remain required. No original
paper example or measured-speaker gate is promoted.

## Optional conforming geometry grading

`CanonicalInteriorMeshConfig.local_refinement` adds bounded local P1 refinement
after the layered mesh is built. Omitting it preserves previous serialized
settings and mesh fingerprints. It does not use the mesher's selected-cell red
refinement API: that path does not propagate the face closure needed here.

The product adapter bisects an entire global edge star, including every incident
tetrahedron and boundary triangle. One shared midpoint splits each parent into
two positive, half-volume children. Boundary orientation, typed patches and
markers survive; final face ownership and closed boundary edges are checked
before publishing the mesh. Volume and every named patch area must agree with
the original polygonal domain within 1e-9. Midpoints preserve the actual polygon,
full bore, tube wall and solid exclusions; they do not improve circle accuracy.

The requested size at position `x` is
`min(max_edge_m, min_interface_edge_m + growth_rate * distance(x, features))`.
An edge uses the smallest target at its endpoints and midpoint. Original boundary
segments at source/patch transitions and sharp sensitive-solid/tube corners
define the feature distance field. A normal change above 45 degrees selects tube
lips and solid corners while avoiding every join of the 24-sided tube polygon.
This is geometry grading, not a residual-based acoustic error estimator or a
general mesh-quality optimizer. Priority and tie-breaking are deterministic.

Node, tetrahedron and bisection budgets are hard limits. Exhausting one while
an edge exceeds its target returns `resolution not reached`, with no partially
refined result admitted. Diagnostics retain original counts, feature segments,
actual bisections, final edge/target maximum and volume/area changes. Listed axial
planes describe the base extrusion; local midpoint nodes need not lie on them.

`interior-graded-meshes.json` retains actual mesh profiles and rejected budgets.
`interior-graded-system.json` checks actual native sweeps against independently
assembled full circuit/FEM equations, compares successive graded meshes, and
retains comparisons with the historical uniform level-2 result under its original
executor identity. These reports keep equation agreement separate from the
unchanged all-frequency/all-observable 1% convergence gate.

| Graded profile | Global/interface target (m) | Nodes | Tetrahedra |
| --- | --- | ---: | ---: |
| graded0 | 0.16 / 0.04 | 9,260 | 42,184 |
| graded1 | 0.12 / 0.025 | 16,161 | 75,026 |
| graded2 | 0.09 / 0.015 | 31,070 | 146,572 |

All three use growth 0.75 and the original 24-sided geometry. All 51 independent
full-equation comparisons pass: maximum flow disagreement 9.600e-13, field
disagreement 1.129e-11, equation residual 5.906e-12 and power closure below
4.859e-14 W. The finer 0.07 / 0.01 m request is rejected after 49,000 bisections:
its bass mesh has 49,835 nodes and 239,262 cells but an edge/target ratio still
1.00258. It is retained as failed resolution, not an admitted acoustic result.

**Both admitted graded convergence comparisons still fail.** At 120 Hz, graded1
to graded2 changes left-port flow by 1.159e-6 m³/s (1.484%) and woofer rear
pressure by 0.0982 Pa (2.932%); terminal impedance changes 0.00620%. Across all
seventeen samples the largest relative differences for these three quantities
are 34.66%, 46.11% and 1.353%, respectively. The curves and complete CSV tables
are exported as `interior-graded-system.{png,svg,pdf,curves.csv,differences.csv}`.
Smaller selected differences than the uniform sequence do not establish an
asymptotic error bound or resolve high-frequency resonances. Acoustic error
estimation/higher-order resolution and pole-robust coupling remain open.

The explicit `native-interior-graded-demo.json` recipe enables the finest admitted
profile and all seventeen frequencies. The native property editor exposes its
global/interface sizes, growth and work budget with transactional validation and
undo/redo. Enabling/disabling the optional policy through a general study-creation
UI remains separate app work.

The reviewed native graded capture retains 31,070 nodes, 146,572 tetrahedra and
17 solved frequencies (68/68 work units). Its full saved pressure fields and
impedance agree exactly with the independently checked graded2 job. The real
240 Hz phase 45/225-degree views use one shared pressure range; reopen at 30 Hz
RMS reuses the same result without another solve. This is initial Linux workflow
evidence, not acoustic or general platform qualification. The evidence auditor
checks current producers/raw files/exports and identical physical product,
drive/grid/switch inputs against the historical uniform baseline.

Run the bounded mesh profile before the acoustic qualification, from the outer
worktree (build `canonical_interior_mesh` and `speaker-product-worker` in `sonium`):

```sh
python3 tests/speaker-contract/profile_graded_interior.py --mesh-executable sonium/target/debug/examples/canonical_interior_mesh --project reference/speaker/l150/native-interior-fine-demo.json --output reference/speaker/validation/interior-graded-meshes.json
python3 tests/speaker-contract/validate_graded_interior.py --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/native-interior-fine-demo.json --profile reference/speaker/validation/interior-graded-meshes.json --baseline reference/speaker/validation/interior-refinement-real.json --output reference/speaker/validation/interior-graded-system.json
```

`export_graded_interior.py` creates the saved-sample figure and complete tables;
`audit_graded_evidence.py` verifies the retained current graded/native/export
identities. The native capture metadata's visual-review flag is updated only
after inspecting its actual images, not by a successful process exit.

## Native field scaling

The native viewer caches each prepared pressure scene by immutable input,
frequency, display domain, section position and phase settings. Camera redraws
do not regenerate tetrahedral sections. Result refresh or pending edits clear
the cache. The reader admits bounded files up to 128 MiB, reads a result once
for summary and decoding, and avoids trying Driver Lab/radiation decoders on a
known interior study. The interior decoder takes ownership of its JSON value.
This admits the actual approximately 82 MiB fine 17-frequency artifact, which
exceeded the previous 32 MiB reader limit. It is not a universal large-artifact
streaming implementation; chunked/streamed data and broader UI parity remain
open.

The refined/fine native recipes are explicit assumptions. See the native
capture reports for actual selected mesh sizes and inspected frequency/phase
controls; these are initial Linux workflow checks, not cross-platform or
complete app qualification.

## Reproduce

Build in the nested Sonium workspace, then run from the outer worktree:

```sh
cd sonium
cargo build -p sonium-sim-speaker --bin speaker-product-worker --example interior_sparse_backends --example interior_real_sparse_backends
cd ..
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_interior_refinement.py --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/native-interior-system-demo.json --output reference/speaker/validation/interior-refinement-real.json
MPLCONFIGDIR=/tmp/speaker-refinement-matplotlib OPENBLAS_NUM_THREADS=1 python3 tests/speaker-contract/export_interior_refinement.py --report reference/speaker/validation/interior-refinement-real.json --output-prefix reference/speaker/validation/interior-refinement-real
```

`--reuse-native` independently rechecks completed raw jobs under the exact saved
executor and input identities, then runs missing cases. It does not reuse old
numerical comparisons. A separate checkpoint is explicitly incomplete until
the final report is written. The initial slow complex-simplicial trial and its
interruption are retained in `interior-refinement-raw`; it is not a completed
refinement qualification. Historical reports retain their executed identities.
