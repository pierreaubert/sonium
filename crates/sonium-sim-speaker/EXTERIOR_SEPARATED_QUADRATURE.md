# Explicit separated-pair exterior quadrature

`GalerkinExteriorOperator::build_radiation_consistent_with_pair_quadrature`
accepts an explicit `RadiationConsistentQuadrature` policy for continuous P1/P2
traces. The existing builders retain their fixed-order behavior. This extends
the [quadratic reference](EXTERIOR_QUADRATIC.md) without changing geometry,
source maps, consistent mass, circuit equations or physical acceptance gates.
An explicitly bounded [larger dense reference](EXTERIOR_REFERENCE_CAPACITY.md)
adds a storage ledger and measured-memory qualification while retaining these
quadrature-work limits; default entry points keep their original capacity.

The purpose is to spend singular-integration work where it is needed and make
a higher-order reference affordable within the existing work budget. It is not
an error estimator, an accelerated exterior solver, or a full-band qualification.
The native full-feedback executor is not promoted by this reference alone.

## Explicit rule and actual admission

The requested triangle order remains the near/singular order. For each unordered
pair, compute the Euclidean gap between its axis-aligned geometric bounding
boxes and the larger triangle diameter. The explicit far order is used only if

```
box_gap >= minimum_separation_ratio * max_panel_diameter
abs(k) * max_panel_diameter <= 1
```

Touching panels have zero gap, so self/common-edge/common-vertex charts retain
the near order. The electrical-size guard prevents automatic lowering for
strongly oscillatory panels merely because their boxes are separated. A finite
separation ratio of at least one and a far order between two and the requested
near order are required. This remains a geometric rule whose acoustic error
must be checked independently; the guard is not a proof of a requested tolerance.

The rule applies only to real V/K/H kernels. Each unordered pair still shares
one kernel evaluation; reciprocal V/H scattering and directed K channels remain.
Positive radiation moments use the requested full triangle/angular orders,
and receiver quadrature uses the requested full triangle order. No assembled
load is averaged, resistance clipped, fictitious loss added, or order silently
changed following a failed request.

Before allocating dense V/K/H, the assembler classifies actual pairs, counts an
order histogram and checks

```
real_pair_work = sum(pair_count_at_order * order^4 * basis_factor)
basis_factor = 1 for P1, 4 for P2
```

The pair limit stays 200 million, as does the separate radiation Gram work
limit. The 600-trace-DOF and 1200-panel limits are unchanged. The histogram and
work count travel from core assembly into product diagnostics; the product
layer no longer assumes every pair ran at the same order. Classification has
two bounded O(T²) scans and O(T) geometric storage, without allocating a full
pair-order matrix. These work units are the existing quadrature proxy, not an
exact flop count; wall/child-CPU timings include classification and solving.

## Independent checks and reproduction

The core test checks true box gap, reversed-pair identity, touching exclusion,
electrical-size exclusion and invalid policies. On an independently generated
closed sphere, it checks actual order/work accounting, fixed/separated real
operators and exactly unchanged imaginary radiation moments. Existing P1/P2
restriction, sphere and outgoing-work tests remain required.

The coupled auditor independently reconstructs every pair classification from
raw triangles, including the electrical-size guard at each frequency. It checks
reported histograms and work, all fifteen distinct LF/HF combinations, acoustic/
mechanical/electrical equations, source work and independent outgoing integrals
for every resistance eigenmode at 200/400 m. It compares fixed/separated results
at the same geometry, degree, near order and angular order, then checks the
far-order, near-order and local-mesh refinements separately.

From the outer implementation worktree:

```sh
cargo build --offline --manifest-path sonium/Cargo.toml \
  -p sonium-sim-speaker --example galerkin_passive_reference \
  --example graded_exterior_mesh
python3 tests/speaker-contract/validate_separated_exterior.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/separated-exterior.json
python3 tests/speaker-contract/export_separated_exterior.py \
  /tmp/separated-exterior.json
```

The output directory must be new. An individual passive reference accepts an
optional final pair-policy JSON argument after pressure degree; omission keeps
fixed-order behavior. `exterior-pair-far3-r4.json` requests far order three and
gap/diameter ratio four. Far order four supplies a separate comparison, while
an overly restrictive distance rule and an invalid far order exercise actual
rejection rather than a fallback.

The retained campaign is `reference/speaker/validation/separated-exterior.json`,
with raw stdout/stderr, executable/source/input identities, actual timings,
CSV/SVG/PNG exports and a replay verification report. Earlier fixed-order and
quadratic reports remain historical evidence with their original producer
identities. Passing separated/fixed comparisons is distinct from passing mesh
convergence, full-band/scalable solving, native integration or measured L150
agreement. Original paper-example acceptance requires those applicable gates.

## Retained numerical result

All twelve accepted assembly settings pass every switch combination at
30/42.4264/60 Hz: 180 switch-state evaluations, 540 independent frequency/state
equation checks and 360 eigenmode/sphere work comparisons. Maximum independent
equation residual is below 1.23e-15, reciprocity defect below 5.76e-16, minimum
sampled resistance eigenvalue 7.9556e-6 Pa s/m³, and maximum outgoing-work
difference below 0.0273%. These are consistency checks in the stated domain.

Five matched fixed/separated comparisons cover P1/P2, base and graded geometry,
and near orders four through six. The largest checked channel change is
0.0000769%, below the declared 0.1% comparison target. Raising far order three
to four on the 578-DOF near-order-six mesh changes channels by 0.0000418%.
Those small differences do not establish the absolute accuracy of either solve.

The previously unavailable 578-DOF order-six reference now completes:

| Real pair policy | Work units | Outcome |
|---|---:|---|
| Fixed order six | 215,737,344 | Rejected by unchanged 200-million budget |
| Near six, far three, ratio four | 189,891,864 | Completed; 5,318 far and 36,298 near pairs |
| Near six, far four, ratio four | 193,614,464 | Completed with the same pair classification |

The order-three variant reduces the defined pair-work proxy by 11.98% on that
mesh; this is not a claimed wall-clock speedup. Actual aggregate campaign child
CPU/wall times are 411.34/412.82 seconds. Raw per-case timings are retained.
An excessively restrictive but valid distance rule still rejects this mesh,
and an invalid far order is rejected explicitly. All three raw failed acoustic
requests retain zero accepted frequencies and fifteen rejected states.

The new higher-order result changes channels by 0.1018% against near order five
on the same mesh. The 534→578 DOF comparison at matched near order six still
changes the worst channel by 1.61%, failing the provisional 1% local-mesh target.
The next finer geometric policy still exhausts its budget. The separated-rule
comparison and highest-order availability gates pass; overall refinement
qualification remains incomplete. Native full-feedback and all seventeen
original paper-example acceptance statuses remain unpromoted.
