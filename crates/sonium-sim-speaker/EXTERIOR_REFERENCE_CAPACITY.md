# Explicit dense-reference capacity and cached geometric refinement

`GalerkinExteriorOperator::build_radiation_consistent_reference` accepts a
`GalerkinExteriorReferenceConfig` with degree, quadrature and explicit
`RadiationReferenceLimits`. Existing builders retain their 600-trace-DOF and
1200-panel envelope. The new reference path is for independently checked finer
studies; it is not the native product executor or a scalable/full-band solver.

## Capacity, planned payload and measured memory

The explicit dense path permits at most 900 trace DOFs and 1800 panels, staying
below the repository's 1000-DOF threshold for mandatory accelerated BEM storage.
The pair and radiation Gram budgets remain 200 million work units each. Larger
capacity does not imply higher quadrature orders or a different far-pair rule;
each request still has to satisfy the actual work bounds.

`RadiationReferenceLimits::check_capacity` checks the requested envelope and
plans dense storage as

```
planned_bytes = 16 * n_trace_dofs² * sizeof(Complex64)
```

Sixteen complex dense blocks conservatively cover kernels, consistent mass/
Schur maps, factorization and temporary solves. The maximum declared payload
budget is 256 MiB. At 600/900 DOFs, the ledger is 92,160,000/207,360,000 bytes.
Mesh/source arrays, allocator/runtime overhead and process memory are separate;
this is not a claim that the operating system enforces a total RSS limit.
The campaign therefore records actual per-process peak RSS independently.

The product checks geometric capacity first and complete trace/storage capacity
before constructing quadratic midpoint coordinates. The core rechecks declared
capacity and actual pair/Gram work before dense kernel allocation. Diagnostics
retain admitted limits, actual trace size, planned payload and storage budget.
Requests exceeding defaults, hard limits, declared storage, pair work or Gram
work fail explicitly. No request silently changes degree, angle/triangle order,
separation policy or geometry.

## Exact size-field caching

The geometric refiner still uses the same original source triangles and physical
size field. Edge targets are the minimum over both endpoints and midpoint;
longest-edge propagation and conforming shared-edge bisection are unchanged.
Geometry and the size field stay fixed during one call, so original vertex and
edge samples need not be recomputed after each bisection.

The refiner now caches vertex targets and active-edge targets by stable node/
edge identity. A new vertex gets its own exact sample; a bisected parent edge
is removed from the cache. New edges are evaluated on first use. This preserves
the original criterion and floating-point selection sequence rather than using
interpolation or an approximate distance field. Resource exhaustion still
returns no partial successful mesh and never mutates the input.

For F original source triangles, V original vertices, E original edges and B
bisections, feature-distance work is bounded by `F * (V + E + 5 B)` under this
algorithm. The 100-million distance-work cap remains. Geometric preprocessing
accepts explicitly requested envelopes up to 900 vertices/1800 panels; existing
policy files keep their original bounds. This does not automatically admit the
resulting mesh to any solver or qualify its acoustic accuracy.

Independent Python checks reconstruct point-to-triangle distances and every
edge target, verify the final maximum ratio and work bound, and retain the
existing parent containment, source-area, volume and manifold checks. A retained
old-policy mesh must be exactly identical to its historical geometric artifact;
only its distance-evaluation count changes.

## Reproduction and qualification boundary

From the outer implementation worktree:

```sh
cargo build --offline --manifest-path sonium/Cargo.toml \
  -p sonium-sim-speaker --example graded_exterior_mesh \
  --example galerkin_passive_reference --example galerkin_sphere_reference
python3 tests/speaker-contract/validate_reference_envelope.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/reference-envelope.json
python3 tests/speaker-contract/export_reference_envelope.py \
  /tmp/reference-envelope.json
```

The output directory must be new. The passive example accepts an optional
reference-limits JSON after its optional pair-policy argument (`-` means no
separated rule). Without that final argument it uses the original entry points.
The sphere example accepts optional limits after pressure degree. The limits
document names trace/panel capacities and planned dense storage bytes explicitly.

The retained campaign is `reference/speaker/validation/reference-envelope-v2.json`.
It records raw stdout/stderr, GNU time peak-RSS files, timings and executable/
source/input/auditor identities. It checks an enlarged analytic sphere, the
actual coupled three-driver/two-port fixture, all fifteen switch combinations,
source work, outgoing eigenmodes and planned storage. Near, far, angular,
geometric and P1/P2 comparisons remain separate. Scientific exports retain
their numeric sources and repeatable identities.

Independent norm calculations can round differently when a panel pair lies
exactly on a separation threshold. The audit records a 32-epsilon relative
roundoff band for that geometric classification: definitely near/far pairs
remain fixed, and reported counts must lie inside the possible threshold-tie
range. Executed histograms still determine exact work and the unchanged budget.
The ambiguous pair count is retained for every frequency. Physical residual,
reciprocity, passivity, source-work and outgoing-power gates are unchanged.
The first attempt's exact-histogram audit failure is retained separately;
its raw numerical outputs were not relabelled as a completed qualification.

Small successive changes do not establish absolute error. A cross-space
comparison can expose an error hidden by one graded sequence, and a failed
higher-order or finer-mesh request stays visible. Full-band stabilization,
accelerated operators, native full-feedback integration, physical losses and
measured L150 validation remain separate work. All original paper-example
acceptance gates remain authoritative.

## Retained results

The cached old-policy mesh is exactly identical to its retained geometry and
maximum edge/target ratio. Actual feature-distance evaluations fall from
35,710,920 to 87,360. This is a work-count comparison, not a general solve-speed
claim; the bisection/edge scans and acoustic solves still have their own costs.

Fourteen accepted coupled settings pass all fifteen switch combinations at
30/42.4264/60 Hz: 210 state evaluations, 630 independent frequency/state equation
checks and 420 eigenmode/sphere work comparisons. Minimum sampled resistance
eigenvalue is 8.5902e-6 Pa s/m³; maximum equation residual is below 1.33e-15,
reciprocity defect below 2.24e-15, and outgoing-work difference below 0.0263%.
Independent quadratic source-work reconstruction agrees within 2.87e-16.

The quadratic ladder reaches 578/678/726/774/830/870/894 trace DOFs. Its final
two all-channel changes are 0.7593% and 0.2430%, below the provisional 1% target.
The finest near-order four→five comparison changes channels by 0.2612%; far-order
three→four and separation-ratio three→four change them by 0.0001531% and
0.0001057%. Angular order six→eight on the 578-DOF baseline changes channels
by less than 2.70e-11% in this low band.

**Overall acoustic convergence remains unqualified.** The independent P1
698→894-DOF comparison changes channels by 1.275%, and the 894-DOF P1/P2
comparison changes them by 3.014%. The latter uses different triangulations
and near orders on the same physical polyhedral geometry; it is a consistency
comparison rather than an absolute reference. A passing final quadratic sequence
does not resolve that disagreement. The next requested geometric policies and
the finest higher near/angular orders remain unavailable under their bounds.

The largest measured native-process RSS is 108.87 MiB, below the separate
256 MiB observation check. Actual campaign child CPU/wall sums are
711.31/714.03 seconds. These observations are distinct from the planned dense
payload, and do not establish a product-wide memory guarantee. All five failed
acoustic requests retain zero accepted frequencies and fifteen rejected states,
covering default capacity, declared storage, invalid capacity, pair-work and
Gram-work rejection. Default P2 sphere refinement still rejects 642 trace DOFs;
the explicitly enlarged sphere completes and reduces analytic impedance error
from 5.070% to 1.328%, with receiver error below 0.0580%.

The complete rerun retains 34 process outputs, timing/RSS records, source and
audit identities. The first exact-histogram audit failed on five far-pair count
differences among 543 separation-threshold ties; its frozen producers and raw
outputs are preserved in `reference-envelope-attempt1.failure.json` and its
associated directory/log. The revised full campaign records the explicit
roundoff classification band without changing any physical acceptance gate.
Independent replay and repeated scientific exports pass. No original paper
example or native full-feedback capability is promoted by this evidence.

## Observable-label correction

The 3.014% P1/P2 channel is aperture-average loading pressure, not receiver
pressure. The historical `front_pressure` comparison reads the network’s
`exterior_pressure_rms_pa` map, which stores `Z Q` on source patches. Keep that
failed loading comparison and the original numeric artifacts unchanged. Actual
2 m receiver fields require a separate observation operator `H Q`; see
[EXTERIOR_COHERENT_RECEIVERS.md](EXTERIOR_COHERENT_RECEIVERS.md).
