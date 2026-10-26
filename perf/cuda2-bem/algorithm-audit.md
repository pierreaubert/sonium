# B0 algorithm audit and frozen interpretation

Baseline `7a80679`; current measured diagnostics are in `baseline.json` and raw
`b0-*-*.json`. This audit separates algorithm work, CUDA execution and physical
accuracy. No speedup is inferred from a class name or an allocation reduction.

## TBEM and quadrature

Production TBEM assembles dense O(N²) pair interactions and a combined Burton–Miller
matrix. The CUDA workspace already shares far-panel charts and retains schedules,
geometry and the resident final matrix. Its GEMM block action already exists.
B1 studies chart coverage, shared phase/channel arithmetic, near/self estimator
behavior and frequency schedule changes; it must compare actual integrals at the
same target. Four-point regular quadrature is not equivalent to production charts.
A checked coarse/fine estimator can reject instead of making a questionable timing
row valid. Near-surface field accuracy is a separate budget.

## Hmatrix

Far blocks are UV^T, never UV^H. Hca is a geometric pivot seed plus ACA+ refinement;
it is not nested H2. The public producer builds Octree centers with leaf32/depth8
and interaction threshold1.2, then maps leaf interaction lists into cluster indices.
The baseline harness mirrors this exact producer. MLFMM's leaf lists cannot be
substituted directly because MLFMM accounts self interactions separately.

Near matrices and unresolved rank-cap blocks share the final dense-block vector.
Therefore `rank_stats().saturated_count == 0` alone does not quantify failed
compression: unresolved blocks have already fallen back to dense. Baseline rows
report total dense entries and ranks without inventing a fallback count; B2 owns
new diagnostic separation and ACA variant/recompression investigations.

CPU factors can store scaled c32 values, but CUDA upload widens them to c64.
Baseline CUDA retains forward/T/H orientation copies and per-block projection
scratch. RHS-major then block-major scalar launch loops are the B2 native block
execution opportunity. Output cluster ownership or an explicit reduction is
required when batched blocks overlap.

## MLFMM

Plane-wave diagonal translation is protected by geometric separation and
k*distance>2 guards. Low-k rejected pairs become dense near work. Near-entry
fraction1 and zero actual far translations are direct-algorithm correctness
cases; they cannot validate fast-path accuracy or asymptotic scaling.

The tree currently uses root angular quadrature at every level so inter-level
T/S phase transfer is diagonal on a shared grid. This prevents interpolation
mismatch but increases fine-level work. Order caps and compensated Hankel sums
are protections, not a complete low/high-frequency expansion or wideband proof.
B3 must preserve these and audit far coverage at more than one level.

Initial observed action findings (frozen target1e-3, six probes): sphere1280 kD10
has29328 translations and worst error1.82e-10; gap640 kD10 has4528 and1.18e-5;
separated640 kD10 has4016 and8.79e-2, **fails**. Hmatrix passes those same fixtures.
These are compressed-operator errors relative to production TBEM, not analytic
acoustic field accuracy. The separated failure remains an algorithm gate; do not
loosen tolerance to promote it. See raw rows for exact geometry/k/hashes.

Directional MLFMM prunes cones on the CPU. Its active plans are unsupported by
native CUDA upload. Cone-count/coverage reductions do not establish a supported
phase-separated directional algorithm. Wideband and directional changes require
independent direct probes, heldout geometries, transition/cancellation studies,
and explicit go/no-go outcomes before public selection.

## Time, memory, reuse and selection

Characterization records tree/build setup, dense/Hmatrix/MLFMM action samples,
near entries, translation points, factor bytes and rank distributions. Setup plus
1/10/100 action models are diagnostic; they do not pretend to measure entire
Krylov solves. Preconditioning, iteration counts, certification, source evaluation,
field work and transfers belong in the B4/B5/B6/B7 total certified workflow.

B5 must invalidate topology/geometry, quadrature, near/far lists, cone/order/rank,
k-dependent coefficients, boundary admittance, factors, recycling and field
receiver state separately. A small frequency step does not guarantee a fixed
schedule. Existing GCRO-DR A(k)U refresh is real work; previous-solution warm starts
are a different comparison. Reusing stale factors to make a sweep faster fails.

B7 diagnostic recommendations may show measured setup/action models and exact
admission limitations. Existing N1280 Auto policy and denseCUDA N<1000 remain
separate and unchanged until heldout physical/cost evidence passes promotion gates.

## Frozen error budgets and nonclaims

Use c343m/s, rho1.21kg/m³, exp(-iωt), outgoing exp(ikr)/(4πr), peak phasors and
explicit outward domain normals. Every raw fixture includes actual diameterD,
kD, sqrt(panel area) h distribution and kh. The mesh heuristic h<=wavelength/6
is admission only; no claim of physical error follows from it. Coarse high-k50
rows are deliberately marked underresolved when applicable.

Compression action target1e-3; represented residual1e-8; independent residual1e-3;
complex field/observable target1e-2, absolute errors near nulls normalized to source
scale, phase only above a declared amplitude floor. Mesh, geometry/basis,
quadrature, compression, solver and physical-field errors remain separate.
A manufactured operator probe is not an analytic sphere field reference.

CPU affinity8-11 with four Rayon threads and single BLAS threads is recorded.
The cooperative CPU lock excludes task benchmarks, not unrelated compilation or
other users. Timings under background compilation are characterization only and
must be remeasured interleaved before promotion. GPU lock and compute-process
inspection guard native runs. Hardware counters/occupancy/spills remain null
unless actual profiler output supports them; no launch-count proxy is substituted.

## Integrated outcomes and final evidence

The preceding characterization retains its original source and measurement
scope. Current source/evidence is indexed in `report.md`, `results.json` and
`b7-review-requirements.json`; the original plan hash is unchanged. Current
operator, quadrature and physical evidence are distinct from old all-near or
pre-repair cases. `b7-review-scaling.json` fits fixed-frequency, fixed-leaf baseline
points explicitly as finite-range diagnostics; low-k near storage remains N².

Packed H-matrix and MLFMM constructors are explicit, preserving coefficient
conventions and checked publication. The MLFMM exactly-once partition and
complete quadrature are correctness changes, so accepted timing arms share
those same corrected inputs. Shared/native block actions are not conflated with
the incremental benefit of a block Krylov solver: the best-packed-scalar physical
comparison rejects block GMRES after an 8.24% warm total regression.

The current receiver kernel passes a qualified far-only prepared workflow gate
on sphere and enclosure (about 14% lower warm total). The accurate CPU coefficient
cache wins the physically passing mixed sphere case by 2.31x. Near accuracy,
quadrature cap exhaustion and enclosure trace error remain explicit; none is
hidden behind a fast approximate field action. Repeated-query setup break-even
and retained bytes are reported independently of unmeasured total peaks.

Held-out selection calibration fails its frozen prediction budget, so Auto
thresholds, resource policies and default preconditioners remain unchanged.
High-frequency refinement, nested/directional, QBX and higher-order outcomes are
bounded go/no-go studies, with actual failures and resource limits preserved.
No unimplemented broad accelerator is implied by a class name or local timing.

All final build/test/QA phase fingerprints match current source; required CUDA
execution has no recorded skips. Native verification isolates test cases with
RUST_TEST_THREADS=1 while retaining internal concurrency tests. One unexplained
default-parallel compute SIGSEGV and four nonreproducing debugger runs remain
documented in `b7-compute-parallel.md`, without attributing a baseline or driver
cause from incomplete evidence.
