# P3.5/P3.6: internal Arnoldi graph replay — no-go

Both eligible graph layouts were implemented, executed, numerically checked,
and measured. Neither improves the declared 1024-row f64/c64 regime by 10%.
**Production graph complexity was removed.** Public sessions retain the
accepted nongraph CUDA2 GMRES path; no graph opt-in or automatic dispatch is
added to the production workspace.

The retained prototype is `perf/cuda2/p3-graphs-experiment.rs`, its CUDA source,
independent tests, and a manual ignored unit benchmark in adjacent `p3-graphs-*`
files. `gmres.rs` includes it only under `cfg(all(test, feature="cuda"))`.
There is no new public feature, production graph state, required SDK, or CPU
build dependency. Production GMRES workspace/test/kernel files are byte-for-byte
restored to the experiment parent `2e332f4`.

Source commits: initial prototype `fdaa10f`, production cleanup `7d35c81`.
The shared private-capture dependency is P1 `6566092` (local cherry `9300a43`).
`p3-graphs-provenance.json` records the executed source revision, the tracked
one-annotation diff, exact source/kernel/executable SHA256, and build profile.
Original example measurements `p3-graphs-1024.json` corroborate the result;
**current authoritative samples are `p3-graphs-retained-1024.json`**, rerun
from the final retained test-only release executable.

## Evaluated candidates and ownership

- **Per-index:** 100 prepared graphs for restart capacity100; each contains
  both CGS2 projection/update passes, norm, Givens/control, and normalization:
  seven arithmetic kernels. Projection grids have exactly j+1 blocks.
- **Masked:** one fixed-capacity graph containing the same arithmetic plus
  a guarded device-index advance: eight kernels. Projection launches capacity
  blocks; blocks above active j return uniformly before any CTA barrier.
  Every indexed wrapper rejects j>=capacity before indexing basis/Hessenberg.

All vector/basis/scalar/control storage is internal to the workspace. Graphs
capture **no external RHS/output/operator/preconditioner**. A/P applications
and the two-int per-step status observation remain outside capture. True
residual certification remains outside the projected recurrence and is also
checked independently by a host CSR product for every timed solve.

The capture path uses P1's isolated private capture stream and prevalidated
raw u64 device addresses extracted before capture. Concurrent submissions on
the ordinary backend stream cannot enter the captured graph. Replay/upload
use the original execution stream, ordering A/P -> internal segment -> status
observation. Graph handles remain private and are the first workspace field,
so they drop before kernel handles, stream ownership, or referenced buffers.
Buffers cannot resize; mutable workspace access serializes preparation/replay.
P1 separately tested same-backend concurrent foreign cuBLAS submissions.

Both graph kinds use identical arithmetic wrappers to the uncaptured prototype.
The comparator uses raw pointer arguments too, isolating graph replay from
argument-event-tracking changes. It is not generic host-control GMRES. Graph
replay preserves the same intermediate global-memory traffic; only submission
and control scheduling change. Masking adds an index kernel and idle blocks.

## Reuse, configuration, quota, and stopping proof

The graph cache key contains exact tolerance bits, total iteration budget, and
layout; dimensions/type/restart/stream are fixed by workspace construction.
Mismatched controls select checked uncaptured execution. A complete new graph
set is staged and uploaded before publication; partial capture failure never
publishes a partial cache. Backend pending failures retain their existing
reusable/terminal contract.

The tests exercise both graph layouts with real and complex variable
preconditioning, restart capacity7 with more than seven iterations, changed
RHS, zero RHS, warm guesses, new fixed-pattern numeric operators, changed
budget/tolerance, then reuse of the old exact-key cache. Reuse is asserted to
avoid recapture. Initialization resets the private active index every restart
and RHS. Replaying a graph after convergence preserves the complete four-int
terminal control record. Later kernels check terminal/cycle state before
mutation/division; norm may write isolated scratch. Last-j normalization can
write only V[restart].

A graph-count budget rejects preparation before capture; workspace allocation
and the extra four-byte index use MemoryPool. Capture allocates no extra
explicit solver buffers. Quota failure, count rejection, failed capture
cleanup, private graph release, and final pooled reservation refund are tested.
Driver graph/stream/module metadata is opaque and is **not** falsely counted
as pooled buffer bytes. The prototype records driver free-memory snapshots,
process RSS snapshots, graph counts, and preparation time separately.

## Matched measurements

RTX PRO 6000 Blackwell; driver610.57.04 / CUDA13.3. One shared GPU lock covers
all samples. The pre-run query found no active compute processes. Fixed
1024x1024 CSR, identity right preconditioner, double arithmetic, restart/total
budget100, tolerance1e-8. f64 is the deterministic nonsymmetric tridiagonal
fixture; c64 is the lossy indefinite Helmholtz chain. Every solve resets to
zero; no warm-start or algorithmic/precision change is hidden in timings.

Each type has one separate first solve per path, then **3 interleaved rounds
of 10 samples per path**. Bootstrap intervals use 10,000 paired round-stratified
resamples, seed20261025. All 186 samples pass independent true-residual and
normwise backward-error certification. Timings include matched solve/terminal
synchronization, exclude final download (reported separately), and report the
same true-residual target.

| dtype | path | warm median ms | speedup vs plain [95% CI] | decision |
|---|---|---:|---|---|
| f64 | uncaptured | 2.52694 | 1.000 | comparator |
| f64 | per-index | 2.52351 | 1.0014 [0.9997,1.0038] | no-go |
| f64 | masked | 2.62598 | 0.9623 [0.9606,0.9646] | no-go |
| c64 | uncaptured | 11.33585 | 1.000 | comparator |
| c64 | per-index | 11.32170 | 1.0012 [0.9980,1.0097] | no-go |
| c64 | masked | 11.57219 | 0.9796 [0.9772,0.9877] | no-go |

Iterations are identical: 17 f64 / 42 c64. Warm device allocations are zero.
Per-index lowers recorded kernel-or-graph submissions from130 to28 (f64) and
305 to53 (c64), but actual custom arithmetic kernels remain130 /305. Masked
executes147 /347 custom arithmetic kernels because of the extra index stage.
The benchmark distinguishes graph submissions from actual arithmetic kernels;
vendor-internal kernels are not counted as custom launches. D2H control bytes
and A/P work remain unchanged. These observations support the negative
whole-solve decision; they do not claim a profiled dominant bottleneck.

### Setup and memory scopes

| dtype | layout | graph count / arithmetic nodes | graph capture+upload ms | process RSS delta |
|---|---|---|---:|---:|
| f64 | per-index | 100 /700 | 6.85976 | +2,183,168 bytes |
| f64 | masked | 1 /8 | 0.11435 | +53,248 bytes |
| c64 | per-index | 100 /700 | 2.94195 | +8,192 bytes |
| c64 | masked | 1 /8 | 0.20178 | 0 at snapshot granularity |

The first f64 per-index preparation observed a 69,206,016-byte device-free
memory decrease. Later snapshots were unchanged. These process/driver deltas
include lazy loading, driver caches, and allocator granularity: they are **not
an exact isolated graph-metadata allocation**, and unchanged snapshots do not
mean zero metadata cost. One private capture stream is retained per graph.

Full workspace+JIT+graph preparation wall times are also retained in raw data:
f64 plain35.779ms/per-index36.466ms/masked35.469ms; c64
30.013ms/31.958ms/31.768ms. All workspaces are prepared in one process before
first-solve sampling, in plain/per-index/masked order. Therefore these are
observed setup stages, not independent-process cold-start speedup claims;
shared lazy/JIT caches can affect attribution. First solve remains a separate
row. Neither graph has a statistically credible warm saving, so no defensible
setup break-even repeat count is reported. No benefit is claimed at repeats
1/10/100 simply from reduced submission counts.

Both layouts are no-go for this declared regime. A lazy subset of per-index
graphs could lower setup but cannot turn the measured <1% uncertain warm
change into the 10% target. Masked setup is small, but its warm solve regresses.
The result does not prove graphs can never help other operators or sizes; it
does reject automatic production expansion from this experiment.

## Reproduction and validation

From the implementation worktree, with a task-local target/TMPDIR:

```sh
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo test -p sonium-compute --features cuda --lib --release \
  cuda_resident_arnoldi_graph_benchmark --no-run --offline
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  CUDA2_GRAPH_N=1024 CUDA2_GRAPH_DTYPE=both \
  CUDA2_GRAPH_OUTPUT=perf/cuda2/p3-graphs-retained-1024.json \
  cargo test -p sonium-compute --features cuda --lib --release \
  cuda_resident_arnoldi_graph_benchmark --offline -- --ignored --nocapture --test-threads=1
python3 perf/cuda2/p3-graphs-analyze.py perf/cuda2/p3-graphs-retained-1024.json
```

The exact executed release binary was
`target/release/deps/sonium_compute-fcefdc9cd2bb2e80`; its hash is recorded.
The final current-tree runtime sequence held the GPU lock and ran:

```sh
env SONIUM_REQUIRE_CUDA=1 "$binary" cuda_resident_gmres --nocapture --test-threads=1
env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool memcheck --error-exitcode 99 \
  "$binary" cuda_resident_gmres --nocapture --test-threads=1
env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool synccheck --error-exitcode 99 \
  "$binary" cuda_resident_gmres --nocapture --test-threads=1
env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool racecheck \
  --kernel-name 'regex=gmres_|regression_divide' --error-exitcode 99 \
  "$binary" cuda_resident_gmres --nocapture --test-threads=1
```

All **6 tests passed**, including all five existing production numerical
regressions and the retained graph reuse test. Unfiltered memcheck and
synccheck report zero errors. Custom-filtered racecheck reports zero hazards;
full-program vendor race freedom is not claimed (prior cuSPARSE reports are
separate). The ignored benchmark was explicitly invoked and passed.

CUDA/CPU checks and focused Clippy ran successfully. Broader Clippy test output
contains existing warnings plus the shared P1 helper's unused warning on this
branch (the separate P2 migration uses it in integration); the retained raw-CSR
fixture's deliberate tuple complexity has an explicit lint expectation.
No sanitizer or timing process remains active. No application graph comparison
is promoted: the negative whole-solve gate leaves public execution unchanged.
