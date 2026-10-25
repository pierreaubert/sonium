# P2 safe private capture and partial-graph reevaluation

Implementation `0e1c9fd`, based on integration `2e332f4`, depends on P1 private
capture API `6566092`. The local dependency cherry-pick was `1ca7573` and is not
part of the P2 handoff. Shared backend code belongs to P1.

## Safe ownership and execution

`CudaPcgPrepared` no longer captures on the shared backend stream. Preparation
warms cuSPARSE on that ordinary stream and extracts all private allocation
addresses before capture. Each address has checked element/byte extents and the
owning stream identity. Cudarc `SyncOnDrop` address guards are acquired and dropped
outside private capture, on the original stream. The callback receives only raw
u64 address values and scalar launch arguments; no `CudaSlice` can introduce an
event edge to the shared stream while capture is active.

P1 creates a fresh unexposed capture stream in the same context. PCG captures
only custom dot, alpha finalization, fused vector updates, beta/convergence
finalization, and direction update. The callback does not allocate, synchronize,
use vendor handles, launch on another stream, or expose/retain its stream.
Every pointer/function is owned by this prepared object. Graph is its first field
and drops before all dependencies; mutation/replay requires mutable ownership.
All actual graph replay, graph upload, ordinary vendor use and allocation
retirement are ordered on the original backend stream. No public PCG API became
unsafe and no exclusive-pool precondition was added.

On every iteration, cuSPARSE SpMV is submitted normally before the graph. Its
shared vendor handle is never rebound to the private capture stream. The graph
therefore covers a **custom-kernel segment**, not a complete iteration. Reuse and
numeric refresh retain their prior invalidation behavior: graph is discarded
before values/inverse mutation; failed refresh disables solving/output access;
successful refresh reconstructs the private graph before the next reset.

The new five-test suite includes the prior f32/f64 numerical, tail, scale,
quota, convergence/breakdown, RHS reuse and refresh checks. It additionally:

- Continuously copies unrelated buffers through the same backend during eight
  constructor/refresh/solve cycles, checking exact foreign-buffer contents and
  independent physical residuals. A stop-on-unwind guard prevents worker hangs.
- Runs two workers concurrently preparing and solving distinct retained CSR
  systems through the same pool/backend, with separate independent residual
  checks. No unsafe Send/Sync declarations or public raw-pointer escape is used.

These tests complement P1's direct capture-isolation/error/unwind tests. Private
buffer ownership and stream ordering provide the lifetime/aliasing argument;
a stress test alone is not a proof of race freedom.

## Current timing evidence and selection

Actual CUDA execution under the shared lock, after inspection showing no other
GPU compute process (`p2-safe-graphs-gpu-processes.csv`). Identical f64 screened
Poisson fixtures, RHS, Jacobi inverse 1/3, zero guess, tolerance 1e-8 and budget
200. Three interleaved rounds of ten warm samples per mode follow one warmup.
Reset is inside timing for every mode. Candidate RHS copy costs remain included.
Outer synchronization boundaries match; final download and independent CPU CSR
true residual/backward error are outside each solve timing and checked per row.
No graph-era historical speedup is reused as evidence for this revision.

| Rows | Baseline ms | B: no graph ms | C: private custom graph ms |
|---|---:|---:|---:|
| 512 | 2.640345 | 1.584199 | 1.589248 |
| 1,024 | 2.665228 | 1.760301 | 1.782422 |
| 10,000 | 2.983328 | 2.882512 | 2.835378 |
| 100,000 | 3.166253 | 14.105593 | 14.135780 |

All modes take 19 iterations at 512/1024 and 18 at 10k/100k and satisfy the
independent residual target. B remains a warm small-system candidate against
the unfused baseline. C has no >=10% incremental gain over B and is slightly
slower in the small public regimes. **Recommendation: use B (`replay=false`) for
public small PCG; retain C only as an explicitly selected experiment.** Public
application and repeated-solve gates must be rerun after dispatch is changed.
No broad optimization is promoted at 10k/100k.

Current metadata separates candidate preparation and first solve. B/C preparation
was approximately 24/20 ms at each shape; it includes NVRTC/module, scratch,
vendor preprocessing and graph construction where applicable, excluding matrix
upload. B is prepared before C, so compiler/driver cache order prevents treating
that difference as a matched cold graph construction penalty. First solves and
all raw samples are retained. Break-even repeat count and opaque driver-owned
graph/stream resource bytes are null. Warm allocation counters remain separate
from opaque graph metadata. No missing total launch/transfer/synchronization or
memory measurement is reported as zero.

`p2-safe-graphs-results.json` contains all twelve summaries, fixture/raw hashes,
paired-bootstrap intervals against baseline and B, validation metadata and the
explicit partial-graph contract. `p2-safe-graphs-analyze.py` is deterministic and
refuses to summarize missing successful sanitizer logs. Historical P2 reports
are marked superseded for graph execution; their data files are preserved.

## Validation and commands

CPU/CUDA checks and focused Clippy pass (only the existing `block_krylov.rs`
unfulfilled-lint expectation). Forced CUDA runs all five tests, including shared
backend concurrency, without skips. Memory, synchronization and custom-filtered
race diagnostics are captured in `p2-safe-graphs-{memcheck,synccheck,racecheck}.log`.
All five tests pass under each tool: memcheck and synccheck each report zero
errors; filtered racecheck reports zero hazards, zero errors and zero warnings.
The numerical kernels and reduction barriers were not changed by this migration.

```bash
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo check -p sonium-compute --features cuda --offline
TMPDIR="$PWD/target/tmp" cargo clippy -p sonium-compute --features cuda --lib --test cuda_pcg_fused --example cuda2_pcg --example cuda2_pcg_vector --offline
TMPDIR="$PWD/target/tmp" cargo test -p sonium-compute --features cuda --test cuda_pcg_fused --no-run --offline
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-compute --features cuda --test cuda_pcg_fused -- --test-threads=1
TMPDIR="$PWD/target/tmp" cargo build -p sonium-compute --features cuda --example cuda2_pcg --release --offline
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 512
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 1024
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 10000
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 100000
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool memcheck --error-exitcode 99 target/debug/deps/cuda_pcg_fused-528a8bb9148e477b --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool synccheck --error-exitcode 99 target/debug/deps/cuda_pcg_fused-528a8bb9148e477b --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool racecheck --kernel-name 'regex=pcg_(dot|vectors|direction|finalize).*' --error-exitcode 99 target/debug/deps/cuda_pcg_fused-528a8bb9148e477b --test-threads=1
python3 perf/cuda2/p2-safe-graphs-analyze.py
```
