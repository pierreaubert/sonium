# P2 prepared real CUDA PCG candidate

> Safety revision: whole-iteration graph capture described in these historical
> B/C measurements was removed. Current PCG captures only custom phases on a
> private preparation stream; vendor SpMV stays outside the graph. See
> `p2-safe-graphs-report.md` and `p2-safe-graphs-results.json` for current
> evidence. P2-A host-controlled vector-fusion rows remain benchmark evidence.


## Handoff

Base `203e9a0` (P1 integrated on committed main). Implementation `2718379`;
shared registration `ece4afa`. Ownership: new `cuda/pcg_fused.rs`,
`cuda/kernels/pcg_fused.cu`, `tests/cuda_pcg_fused.rs`,
`examples/cuda2_pcg.rs`, and `perf/cuda2/p2-*`. No change to generic PCG dispatch.
The final evidence commit also corrects benchmark telemetry labels: aggregate
transfer/launch/synchronization totals are null because existing counters omit
vendor scalar readbacks and graph-expanded launches.

`CudaPcgPrepared<'pool,T>` owns a moved `PersistentDeviceCsr`, solution/RHS,
Jacobi inverse, six f64 scalar slots, the shared four-i32 control ABI, and
three f64 partials per 256-vector-element block. New persistent scratch is
quota-accounted through the existing `MemoryPool`. A private graph is declared
before every dependency and never exported. Mutable reset/solve/refresh methods
serialize use; the graph is dropped before any failed or successful refresh.
The existing matrix/vendor allocations preserve their existing accounting.

API for P7 storage inside the existing public session:

```text
try_new(pool, owned_matrix, inverse, tolerance, max_iterations, replay)
try_reset(rhs_host, optional_guess_host)
try_reset_device(rhs_buffer, optional_guess_buffer)
try_solve() -> CudaPcgOutcome
try_copy_solution_into(existing_resident_output)
try_download_solution(existing_host_slice)
try_refresh(fixed_pattern_values, inverse)
```

`CudaPcgOutcome.status` is device termination, with recurrence residual norm;
**it is not independent certification**. Public-session result certification
must still evaluate the physical matrix independently before publishing success.
A completed solve is required for output access. Invalid RHS/reset/refresh hides
prior results. Shape/type/layout changes require a new preparation; no stale
capture survives a failed refresh. Configuration changes also require preparation.

## Arithmetic and capture

Fused x/r/Jacobi/z plus partial rho/norm; separate global finalization;
fused direction update. The f64 candidate keeps ordinary f64 arithmetic. The
f32 candidate widens dot/scalar accumulation to f64 and must be reported as a
separate arithmetic mode; it has correctness coverage, not matched promotion.
Complex scalars return checked `Unsupported` and retain existing PCG fallback.

The physical operator must be admitted SPD by the caller, as for existing PCG.
Positive finite inverse entries are checked at preparation/update. Device scalar
phases reject nonpositive curvature, zero/negative rho before division, and
nonfinite arithmetic. No absolute value hides curvature. Norms use max-scaled
sum-of-squares in blocks and a separate finalization; representable Euclidean
norms do not overflow merely from squaring large components. Dot overflow or
underflow to invalid rho terminates explicitly; this is not a universally scaled
PCG recurrence. No cross-block spin barriers or concurrent control writers.

cuSPARSE SpMV preprocessing is warmed outside capture. The existing checked
capture helper captures one complete iteration. On convergence/breakdown, every
later scalar/update phase guards control before divisions or mutation; vendor
SpMV writes isolated q scratch. Only a four-i32 control observation returns each
iteration; six final scalars return once at termination. No projection/vector
readbacks, device allocations or staging allocations occur in warm iterations.
Host callbacks/observers are unsupported by this explicit candidate, so existing
paths remain necessary where those semantics are required.

P2-A and P2-B are measured together versus the unfused host-scalar solver;
results do not attribute the combined gain to vector fusion alone. P2-C is the
same fused/device-scalar arithmetic with graph replay enabled. P2-D custom
SpMV+dot was not pursued: cuSPARSE remains the reference physical operator and
large-vector reduction overhead is already a limiting cost. Guarded chunks are
not promoted; one iteration per observation preserves prompt stopping.

## Measurements

RTX PRO 6000 Blackwell; actual GPU execution outside the device-hiding sandbox.
`p2-gpu-processes.csv` contains the idle-process inspection before final timings.
The shared lock covered all cases and interleaved rounds. f64 screened 1D Poisson
uses diagonal 3, offdiagonals -1, fixed modular exact-solution/RHS construction,
Jacobi inverse 1/3, zero guess, tolerance 1e-8, maximum 200. Fixture hashes and
independent CPU CSR true residual/backward error appear in every raw file.

Thirty warm samples per mode (three interleaved rounds of ten) follow one warmup
per mode. Outer wall-timing synchronization boundaries match. Every candidate
reset and solve is timed; candidate additionally pays a resident RHS copy. Final
output download/CPU certification is outside solve timing for every mode and
reported separately. No previous solution becomes the next initial guess.

| Rows | Baseline ms | Fused/device ms | Graph ms | Graph speedup |
|---|---:|---:|---:|---:|
| 1,024 | 2.6611 | 1.7641 | 1.6452 | 1.618x |
| 10,000 | 2.9662 | 2.8810 | 2.7847 | 1.065x |
| 100,000 | 3.2392 | 14.0947 | 14.1421 | 0.229x |

Paired-bootstrap 95% speedup intervals (10,000 resamples, fixed seed):
1,024 `[1.6135,1.6226]`; 10,000 `[1.0638,1.0674]`;
100,000 `[0.2283,0.2294]`. These describe this run, not application generality.
All modes use 19 iterations at 1,024 and 18 at larger sizes; all rows pass the
same independent 1e-8 residual gate. Warm telemetry reports zero device and host
staging allocation operations. Counter limitations are explicit in the driver;
GPU graph nodes, vendor hidden scalar transfers, bandwidth, register pressure,
occupancy and device memory peaks require profiler evidence and remain unknown.

Initial `p2-v1-*` retained the accurate but expensive hypot reduction tree:
1024 fused/graph ~2.06/2.11ms; 10k ~4.50/4.42ms; 100k ~28.2/28.1ms.
Replacing repeated hypot with stable scaled-sum reduction improved this candidate
but did not rescue the large regime. These superseded rows are diagnostic only;
their original telemetry fields are tracked backend counters, not total traffic.

**Recommendation:** retain an explicit small-system candidate; do not enable
broad default dispatch. The 1,024 synthetic case passes the local performance
gate; 10k misses the 10% gate and 100k is rejected. Application-derived SPD
comparison and tests immediately around any dispatch threshold remain P7 gates.
No f32 default promotion, complex optimization, or AMG/ILU fusion is claimed.
Baseline cold setup was not isolated equivalently in this driver, so setup
penalty/break-even is null; candidate compile/scratch/preprocess/capture times and
first solves are separate raw fields. Numeric-refresh correctness is tested but
refresh timing is not claimed. True setup amortization remains an integration
gate; no warm speedup implies a one-off application wall-time improvement.

## Validation and reproduction

Run from this task worktree (or after integration). Keep build outputs and
`TMPDIR` under the worktree to avoid the full `/tmp` filesystem.

```bash
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo check -p sonium-compute --offline
TMPDIR="$PWD/target/tmp" cargo check -p sonium-compute --features cuda --offline
TMPDIR="$PWD/target/tmp" cargo clippy -p sonium-compute --features cuda --lib --test cuda_pcg_fused --example cuda2_pcg --offline
TMPDIR="$PWD/target/tmp" cargo test -p sonium-compute --features cuda --test cuda_pcg_fused --no-run --offline
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-compute --features cuda --test cuda_pcg_fused -- --test-threads=1
TMPDIR="$PWD/target/tmp" cargo build -p sonium-compute --features cuda --example cuda2_pcg --release --offline
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 1024
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 10000
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg 100000
python3 perf/cuda2/p2-analyze.py
```

CPU-only check, CUDA check and focused Clippy passed (one pre-existing
`block_krylov.rs` unfulfilled lint expectation). Three forced CUDA tests pass:
f32/f64, tail 1027, graph/uncaptured, repeated RHS, zero/initial convergence,
nonzero warm start, one-step solve, max/zero budgets, negative curvature,
nonfinite host input, finite extreme norms with explicit dot-overflow status,
complex rejection, quota failure, invalid refresh rejection and successful
recovery/recapture. Memory and synchronization sanitizer runs each pass all three
tests with `ERROR SUMMARY: 0 errors` (`p2-memcheck.log`, `p2-synccheck.log`).
Actual commands used the compiled test binary printed by `cargo test --no-run`:

```bash
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool memcheck --error-exitcode 99 target/debug/deps/cuda_pcg_fused-528a8bb9148e477b --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 compute-sanitizer --tool synccheck --error-exitcode 99 target/debug/deps/cuda_pcg_fused-528a8bb9148e477b --test-threads=1
```

Raw artifacts, exact samples and deterministic summary code accompany this report.
No cross-architecture SIMD path was changed; no cross-architecture speedup claimed.
