# P2-A: separately evaluated host-controlled vector fusion

> Safety revision: whole-iteration graph capture described in these historical
> B/C measurements was removed. Current PCG captures only custom phases on a
> private preparation stream; vendor SpMV stays outside the graph. See
> `p2-safe-graphs-report.md` and `p2-safe-graphs-results.json` for current
> evidence. P2-A host-controlled vector-fusion rows remain benchmark evidence.


Base `b2bb2c71636bf217942b28f3c77525f8c4ce1bb7` from the integration worktree.
Code commit `3565238` adds only a benchmark example and its private CUDA/Rust
helpers; no production API, generic backend contract, or dispatch changes.
Minor comment placement corrections accompany the evidence commit. Read the
machine-readable `p2-vector-results.json` (`rows`: 12 matched summary rows).

## Candidate and numerical contract

The f64 host-controlled candidate fuses x/r/Jacobi/z updates with partial rho
and stable norm production, and fuses the direction update. It reuses the actual
v2 PCG vector source, adapting its alpha access to a direct CUDA launch argument
and omitting device-control guards. Initial r=b is admitted specifically because
this benchmark uses a zero starting guess. A private parallel reduction combines
partial rho and max-scaled sum-of-squares norms, then deliberately returns three
doubles to the host. cuBLAS supplies the ordinary host-returning p^Tq reduction.
The host computes alpha, beta, checks positive curvature/rho and nonfinite
arithmetic, and makes convergence decisions. No device scalar recurrence/control
record, graph replay, extra scalar H2D uploads, or per-iteration allocations are
introduced. Beta is also passed directly as a kernel argument.

All modes use the same f64 screened Poisson CSR, RHS, Jacobi inverse 1/3, zero
guess, 1e-8 stopping target and 200-iteration cap. This adds an implemented and
evaluated **P2-A without device control**. Data fusion here includes combined
rho/norm production and prepared parallel partial finalization. Baseline uses
cuBLAS dot(r,r) followed by sqrt; A/B/C use stable scaled norm partials. A keeps
vendor p^Tq while B/C use their existing custom dot and serial scalar finalizer.
Therefore **A-to-B is not attributed solely to device control**. B-to-C uses
identical fused/device-controlled arithmetic and isolates graph replay. No
orthogonalization, preconditioner, Krylov recurrence, precision, tolerance or
warm-start algorithm is changed. Exact rounded results need not match bitwise;
all modes meet the same independent true-residual target with equal iterations.

This is a private benchmark for admitted f64 SPD/Jacobi fixtures, not a general
solver path. It does not claim arbitrary preconditioners, complex types, warm
starts, observer semantics, update generations or automatic dispatch.

## Matched measurements

Actual RTX PRO 6000 Blackwell execution under the common advisory GPU lock.
`p2-vector-gpu-processes.csv` records no competing GPU process immediately before
the primary run. Four modes are interleaved in baseline/A/B/C order within each
sample, with three rounds of ten warm samples after one warmup per mode. All
state reset is timed; every solve starts at zero with the same resident RHS.
The device-controlled candidates additionally copy the RHS device-to-device;
A and baseline directly borrow the resident input. Matrix upload and preparation
are outside warm timing. Outer synchronization boundaries match. Final download
and independent CPU CSR true residual and normwise backward-error certification
are outside solve timing for every mode. Every one of 372 total samples passes
these checks; no legacy timing-only success is accepted.

| Rows | Baseline ms | A: host-controlled fused ms | B: resident scalars ms | C: graph ms | A speedup |
|---|---:|---:|---:|---:|---:|
| 1,024 | 2.696366 | 1.935961 | 1.689470 | 1.669266 | 1.393x |
| 10,000 | 3.033089 | 2.037168 | 2.918607 | 2.803539 | 1.489x |
| 100,000 | 3.231695 | 2.358341 | 14.135097 | 14.101123 | 1.370x |

A saves approximately 28.2%, 32.8% and 27.0% wall time in these declared regimes.
The result passes the local 10% engineering threshold at these three synthetic
sizes. Independent relative residuals are at most 4.162e-9, 7.094e-9 and
5.638e-9 respectively; all modes take 19/18/18 iterations. Seeded paired-bootstrap
95% intervals over 30 paired timing samples accompany every summary row. They
characterize this run, not cross-machine, application or future-run uncertainty.
No broad/default promotion follows: application, boundary and matched cold-setup
amortization evidence are still required for this benchmark-only path.

Cold A preparation measured approximately 224.3/25.2/24.0 ms (NVRTC/module loading,
scratch allocation, inverse upload and vendor preprocessing; matrix upload
excluded). The first run includes cold compiler/driver cache effects, so these
must not be interpreted as shape scaling. Baseline extra cold setup was not
isolated equivalently. `break_even_repeats` is null; warm savings are not evidence
of an improved one-off/application wall time. No new factorization occurs:
Jacobi inverse 1/3 is identical in every mode and reused across samples. Matrix
value refresh and factor-reuse comparisons are not part of this P2-A experiment.

Warm tracked device and staging allocation counts are zero for all variants.
A reports zero tracked H2D bytes: no contrived per-iteration alpha/beta upload is
charged. Vendor scalar transfers and direct benchmark CUDA launches are not fully
represented by backend counters; aggregate bytes, launch counts, synchronization
counts and peak memory remain null. Raw tracked counters are explicitly separate.
No bandwidth, register, occupancy or algorithmic-causal claim is inferred from
these incomplete counters.

## Validation and reproduction

CPU-only example check, CUDA example check, and focused CUDA Clippy pass; Clippy
emits one existing `block_krylov.rs` unfulfilled-lint-expectation warning. Building
and executing the release example validates both NVRTC compilation and actual
CUDA execution. CUDA unavailability fails this example; there is no CPU fallback.
Compute Sanitizer `memcheck`, `synccheck` and custom-filtered `racecheck` each
execute all four modes at tail length 1027 with independent residual assertions.
Memory/synchronization checks finish with zero errors; racecheck reports zero
hazards (zero errors, zero warnings). Its filter is
`regex=host_(vectors|direction|reduce)`, covering all new A kernels while
excluding unrelated vendor kernels. Both shared-maximum reuse sites have a
barrier after all lanes consume maxima and before sum scratch is overwritten.
Their `.raw.log` files preserve complete combined sanitizer/program output;
profiler-instrumented samples are diagnostic and excluded from primary summaries.

```bash
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo check -p sonium-compute --example cuda2_pcg_vector --offline
TMPDIR="$PWD/target/tmp" cargo check -p sonium-compute --features cuda --example cuda2_pcg_vector --offline
TMPDIR="$PWD/target/tmp" cargo clippy -p sonium-compute --features cuda --example cuda2_pcg_vector --offline
TMPDIR="$PWD/target/tmp" cargo build -p sonium-compute --features cuda --example cuda2_pcg_vector --release --offline
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg_vector 1024
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg_vector 10000
flock /tmp/sonium-cuda2-gpu.lock target/release/examples/cuda2_pcg_vector 100000
flock /tmp/sonium-cuda2-gpu.lock compute-sanitizer --tool memcheck --error-exitcode 99 target/release/examples/cuda2_pcg_vector 1027
flock /tmp/sonium-cuda2-gpu.lock compute-sanitizer --tool synccheck --error-exitcode 99 target/release/examples/cuda2_pcg_vector 1027
flock /tmp/sonium-cuda2-gpu.lock compute-sanitizer --tool racecheck --kernel-name 'regex=host_(vectors|direction|reduce)' --error-exitcode 99 target/release/examples/cuda2_pcg_vector 1027
python3 perf/cuda2/p2-vector-analyze.py
```

Raw primary files are `p2-vector-{1024,10000,100000}.json`; their hashes, fixture
hashes and the exact code/base IDs are in `p2-vector-results.json`. Shared lock
covered the complete primary suite, not only individual launches. No other
worker's files were modified.
