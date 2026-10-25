# P4.2.1 and P6.5: dense multi-RHS reuse on CPU and CUDA

Code commits: `5400d09`, `7aa40ff`, corrected layout mapping `573ff33`.
Base: integration `098dda7`; worktree `cuda2-workers/p4-dense`.

This experiment compares the existing checked GEMV loop and existing checked
GEMM, without replacing production kernels or changing automatic dispatch. It
covers the complete requested dense matrix-application slice: orders
256/1024/4096, RHS counts 1/4/16/32, full f64 precision. CPU configured Rayon
thread counts are 1/4/16 with affinities 0, 0-3, and 0-15 respectively; GPU host
affinity is 0-15 and Rayon is configured to 1. OMP, OpenBLAS, and MKL thread
counts are 1. The CPU is AMD Ryzen Threadripper PRO 3995WX; the GPU is RTX PRO
6000 Blackwell, driver 610.57.04, CUDA 13.3. Runtime versions are also recorded
in the earlier P4 vendor probe. These are current CPU kernels, not a scalar
performance baseline; the scalar host implementation is used only for an
independent certificate.

## Correctness and layout

Backend GEMV/GEMM have a **row-major** public contract. The benchmark starts with
row-major host fixtures and explicitly packs A and RHS into column-major storage.
For the packed matrix, GEMV uses `Transpose::Trans`, since the public backend sees
row-major A-transpose. GEMM applies `X^T * A^T` (row-major dimensions
`nrhs * n * n`), producing row-major Y-transpose, which is exactly column-major Y.
Both paths therefore use the same packed A and RHS and return the same layout.
No output transpose or packing is hidden in the resident measurement.

A pre-measurement attempt incorrectly assumed a column-major Backend contract.
The independent host certificate rejected the first 256/RHS1 GEMV before timing
rows were emitted. Its failed command and error are preserved in
`p4-dense-apply-failed-harness-metadata.json`; it contributes no timing data.
The corrected mapping passed all subsequent CPU/CUDA cases.

An independent scalar multiplication over the original **row-major** A/RHS
computes a reference and absolute product-sum scales once outside timing. Every
warmup and timed output is downloaded and checked against this reference. The
fixed threshold is `abs(error)/max(sum(abs(products)),1) <= 1e-12`; NaN/Inf never
passes. Across 2,880 timed samples (48 backend/thread/shape cases, three rounds
of ten observations per path), maximum scaled error was 2.95e-16 and maximum
relative output error was 1.46e-15. These are dense-application output errors,
not solver residuals or convergence claims.

## Timing and preparation scope

Each case performs three untimed warmups, then three rounds of ten paired
observations. Baseline/candidate order alternates. Resident CPU wall time includes
all GEMV calls or one GEMM call followed by exactly one final backend synchronize.
Input state is immutable and beta is zero on every call; prior outputs cannot
become warm starts. Output download and certificate comparisons are excluded.

Row-major fixture generation, explicit host row-to-column packing (A and RHS),
matrix preparation/upload, vector-column preparation/upload, and block
preparation/upload are recorded separately in every raw artifact. Input packing
is common to both paths and is not assigned solely to the GEMM candidate.
Packing costs ranged from about 0.5 ms at the smallest shapes to 370 ms at order
4096, so warm resident improvements cannot be presented as first-call application
improvements. Single setup observations are not statistically certified setup
benchmarks; approximate break-even counts appear only where a positive observed
candidate setup penalty and warm saving both exist. No numeric refresh or real
application wall-time result is implied by this matrix experiment.

GPU timings ran under the coordinator's reserved slot and shared lock. The GPU
was idle with no compute processes before the initial attempt; the coordinator
finished its intervening GPU work and explicitly released the slot before the
corrected sweep. CPU timings ran in a separate reserved window after root build,
CUDA tests/profiling, and P5 BSR measurements completed. GPU certificate-heavy
runs and other heavy builds were held until the CPU sweep ended. This host
exposes one NUMA node; no cross-node scaling claim is made. Rayon counts specify
configuration, not proof every kernel uses all configured workers.

## Results and selection

Median speedup is GEMV-loop time divided by GEMM time; values below one are
losses. Full baseline/candidate milliseconds, raw samples, fixture SHA256 hashes,
and seeded paired bootstrap intervals are in `p4-dense-apply-results.json` and
per-case files. No generic matrix-RHS threshold is promoted: CUDA behavior is
nonmonotonic, and one-RHS CPU GEMM is consistently slower. Existing GEMV remains
the checked choice outside demonstrated workload-specific reuse cases.

| Order | RHS | CPU 1 thread | CPU 4 threads | CPU 16 threads | CUDA |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 0.213 | 0.199 | 0.238 | 0.956 |
| 256 | 4 | 0.900 | 0.901 | 1.113 | 0.228 |
| 256 | 16 | 1.547 | 1.706 | 1.953 | 0.770 |
| 256 | 32 | 1.738 | 1.700 | 1.689 | 1.483 |
| 1024 | 1 | 0.203 | 0.178 | 0.156 | 0.969 |
| 1024 | 4 | 1.069 | 1.400 | 1.858 | 0.754 |
| 1024 | 16 | 1.999 | 2.776 | 7.148 | 1.543 |
| 1024 | 32 | 1.871 | 3.463 | 10.384 | 0.623 |
| 4096 | 1 | 0.248 | 0.753 | 0.704 | 1.000 |
| 4096 | 4 | 0.830 | 3.496 | 2.918 | 0.155 |
| 4096 | 16 | 3.606 | 8.632 | 8.239 | 1.573 |
| 4096 | 32 | 3.613 | 9.775 | 12.550 | 1.657 |

The useful CPU regimes include 16/32 RHS for every tested order and thread
configuration. Four RHS is mixed and must retain GEMV where measured slower.
CUDA GEMM wins for 256/32, 1024/16, and 4096/16 or /32; it loses for 4 RHS at all
orders and for 1024/32. This is evidence for explicitly chosen batching and reuse,
not a claim that fewer library calls always win. No SIMD kernel changes,
autotuning thresholds, or new default dispatch are introduced. Promotion to an
automatic application path still requires application evidence and boundary tests.

Peak quota-accounted input/output storage reaches 138,412,032 bytes. Vendor
workspace, actual kernel launches, HBM/DRAM traffic, and CPU cache-counter metrics
were not profiled in this experiment and are explicitly unavailable; pool storage
is not total process/device peak. Setup and transfers use the existing public
MemoryPool and checked Backend entry points. No new SDK or precision mode is used.

## Reproduction and validation

Commands run from the dense worktree. To preserve build space, use
`CARGO_TARGET_DIR=/home/pierre/src/all_of_sonium/cuda2-workers/p4/target` and
`TMPDIR` pointing to that directory (the `/tmp` filesystem was previously full).

```sh
cargo check -p sonium-compute --example cuda2_dense_apply
cargo check -p sonium-compute --features cuda --example cuda2_dense_apply
cargo clippy -p sonium-compute --features cuda --example cuda2_dense_apply
cargo build -p sonium-compute --features cuda --example cuda2_dense_apply --release
# BIN is the built absolute target/release/examples/cuda2_dense_apply path.
# Reserve idle GPU and CPU windows with the coordinator before these runs.
flock /tmp/sonium-cuda2-gpu.lock python3 perf/cuda2/p4_dense_run.py cuda "$BIN" --cpus 0-15
python3 perf/cuda2/p4_dense_run.py cpu "$BIN" --threads 1 --cpus 0
python3 perf/cuda2/p4_dense_run.py cpu "$BIN" --threads 4 --cpus 0-3
python3 perf/cuda2/p4_dense_run.py cpu "$BIN" --threads 16 --cpus 0-15
python3 perf/cuda2/p4_dense_summarize.py
```

CPU-only check, CUDA check, focused Clippy, and release build passed. The sole
Clippy warning is the pre-existing unfulfilled expectation in
`block_krylov.rs:2019`. Every one of the 48 corrected runtime cases exited zero,
with certificates enforced internally. No new CUDA kernel or architecture-specific
SIMD block is added; no cross-architecture kernel-validation claim is needed for
this benchmark-only change. Actual architecture performance remains host-specific.
