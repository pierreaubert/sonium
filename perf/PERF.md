# Direct Solver Performance

_Generated 2026-10-24T17:42:09Z from commit `eb67217-dirty`._

## Platform

| Property | Value |
|---|---|
| OS | Linux 6.8.0-146-generic #146-Ubuntu SMP PREEMPT_DYNAMIC Thu Sep  3 16:12:30 UTC 2026 |
| Architecture | x86_64 |
| CPU | AMD Ryzen Threadripper PRO 3995WX 64-Cores |
| Memory | 251.5 GiB |
| Logical CPUs | 128 |
| Rust | rustc 1.99.1 (58cf8f9c3 2026-10-13) |

## Backend availability

| Backend | Status | Workload |
|---|---|---|
| Sonium blocked LU | available | dense |
| Apple Accelerate | unavailable on this platform | dense |
| Sonium sparse simplicial | available | sparse |
| Sonium sparse supernodal | available | sparse |
| SuperLU | available (6.0.1) | sparse |
| CUDA | adapter pending | dense and sparse |
| ROCm | adapter pending | dense and sparse |

## Dense LU: factorization and solve

| N | Sonium blocked (ms) | Sonium factor (ms) | Sonium solve (ms) | Accelerate (ms) | Sonium / Accelerate | Sonium residual | Accelerate residual | Sonium factor nnz | Sonium factor bytes | Modeled peak bytes | Peak RSS bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.209 | 0.148 | 0.009 | — | — | 7.74e-16 | — | 16384 | 131072 | 265216 | 8511488 |
| 256 | 0.643 | 0.564 | 0.031 | — | — | 1.11e-15 | — | 65536 | 524288 | 1054720 | 11689984 |
| 512 | 3.192 | 2.738 | 0.185 | — | — | 2.43e-15 | — | 262144 | 2097152 | 4206592 | 17248256 |
| 1024 | 12.428 | 7.989 | 0.565 | — | — | 2.88e-15 | — | 1048576 | 8388608 | 16801792 | 40562688 |
| 2048 | 61.001 | 56.833 | 2.933 | — | — | 3.99e-15 | — | 4194304 | 33554432 | 67158016 | 126918656 |

## Sparse LU: 2D nonsymmetric convection-diffusion

| Grid | N | NNZ | Simplicial (ms) | Simplicial factor (ms) | Simplicial solve (ms) | Supernodal (ms) | Supernodal factor (ms) | Supernodal solve (ms) | Reused symbolic (ms) | Reused factor (ms) | Reused solve (ms) | SuperLU (ms) | Simplicial / SuperLU | Supernodal / SuperLU | Simplicial factor nnz | Supernodal factor nnz | Reused factor nnz | Simplicial factor bytes | Supernodal factor bytes | Reused factor bytes | Modeled peak bytes | Peak RSS bytes | Max residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 256 | 1216 | 0.493 | 0.478 | 0.008 | 0.963 | 0.947 | 0.008 | 0.746 | 0.731 | 0.008 | 0.316 | 1.56× | 3.05× | 6060 | 6060 | 6103 | 48480 | 48480 | 48824 | 76480 | 126918656 | 2.58e-15 |
| 24×24 | 576 | 2784 | 1.357 | 1.330 | 0.021 | 2.500 | 2.462 | 0.022 | 2.034 | 2.002 | 0.022 | 0.837 | 1.62× | 2.99× | 17854 | 17854 | 17865 | 142832 | 142832 | 142920 | 205904 | 126918656 | 1.76e-15 |
| 32×32 | 1024 | 4992 | 2.935 | 2.873 | 0.055 | 4.743 | 4.674 | 0.057 | 3.934 | 3.823 | 0.058 | 1.552 | 1.89× | 3.06× | 38988 | 38988 | 39017 | 311904 | 311904 | 312136 | 424784 | 126918656 | 1.05e-14 |
| 40×40 | 1600 | 7840 | 4.932 | 4.818 | 0.092 | 7.685 | 7.579 | 0.095 | 6.593 | 6.398 | 0.096 | 2.448 | 2.01× | 3.14× | 65924 | 65924 | 66216 | 527392 | 527392 | 529728 | 706376 | 126918656 | 2.60e-15 |
| 64×64 | 4096 | 20224 | 17.993 | 17.644 | 0.299 | 22.139 | 21.873 | 0.329 | 19.296 | 19.040 | 0.346 | 7.026 | 2.56× | 3.15× | 218740 | 218740 | 219019 | 1749920 | 1749920 | 1752152 | 2206816 | 126918656 | 4.04e-15 |

## Methodology

- Times are medians of 7 measured runs after one warm-up run.
- Each measured operation includes one factorization and one right-hand-side solve; the factor/solve columns split the two stages (solve reuses the timed factorization's factor).
- The reused-symbolic column excludes Sonium ordering and symbolic analysis; all other sparse columns are one-shot.
- Factor nnz is the stored numeric factor count; factor bytes use scalar width and exclude allocator overhead.
- Modeled peak bytes include the input matrix, largest reported factor, and three scalar work vectors; this is an explicit lower-bound model, not OS RSS.
- Peak RSS bytes is the process high-water mark (`VmHWM` on Linux, `n/a` elsewhere), sampled after each size; it covers the harness, allocator overhead, and all backends.
- Every backend must pass a relative infinity-norm residual gate of `1e-10` before timing.
- Ratios above 1.0 mean Sonium is slower than the platform reference; below 1.0 means faster.
- Regenerate with `scripts/direct_solver_perf.sh`. Override sizes with `DIRECT_PERF_DENSE_SIZES`, `DIRECT_PERF_SPARSE_GRIDS`, and `DIRECT_PERF_REPEATS`.
- For the Phase B5 two-deck procedure, run `just phase-b-perf-decks` from the same clean commit on each of two machine classes. It regenerates this report and `perf/ITERATIVE_PERF.json`, retaining each machine's raw logs and reports under `target/phase-b-perf-decks/`.

<!-- BENCHMARK-RUN-BEGIN -->
## CPU and CUDA report scope

This factor-plus-solve report uses the CPU direct harness. [The 2026-10-24 CPU/CUDA inventory](compute-solvers-benchmarks-2026-10-24.md) also measures CUDA factorization variants; their setup and transfer scopes differ from this harness.
<!-- BENCHMARK-RUN-END -->
