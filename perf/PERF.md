# Direct Solver Performance

_Generated 2026-11-14T03:33:56Z from commit `1bc2b091`._

## Platform

| Property | Value |
|---|---|
| OS | Linux 6.8.0-147-generic #147-Ubuntu SMP PREEMPT_DYNAMIC Thu Sep 24 11:33:16 UTC 2026 |
| Architecture | x86_64 |
| CPU | AMD Ryzen Threadripper PRO 3995WX 64-Cores |
| Memory | 251.5 GiB |
| Logical CPUs | 128 |
| Rust | rustc 1.99.0 (b940084d7 2026-09-28) |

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
| 128 | 0.206 | 0.172 | 0.011 | — | — | 7.74e-16 | — | 16384 | 131072 | 265216 | 12349440 |
| 256 | 0.684 | 0.647 | 0.038 | — | — | 1.11e-15 | — | 65536 | 524288 | 1054720 | 15912960 |
| 512 | 2.864 | 2.062 | 0.111 | — | — | 2.43e-15 | — | 262144 | 2097152 | 4206592 | 21172224 |
| 1024 | 8.175 | 7.767 | 0.328 | — | — | 2.88e-15 | — | 1048576 | 8388608 | 16801792 | 44486656 |
| 2048 | 63.570 | 60.976 | 3.333 | — | — | 3.99e-15 | — | 4194304 | 33554432 | 67158016 | 133337088 |

## Sparse LU: 2D nonsymmetric convection-diffusion

| Grid | N | NNZ | Simplicial (ms) | Simplicial factor (ms) | Simplicial solve (ms) | Supernodal (ms) | Supernodal factor (ms) | Supernodal solve (ms) | Reused symbolic (ms) | Reused factor (ms) | Reused solve (ms) | SuperLU (ms) | Simplicial / SuperLU | Supernodal / SuperLU | Simplicial factor nnz | Supernodal factor nnz | Reused factor nnz | Simplicial factor bytes | Supernodal factor bytes | Reused factor bytes | Modeled peak bytes | Peak RSS bytes | Max residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 256 | 1216 | 0.603 | 0.516 | 0.008 | 1.039 | 1.039 | 0.011 | 0.946 | 0.771 | 0.008 | 0.385 | 1.57× | 2.70× | 6060 | 6060 | 6103 | 48480 | 48480 | 48824 | 76480 | 133337088 | 2.58e-15 |
| 24×24 | 576 | 2784 | 1.573 | 1.648 | 0.022 | 2.638 | 2.587 | 0.032 | 2.572 | 2.213 | 0.022 | 1.060 | 1.48× | 2.49× | 17854 | 17854 | 17865 | 142832 | 142832 | 142920 | 205904 | 133337088 | 1.76e-15 |
| 32×32 | 1024 | 4992 | 3.193 | 3.463 | 0.050 | 5.854 | 5.055 | 0.053 | 4.551 | 4.434 | 0.076 | 1.959 | 1.63× | 2.99× | 38988 | 38988 | 39017 | 311904 | 311904 | 312136 | 424784 | 133337088 | 1.05e-14 |
| 40×40 | 1600 | 7840 | 6.026 | 5.798 | 0.121 | 7.963 | 7.909 | 0.093 | 6.721 | 6.632 | 0.095 | 2.785 | 2.16× | 2.86× | 65924 | 65924 | 66216 | 527392 | 527392 | 529728 | 706376 | 133337088 | 2.60e-15 |
| 64×64 | 4096 | 20224 | 19.865 | 19.299 | 0.296 | 24.036 | 23.884 | 0.299 | 20.823 | 20.502 | 0.312 | 8.104 | 2.45× | 2.97× | 218740 | 218740 | 219019 | 1749920 | 1749920 | 1752152 | 2206816 | 133337088 | 4.04e-15 |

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

## Timing confidence intervals

Intervals use exact binomial order-statistic coverage for the median, assuming independent continuous samples. The narrowest symmetric interval with at least 95% coverage is shown when the repeat count permits it.

| Measurement | Median (ms) | Lower (ms) | Upper (ms) | Coverage | Sorted samples (ms) |
|---|---:|---:|---:|---:|---|
| dense/128/sonium_total | 0.206 | 0.202 | 0.416 | 98.44% | 0.202, 0.203, 0.205, 0.206, 0.213, 0.271, 0.416 |
| dense/128/sonium_factor | 0.172 | 0.171 | 0.184 | 98.44% | 0.171, 0.171, 0.172, 0.172, 0.174, 0.182, 0.184 |
| dense/128/sonium_solve | 0.011 | 0.011 | 0.011 | 98.44% | 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011 |
| dense/256/sonium_total | 0.684 | 0.618 | 1.278 | 98.44% | 0.618, 0.635, 0.656, 0.684, 0.958, 1.167, 1.278 |
| dense/256/sonium_factor | 0.647 | 0.596 | 0.804 | 98.44% | 0.596, 0.635, 0.639, 0.647, 0.697, 0.713, 0.804 |
| dense/256/sonium_solve | 0.038 | 0.038 | 0.039 | 98.44% | 0.038, 0.038, 0.038, 0.038, 0.038, 0.038, 0.039 |
| dense/512/sonium_total | 2.864 | 2.824 | 2.912 | 98.44% | 2.824, 2.850, 2.863, 2.864, 2.881, 2.886, 2.912 |
| dense/512/sonium_factor | 2.062 | 1.951 | 3.205 | 98.44% | 1.951, 1.987, 2.054, 2.062, 2.085, 2.171, 3.205 |
| dense/512/sonium_solve | 0.111 | 0.109 | 0.157 | 98.44% | 0.109, 0.110, 0.110, 0.111, 0.113, 0.128, 0.157 |
| dense/1024/sonium_total | 8.175 | 8.016 | 13.002 | 98.44% | 8.016, 8.128, 8.155, 8.175, 8.269, 8.390, 13.002 |
| dense/1024/sonium_factor | 7.767 | 7.515 | 8.175 | 98.44% | 7.515, 7.590, 7.731, 7.767, 7.854, 7.911, 8.175 |
| dense/1024/sonium_solve | 0.328 | 0.315 | 0.362 | 98.44% | 0.315, 0.318, 0.322, 0.328, 0.333, 0.346, 0.362 |
| dense/2048/sonium_total | 63.570 | 63.094 | 65.547 | 98.44% | 63.094, 63.164, 63.565, 63.570, 63.689, 64.846, 65.547 |
| dense/2048/sonium_factor | 60.976 | 58.807 | 62.049 | 98.44% | 58.807, 59.973, 60.294, 60.976, 61.006, 61.629, 62.049 |
| dense/2048/sonium_solve | 3.333 | 3.001 | 4.067 | 98.44% | 3.001, 3.224, 3.275, 3.333, 3.744, 4.010, 4.067 |
| sparse/16/simplicial_total | 0.603 | 0.521 | 0.675 | 98.44% | 0.521, 0.538, 0.556, 0.603, 0.665, 0.675, 0.675 |
| sparse/16/simplicial_factor | 0.516 | 0.507 | 0.614 | 98.44% | 0.507, 0.509, 0.509, 0.516, 0.516, 0.610, 0.614 |
| sparse/16/simplicial_solve | 0.008 | 0.008 | 0.009 | 98.44% | 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.009 |
| sparse/16/supernodal_total | 1.039 | 1.020 | 1.210 | 98.44% | 1.020, 1.021, 1.022, 1.039, 1.090, 1.124, 1.210 |
| sparse/16/supernodal_factor | 1.039 | 1.007 | 1.278 | 98.44% | 1.007, 1.007, 1.017, 1.039, 1.204, 1.260, 1.278 |
| sparse/16/supernodal_solve | 0.011 | 0.011 | 0.014 | 98.44% | 0.011, 0.011, 0.011, 0.011, 0.012, 0.012, 0.014 |
| sparse/16/reused_total | 0.946 | 0.937 | 0.976 | 98.44% | 0.937, 0.938, 0.943, 0.946, 0.948, 0.961, 0.976 |
| sparse/16/reused_factor | 0.771 | 0.748 | 0.944 | 98.44% | 0.748, 0.757, 0.770, 0.771, 0.925, 0.929, 0.944 |
| sparse/16/reused_solve | 0.008 | 0.008 | 0.010 | 98.44% | 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.010 |
| sparse/16/superlu_solve | 0.385 | 0.356 | 0.447 | 98.44% | 0.356, 0.358, 0.374, 0.385, 0.387, 0.443, 0.447 |
| sparse/24/simplicial_total | 1.573 | 1.417 | 1.725 | 98.44% | 1.417, 1.439, 1.510, 1.573, 1.645, 1.710, 1.725 |
| sparse/24/simplicial_factor | 1.648 | 1.612 | 1.745 | 98.44% | 1.612, 1.627, 1.643, 1.648, 1.654, 1.719, 1.745 |
| sparse/24/simplicial_solve | 0.022 | 0.022 | 0.034 | 98.44% | 0.022, 0.022, 0.022, 0.022, 0.024, 0.032, 0.034 |
| sparse/24/supernodal_total | 2.638 | 2.570 | 2.848 | 98.44% | 2.570, 2.576, 2.587, 2.638, 2.809, 2.845, 2.848 |
| sparse/24/supernodal_factor | 2.587 | 2.548 | 3.165 | 98.44% | 2.548, 2.569, 2.578, 2.587, 2.968, 3.006, 3.165 |
| sparse/24/supernodal_solve | 0.032 | 0.032 | 0.035 | 98.44% | 0.032, 0.032, 0.032, 0.032, 0.032, 0.033, 0.035 |
| sparse/24/reused_total | 2.572 | 2.271 | 2.644 | 98.44% | 2.271, 2.452, 2.498, 2.572, 2.602, 2.622, 2.644 |
| sparse/24/reused_factor | 2.213 | 2.041 | 2.492 | 98.44% | 2.041, 2.049, 2.061, 2.213, 2.399, 2.426, 2.492 |
| sparse/24/reused_solve | 0.022 | 0.022 | 0.024 | 98.44% | 0.022, 0.022, 0.022, 0.022, 0.023, 0.023, 0.024 |
| sparse/24/superlu_solve | 1.060 | 0.979 | 1.166 | 98.44% | 0.979, 0.989, 1.010, 1.060, 1.091, 1.155, 1.166 |
| sparse/32/simplicial_total | 3.193 | 3.094 | 3.559 | 98.44% | 3.094, 3.117, 3.124, 3.193, 3.404, 3.542, 3.559 |
| sparse/32/simplicial_factor | 3.463 | 3.099 | 3.575 | 98.44% | 3.099, 3.424, 3.431, 3.463, 3.484, 3.538, 3.575 |
| sparse/32/simplicial_solve | 0.050 | 0.049 | 0.054 | 98.44% | 0.049, 0.050, 0.050, 0.050, 0.051, 0.054, 0.054 |
| sparse/32/supernodal_total | 5.854 | 5.361 | 5.993 | 98.44% | 5.361, 5.583, 5.678, 5.854, 5.900, 5.903, 5.993 |
| sparse/32/supernodal_factor | 5.055 | 4.838 | 5.768 | 98.44% | 4.838, 4.949, 5.051, 5.055, 5.104, 5.310, 5.768 |
| sparse/32/supernodal_solve | 0.053 | 0.052 | 0.058 | 98.44% | 0.052, 0.052, 0.053, 0.053, 0.054, 0.055, 0.058 |
| sparse/32/reused_total | 4.551 | 4.028 | 4.854 | 98.44% | 4.028, 4.129, 4.470, 4.551, 4.634, 4.757, 4.854 |
| sparse/32/reused_factor | 4.434 | 3.962 | 4.904 | 98.44% | 3.962, 3.986, 4.392, 4.434, 4.782, 4.873, 4.904 |
| sparse/32/reused_solve | 0.076 | 0.055 | 0.076 | 98.44% | 0.055, 0.058, 0.063, 0.076, 0.076, 0.076, 0.076 |
| sparse/32/superlu_solve | 1.959 | 1.768 | 2.092 | 98.44% | 1.768, 1.880, 1.904, 1.959, 2.057, 2.075, 2.092 |
| sparse/40/simplicial_total | 6.026 | 5.684 | 6.080 | 98.44% | 5.684, 5.943, 6.004, 6.026, 6.029, 6.058, 6.080 |
| sparse/40/simplicial_factor | 5.798 | 5.379 | 5.960 | 98.44% | 5.379, 5.456, 5.644, 5.798, 5.888, 5.891, 5.960 |
| sparse/40/simplicial_solve | 0.121 | 0.092 | 0.134 | 98.44% | 0.092, 0.118, 0.118, 0.121, 0.122, 0.123, 0.134 |
| sparse/40/supernodal_total | 7.963 | 7.937 | 8.076 | 98.44% | 7.937, 7.952, 7.961, 7.963, 7.974, 8.001, 8.076 |
| sparse/40/supernodal_factor | 7.909 | 7.900 | 8.088 | 98.44% | 7.900, 7.902, 7.905, 7.909, 7.949, 7.975, 8.088 |
| sparse/40/supernodal_solve | 0.093 | 0.092 | 0.113 | 98.44% | 0.092, 0.093, 0.093, 0.093, 0.095, 0.101, 0.113 |
| sparse/40/reused_total | 6.721 | 6.679 | 6.886 | 98.44% | 6.679, 6.685, 6.718, 6.721, 6.740, 6.741, 6.886 |
| sparse/40/reused_factor | 6.632 | 6.588 | 6.726 | 98.44% | 6.588, 6.597, 6.617, 6.632, 6.672, 6.686, 6.726 |
| sparse/40/reused_solve | 0.095 | 0.092 | 0.099 | 98.44% | 0.092, 0.094, 0.095, 0.095, 0.096, 0.099, 0.099 |
| sparse/40/superlu_solve | 2.785 | 2.768 | 2.814 | 98.44% | 2.768, 2.779, 2.780, 2.785, 2.796, 2.803, 2.814 |
| sparse/64/simplicial_total | 19.865 | 19.733 | 19.939 | 98.44% | 19.733, 19.748, 19.821, 19.865, 19.896, 19.915, 19.939 |
| sparse/64/simplicial_factor | 19.299 | 19.072 | 20.687 | 98.44% | 19.072, 19.111, 19.127, 19.299, 19.447, 19.778, 20.687 |
| sparse/64/simplicial_solve | 0.296 | 0.289 | 0.329 | 98.44% | 0.289, 0.289, 0.294, 0.296, 0.306, 0.313, 0.329 |
| sparse/64/supernodal_total | 24.036 | 23.927 | 24.424 | 98.44% | 23.927, 23.928, 24.005, 24.036, 24.245, 24.400, 24.424 |
| sparse/64/supernodal_factor | 23.884 | 23.681 | 24.037 | 98.44% | 23.681, 23.714, 23.849, 23.884, 23.938, 24.031, 24.037 |
| sparse/64/supernodal_solve | 0.299 | 0.294 | 0.324 | 98.44% | 0.294, 0.295, 0.296, 0.299, 0.301, 0.301, 0.324 |
| sparse/64/reused_total | 20.823 | 20.677 | 21.291 | 98.44% | 20.677, 20.775, 20.821, 20.823, 20.958, 21.120, 21.291 |
| sparse/64/reused_factor | 20.502 | 20.290 | 21.100 | 98.44% | 20.290, 20.430, 20.456, 20.502, 20.616, 20.712, 21.100 |
| sparse/64/reused_solve | 0.312 | 0.303 | 0.334 | 98.44% | 0.303, 0.305, 0.307, 0.312, 0.313, 0.328, 0.334 |
| sparse/64/superlu_solve | 8.104 | 8.034 | 8.131 | 98.44% | 8.034, 8.046, 8.052, 8.104, 8.111, 8.115, 8.131 |
