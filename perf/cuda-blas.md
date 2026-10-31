# CUDA (NVIDIA GPU, Linux) — Dense BLAS

_Generated 2026-10-24T18:05:48+00:00 from the initial source snapshot at commit `bf781ac41d8b-dirty`._

_Measured 2026-10-24T08:10:48.864390+00:00 through 2026-10-24T17:41:51.326304+00:00._

- status: partial (benchmark or supplemental validation failures recorded)
- Supplemental report failures: `iterative`: exit 1, 6 validation mismatches, complete failure data retained.
- Initial Git base: `bf781ac41d8bc590375420660c3044198e6c2125`; measured source/config fingerprints are in the [run artifact](compute-solvers-benchmarks-2026-10-24.json).
- Git HEAD at publication: `eb672174f9812e6dba24d040e50a41312c30e277`. Source fingerprints and recorded harness revisions identify the measured inputs across these Git revisions.
- host: Linux x86_64; AMD Ryzen Threadripper PRO 3995WX 64-Cores; 128 logical CPUs.
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition; NVIDIA driver 610.57.04.
- OpenBLAS: `OpenBLAS 0.3.26 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Zen MAX_THREADS=64`.
- Toolchain: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`.
- Thread budgets: Rayon 16, OpenBLAS 16, OMP 16.
- Full harness defaults; targets execute sequentially. Times below are Criterion median estimates.
- Exact variant names are retained. A CUDA invocation also measures CPU reference arms; BLAS/LAPACK `sonium` and `sonium_*` variants are host CPU arms, including `sonium_bf16`.
- GEMM `fp32_pedantic`, `tf32` and BF16 variants retain their distinct arithmetic modes. Their timings do not establish equal numerical accuracy.
- CUDA BLAS timings use prestaged buffers and include stream synchronization. LAPACK cuSOLVER arms include their harness upload/setup costs. Explicit `cuda_e2e` variants include transfer/allocation costs.
- BEM `cuda_c32` measures the host batch API: input/output validation, allocations, upload, launch, synchronization and readback, excluding backend construction. Its CPU references use f64; the resident device BEM API is not timed by this harness.
- Thread budgets above are environment settings, not affinity limits. Harness-specific local pools can use other counts recorded in their labels and logs.
- Exclusive machine isolation was not enforced. Observed background workloads are retained in the artifact and raw archive.
- Solver variants may use different preconditioners and setup scopes. Timing success alone does not certify convergence; the legacy backend-GMRES harness does not assert every returned convergence flag.
- Empty cells are unmeasured; no stale estimates or measurements from other suites are substituted.
- Deferred benchmark harness correction: `crates/sonium-solvers/benches/petsc_compare_bench.rs` at 2026-10-24T15:32:03.965591+00:00. Raise invalid Criterion sample size 5 to its minimum 10 after primary timing finishes. Before/after hashes and rerun commands are retained in the artifact.
- [Raw logs, snapshots and previous documentation](compute-solvers-benchmarks-2026-10-24-logs.tar.gz).

## Commands

```sh
cargo bench --locked -p sonium-compute --bench blas1_compare --features bench-openblas,cuda -- --save-baseline cuda
```

```sh
cargo bench --locked -p sonium-compute --bench blas2_compare --features bench-openblas,cuda -- --save-baseline cuda
```

```sh
cargo bench --locked -p sonium-compute --bench blas3_compare --features bench-openblas,cuda -- --save-baseline cuda
```

## Results

### `axpy_c32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 8.186 µs | 22.75 ns | 13.91 ns |
| 1024 | 8.461 µs | 141.59 ns | 142.71 ns |
| 16384 | 8.616 µs | 3.331 µs | 2.549 µs |
| 262144 | 10.216 µs | 5.360 µs | 6.286 µs |

### `axpy_c64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 8.926 µs | 21.50 ns | 22.09 ns |
| 1024 | 10.100 µs | 224.85 ns | 301.83 ns |
| 16384 | 10.204 µs | 3.497 µs | 3.019 µs |
| 262144 | 16.212 µs | 8.914 µs | 12.011 µs |

### `axpy_f32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 8.029 µs | 10.23 ns | 5.50 ns |
| 1024 | 8.194 µs | 72.09 ns | 48.68 ns |
| 16384 | 8.332 µs | 3.128 µs | 1.024 µs |
| 262144 | 9.866 µs | 4.103 µs | 3.375 µs |

### `axpy_f64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 8.184 µs | 12.35 ns | 6.96 ns |
| 1024 | 8.620 µs | 139.50 ns | 137.34 ns |
| 16384 | 8.809 µs | 3.294 µs | 2.661 µs |
| 262144 | 10.502 µs | 7.073 µs | 6.647 µs |

### `dot_f32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 16.332 µs | 9.30 ns | 4.37 ns |
| 1024 | 16.293 µs | 48.93 ns | 43.21 ns |
| 16384 | 16.558 µs | 1.028 µs | 1.024 µs |
| 262144 | 24.924 µs | 22.558 µs | 3.933 µs |

### `dot_f64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 24.723 µs | 11.54 ns | 6.02 ns |
| 1024 | 24.795 µs | 89.77 ns | 84.70 ns |
| 16384 | 24.896 µs | 3.213 µs | 2.087 µs |
| 262144 | 37.122 µs | 5.073 µs | 4.751 µs |

### `dotc_c32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 16.284 µs | 20.24 ns | 14.71 ns |
| 1024 | 15.731 µs | 114.16 ns | 122.31 ns |
| 16384 | 16.249 µs | 2.072 µs | 2.074 µs |
| 262144 | 25.331 µs | 45.116 µs | 5.187 µs |

### `dotc_c64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 25.661 µs | 24.68 ns | 20.02 ns |
| 1024 | 25.659 µs | 244.61 ns | 252.48 ns |
| 16384 | 25.666 µs | 3.440 µs | 2.977 µs |
| 262144 | 37.961 µs | 8.348 µs | 7.986 µs |

### `nrm2_c32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 24.857 µs | 25.71 ns | 7.74 ns |
| 1024 | 26.876 µs | 313.18 ns | 148.92 ns |
| 16384 | 28.590 µs | 4.915 µs | 2.525 µs |
| 262144 | 28.840 µs | 79.678 µs | 41.278 µs |

### `nrm2_c64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 109.977 µs | 64.42 ns | 14.82 ns |
| 1024 | 123.308 µs | 1.018 µs | 303.52 ns |
| 16384 | 147.685 µs | 16.303 µs | 5.071 µs |
| 262144 | 212.937 µs | 261.188 µs | 82.879 µs |

### `nrm2_f32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 25.022 µs | 14.38 ns | 5.05 ns |
| 1024 | 26.390 µs | 160.00 ns | 69.87 ns |
| 16384 | 26.992 µs | 2.506 µs | 1.280 µs |
| 262144 | 28.544 µs | 39.995 µs | 20.686 µs |

### `nrm2_f64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 100.820 µs | 32.62 ns | 9.60 ns |
| 1024 | 123.265 µs | 509.07 ns | 144.33 ns |
| 16384 | 148.881 µs | 8.125 µs | 2.528 µs |
| 262144 | 222.867 µs | 130.372 µs | 40.867 µs |

### `scal_c32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 7.982 µs | 24.99 ns | 8.66 ns |
| 1024 | 8.161 µs | 125.04 ns | 122.20 ns |
| 16384 | 8.277 µs | 2.392 µs | 2.481 µs |
| 262144 | 9.798 µs | 42.503 µs | 44.816 µs |

### `scal_c64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 8.306 µs | 33.95 ns | 17.04 ns |
| 1024 | 9.379 µs | 288.82 ns | 286.02 ns |
| 16384 | 9.521 µs | 4.928 µs | 5.230 µs |
| 262144 | 13.754 µs | 84.439 µs | 81.447 µs |

### `scal_f32`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 7.918 µs | 12.38 ns | 3.69 ns |
| 1024 | 8.057 µs | 47.86 ns | 68.94 ns |
| 16384 | 8.080 µs | 1.206 µs | 1.161 µs |
| 262144 | 9.593 µs | 20.182 µs | 19.588 µs |

### `scal_f64`

Target: `blas1_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64 | 7.985 µs | 11.46 ns | 5.26 ns |
| 1024 | 8.354 µs | 138.29 ns | 136.55 ns |
| 16384 | 8.740 µs | 2.422 µs | 2.258 µs |
| 262144 | 9.900 µs | 40.585 µs | 39.436 µs |

### `gemv_c32`

Target: `blas2_compare`.

| shape | `cublas` | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|---:|
| 64x64 | 13.166 µs | 3.521 µs | 3.266 µs | 1.087 µs |
| 256x256 | 13.839 µs | 92.334 µs | 104.734 µs | 18.028 µs |
| 1024x1024 | 18.534 µs | 4.466 ms | 2.773 ms | 43.170 µs |
| 4096x1024 | 29.796 µs | 59.937 ms | 46.978 ms | 186.009 µs |

### `gemv_c64`

Target: `blas2_compare`.

| shape | `cublas` | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|---:|
| 64x64 | 18.476 µs | 4.429 µs | 4.547 µs | 1.570 µs |
| 256x256 | 20.367 µs | 264.484 µs | 248.920 µs | 21.667 µs |
| 1024x1024 | 47.392 µs | 8.118 ms | 5.117 ms | 68.410 µs |
| 4096x1024 | 92.331 µs | 86.121 ms | 81.922 ms | 495.519 µs |

### `gemv_f32`

Target: `blas2_compare`.

| shape | `cublas` | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|---:|
| 64x64 | 13.740 µs | 2.541 µs | 2.302 µs | 528.88 ns |
| 256x256 | 14.843 µs | 69.250 µs | 71.434 µs | 3.977 µs |
| 1024x1024 | 15.463 µs | 5.736 ms | 5.822 ms | 15.659 µs |
| 4096x1024 | 24.464 µs | 21.883 ms | 23.464 ms | 28.335 µs |

### `gemv_f32_trans`

Target: `blas2_compare`.

| shape | `cublas` | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|---:|
| 64x64 | 15.259 µs | 2.745 µs | 1.615 µs | 374.26 ns |
| 256x256 | 16.548 µs | 47.320 µs | 67.395 µs | 2.920 µs |
| 1024x1024 | 16.735 µs | 787.903 µs | 6.081 ms | 35.338 µs |
| 4096x1024 | 29.692 µs | 3.403 ms | 33.906 ms | 86.151 µs |

### `gemv_f64`

Target: `blas2_compare`.

| shape | `cublas` | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|---:|
| 64x64 | 67.366 µs | 2.941 µs | 2.550 µs | 597.20 ns |
| 256x256 | 16.478 µs | 130.308 µs | 30.075 µs | 6.958 µs |
| 1024x1024 | 25.882 µs | 5.971 ms | 1.406 ms | 25.348 µs |
| 4096x1024 | 41.653 µs | 19.202 ms | 6.220 ms | 48.817 µs |

### `dense_products_f32`

Target: `blas3_compare`.

| shape | `cublas_ab_gemm` | `cublas_cov_gemm` | `cublas_gemmex_fp32_pedantic_ab_gemm` | `cublas_gemmex_fp32_pedantic_cov_gemm` | `cublas_gemmex_fp32_pedantic_gram_gemm` | `cublas_gemmex_tf32_ab_gemm` | `cublas_gemmex_tf32_cov_gemm` | `cublas_gemmex_tf32_gram_gemm` | `cublas_gram_gemm` | `sonium_ab_gemm` | `sonium_cov_gemm` | `sonium_gram_gemm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64x64x64 | 21.192 µs | — | 20.481 µs | — | — | 15.187 µs | — | — | — | 5.717 µs | — | — |
| 256x256x256 | 25.887 µs | — | 25.102 µs | — | — | 22.157 µs | — | — | — | 48.502 µs | — | — |
| 1024x1024x1024 | 149.494 µs | — | 148.958 µs | — | — | 70.519 µs | — | — | — | 1.596 ms | — | — |
| 2048x128x2048 | 107.161 µs | — | 107.012 µs | — | — | 48.246 µs | — | — | — | 1.017 ms | — | — |
| 4096x64 | — | 31.208 µs | — | 30.417 µs | 30.432 µs | — | 26.633 µs | 26.428 µs | 31.067 µs | — | 232.492 µs | 235.478 µs |
| 4096x256 | — | 50.903 µs | — | 50.354 µs | 50.403 µs | — | 35.012 µs | 34.898 µs | 50.690 µs | — | 936.586 µs | 857.827 µs |
| 16384x64 | — | 41.614 µs | — | 41.110 µs | 41.272 µs | — | 34.509 µs | 34.367 µs | 41.670 µs | — | 910.271 µs | 881.017 µs |

### `dense_products_f64`

Target: `blas3_compare`.

| shape | `cublas_ab_gemm` | `cublas_cov_gemm` | `cublas_gram_gemm` | `sonium_ab_gemm` | `sonium_cov_gemm` | `sonium_gram_gemm` |
|---|---:|---:|---:|---:|---:|---:|
| 64x64x64 | 66.107 µs | — | — | 10.342 µs | — | — |
| 256x256x256 | 222.335 µs | — | — | 74.759 µs | — | — |
| 1024x1024x1024 | 5.022 ms | — | — | 3.298 ms | — | — |
| 2048x128x2048 | 3.349 ms | — | — | 2.525 ms | — | — |
| 4096x64 | — | 161.309 µs | 161.271 µs | — | 325.166 µs | 326.261 µs |
| 4096x256 | — | 1.718 ms | 1.718 ms | — | 1.326 ms | 1.297 ms |
| 16384x64 | — | 449.896 µs | 449.913 µs | — | 1.137 ms | 1.136 ms |

### `gemm_bf16`

> **Invalid arm — do not quote as bf16 performance** (Phase B5): `sonium_bf16` widens to f32 and routes through `sgemm`/scalar fallback; these rows measure conversion + fallback. See [INVALID_ARMS.md](INVALID_ARMS.md).


Target: `blas3_compare`.

| shape | `sonium_bf16` | `sonium_f32_baseline` |
|---|---:|---:|
| 64x64x64 | 350.069 µs | 5.727 µs |
| 256x256x256 | 22.778 ms | 52.180 µs |
| 1024x1024x1024 | 2.361 s | 1.451 ms |
| 2048x128x2048 | 844.528 ms | 1.010 ms |

### `gemm_c32`

Target: `blas3_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64x64x64 | 22.126 µs | 24.220 µs | 18.389 µs |
| 256x256x256 | 37.546 µs | 191.929 µs | 142.704 µs |
| 1024x1024x1024 | 476.742 µs | 6.120 ms | 6.097 ms |
| 2048x128x2048 | 271.209 µs | 3.877 ms | 3.826 ms |

### `gemm_c64`

Target: `blas3_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64x64x64 | 223.349 µs | 28.472 µs | 28.445 µs |
| 256x256x256 | 849.875 µs | 374.788 µs | 307.124 µs |
| 1024x1024x1024 | 19.984 ms | 12.638 ms | 12.803 ms |
| 2048x128x2048 | 10.015 ms | 6.793 ms | 7.132 ms |

### `gemm_f32`

Target: `blas3_compare`.

| shape | `cublas` | `cublas_gemmex_fp32_pedantic_gemm` | `cublas_gemmex_tf32_gemm` | `openblas` | `sonium` |
|---|---:|---:|---:|---:|---:|
| 64x64x64 | 20.831 µs | 20.463 µs | 15.141 µs | 6.413 µs | 5.750 µs |
| 256x256x256 | 25.628 µs | 25.008 µs | 22.199 µs | 81.868 µs | 54.721 µs |
| 1024x1024x1024 | 149.434 µs | 149.368 µs | 70.284 µs | 2.167 ms | 1.496 ms |
| 2048x128x2048 | 107.245 µs | 106.651 µs | 48.050 µs | 1.116 ms | 1.117 ms |

### `gemm_f64`

Target: `blas3_compare`.

| shape | `cublas` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 64x64x64 | 66.166 µs | 12.017 µs | 10.200 µs |
| 256x256x256 | 222.473 µs | 153.085 µs | 75.054 µs |
| 1024x1024x1024 | 5.026 ms | 4.447 ms | 3.748 ms |
| 2048x128x2048 | 3.351 ms | 2.231 ms | 2.408 ms |
