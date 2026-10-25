# Compute and solver benchmark rerun — 2026-10-24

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

## Target inventory

| backend | package | target | exit | fresh Criterion estimates | elapsed |
|---|---|---|---:|---:|---:|
| cpu | sonium-compute | bem_regular_pair_compare | 0 | 16 | 181.0 s |
| cpu | sonium-compute | blas1_compare | 0 | 128 | 1258.5 s |
| cpu | sonium-compute | blas2_compare | 0 | 60 | 607.2 s |
| cpu | sonium-compute | blas3_compare | 0 | 60 | 641.9 s |
| cpu | sonium-compute | block_gmres_accelerator | 0 | 1 | 12.7 s |
| cpu | sonium-compute | explicit_dt | 0 | 13 | 124.0 s |
| cpu | sonium-compute | explicit_hourglass | 0 | 18 | 184.7 s |
| cpu | sonium-compute | explicit_restart | 0 | 9 | 100.4 s |
| cpu | sonium-compute | explicit_scatter | 0 | 17 | 187.4 s |
| cpu | sonium-compute | roofline_preflight | 0 | 11 | 113.9 s |
| cpu | sonium-solvers-direct | lapack_compare | 0 | 72 | 1395.2 s |
| cpu | sonium-solvers-sparse | sparse_x86 | 0 | 0 | 9.7 s |
| cpu | sonium-solvers-sparse | spmv_host_scale | 0 | 0 | 1.2 s |
| cpu | sonium-solvers | backend_gmres_bench | 0 | 30 | 543.8 s |
| cpu | sonium-solvers | dense_gemv_bench | 0 | 76 | 736.1 s |
| cpu | sonium-solvers | dense_lu_bench | 0 | 10 | 102.3 s |
| cpu | sonium-solvers | low_rank_truncation_bench | 0 | 8 | 78.6 s |
| cpu | sonium-solvers | multifrontal_blr_bench | 0 | 18 | 175.7 s |
| cpu | sonium-solvers | numa_first_touch_bench | 0 | 2 | 24.5 s |
| cpu | sonium-solvers | petsc_compare_bench | 0 | 22 | 7787.3 s |
| cpu | sonium-solvers | preconditioner_bench | 0 | 48 | 894.6 s |
| cpu | sonium-solvers | roofline_preflight_bench | 0 | 9 | 94.2 s |
| cpu | sonium-solvers | selection_evidence_bench | 0 | 0 | 9.7 s |
| cpu | sonium-solvers | solver_bench | 0 | 80 | 2214.5 s |
| cpu | sonium-solvers | sparse_lu_bench | 0 | 15 | 145.2 s |
| cpu | sonium-solvers | spmv_bench | 0 | 89 | 1122.8 s |
| cpu | sonium-solvers | two_socket_spmv_bench | 0 | 18 | 179.5 s |
| cpu | sonium-solvers-nonlinear | nonlinear_bench | 0 | 6 | 151.6 s |
| cpu | sonium-solvers-optimization | optim_bench | 0 | 4 | 91.2 s |
| cuda | sonium-compute | bem_regular_pair_compare | 0 | 21 | 234.0 s |
| cuda | sonium-compute | blas1_compare | 0 | 192 | 1906.6 s |
| cuda | sonium-compute | blas2_compare | 0 | 80 | 805.3 s |
| cuda | sonium-compute | blas3_compare | 0 | 124 | 1283.4 s |
| cuda | sonium-compute | block_gmres_accelerator | 0 | 2 | 23.0 s |
| cuda | sonium-compute | explicit_cuda | 0 | 56 | 597.5 s |
| cuda | sonium-compute | roofline_preflight | 0 | 23 | 235.2 s |
| cuda | sonium-solvers-direct | lapack_compare | 0 | 80 | 1746.2 s |
| cuda | sonium-solvers | backend_gmres_bench | 0 | 51 | 911.9 s |

## CPU Criterion estimates

### `backend_gmres/poisson_2d`

Target: `backend_gmres_bench`.

| shape | `cpu_backend_cheb_K=3` | `cpu_backend_cheb_K=5` | `cpu_backend_ir_cheb_K=3` | `cpu_backend_ir_cheb_K=5` | `cpu_backend_ir_inner_K=2` | `cpu_backend_ir_inner_K=3` | `cpu_backend_poly_K=1` | `cpu_backend_poly_K=2` | `cpu_backend_poly_K=3` | `cpu_legacy_ilu` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 961 | 12.991 ms | 13.322 ms | 20.112 ms | 20.003 ms | 19.168 ms | 30.785 ms | 16.780 ms | 13.193 ms | 20.429 ms | 799.775 µs |
| 10000 | 111.593 ms | 95.525 ms | 126.908 ms | 137.810 ms | 147.116 ms | 198.639 ms | 237.286 ms | 139.457 ms | 208.004 ms | 46.547 ms |
| 49729 | 989.550 ms | 901.113 ms | 1.309 s | 1.181 s | 1.497 s | 2.214 s | 588.577 ms | 798.483 ms | 991.949 ms | 875.790 ms |

### `bem_regular_pair`

Target: `bem_regular_pair_compare`.

| shape | `cpu_parallel_f64` | `cpu_serial_f64` | `cpu_simd_f64` | `cpu_simd_parallel_f64` |
|---|---:|---:|---:|---:|
| 64 | 28.235 µs | 10.360 µs | 46.120 µs | 44.773 µs |
| 1024 | 75.758 µs | 164.426 µs | 84.873 µs | 89.228 µs |
| 16384 | 279.332 µs | 2.658 ms | 737.785 µs | 313.276 µs |
| 262144 | 2.916 ms | — | — | 3.346 ms |
| 1048576 | 25.458 ms | — | — | 45.895 ms |

### `axpy_c32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 15.73 ns | 13.47 ns |
| 1024 | 101.65 ns | 133.48 ns |
| 16384 | 3.111 µs | 2.652 µs |
| 262144 | 4.972 µs | 6.230 µs |

### `axpy_c64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 20.85 ns | 20.99 ns |
| 1024 | 335.65 ns | 302.17 ns |
| 16384 | 3.269 µs | 2.833 µs |
| 262144 | 8.686 µs | 11.544 µs |

### `axpy_f32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 9.95 ns | 3.99 ns |
| 1024 | 53.08 ns | 47.43 ns |
| 16384 | 2.983 µs | 1.582 µs |
| 262144 | 4.695 µs | 3.660 µs |

### `axpy_f64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 12.09 ns | 6.81 ns |
| 1024 | 137.05 ns | 135.78 ns |
| 16384 | 3.213 µs | 2.405 µs |
| 262144 | 6.764 µs | 5.877 µs |

### `dot_f32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 9.01 ns | 4.39 ns |
| 1024 | 47.28 ns | 41.60 ns |
| 16384 | 989.48 ns | 990.06 ns |
| 262144 | 21.206 µs | 3.517 µs |

### `dot_f64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 11.46 ns | 6.73 ns |
| 1024 | 86.64 ns | 82.34 ns |
| 16384 | 3.097 µs | 1.959 µs |
| 262144 | 5.037 µs | 4.729 µs |

### `dotc_c32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 19.18 ns | 14.29 ns |
| 1024 | 104.95 ns | 110.02 ns |
| 16384 | 1.988 µs | 1.998 µs |
| 262144 | 40.707 µs | 4.740 µs |

### `dotc_c64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 24.20 ns | 19.14 ns |
| 1024 | 206.53 ns | 216.41 ns |
| 16384 | 3.376 µs | 2.891 µs |
| 262144 | 8.262 µs | 7.476 µs |

### `nrm2_c32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 24.86 ns | 7.33 ns |
| 1024 | 302.83 ns | 144.86 ns |
| 16384 | 4.769 µs | 2.444 µs |
| 262144 | 76.645 µs | 39.966 µs |

### `nrm2_c64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 61.60 ns | 12.75 ns |
| 1024 | 987.80 ns | 289.87 ns |
| 16384 | 15.749 µs | 4.896 µs |
| 262144 | 252.091 µs | 80.266 µs |

### `nrm2_f32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 12.73 ns | 4.87 ns |
| 1024 | 155.28 ns | 66.97 ns |
| 16384 | 2.385 µs | 1.212 µs |
| 262144 | 37.877 µs | 19.603 µs |

### `nrm2_f64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 31.18 ns | 6.86 ns |
| 1024 | 492.78 ns | 136.96 ns |
| 16384 | 7.806 µs | 2.437 µs |
| 262144 | 126.642 µs | 40.171 µs |

### `scal_c32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 20.96 ns | 8.68 ns |
| 1024 | 119.80 ns | 109.85 ns |
| 16384 | 2.320 µs | 2.416 µs |
| 262144 | 39.904 µs | 40.862 µs |

### `scal_c64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 33.59 ns | 20.89 ns |
| 1024 | 273.71 ns | 266.05 ns |
| 16384 | 4.651 µs | 4.862 µs |
| 262144 | 78.694 µs | 78.212 µs |

### `scal_f32`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 12.02 ns | 4.85 ns |
| 1024 | 68.64 ns | 66.83 ns |
| 16384 | 1.181 µs | 1.129 µs |
| 262144 | 18.904 µs | 18.871 µs |

### `scal_f64`

Target: `blas1_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64 | 10.61 ns | 8.67 ns |
| 1024 | 77.22 ns | 64.26 ns |
| 16384 | 2.346 µs | 2.272 µs |
| 262144 | 39.186 µs | 38.350 µs |

### `gemv_c32`

Target: `blas2_compare`.

| shape | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|
| 64x64 | 3.358 µs | 3.155 µs | 1.002 µs |
| 256x256 | 82.796 µs | 95.014 µs | 17.161 µs |
| 1024x1024 | 4.226 ms | 2.918 ms | 43.501 µs |
| 4096x1024 | 16.885 ms | 16.148 ms | 188.384 µs |

### `gemv_c64`

Target: `blas2_compare`.

| shape | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|
| 64x64 | 4.065 µs | 4.414 µs | 1.417 µs |
| 256x256 | 272.990 µs | 258.908 µs | 21.352 µs |
| 1024x1024 | 3.617 ms | 4.475 ms | 70.538 µs |
| 4096x1024 | 20.242 ms | 20.175 ms | 489.330 µs |

### `gemv_f32`

Target: `blas2_compare`.

| shape | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|
| 64x64 | 2.796 µs | 2.208 µs | 506.74 ns |
| 256x256 | 61.677 µs | 62.013 µs | 3.451 µs |
| 1024x1024 | 7.150 ms | 5.719 ms | 14.942 µs |
| 4096x1024 | 18.317 ms | 22.763 ms | 27.782 µs |

### `gemv_f32_trans`

Target: `blas2_compare`.

| shape | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|
| 64x64 | 2.431 µs | 2.067 µs | 315.85 ns |
| 256x256 | 45.137 µs | 61.397 µs | 2.366 µs |
| 1024x1024 | 761.695 µs | 5.828 ms | 28.777 µs |
| 4096x1024 | 3.048 ms | 23.374 ms | 95.126 µs |

### `gemv_f64`

Target: `blas2_compare`.

| shape | `openblas` | `oxiblas` | `sonium` |
|---|---:|---:|---:|
| 64x64 | 2.492 µs | 2.437 µs | 503.46 ns |
| 256x256 | 117.112 µs | 25.525 µs | 6.376 µs |
| 1024x1024 | 5.689 ms | 1.684 ms | 19.649 µs |
| 4096x1024 | 17.427 ms | 5.279 ms | 42.561 µs |

### `dense_products_f32`

Target: `blas3_compare`.

| shape | `sonium_ab_gemm` | `sonium_cov_gemm` | `sonium_gram_gemm` |
|---|---:|---:|---:|
| 64x64x64 | 5.726 µs | — | — |
| 256x256x256 | 51.257 µs | — | — |
| 1024x1024x1024 | 1.636 ms | — | — |
| 2048x128x2048 | 1.021 ms | — | — |
| 4096x64 | — | 227.478 µs | 229.517 µs |
| 4096x256 | — | 816.714 µs | 824.656 µs |
| 16384x64 | — | 1.303 ms | 1.295 ms |

### `dense_products_f64`

Target: `blas3_compare`.

| shape | `sonium_ab_gemm` | `sonium_cov_gemm` | `sonium_gram_gemm` |
|---|---:|---:|---:|
| 64x64x64 | 10.691 µs | — | — |
| 256x256x256 | 75.457 µs | — | — |
| 1024x1024x1024 | 3.455 ms | — | — |
| 2048x128x2048 | 2.163 ms | — | — |
| 4096x64 | — | 324.461 µs | 327.448 µs |
| 4096x256 | — | 1.344 ms | 1.345 ms |
| 16384x64 | — | 1.159 ms | 1.153 ms |

### `gemm_bf16`

Target: `blas3_compare`.

| shape | `sonium_bf16` | `sonium_f32_baseline` |
|---|---:|---:|
| 64x64x64 | 345.276 µs | 5.754 µs |
| 256x256x256 | 22.326 ms | 47.571 µs |
| 1024x1024x1024 | 2.283 s | 1.551 ms |
| 2048x128x2048 | 851.400 ms | 966.594 µs |

### `gemm_c32`

Target: `blas3_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64x64x64 | 25.063 µs | 22.543 µs |
| 256x256x256 | 184.879 µs | 148.026 µs |
| 1024x1024x1024 | 6.005 ms | 6.011 ms |
| 2048x128x2048 | 3.189 ms | 3.564 ms |

### `gemm_c64`

Target: `blas3_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64x64x64 | 27.556 µs | 29.919 µs |
| 256x256x256 | 377.568 µs | 292.435 µs |
| 1024x1024x1024 | 12.103 ms | 12.745 ms |
| 2048x128x2048 | 6.147 ms | 7.120 ms |

### `gemm_f32`

Target: `blas3_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64x64x64 | 6.344 µs | 5.695 µs |
| 256x256x256 | 89.838 µs | 50.962 µs |
| 1024x1024x1024 | 2.117 ms | 1.590 ms |
| 2048x128x2048 | 1.077 ms | 1.003 ms |

### `gemm_f64`

Target: `blas3_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 64x64x64 | 12.079 µs | 10.496 µs |
| 256x256x256 | 154.959 µs | 76.125 µs |
| 1024x1024x1024 | 4.410 ms | 3.455 ms |
| 2048x128x2048 | 2.186 ms | 2.210 ms |

### `block_gmres/cpu/n512/rhs8`

Target: `block_gmres_accelerator`.

| shape | `block_gmres/cpu/n512/rhs8` |
|---|---:|
| — | 3.225 ms |

### `blas2_complex_gemv`

Target: `dense_gemv_bench`.

| shape | `c32/ConjTrans/native` | `c32/ConjTrans/scalar` | `c32/NoTrans/native` | `c32/NoTrans/scalar` | `c64/ConjTrans/native` | `c64/ConjTrans/scalar` | `c64/NoTrans/native` | `c64/NoTrans/scalar` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 675.80 ns | 1.588 µs | 992.33 ns | 2.903 µs | 1.638 µs | 3.537 µs | 1.395 µs | 3.094 µs |
| 128 | 2.623 µs | 5.777 µs | 3.986 µs | 11.774 µs | 6.181 µs | 14.291 µs | 5.314 µs | 12.439 µs |
| 256 | 10.313 µs | 21.965 µs | 17.139 µs | 46.864 µs | 26.016 µs | 56.482 µs | 20.585 µs | 49.143 µs |
| 512 | 46.766 µs | 87.086 µs | 30.794 µs | 189.269 µs | 52.654 µs | 229.528 µs | 34.090 µs | 191.807 µs |
| 1024 | 85.658 µs | 350.467 µs | 43.667 µs | 765.928 µs | 157.149 µs | 1.108 ms | 70.168 µs | 1.040 ms |
| 2048 | 247.722 µs | 2.550 ms | 203.652 µs | 3.338 ms | 510.901 µs | 5.379 ms | 481.211 µs | 4.716 ms |
| 4096 | 1.967 ms | 9.971 ms | 1.998 ms | 12.932 ms | 5.005 ms | 19.680 ms | 3.824 ms | 18.664 ms |

### `dense_gemv`

Target: `dense_gemv_bench`.

| shape | `c64/blas2_dispatch` | `c64/scalar_baseline` | `f64/blas2_dispatch` | `f64/scalar_baseline` |
|---|---:|---:|---:|---:|
| 64 | 1.535 µs | 2.665 µs | 2.377 µs | 2.154 µs |
| 128 | 5.426 µs | 11.765 µs | 2.002 µs | 10.158 µs |
| 256 | 21.646 µs | 48.142 µs | 7.883 µs | 43.966 µs |
| 1024 | 70.431 µs | 1.007 ms | 21.593 µs | 746.597 µs |
| 4096 | 3.762 ms | 19.353 ms | 132.372 µs | 13.066 ms |

### `dense_lu/factorize_f64`

Target: `dense_lu_bench`.

| shape | `sonium_blocked` | `sonium_unblocked` |
|---|---:|---:|
| 64 | 23.863 µs | 22.426 µs |
| 128 | 123.366 µs | 149.516 µs |
| 256 | 425.073 µs | 1.030 ms |
| 512 | 1.577 ms | 9.702 ms |
| 1024 | 7.755 ms | 70.763 ms |

### `cd_amplification/batch_1025`

Target: `explicit_dt`.

| shape | `cd_amplification/batch_1025` |
|---|---:|
| — | 20.012 µs |

### `critical_dt`

Target: `explicit_dt`.

| shape | `parallel` | `serial` |
|---|---:|---:|
| 1024 | 58.021 µs | 2.493 µs |
| 65536 | 131.411 µs | 159.277 µs |
| 1048576 | 365.005 µs | 2.578 ms |

### `mass_scale`

Target: `explicit_dt`.

| shape | `selective` | `uniform` |
|---|---:|---:|
| 1024 | 6.739 µs | 1.898 µs |
| 65536 | 431.562 µs | 118.828 µs |
| 1048576 | 7.074 ms | 1.966 ms |

### `bulk_viscosity_q`

Target: `explicit_hourglass`.

| shape | `batch` | `scalar` |
|---|---:|---:|
| 64 | 490.40 ns | 588.44 ns |
| 1024 | 7.624 µs | 9.335 µs |
| 16384 | 122.032 µs | 150.734 µs |

### `hexa8_gamma`

Target: `explicit_hourglass`.

| shape | `sonium` |
|---|---:|
| 64 | 3.500 µs |
| 1024 | 57.043 µs |
| 16384 | 917.188 µs |

### `hexa8_hourglass_forces`

Target: `explicit_hourglass`.

| shape | `sonium` |
|---|---:|
| 64 | 3.277 µs |
| 1024 | 53.712 µs |
| 16384 | 880.470 µs |

### `q4_gamma`

Target: `explicit_hourglass`.

| shape | `sonium` |
|---|---:|
| 64 | 824.41 ns |
| 1024 | 13.128 µs |
| 16384 | 215.260 µs |

### `q4_hourglass_forces`

Target: `explicit_hourglass`.

| shape | `sonium` |
|---|---:|
| 64 | 642.16 ns |
| 1024 | 10.196 µs |
| 16384 | 169.295 µs |

### `decode`

Target: `explicit_restart`.

| shape | `decode` |
|---|---:|
| 64 | 53.737 µs |
| 1024 | 830.966 µs |
| 16384 | 13.361 ms |

### `encode`

Target: `explicit_restart`.

| shape | `encode` |
|---|---:|
| 64 | 36.482 µs |
| 1024 | 563.176 µs |
| 16384 | 9.044 ms |

### `round_trip`

Target: `explicit_restart`.

| shape | `round_trip` |
|---|---:|
| 64 | 90.778 µs |
| 1024 | 1.385 ms |
| 16384 | 24.774 ms |

### `gather_nodal`

Target: `explicit_scatter`.

| shape | `gather` |
|---|---:|
| 256 | 4.466 µs |
| 4096 | 72.211 µs |
| 65536 | 1.201 ms |
| 262144 | 5.822 ms |

### `lumped_mass`

Target: `explicit_scatter`.

| shape | `assemble` |
|---|---:|
| 256 | 1.240 µs |
| 4096 | 19.708 µs |
| 65536 | 452.651 µs |
| 262144 | 1.813 ms |

### `scatter_parallel`

Target: `explicit_scatter`.

| shape | `parallel` |
|---|---:|
| 256 | 22.510 µs |
| 4096 | 63.085 µs |
| 65536 | 772.354 µs |
| 262144 | 4.013 ms |

### `scatter_serial`

Target: `explicit_scatter`.

| shape | `serial` |
|---|---:|
| 256 | 5.273 µs |
| 4096 | 79.509 µs |
| 65536 | 1.327 ms |
| 262144 | 5.447 ms |

### `validate_scatter_correctness`

Target: `explicit_scatter`.

| shape | `validate_scatter_correctness` |
|---|---:|
| — | 74.805 µs |

### `geqrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 16.788 ms | 16.223 ms |
| 1024 | 63.225 ms | 73.154 ms |
| 2048 | 284.873 ms | 360.433 ms |

### `geqrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 25.560 ms | 39.387 ms |
| 1024 | 93.351 ms | 160.765 ms |
| 2048 | 448.073 ms | 797.148 ms |

### `geqrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 43.967 ms | 25.873 ms |
| 2048 | 181.340 ms | 106.582 ms |

### `geqrf_f64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 13.032 ms | 11.857 ms |
| 1024 | 53.582 ms | 41.956 ms |
| 2048 | 247.681 ms | 225.087 ms |
| 4096 | 1.432 s | 1.081 s |

### `getrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 3.544 ms | 2.339 ms |
| 1024 | 8.741 ms | 12.625 ms |
| 2048 | 35.835 ms | 58.141 ms |

### `getrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 3.855 ms | 4.274 ms |
| 1024 | 12.627 ms | 21.688 ms |
| 2048 | 60.530 ms | 109.271 ms |

### `getrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 4.671 ms | 4.385 ms |
| 2048 | 16.499 ms | 21.885 ms |

### `getrf_f64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 1.682 ms | 1.731 ms |
| 1024 | 6.007 ms | 8.226 ms |
| 2048 | 29.182 ms | 36.851 ms |
| 4096 | 134.512 ms | 200.692 ms |

### `potrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 1.383 ms | 1.664 ms |
| 1024 | 4.390 ms | 5.725 ms |
| 2048 | 20.281 ms | 34.442 ms |

### `potrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 2.033 ms | 2.626 ms |
| 1024 | 6.514 ms | 9.001 ms |
| 2048 | 34.725 ms | 50.127 ms |

### `potrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 2.467 ms | 2.014 ms |
| 2048 | 7.090 ms | 7.740 ms |

### `potrf_f64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 840.535 µs | 1.021 ms |
| 1024 | 2.741 ms | 4.114 ms |
| 2048 | 14.687 ms | 18.147 ms |
| 4096 | 68.187 ms | 84.857 ms |

### `low_rank_truncation/rank8_f64`

Target: `low_rank_truncation_bench`.

| shape | `randomized` | `rrqr` |
|---|---:|---:|
| 64 | 29.058 µs | 55.040 µs |
| 128 | 92.705 µs | 231.077 µs |
| 256 | 346.285 µs | 970.241 µs |
| 512 | 3.288 ms | 4.767 ms |

### `multifrontal_blr/factor`

Target: `multifrontal_blr_bench`.

| shape | `nx=16_n=256` | `nx=24_n=576` | `nx=32_n=1024` | `nx=48_n=2304` |
|---|---:|---:|---:|---:|
| — | 1.437 ms | 2.763 ms | 8.060 ms | 16.313 ms |

### `multifrontal_blr/front_schur_f64`

Target: `multifrontal_blr_bench`.

| shape | `blas3` | `scalar` |
|---|---:|---:|
| 64 | 5.904 µs | 28.613 µs |
| 128 | 39.247 µs | 196.367 µs |
| 256 | 55.629 µs | 1.550 ms |

### `multifrontal_blr/modes`

Target: `multifrontal_blr_bench`.

| shape | `blr_leftlook_n=1024` | `blr_rightlook_n=1024` | `hodlr_rightlook_n=1024` | `rook_pivoting_n=1024` |
|---|---:|---:|---:|---:|
| — | 8.042 ms | 8.019 ms | 7.361 ms | 8.033 ms |

### `multifrontal_blr/solve`

Target: `multifrontal_blr_bench`.

| shape | `nx=16_n=256` | `nx=24_n=576` | `nx=32_n=1024` | `nx=48_n=2304` |
|---|---:|---:|---:|---:|
| — | 55.635 µs | 168.682 µs | 213.964 µs | 461.467 µs |

### `nonlinear/bratu-newton`

Target: `nonlinear_bench`.

| shape | `nonlinear/bratu-newton/2000` | `nonlinear/bratu-newton/8000` | `nonlinear/bratu-newton/32000` |
|---|---:|---:|---:|
| 2000 | 127.785 µs | — | — |
| 8000 | — | 513.577 µs | — |
| 32000 | — | — | 2.538 ms |

### `nonlinear/contract-anderson`

Target: `nonlinear_bench`.

| shape | `nonlinear/contract-anderson/2000` | `nonlinear/contract-anderson/8000` | `nonlinear/contract-anderson/32000` |
|---|---:|---:|---:|
| 2000 | 903.434 µs | — | — |
| 8000 | — | 10.566 ms | — |
| 32000 | — | — | 51.580 ms |

### `numa/first_touch`

Target: `numa_first_touch_bench`.

| shape | `numa/first_touch/pinned_replicated_x` | `numa/first_touch/pinned_shared_x` |
|---|---:|---:|
| pinned_replicated_x | 3.026 ms | — |
| pinned_shared_x | — | 2.831 ms |

### `de_sphere_30d`

Target: `optim_bench`.

| shape | `de_sphere_30d` |
|---|---:|
| — | 5.334 ms |

### `optim/lbfgs-rosen`

Target: `optim_bench`.

| shape | `optim/lbfgs-rosen/100` | `optim/lbfgs-rosen/1000` | `optim/lbfgs-rosen/10000` |
|---|---:|---:|---:|
| 100 | 54.324 µs | — | — |
| 1000 | — | 388.463 µs | — |
| 10000 | — | — | 4.446 ms |

### `petsc_compare/baseline`

Target: `petsc_compare_bench`.

| shape | `jacobi` | `none` |
|---|---:|---:|
| 1024 | 9.382 ms | 1.381 ms |

### `petsc_compare/ilu`

Target: `petsc_compare_bench`.

| shape | `setup+solve` | `solve_only` |
|---|---:|---:|
| 1024 | 654.917 µs | 580.465 µs |
| 10000 | 33.543 ms | 33.742 ms |
| 99856 | 2.781 s | 2.815 s |
| 1000000 | 238.441 s | 220.212 s |

### `petsc_compare/sa_amg`

Target: `petsc_compare_bench`.

| shape | `setup+solve` | `solve_only` |
|---|---:|---:|
| 1024 | 2.740 ms | 940.556 µs |
| 10000 | 25.112 ms | 11.112 ms |
| 99856 | 307.743 ms | 162.450 ms |
| 1000000 | 37.227 s | 34.991 s |

### `petsc_compare/sota_amg_profiles`

Target: `petsc_compare_bench`.

| shape | `hypre_boomeramg_like` | `muelu_sa_like` |
|---|---:|---:|
| 10000 | 24.208 ms | 446.158 ms |
| 99856 | 247.080 ms | 3.676 s |

### `precond/apply`

Target: `preconditioner_bench`.

| shape | `amg` | `amg_aggregation` | `ilu0` | `ilut` | `jacobi` |
|---|---:|---:|---:|---:|---:|
| 961 | 30.831 µs | 29.831 µs | 7.699 µs | 23.315 µs | 190.26 ns |
| 10000 | 565.339 µs | 322.788 µs | 93.341 µs | 307.146 µs | 198.008 µs |
| 99856 | 3.495 ms | 2.878 ms | 984.912 µs | 3.988 ms | 244.151 µs |

### `precond/apply_into`

Target: `preconditioner_bench`.

| shape | `amg` | `amg_aggregation` | `block_jacobi` | `hilu` | `ilut` | `schwarz` |
|---|---:|---:|---:|---:|---:|---:|
| 961 | 29.275 µs | 29.491 µs | 14.672 µs | 15.766 µs | 23.850 µs | 13.619 µs |
| 10000 | 567.187 µs | 328.469 µs | 66.069 µs | 228.491 µs | 305.959 µs | 68.761 µs |

### `precond/setup`

Target: `preconditioner_bench`.

| shape | `amg_aggregation` | `amg_chebyshev` | `amg_default` | `ilu0` | `ilut_default` | `ilut_tight` | `jacobi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 961 | 1.157 ms | 2.644 ms | 2.471 ms | 62.284 µs | 3.067 ms | 5.355 ms | 2.526 µs |
| 10000 | 13.499 ms | 32.151 ms | 28.965 ms | 668.539 µs | 48.362 ms | 507.643 ms | 24.984 µs |
| 99856 | 126.490 ms | 244.301 ms | 230.254 ms | 7.105 ms | 559.770 ms | 7.530 s | 256.705 µs |

### `roofline_preflight/blas1`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| axpy_f32 | 3.383 µs |
| dot_f32 | 4.220 µs |
| scale_f32 | 11.640 µs |

### `roofline_preflight/cast`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| f32_to_f64 | 119.313 µs |
| f64_to_f32 | 126.196 µs |

### `roofline_preflight/copy`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| d2d_f32 | 20.926 µs |
| h2d_f32 | 21.555 µs |

### `roofline_preflight/gather4`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| f32 | 470.848 µs |

### `roofline_preflight/gemv`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| f32 | 18.185 µs |

### `roofline_preflight/overhead`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| synchronize | 0.62 ns |

### `roofline_preflight/spmv`

Target: `roofline_preflight`.

| shape | `cpu` |
|---|---:|
| csr_f32_prebaked | 124.787 µs |

### `roofline/dense`

Target: `roofline_preflight_bench`.

| shape | `roofline/dense/axpy_f64` | `roofline/dense/copy_f64` | `roofline/dense/dot_f64` | `roofline/dense/fill_f64` | `roofline/dense/nrm2_f64` |
|---|---:|---:|---:|---:|---:|
| axpy_f64 | 17.366 µs | — | — | — | — |
| copy_f64 | — | 467.821 µs | — | — | — |
| dot_f64 | — | — | 14.344 µs | — | — |
| fill_f64 | — | — | — | 142.764 µs | — |
| nrm2_f64 | — | — | — | — | 163.118 µs |

### `roofline/spmv`

Target: `roofline_preflight_bench`.

| shape | `poisson_2d` | `synthetic_long_rows_63nnz` | `synthetic_medium_rows_15nnz` | `synthetic_short_rows_3nnz` |
|---|---:|---:|---:|---:|
| 99856 | 329.209 µs | — | — | — |
| 100000 | — | 4.613 ms | 823.227 µs | 271.169 µs |

### `solver/bicgstab`

Target: `solver_bench`.

| shape | `none` |
|---|---:|
| 961 | 543.223 µs |
| 10000 | 30.464 ms |

### `solver/bicgstab_f32`

Target: `solver_bench`.

| shape | `none` |
|---|---:|
| 961 | 408.996 µs |
| 10000 | 23.238 ms |

### `solver/cg`

Target: `solver_bench`.

| shape | `amg_sgs` | `jacobi` | `none` |
|---|---:|---:|---:|
| 961 | 489.782 µs | 381.053 µs | 326.575 µs |
| 10000 | 10.788 ms | 55.913 ms | 10.557 ms |

### `solver/cg_f16`

Target: `solver_bench`.

| shape | `jacobi` | `none` |
|---|---:|---:|
| 961 | 2.610 ms | 2.056 ms |
| 10000 | 299.062 ms | 192.370 ms |

### `solver/cg_f32`

Target: `solver_bench`.

| shape | `amg_sgs` | `jacobi` | `none` |
|---|---:|---:|---:|
| 961 | 427.032 µs | 301.023 µs | 256.381 µs |
| 10000 | 8.698 ms | 40.366 ms | 8.494 ms |

### `solver/fgmres`

Target: `solver_bench`.

| shape | `amg` | `amg_chebyshev` | `jacobi` |
|---|---:|---:|---:|
| 961 | 491.097 µs | 711.127 µs | 1.148 ms |
| 10000 | 7.855 ms | 13.344 ms | 556.608 ms |

### `solver/gmres`

Target: `solver_bench`.

| shape | `amg` | `ilu0` | `ilut` | `jacobi` | `none` |
|---|---:|---:|---:|---:|---:|
| 961 | 1.040 ms | 466.460 µs | 249.018 µs | 1.155 ms | 1.010 ms |
| 10000 | 426.703 ms | 29.729 ms | 6.693 ms | 519.702 ms | 244.731 ms |

### `solver/gmres_f16`

Target: `solver_bench`.

| shape | `ilu0` | `jacobi` |
|---|---:|---:|
| 961 | 75.121 ms | 95.343 ms |
| 10000 | 16.045 s | 2.251 s |

### `solver/gmres_f32`

Target: `solver_bench`.

| shape | `amg` | `ilu0` | `ilut` |
|---|---:|---:|---:|
| 961 | 625.356 µs | 282.455 µs | 151.707 µs |
| 10000 | 407.833 ms | 18.321 ms | 4.752 ms |

### `solver/gmres_preconditioner_choice`

Target: `solver_bench`.

| shape | `setup_solve/amg` | `setup_solve/amg_agg` | `setup_solve/amg_sa` | `setup_solve/amg_sgs` | `setup_solve/block_jacobi` | `setup_solve/hilu` | `setup_solve/ilut` | `setup_solve/schwarz` | `solve_only/amg` | `solve_only/amg_agg` | `solve_only/amg_cheb` | `solve_only/amg_sa` | `solve_only/amg_sgs` | `solve_only/block_jacobi` | `solve_only/hilu` | `solve_only/ilut` | `solve_only/schwarz` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 43.808 ms | 436.053 ms | 27.519 ms | 46.593 ms | 58.156 ms | 89.894 ms | 56.716 ms | 31.508 ms | 14.280 ms | 424.869 ms | 21.179 ms | 10.443 ms | 17.378 ms | 29.767 ms | 40.937 ms | 6.652 ms | 29.030 ms |

### `solver/helmholtz`

Target: `solver_bench`.

| shape | `gmres/k1` | `gmres/k5` | `gmres/k10` | `gmres_jacobi/k1` | `gmres_jacobi/k5` | `gmres_jacobi/k10` | `idrs4/k1` | `idrs4/k5` | `idrs4/k10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4900 | 53.062 ms | 137.990 ms | 231.395 ms | 124.467 ms | 404.969 ms | 524.570 ms | 57.407 ms | 65.031 ms | 84.840 ms |

### `solver/idrs`

Target: `solver_bench`.

| shape | `s2/none` | `s4/ilut` | `s4/none` | `s8/none` |
|---|---:|---:|---:|---:|
| 961 | 1.245 ms | 189.854 µs | 2.914 ms | 4.229 ms |
| 10000 | 62.138 ms | 7.565 ms | 92.826 ms | 162.657 ms |

### `sparse_lu/factor_convection_diffusion`

Target: `sparse_lu_bench`.

| shape | `partial` | `supernodal_numeric_only` | `supernodal_partial` | `supernodal_threshold_0.1` | `threshold_0.1` |
|---|---:|---:|---:|---:|---:|
| 144 | 238.993 µs | 356.148 µs | 485.672 µs | 484.890 µs | 228.386 µs |
| 400 | 825.493 µs | 1.320 ms | 1.638 ms | 1.637 ms | 827.221 µs |
| 784 | 1.945 ms | 2.892 ms | 3.398 ms | 3.389 ms | 1.904 ms |

### `spmv/bsr`

Target: `spmv_bench`.

| shape | `bsr2` | `bsr3` | `bsr4` |
|---|---:|---:|---:|
| 4096 | 6.102 µs | — | — |
| 6144 | — | 9.347 µs | — |
| 8192 | — | — | 12.621 µs |

### `spmv/csr`

Target: `spmv_bench`.

| shape | `laplacian_3d` | `poisson_2d` | `random_banded` |
|---|---:|---:|---:|
| 961 | — | 5.026 µs | — |
| 1000 | 6.757 µs | — | 20.166 µs |
| 9261 | 51.753 µs | — | — |
| 10000 | — | 52.568 µs | 125.609 µs |
| 97336 | 412.934 µs | — | — |
| 99856 | — | 369.374 µs | — |
| 100000 | — | — | 1.635 ms |

### `spmv/fixtures`

Target: `spmv_bench`.

| shape | `rectangular_duplicate_compact` | `rectangular_duplicate_csr` | `rectangular_duplicate_sell` |
|---|---:|---:|---:|
| 4096 | 25.147 µs | — | 27.087 µs |
| 4096x8192 | — | 29.911 µs | — |

### `spmv/numa`

Target: `spmv_bench`.

| shape | `csr` | `numa_p1` | `numa_pinned_replicated_p1` | `numa_pinned_shared_p1` | `numa_plan` |
|---|---:|---:|---:|---:|---:|
| 10000 | 50.711 µs | 56.953 µs | 162.205 µs | 155.018 µs | 60.545 µs |
| 99856 | 379.404 µs | 593.074 µs | 1.417 ms | 1.304 ms | 595.973 µs |
| 499849 | 2.616 ms | 3.998 ms | 5.825 ms | 5.445 ms | 3.923 ms |

### `spmv/plan`

Target: `spmv_bench`.

| shape | `auto_Csr` | `auto_SellCSigma` | `compact_u32` | `csr` | `irregular_auto_RowBucketedCsr` | `irregular_csr` | `row_bucketed` | `sell_c_sigma` | `uniform_band_auto_SellCSigma` | `uniform_band_csr` | `uniform_band_sell_c_sigma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 53.747 µs | — | 49.341 µs | 53.863 µs | 99.530 µs | 84.668 µs | 104.870 µs | 49.918 µs | 64.853 µs | 70.195 µs | 66.297 µs |
| 99856 | — | 248.533 µs | 164.621 µs | 377.542 µs | — | — | — | 237.117 µs | — | — | — |
| 100000 | — | — | — | — | 438.949 µs | 612.525 µs | 434.226 µs | — | 286.686 µs | 591.188 µs | 356.100 µs |
| 499849 | — | 974.001 µs | 720.958 µs | 2.613 ms | — | — | — | 997.203 µs | — | — | — |

### `spmv/scaling`

Target: `spmv_bench`.

| shape | `spmv/scaling/100` | `spmv/scaling/400` | `spmv/scaling/1024` | `spmv/scaling/2500` | `spmv/scaling/6400` | `spmv/scaling/10000` | `spmv/scaling/25600` | `spmv/scaling/62500` | `spmv/scaling/250000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 576.78 ns | — | — | — | — | — | — | — | — |
| 400 | — | 2.195 µs | — | — | — | — | — | — | — |
| 1024 | — | — | 5.409 µs | — | — | — | — | — | — |
| 2500 | — | — | — | 13.088 µs | — | — | — | — | — |
| 6400 | — | — | — | — | 33.287 µs | — | — | — | — |
| 10000 | — | — | — | — | — | 52.659 µs | — | — | — |
| 25600 | — | — | — | — | — | — | 111.206 µs | — | — |
| 62500 | — | — | — | — | — | — | — | 232.576 µs | — |
| 250000 | — | — | — | — | — | — | — | — | 998.382 µs |

### `spmv/skewed`

Target: `spmv_bench`.

| shape | `matvec` | `matvec_transpose` |
|---|---:|---:|
| 8192x8192/nnz199984 | 138.001 µs | 259.447 µs |

### `spmv/spmm`

Target: `spmv_bench`.

| shape | `separate_spmv` | `spmm` |
|---|---:|---:|
| n9261/k2 | 80.172 µs | 40.887 µs |
| n9261/k4 | 166.089 µs | 41.154 µs |
| n9261/k8 | 322.558 µs | 43.936 µs |
| n97336/k2 | 746.967 µs | 355.487 µs |
| n97336/k4 | 1.406 ms | 345.764 µs |
| n97336/k8 | 2.926 ms | 351.080 µs |

### `spmv/types`

Target: `spmv_bench`.

| shape | `compact_u32` | `csr` | `sell_c_sigma` |
|---|---:|---:|---:|
| complex32 | 28.590 µs | 47.823 µs | 58.760 µs |
| complex64 | 34.999 µs | 98.242 µs | 69.185 µs |
| f32 | 28.036 µs | 48.003 µs | 52.319 µs |
| f64 | 29.410 µs | 47.938 µs | 55.312 µs |

### `spmv/two_socket`

Target: `two_socket_spmv_bench`.

| shape | `large_poisson/p1/replicated_pinned` | `large_poisson/p1/shared_pinned` | `large_poisson/p1/shared_unpinned` | `large_poisson/p2/replicated_pinned` | `large_poisson/p2/shared_pinned` | `large_poisson/p2/shared_unpinned` | `skewed_rows/p1/replicated_pinned` | `skewed_rows/p1/shared_pinned` | `skewed_rows/p1/shared_unpinned` | `skewed_rows/p2/replicated_pinned` | `skewed_rows/p2/shared_pinned` | `skewed_rows/p2/shared_unpinned` | `small_poisson/p1/replicated_pinned` | `small_poisson/p1/shared_pinned` | `small_poisson/p1/shared_unpinned` | `small_poisson/p2/replicated_pinned` | `small_poisson/p2/shared_pinned` | `small_poisson/p2/shared_unpinned` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | — | — | — | — | — | — | — | — | — | — | — | — | 178.981 µs | 171.359 µs | 46.550 µs | 200.952 µs | 189.023 µs | 67.324 µs |
| 100000 | — | — | — | — | — | — | 1.156 ms | 1.009 ms | 517.004 µs | 900.511 µs | 823.238 µs | 410.612 µs | — | — | — | — | — | — |
| 499849 | 6.025 ms | 5.402 ms | 3.793 ms | 4.680 ms | 4.307 ms | 3.743 ms | — | — | — | — | — | — | — | — | — | — | — | — |

## CUDA invocation Criterion estimates

### `backend_gmres/poisson_2d`

Target: `backend_gmres_bench`.

| shape | `cpu_backend_cheb_K=3` | `cpu_backend_cheb_K=5` | `cpu_backend_ir_cheb_K=3` | `cpu_backend_ir_cheb_K=5` | `cpu_backend_ir_inner_K=2` | `cpu_backend_ir_inner_K=3` | `cpu_backend_poly_K=1` | `cpu_backend_poly_K=2` | `cpu_backend_poly_K=3` | `cpu_legacy_ilu` | `cuda_cheb_K=3` | `cuda_cheb_K=5` | `cuda_ir_inner_K=2` | `cuda_ir_inner_K=3` | `cuda_poly_K=1` | `cuda_poly_K=2` | `cuda_poly_K=3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 961 | 13.532 ms | 13.988 ms | 21.316 ms | 21.035 ms | 19.834 ms | 32.196 ms | 17.687 ms | 13.712 ms | 21.068 ms | 803.486 µs | 12.873 ms | 10.392 ms | 15.734 ms | 21.195 ms | 33.098 ms | 18.917 ms | 25.362 ms |
| 10000 | 116.054 ms | 101.194 ms | 144.961 ms | 155.935 ms | 162.710 ms | 222.447 ms | 272.769 ms | 157.186 ms | 234.334 ms | 50.596 ms | 47.050 ms | 34.684 ms | 56.341 ms | 68.878 ms | 105.637 ms | 73.379 ms | 98.064 ms |
| 49729 | 1.164 s | 1.001 s | 1.763 s | 1.285 s | 1.765 s | 2.784 s | 705.126 ms | 934.210 ms | 1.160 s | 1.010 s | 161.619 ms | 111.806 ms | 223.301 ms | 293.633 ms | 145.887 ms | 165.419 ms | 182.429 ms |

### `bem_regular_pair`

Target: `bem_regular_pair_compare`.

| shape | `cpu_parallel_f64` | `cpu_serial_f64` | `cpu_simd_f64` | `cpu_simd_parallel_f64` | `cuda_c32` |
|---|---:|---:|---:|---:|---:|
| 64 | 23.618 µs | 10.680 µs | 46.689 µs | 46.990 µs | 27.758 µs |
| 1024 | 58.908 µs | 171.273 µs | 87.562 µs | 92.156 µs | 73.671 µs |
| 16384 | 265.057 µs | 2.742 ms | 752.803 µs | 327.893 µs | 539.634 µs |
| 262144 | 2.934 ms | — | — | 3.356 ms | 7.116 ms |
| 1048576 | 25.371 ms | — | — | 45.663 ms | 45.360 ms |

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

### `block_gmres/cpu/n512/rhs8`

Target: `block_gmres_accelerator`.

| shape | `block_gmres/cpu/n512/rhs8` |
|---|---:|
| — | 3.283 ms |

### `block_gmres/cuda/n512/rhs8`

Target: `block_gmres_accelerator`.

| shape | `block_gmres/cuda/n512/rhs8` |
|---|---:|
| — | 3.832 ms |

### `gather_cuda`

Target: `explicit_cuda`.

| shape | `cpu` | `cuda` | `cuda_e2e` |
|---|---:|---:|---:|
| 256 | 5.092 µs | 8.903 µs | — |
| 4096 | 82.078 µs | 8.909 µs | 351.357 µs |
| 65536 | 1.499 ms | 21.738 µs | — |
| 262144 | 5.442 ms | 63.457 µs | 41.360 ms |
| 1048576 | 21.682 ms | 316.186 µs | — |

### `hourglass_cuda`

Target: `explicit_cuda`.

| shape | `cpu` | `cuda` | `cuda_e2e` |
|---|---:|---:|---:|
| 256 | 13.272 µs | 96.223 µs | — |
| 4096 | 224.188 µs | 126.219 µs | 571.768 µs |
| 65536 | 4.750 ms | 245.624 µs | — |
| 262144 | 19.583 ms | 603.874 µs | 24.888 ms |
| 1048576 | 79.518 ms | 2.036 ms | — |

### `lumped_mass_cuda`

Target: `explicit_cuda`.

| shape | `cpu` | `cuda_e2e` |
|---|---:|---:|
| 256 | 1.330 µs | — |
| 4096 | 22.134 µs | 173.530 µs |
| 65536 | 427.444 µs | — |
| 262144 | 1.823 ms | 9.505 ms |
| 1048576 | 7.522 ms | — |

### `min_dt_cuda`

Target: `explicit_cuda`.

| shape | `cpu` | `cuda` | `cuda_e2e` |
|---|---:|---:|---:|
| 256 | 634.32 ns | 17.217 µs | — |
| 4096 | 9.875 µs | 17.534 µs | 50.371 µs |
| 65536 | 160.456 µs | 19.462 µs | — |
| 262144 | 646.393 µs | 28.098 µs | 1.444 ms |
| 1048576 | 2.606 ms | 62.380 µs | — |

### `scatter_cuda`

Target: `explicit_cuda`.

| shape | `cpu` | `cuda` | `cuda_e2e` |
|---|---:|---:|---:|
| 256 | 5.137 µs | 14.081 µs | — |
| 4096 | 81.585 µs | 16.796 µs | 231.083 µs |
| 65536 | 1.344 ms | 26.115 µs | — |
| 262144 | 5.564 ms | 55.446 µs | 11.567 ms |
| 1048576 | 21.822 ms | 194.983 µs | — |

### `validate_cuda_parity`

Target: `explicit_cuda`.

| shape | `validate_cuda_parity` |
|---|---:|
| — | 0.49 ns |

### `geqrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 18.757 ms | 18.465 ms |
| 1024 | 73.882 ms | 75.006 ms |
| 2048 | 389.025 ms | 389.357 ms |

### `geqrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 29.669 ms | 40.980 ms |
| 1024 | 109.652 ms | 192.716 ms |
| 2048 | 556.618 ms | 861.411 ms |

### `geqrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 51.012 ms | 30.107 ms |
| 2048 | 257.748 ms | 149.383 ms |

### `geqrf_f64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 14.577 ms | 12.108 ms |
| 1024 | 60.975 ms | 46.600 ms |
| 2048 | 290.142 ms | 251.069 ms |
| 4096 | 2.192 s | 1.291 s |

### `getrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 4.117 ms | 2.561 ms |
| 1024 | 10.653 ms | 13.953 ms |
| 2048 | 42.166 ms | 66.561 ms |

### `getrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 4.523 ms | 4.511 ms |
| 1024 | 15.844 ms | 23.445 ms |
| 2048 | 72.341 ms | 128.773 ms |

### `getrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 5.732 ms | 5.018 ms |
| 2048 | 18.904 ms | 26.974 ms |

### `getrf_f64`

Target: `lapack_compare`.

| shape | `cusolver` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 512 | 5.685 ms | 1.994 ms | 2.660 ms |
| 1024 | 15.321 ms | 7.386 ms | 8.822 ms |
| 2048 | 46.986 ms | 34.154 ms | 43.639 ms |
| 4096 | 178.314 ms | 155.468 ms | 234.089 ms |

### `potrf_c32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 1.632 ms | 1.776 ms |
| 1024 | 5.088 ms | 7.434 ms |
| 2048 | 22.923 ms | 38.567 ms |

### `potrf_c64`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 512 | 2.433 ms | 2.851 ms |
| 1024 | 8.424 ms | 10.283 ms |
| 2048 | 39.729 ms | 55.920 ms |

### `potrf_f32`

Target: `lapack_compare`.

| shape | `openblas` | `sonium` |
|---|---:|---:|
| 1024 | 2.699 ms | 2.654 ms |
| 2048 | 8.281 ms | 9.058 ms |

### `potrf_f64`

Target: `lapack_compare`.

| shape | `cusolver` | `openblas` | `sonium` |
|---|---:|---:|---:|
| 512 | 5.054 ms | 969.156 µs | 1.164 ms |
| 1024 | 10.959 ms | 3.198 ms | 4.609 ms |
| 2048 | 26.789 ms | 16.739 ms | 21.293 ms |
| 4096 | 83.233 ms | 72.812 ms | 102.853 ms |

### `roofline_preflight/bem_regular_pair`

Target: `roofline_preflight`.

| shape | `cuda` |
|---|---:|
| c32 | 635.029 µs |

### `roofline_preflight/blas1`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| axpy_f32 | 3.976 µs | 4.107 µs |
| dot_f32 | 4.699 µs | 24.881 µs |
| scale_f32 | 13.028 µs | 3.794 µs |

### `roofline_preflight/cast`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| f32_to_f64 | 119.975 µs | 4.527 µs |
| f64_to_f32 | 128.728 µs | 4.585 µs |

### `roofline_preflight/copy`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| d2d_f32 | 22.188 µs | 3.052 µs |
| h2d_f32 | 20.970 µs | 83.280 µs |

### `roofline_preflight/gather4`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| f32 | 451.445 µs | 19.606 µs |

### `roofline_preflight/gemv`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| f32 | 21.600 µs | 6.439 µs |

### `roofline_preflight/overhead`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| synchronize | 0.77 ns | 323.26 ns |

### `roofline_preflight/spmv`

Target: `roofline_preflight`.

| shape | `cpu` | `cuda` |
|---|---:|---:|
| csr_f32_prebaked | 130.074 µs | 18.041 µs |

## Corrected invocations

Cargo appended --bench was treated as a case filter; initial invocation timed no cases. The initial invocation remains in the JSON history and raw archive.

```sh
cargo bench --locked -p sonium-solvers-sparse --bench spmv_host_scale -- all
```

Final AMG profile group panicked at invalid Criterion sample size 5; full target rerun with minimum 10. The initial invocation remains in the JSON history and raw archive.

```sh
cargo bench --locked -p sonium-solvers --bench petsc_compare_bench -- --save-baseline cpu
```


## Custom harness results


### cpu `sonium-solvers-sparse/sparse_x86`

```text
SONIUM_SPARSE_PLAN_EVIDENCE {
  "artifact_kind": "sonium-solvers-sparse.ss2.plan-thresholds",
  "cpu_microcode": "0x830107c",
  "cpu_model": "AMD Ryzen Threadripper PRO 3995WX 64-Cores",
  "derived_thresholds": {
    "bsr_block_fill_ratio": 1.0,
    "bsr_saved_bytes_per_apply": 147456,
    "compact_saved_index_bytes_per_apply": 147460,
    "numa_nnz": 65536,
    "row_bucket_cv": 1.0,
    "sell_fill_ratio": 1.0,
    "sell_nnz": 131072,
    "sell_padded_nnz": 131072
  },
  "deterministic_fixture": "ss2-plan-thresholds-v1",
  "evidence": "sonium_sparse_spmv_plan_thresholds",
  "fixture_version": 1,
  "force_scalar": false,
  "measurement_contract": {
    "baseline": "raw CSR",
    "correctness_before_timing": true,
    "deterministic_metadata": true,
    "paired_modes": "native-avx2-fma/scalar",
    "reference_oracle": "independent_scalar_csr",
    "row_parallel_dispatch": "nnz >= 50000 && rows >= 4000 && runtime bandwidth threads > 1",
    "threshold_predicates": "inclusive below/at/above sweeps",
    "threshold_side_semantics": "below/at/above describe the measured metric relative to the configured threshold",
    "timing_scope": "steady_state_apply_only;setup_separate"
  },
  "mode": "native-avx2-fma",
  "records": [
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 0.0,
      "planned_ns": 34355,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=7, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=7, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=7 or saved_index_bytes/apply=147460 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=622600; saved_bytes/apply=0; expected_reuse=7; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=7, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=7, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=7 or saved_index_bytes/apply=147460 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 37431,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 910084,
      "speedup_raw_over_plan": 1.0895357298792026,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 7,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "CompactCsrU32",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 28210,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=8, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=8, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "auto selected compact u32 CSR: expected_reuse=8 >= 8, saved_index_bytes/apply=147460 >= 0"
      ],
      "planner_summary": "format=CompactCsrU32; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=4; chosen_bytes/apply=475140; saved_bytes/apply=147460; expected_reuse=8; saved_bytes/reuse=1179680; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=8, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=8, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; auto selected compact u32 CSR: expected_reuse=8 >= 8, saved_index_bytes/apply=147460 >= 0",
      "predicate_passes": true,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 37008,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "CompactCsrU32",
      "selected_kernel": "avx2-fma",
      "setup_ns": 627068,
      "speedup_raw_over_plan": 1.3118752215526408,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 8,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "CompactCsrU32",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 32939,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=9, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=9, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "auto selected compact u32 CSR: expected_reuse=9 >= 8, saved_index_bytes/apply=147460 >= 0"
      ],
      "planner_summary": "format=CompactCsrU32; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=4; chosen_bytes/apply=475140; saved_bytes/apply=147460; expected_reuse=9; saved_bytes/reuse=1327140; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=9, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=9, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; auto selected compact u32 CSR: expected_reuse=9 >= 8, saved_index_bytes/apply=147460 >= 0",
      "predicate_passes": true,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 35485,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "CompactCsrU32",
      "selected_kernel": "avx2-fma",
      "setup_ns": 563548,
      "speedup_raw_over_plan": 1.0772943926652296,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 9,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "CompactCsrU32",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 28227,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "auto selected compact u32 CSR: expected_reuse=16 >= 8, saved_index_bytes/apply=147460 >= 147459"
      ],
      "planner_summary": "format=CompactCsrU32; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=4; chosen_bytes/apply=475140; saved_bytes/apply=147460; expected_reuse=16; saved_bytes/reuse=2359360; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; auto selected compact u32 CSR: expected_reuse=16 >= 8, saved_index_bytes/apply=147460 >= 147459",
      "predicate_passes": true,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 34300,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "CompactCsrU32",
      "selected_kernel": "avx2-fma",
      "setup_ns": 553969,
      "speedup_raw_over_plan": 1.215148616572785,
      "threshold_dimension": "saved_index_bytes_per_apply",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147459,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "CompactCsrU32",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 28295,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "auto selected compact u32 CSR: expected_reuse=16 >= 8, saved_index_bytes/apply=147460 >= 147460"
      ],
      "planner_summary": "format=CompactCsrU32; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=4; chosen_bytes/apply=475140; saved_bytes/apply=147460; expected_reuse=16; saved_bytes/reuse=2359360; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; auto selected compact u32 CSR: expected_reuse=16 >= 8, saved_index_bytes/apply=147460 >= 147460",
      "predicate_passes": true,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 34633,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "CompactCsrU32",
      "selected_kernel": "avx2-fma",
      "setup_ns": 558107,
      "speedup_raw_over_plan": 1.2239971726453438,
      "threshold_dimension": "saved_index_bytes_per_apply",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147460,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "compact_index",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 32768,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "d4f425eb0b4c1e33",
      "planned_checksum": 77189075.31149994,
      "planned_max_abs": 0.0,
      "planned_ns": 34231,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=147460 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=622600; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=32768 row_nnz=min:8 mean:8.00 max:8 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=622600 u32=Some(475140) row_bucket:buckets=1,largest=4096,bytes=655368 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=32768,bytes=622592 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=32768, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=32768, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=147460 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 77189075.31149994,
      "raw_csr_ns": 34311,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 578446,
      "speedup_raw_over_plan": 1.0023370628962052,
      "threshold_dimension": "saved_index_bytes_per_apply",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147461,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 18495,
      "planner_reasons": [
        "kept CSR over BSR4: expected_reuse=3, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds",
        "kept CSR over SELL-C-sigma: expected_reuse=3, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=3, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=3 or saved_index_bytes/apply=81924 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=360456; saved_bytes/apply=0; expected_reuse=3; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=kept CSR over BSR4: expected_reuse=3, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds; kept CSR over SELL-C-sigma: expected_reuse=3, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=3, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=3 or saved_index_bytes/apply=81924 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18825,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 221329,
      "speedup_raw_over_plan": 1.0178426601784265,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 3,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4914,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=4 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.000"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=4; saved_bytes/reuse=589824; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=4 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18283,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 333842,
      "speedup_raw_over_plan": 3.7205942205942204,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 4,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4855,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=5 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.000"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=5; saved_bytes/reuse=737280; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=5 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18717,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 338160,
      "speedup_raw_over_plan": 3.855200823892894,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 5,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4851,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 147455, block_fill_ratio=1.000 >= 0.000"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=16; saved_bytes/reuse=2359296; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 147455, block_fill_ratio=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18303,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 339423,
      "speedup_raw_over_plan": 3.7730364873222015,
      "threshold_dimension": "saved_bytes_per_apply",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147455,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4844,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 147456, block_fill_ratio=1.000 >= 0.000"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=16; saved_bytes/reuse=2359296; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 147456, block_fill_ratio=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18322,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 335625,
      "speedup_raw_over_plan": 3.782411230388109,
      "threshold_dimension": "saved_bytes_per_apply",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147456,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 18429,
      "planner_reasons": [
        "kept CSR over BSR4: expected_reuse=16, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=81924 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=360456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=kept CSR over BSR4: expected_reuse=16, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=81924 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18294,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 213965,
      "speedup_raw_over_plan": 0.9926745889630474,
      "threshold_dimension": "saved_bytes_per_apply",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 147457,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4871,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.999"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=16; saved_bytes/reuse=2359296; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 0.999",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18729,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 330385,
      "speedup_raw_over_plan": 3.8450010264832684,
      "threshold_dimension": "block_fill_ratio",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 0.999,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Bsr4",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 4835,
      "planner_reasons": [
        "auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 1.000"
      ],
      "planner_summary": "format=Bsr4; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=213000; saved_bytes/apply=147456; expected_reuse=16; saved_bytes/reuse=2359296; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=auto selected BSR4: expected_reuse=16 >= 4, saved_bytes/apply=147456 >= 0, block_fill_ratio=1.000 >= 1.000",
      "predicate_passes": true,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18200,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Bsr4",
      "selected_kernel": "scalar",
      "setup_ns": 339853,
      "speedup_raw_over_plan": 3.764219234746639,
      "threshold_dimension": "block_fill_ratio",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.0,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "bsr",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 16384,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "152bb9e02f6d301b",
      "planned_checksum": 38595579.81039997,
      "planned_max_abs": 0.0,
      "planned_ns": 18389,
      "planner_reasons": [
        "kept CSR over BSR4: expected_reuse=16, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=81924 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=360456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=16384 row_nnz=min:4 mean:4.00 max:4 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=360456 u32=Some(278532) row_bucket:buckets=1,largest=4096,bytes=393224 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=16384,bytes=360448 bsr2:fill=1.000,bytes=245768 bsr4:fill=1.000,bytes=213000; reasons=kept CSR over BSR4: expected_reuse=16, saved_bytes/apply=147456, block_fill_ratio=1.000 below BSR thresholds; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=16384, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=16384, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=81924 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 38595579.81039997,
      "raw_csr_ns": 18259,
      "raw_max_abs": 0.0,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 221860,
      "speedup_raw_over_plan": 0.992930556310838,
      "threshold_dimension": "block_fill_ratio",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.001,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 98999,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=7, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=7, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=7 or saved_index_bytes/apply=557060 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293768; saved_bytes/apply=0; expected_reuse=7; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=7, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=7, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=7 or saved_index_bytes/apply=557060 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 96665,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 3427040,
      "speedup_raw_over_plan": 0.9764240042828716,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 7,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 73061,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=8 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=8; saved_bytes/reuse=64; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=8 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 92316,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5263528,
      "speedup_raw_over_plan": 1.26354689916645,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 8,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 77667,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=9 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=9; saved_bytes/reuse=72; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=9 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 93368,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5108044,
      "speedup_raw_over_plan": 1.2021579306526582,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 9,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 77474,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 131071, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=16; saved_bytes/reuse=128; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 131071, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 90849,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5095790,
      "speedup_raw_over_plan": 1.1726385626145546,
      "threshold_dimension": "nnz",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 131071,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 82476,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 131072, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=16; saved_bytes/reuse=128; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 131072, fill_ratio=1.000 >= 0.000, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 82462,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5124875,
      "speedup_raw_over_plan": 0.9998302536495466,
      "threshold_dimension": "nnz",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 131072,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 82890,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=557060 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293768; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=557060 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 87774,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 3259763,
      "speedup_raw_over_plan": 1.0589214621787912,
      "threshold_dimension": "nnz",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 131073,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 83613,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.999, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=16; saved_bytes/reuse=128; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 0.999, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 80989,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5341495,
      "speedup_raw_over_plan": 0.9686173202731633,
      "threshold_dimension": "fill_ratio",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 0.999,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "SellCSigma",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 82580,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 1.000, padding_overhead_nnz=0"
      ],
      "planner_summary": "format=SellCSigma; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293760; saved_bytes/apply=8; expected_reuse=16; saved_bytes/reuse=128; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; auto selected SELL-C-sigma: expected_reuse=16 >= 8, nnz=131072 >= 0, fill_ratio=1.000 >= 1.000, padding_overhead_nnz=0",
      "predicate_passes": true,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 80760,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "SellCSigma",
      "selected_kernel": "avx2-fma",
      "setup_ns": 5133391,
      "speedup_raw_over_plan": 0.9779607653184791,
      "threshold_dimension": "fill_ratio",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.0,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "sell_c_sigma",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 131072,
        "row_nnz_cv": 0.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "3b1cf245f6c22550",
      "planned_checksum": 617429483.7720009,
      "planned_max_abs": 7.105427357601002e-15,
      "planned_ns": 85231,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=557060 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=2293768; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=131072 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=2293768 u32=Some(1736708) row_bucket:buckets=1,largest=8192,bytes=2359304 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=131072,bytes=2293760 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=131072, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=131072, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=557060 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 617429483.7720009,
      "raw_csr_ns": 88922,
      "raw_max_abs": 7.105427357601002e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 3244304,
      "speedup_raw_over_plan": 1.0433058394246224,
      "threshold_dimension": "fill_ratio",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.001,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543008,
      "planned_max_abs": 5.684341886080802e-14,
      "planned_ns": 161380,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=3, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=3, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=3 or saved_index_bytes/apply=1081348 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4390920; saved_bytes/apply=0; expected_reuse=3; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=3, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=3, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=3 or saved_index_bytes/apply=1081348 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 174300,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 7484905,
      "speedup_raw_over_plan": 1.0800594869252695,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 3,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 167444,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=4, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=4 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.000"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=4; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=4, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=4 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 159424,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7727654,
      "speedup_raw_over_plan": 0.9521033897900193,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 4,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 162420,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=5, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=5 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.000"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=5; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=5, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=5 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 192344,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7852120,
      "speedup_raw_over_plan": 1.1842383942864179,
      "threshold_dimension": "expected_reuse",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 5,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 161608,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 262143, row_nnz_cv=1.000 >= 0.000"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 262143, row_nnz_cv=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 157117,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7843403,
      "speedup_raw_over_plan": 0.9722105341319737,
      "threshold_dimension": "nnz",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 262143,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 152877,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 262144, row_nnz_cv=1.000 >= 0.000"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 262144, row_nnz_cv=1.000 >= 0.000",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 169566,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7826171,
      "speedup_raw_over_plan": 1.1091661924292078,
      "threshold_dimension": "nnz",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 262144,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543008,
      "planned_max_abs": 5.684341886080802e-14,
      "planned_ns": 160115,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=1081348 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4390920; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=1081348 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 174961,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 7366670,
      "speedup_raw_over_plan": 1.0927208568841145,
      "threshold_dimension": "nnz",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 262145,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 159231,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.999"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 0.999",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 161423,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7801163,
      "speedup_raw_over_plan": 1.0137661636239175,
      "threshold_dimension": "row_nnz_cv",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 0.999,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 4.76837158203125e-7,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "RowBucketedCsr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543013,
      "planned_max_abs": 0.0,
      "planned_ns": 149370,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 1.000"
      ],
      "planner_summary": "format=RowBucketedCsr; selected_kernel=scalar; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4456456; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; auto selected row-bucketed CSR: expected_reuse=16 >= 4, nnz=262144 >= 0, row_nnz_cv=1.000 >= 1.000",
      "predicate_passes": true,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 159437,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "RowBucketedCsr",
      "selected_kernel": "scalar",
      "setup_ns": 7844937,
      "speedup_raw_over_plan": 1.0673963982057977,
      "threshold_dimension": "row_nnz_cv",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.0,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "row_bucket",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 8192,
        "conditioning_proxy": 1.0,
        "empty_rows": 4096,
        "nnz": 262144,
        "row_nnz_cv": 1.0,
        "rows": 8192
      },
      "format_match": true,
      "matrix_checksum": "b3f5c0f04dcab236",
      "planned_checksum": 1235018402.0543008,
      "planned_max_abs": 5.684341886080802e-14,
      "planned_ns": 163279,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=1081348 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=4390920; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=8192 cols=8192 nnz=262144 row_nnz=min:0 mean:32.00 max:64 stddev:32.00 cv:1.000 empty=4096 u32_indices=true bytes/apply usize=4390920 u32=Some(3309572) row_bucket:buckets=2,largest=4096,bytes=4456456 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=262144,bytes=4390912 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=262144, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=262144, row_nnz_cv=1.000, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=1081348 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 1235018402.0543008,
      "raw_csr_ns": 173456,
      "raw_max_abs": 5.684341886080802e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 4,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 7364356,
      "speedup_raw_over_plan": 1.0623288971637503,
      "threshold_dimension": "row_nnz_cv",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 1.001,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "NumaCsr",
      "family": "numa",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 65536,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "735a11a92a11a861",
      "planned_checksum": 154379580.17879966,
      "planned_max_abs": 1.0658141036401503e-14,
      "planned_ns": 100813,
      "planner_reasons": [
        "auto selected NUMA CSR: partitions=2, nnz=65536 >= threshold=65535"
      ],
      "planner_summary": "format=NumaCsr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=1146888; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=65536 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=1146888 u32=Some(868356) row_bucket:buckets=1,largest=4096,bytes=1179656 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=65536,bytes=1146880 ; reasons=auto selected NUMA CSR: partitions=2, nnz=65536 >= threshold=65535",
      "predicate_passes": true,
      "raw_checksum": 154379580.17879966,
      "raw_csr_ns": 53543,
      "raw_max_abs": 1.0658141036401503e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "NumaCsr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 3578066,
      "speedup_raw_over_plan": 0.53111205896065,
      "threshold_dimension": "nnz",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 65535,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "NumaCsr",
      "family": "numa",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 65536,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "735a11a92a11a861",
      "planned_checksum": 154379580.17879966,
      "planned_max_abs": 1.0658141036401503e-14,
      "planned_ns": 99756,
      "planner_reasons": [
        "auto selected NUMA CSR: partitions=2, nnz=65536 >= threshold=65536"
      ],
      "planner_summary": "format=NumaCsr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=1146888; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=65536 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=1146888 u32=Some(868356) row_bucket:buckets=1,largest=4096,bytes=1179656 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=65536,bytes=1146880 ; reasons=auto selected NUMA CSR: partitions=2, nnz=65536 >= threshold=65536",
      "predicate_passes": true,
      "raw_checksum": 154379580.17879966,
      "raw_csr_ns": 51061,
      "raw_max_abs": 1.0658141036401503e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "NumaCsr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 2786266,
      "speedup_raw_over_plan": 0.5118589358033602,
      "threshold_dimension": "nnz",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 65536,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "format_specific",
      "expected_format": "Csr",
      "family": "numa",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.0,
        "empty_rows": 0,
        "nnz": 65536,
        "row_nnz_cv": 0.0,
        "rows": 4096
      },
      "format_match": true,
      "matrix_checksum": "735a11a92a11a861",
      "planned_checksum": 154379580.17879966,
      "planned_max_abs": 1.0658141036401503e-14,
      "planned_ns": 52198,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=16, nnz=65536, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=16, nnz=65536, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=278532 below compact thresholds",
        "kept CSR: nnz=65536 below NUMA threshold=65537"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=1146888; saved_bytes/apply=0; expected_reuse=16; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4096 cols=4096 nnz=65536 row_nnz=min:16 mean:16.00 max:16 stddev:0.00 cv:0.000 empty=0 u32_indices=true bytes/apply usize=1146888 u32=Some(868356) row_bucket:buckets=1,largest=4096,bytes=1179656 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=65536,bytes=1146880 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=16, nnz=65536, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=16, nnz=65536, row_nnz_cv=0.000, buckets=1 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=16 or saved_index_bytes/apply=278532 below compact thresholds; kept CSR: nnz=65536 below NUMA threshold=65537",
      "predicate_passes": false,
      "raw_checksum": 154379580.17879966,
      "raw_csr_ns": 53411,
      "raw_max_abs": 1.0658141036401503e-14,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 1695110,
      "speedup_raw_over_plan": 1.0232384382543394,
      "threshold_dimension": "nnz",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": 65537,
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "sequential",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.04000079501589831,
        "empty_rows": 0,
        "nnz": 49999,
        "row_nnz_cv": 0.04000079501589831,
        "rows": 4000
      },
      "format_match": true,
      "matrix_checksum": "a56dc111e3063a58",
      "planned_checksum": 112721547.70320007,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 56078,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=49999, fill_ratio=1.000, padding_overhead_nnz=1 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=49999, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216000 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896760; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4000 cols=4096 nnz=49999 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896760 u32=Some(680760) row_bucket:buckets=2,largest=2001,bytes=928760 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50000,bytes=896768 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=49999, fill_ratio=1.000, padding_overhead_nnz=1 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=49999, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216000 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 112721547.70320007,
      "raw_csr_ns": 55955,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 1127946,
      "speedup_raw_over_plan": 0.9978066264845394,
      "threshold_dimension": "nnz_and_rows",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 49999,
        "nnz_threshold": 50000,
        "rows": 4000,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "row_parallel",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.04,
        "empty_rows": 0,
        "nnz": 50000,
        "row_nnz_cv": 0.04,
        "rows": 4000
      },
      "format_match": true,
      "matrix_checksum": "51fcb627311d7b5e",
      "planned_checksum": 112724030.10320006,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 45778,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216004 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896776; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4000 cols=4096 nnz=50000 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896776 u32=Some(680772) row_bucket:buckets=2,largest=2000,bytes=928776 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50000,bytes=896768 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216004 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": true,
      "raw_checksum": 112724030.10320006,
      "raw_csr_ns": 46459,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 962092,
      "speedup_raw_over_plan": 1.0148761413779546,
      "threshold_dimension": "nnz_and_rows",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 50000,
        "nnz_threshold": 50000,
        "rows": 4000,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "row_parallel",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.03999919501609995,
        "empty_rows": 0,
        "nnz": 50001,
        "row_nnz_cv": 0.03999919501609995,
        "rows": 4000
      },
      "format_match": true,
      "matrix_checksum": "55acfa5a271b2c67",
      "planned_checksum": 112726464.92000006,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 47114,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50001, fill_ratio=1.000, padding_overhead_nnz=15 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50001, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216008 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896792; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4000 cols=4096 nnz=50001 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896792 u32=Some(680784) row_bucket:buckets=2,largest=2001,bytes=928792 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50016,bytes=897024 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50001, fill_ratio=1.000, padding_overhead_nnz=15 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50001, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216008 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": true,
      "raw_checksum": 112726464.92000006,
      "raw_csr_ns": 45715,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 1058254,
      "speedup_raw_over_plan": 0.9703060661374538,
      "threshold_dimension": "nnz_and_rows",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 50001,
        "nnz_threshold": 50000,
        "rows": 4000,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "sequential",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.039989218547005254,
        "empty_rows": 0,
        "nnz": 50000,
        "row_nnz_cv": 0.039989218547005254,
        "rows": 3999
      },
      "format_match": true,
      "matrix_checksum": "1eada783ce696e34",
      "planned_checksum": 112694379.53520006,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 54929,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=4 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216000 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896760; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=3999 cols=4096 nnz=50000 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896760 u32=Some(680760) row_bucket:buckets=2,largest=2012,bytes=928752 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50004,bytes=896816 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=4 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216000 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": false,
      "raw_checksum": 112694379.53520006,
      "raw_csr_ns": 56370,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": false,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 172857,
      "speedup_raw_over_plan": 1.0262338655355094,
      "threshold_dimension": "rows",
      "threshold_side": "below",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 50000,
        "nnz_threshold": 50000,
        "rows": 3999,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "row_parallel",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.04,
        "empty_rows": 0,
        "nnz": 50000,
        "row_nnz_cv": 0.04,
        "rows": 4000
      },
      "format_match": true,
      "matrix_checksum": "51fcb627311d7b5e",
      "planned_checksum": 112724030.10320006,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 47328,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216004 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896776; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4000 cols=4096 nnz=50000 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896776 u32=Some(680772) row_bucket:buckets=2,largest=2000,bytes=928776 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50000,bytes=896768 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=0 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216004 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": true,
      "raw_checksum": 112724030.10320006,
      "raw_csr_ns": 47284,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 922577,
      "speedup_raw_over_plan": 0.9990703177822853,
      "threshold_dimension": "rows",
      "threshold_side": "at",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 50000,
        "nnz_threshold": 50000,
        "rows": 4000,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    },
    {
      "action": "forward",
      "checksum_delta": 0.0,
      "correctness_before_timing": true,
      "correctness_status": "passed",
      "dtype": "f64",
      "execution_mode": "row_parallel",
      "expected_format": "Csr",
      "family": "row_parallel",
      "features": "arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false",
      "fixture": {
        "cols": 4096,
        "conditioning_proxy": 0.04000921893764075,
        "empty_rows": 0,
        "nnz": 50000,
        "row_nnz_cv": 0.04000921893764075,
        "rows": 4001
      },
      "format_match": true,
      "matrix_checksum": "8208e2332724f6aa",
      "planned_checksum": 112752103.12850004,
      "planned_max_abs": 3.552713678800501e-15,
      "planned_ns": 48031,
      "planner_reasons": [
        "kept CSR: no 2/3/4 block structure saves bytes",
        "kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=12 below SELL thresholds",
        "kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds",
        "kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216008 below compact thresholds",
        "kept CSR: only one NUMA partition detected/requested"
      ],
      "planner_summary": "format=Csr; selected_kernel=avx2-fma; features=arch=x86_64;avx2=true;fma=true;avx2_fma=true;disable_fma=false;force_scalar=false; chosen_index_bytes=8; chosen_bytes/apply=896792; saved_bytes/apply=0; expected_reuse=1; saved_bytes/reuse=0; transpose_prebaked=false; hermitian_prebaked=false; rows=4001 cols=4096 nnz=50000 row_nnz=min:12 mean:12.50 max:13 stddev:0.50 cv:0.040 empty=0 u32_indices=true bytes/apply usize=896792 u32=Some(680784) row_bucket:buckets=2,largest=2013,bytes=928800 sell_c_sigma:C=16,sigma=256,fill=1.000,padded_nnz=50012,bytes=896976 ; reasons=kept CSR: no 2/3/4 block structure saves bytes; kept CSR over SELL-C-sigma: expected_reuse=1, nnz=50000, fill_ratio=1.000, padding_overhead_nnz=12 below SELL thresholds; kept CSR over row-bucketed CSR: expected_reuse=1, nnz=50000, row_nnz_cv=0.040, buckets=2 below row-bucket thresholds; kept CSR: u32 indices fit, but expected_reuse=1 or saved_index_bytes/apply=216008 below compact thresholds; kept CSR: only one NUMA partition detected/requested",
      "predicate_passes": true,
      "raw_checksum": 112752103.12850004,
      "raw_csr_ns": 46205,
      "raw_max_abs": 3.552713678800501e-15,
      "reference_oracle": "independent_scalar_csr",
      "repeats": 12,
      "runtime_bandwidth_threads": 16,
      "runtime_parallel_selected": true,
      "selected_format": "Csr",
      "selected_kernel": "avx2-fma",
      "setup_ns": 175903,
      "speedup_raw_over_plan": 0.9619828860527576,
      "threshold_dimension": "rows",
      "threshold_side": "above",
      "threshold_side_semantics": "measured metric relative to configured threshold",
      "threshold_value": {
        "nnz": 50000,
        "nnz_threshold": 50000,
        "rows": 4001,
        "rows_threshold": 4000
      },
      "tolerance": 1e-9
    }
  ],
  "runtime_avx2": true,
  "runtime_fma": true,
  "rustc_verbose": "rustc 1.99.1 (58cf8f9c3 2026-10-13)\nbinary: rustc\ncommit-hash: 58cf8f9c35b355199727627d07ae34a4e2846d67\ncommit-date: 2026-10-13\nhost: x86_64-unknown-linux-gnu\nrelease: 1.99.1\nLLVM version: 23.1.1",
  "rustflags": "",
  "schema": 2,
  "status": "passed",
  "target_arch": "x86_64",
  "target_os": "linux",
  "threshold_metadata": {
    "families": [
      "compact_index",
      "bsr",
      "sell_c_sigma",
      "row_bucket",
      "numa",
      "row_parallel"
    ],
    "fixture": "ss2-plan-thresholds-v1",
    "reference_oracle": "independent_scalar_csr",
    "schema": "sonium-solvers-sparse.ss2.threshold-metadata/v1",
    "sides": [
      "below",
      "at",
      "above"
    ]
  }
}
```

### cpu `sonium-solvers-sparse/spmv_host_scale`

```text
spmv_host_scale parallelism=128 compute_threads=128 bandwidth_threads=16 rayon_current_main=16
 small rows=   4096 nnz=   102244 tier_threads= 16      0.105 ms/iter     12.3 GB/s checksum=2.408634878434498e8
{"bench":"spmv_host_scale","case":"small","rows":4096,"nnz":102244,"tier_threads":16,"unchecked":false,"ns_per_iter":105450.9,"gbps":12.26}
medium rows=  50000 nnz=  3049070 tier_threads= 32      2.880 ms/iter     13.0 GB/s checksum=8.765892281306912e10
{"bench":"spmv_host_scale","case":"medium","rows":50000,"nnz":3049070,"tier_threads":32,"unchecked":false,"ns_per_iter":2879868.8,"gbps":12.98}
 large rows= 361591 nnz= 34348889 tier_threads= 32     29.816 ms/iter     14.0 GB/s checksum=7.141351303201463e12
{"bench":"spmv_host_scale","case":"large","rows":361591,"nnz":34348889,"tier_threads":32,"unchecked":false,"ns_per_iter":29816203.3,"gbps":14.02}
```

### cpu `sonium-solvers/selection_evidence_bench`

```text
Gnuplot not found, using plotters backend

# Selection evidence (facade Auto dispatch)

| case | class | scalar | N | nnz | assumption | resolved | setup ms | solve ms | total ms | iters | residual | backward err | mfg err | converged | peak KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poisson-2d | SPD Laplacian | f64 | 2304 | 11328 | General | GmresIlu | 0.168 | 2.944 | 3.112 | 50 | 5.47e-10 | 7.51e-13 | 8.59e-10 | true | 984.0 |
| poisson-2d-cgamg | SPD Laplacian | f64 | 2304 | 11328 | PositiveDefinite | CgAmg | 11.018 | 38.559 | 49.577 | 8 | 3.35e-9 | 4.60e-12 | 3.11e-9 | true | 693.0 |
| convection-diffusion-2d | nonsymmetric upwind | f64 | 4096 | 20224 | General | GmresIlu | 0.297 | 10.027 | 10.324 | 88 | 6.26e-10 | 5.55e-13 | 4.08e-9 | true | 1752.0 |
| helmholtz-2d | complex indefinite | Complex64 | 1024 | 4992 | General | GmresIlu | 0.200 | 16.243 | 16.443 | 346 | 9.98e-10 | 3.17e-12 | 2.34e-9 | true | 786.0 |
| helmholtz-2d-large | complex indefinite (large arm) | Complex64 | 9216 | 45696 | General | FgmresSchwarz | 4.123 | 298.816 | 302.938 | 523 | 9.83e-10 | 4.67e-13 | 3.29e-8 | true | 7789.5 |
| laplacian-3d-large | SPD Laplacian 3D (large arm) | f64 | 8000 | 53600 | General | GmresIlu | 0.941 | 12.763 | 13.704 | 26 | 7.76e-10 | 8.05e-13 | 7.39e-10 | true | 3862.5 |
| saddle-point-kkt | KKT block (contract scale) | f64 | 4 | 10 | General | solve_saddle_point(explicit) | n/a | n/a | 0.022 | 3 | 1.25e-16 | 3.78e-17 | 1.56e-16 | true | 1.4 |

Protocol: 1 warm + 5 timed facade solves, median total; setup = median of 5 explicit preconditioner builds through the same public constructors the facade uses; solve = total - setup (derived). Memory is a lower-bound model (PERF.md style), not RSS.
```

## Supplemental solver reports

Measured 2026-10-24T17:41:51.755111+00:00 through 2026-10-24T17:56:40.178870+00:00.

- `direct`: exit 0, 17.7 s; passed report published=True; failed-validation data retained=False.
- `iterative`: exit 1, 234.0 s; passed report published=False; failed-validation data retained=True.

### Iterative PETSc validation failed

The [current measured dataset](ITERATIVE_PERF.json) retains all 108 runs. Validation checks: 37 passed, 6 failed. The mismatches below do not support a matched-convergence speedup claim; preconditioner implementations, restart policies and stopping rules can differ.

| solver | preconditioner | matrix | n | validation failure | Sonium iterations | PETSc iterations |
|---|---|---|---:|---|---:|---:|
| gmres | amg | poisson_2d | 10000 | Convergence mismatch: sonium=false, petsc=true | 509 | 7 |
| gmres | amg | poisson_2d | 99856 | Convergence mismatch: sonium=false, petsc=true | 510 | 7 |
| bicgstab | none | poisson_2d | 99856 | Convergence mismatch: sonium=false, petsc=true | 500 | 373 |
| gmres | none | poisson_2d | 10000 | Convergence mismatch: sonium=true, petsc=false | 1043 | 500 |
| gmres | jacobi | poisson_2d | 10000 | Convergence mismatch: sonium=true, petsc=false | 1043 | 500 |
| gmres | ilu | poisson_2d | 99856 | Convergence mismatch: sonium=true, petsc=false | 917 | 500 |

- `eigen`: exit 0, 16.0 s; passed report published=True; failed-validation data retained=False.
- `preconditioners`: exit 0, 7.8 s; passed report published=True; failed-validation data retained=False.
- `cuda-preconditioners`: exit 0, 33.2 s; passed report published=True; failed-validation data retained=False.
- `gmres-ir`: exit 0, 579.8 s; passed report published=True; failed-validation data retained=False.

### CPU/CUDA preconditioner scaling

[CUDA_PRECONDITIONERS.csv](CUDA_PRECONDITIONERS.csv) retains raw seconds, iteration counts and convergence flags.

| backend | precond | n | setup_seconds | apply_seconds |
| --- | --- | --- | --- | --- |
| cpu | point-jacobi | 103823 | 0.005100293 | 0.000580412 |
| cpu | poly-jacobi | 103823 | 0.006906274 | 0.006816819 |
| cpu | chebyshev | 103823 | 0.02701412 | 0.007133724 |
| cpu | point-jacobi | 512000 | 0.030021899 | 0.002086604 |
| cpu | poly-jacobi | 512000 | 0.039002964 | 0.028843699 |
| cpu | chebyshev | 512000 | 0.155453789 | 0.031370601 |
| cpu | point-jacobi | 1000000 | 0.037310738 | 0.003730589 |
| cpu | poly-jacobi | 1000000 | 0.076100298 | 0.055804804 |
| cpu | chebyshev | 1000000 | 0.297125146 | 0.061612627 |
| cuda | point-jacobi | 103823 | 0.004025196 | 0.000044777 |
| cuda | poly-jacobi | 103823 | 0.003047043 | 0.000314212 |
| cuda | chebyshev | 103823 | 0.022467246 | 0.000144273 |
| cuda | point-jacobi | 512000 | 0.015869166 | 0.000050051 |
| cuda | poly-jacobi | 512000 | 0.016709397 | 0.000556796 |
| cuda | chebyshev | 512000 | 0.125598376 | 0.000382894 |
| cuda | point-jacobi | 1000000 | 0.030553606 | 0.000071744 |
| cuda | poly-jacobi | 1000000 | 0.032088344 | 0.000903116 |
| cuda | chebyshev | 1000000 | 0.2396787 | 0.000689107 |

### CPU/CUDA mixed-precision scaling

[GMRES_IR_SCALING.csv](GMRES_IR_SCALING.csv) retains raw seconds, iteration counts and convergence flags.

| backend | mode | n | wall_seconds | outer_iters | inner_iters | residual | converged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | f64 | 103823 | 0.403624159 | 36 | 0 | 5.978106e-9 | true |
| cpu | ir | 103823 | 0.470588648 | 3 | 53 | 3.033596e-9 | true |
| cpu | f64 | 512000 | 11.289184298 | 200 | 0 | 2.521072e-7 | false |
| cpu | ir | 512000 | 26.751426166999998 | 15 | 724 | 8.280905e-9 | true |
| cpu | f64 | 1000000 | 21.923344449 | 200 | 0 | 5.545990e-8 | false |
| cpu | ir | 1000000 | 117.326097665 | 34 | 1680 | 6.431864e-9 | true |
| cuda | f64 | 103823 | 0.024429578 | 36 | 0 | 5.978107e-9 | true |
| cuda | ir | 103823 | 0.040877703 | 3 | 53 | 3.108247e-9 | true |
| cuda | f64 | 512000 | 0.552277156 | 200 | 0 | 2.602785e-7 | false |
| cuda | ir | 512000 | 2.074114955 | 16 | 774 | 4.600055e-9 | true |
| cuda | f64 | 1000000 | 0.996995906 | 200 | 0 | 5.545990e-8 | false |
| cuda | ir | 1000000 | 9.222278601 | 33 | 1630 | 5.158520e-9 | true |
