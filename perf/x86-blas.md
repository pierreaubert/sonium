# x86-64 (Linux) — Dense BLAS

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
cargo bench --locked -p sonium-compute --bench blas1_compare --features bench-openblas -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-compute --bench blas2_compare --features bench-openblas -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-compute --bench blas3_compare --features bench-openblas -- --save-baseline cpu
```

## Results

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

> **Invalid arm — do not quote as bf16 performance** (Phase B5): `sonium_bf16` widens to f32 and routes through `sgemm`/scalar fallback; these rows measure conversion + fallback. See [INVALID_ARMS.md](INVALID_ARMS.md).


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
