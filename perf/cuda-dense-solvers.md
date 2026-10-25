# CUDA (NVIDIA GPU, Linux) — Dense solvers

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

This rerun measures dense factorization through `lapack_compare`. A fresh CUDA factor-plus-solve measurement is not supplied by this inventory.

## Commands

```sh
cargo bench --locked -p sonium-solvers-direct --bench lapack_compare --features bench-openblas,cuda -- --save-baseline cuda
```

## Results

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
