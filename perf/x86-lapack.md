# x86-64 (Linux) — Dense LAPACK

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
cargo bench --locked -p sonium-solvers-direct --bench lapack_compare --features bench-openblas -- --save-baseline cpu
```

## Results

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
