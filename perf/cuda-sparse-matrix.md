# CUDA (NVIDIA GPU, Linux) — Sparse matrix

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
cargo bench --locked -p sonium-compute --bench roofline_preflight --features bench-openblas,cuda -- --save-baseline cuda
```

## Results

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
