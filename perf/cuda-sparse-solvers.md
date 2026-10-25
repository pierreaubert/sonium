# CUDA (NVIDIA GPU, Linux) — Sparse solvers + preconditioners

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
cargo bench --locked -p sonium-compute --bench block_gmres_accelerator --features bench-openblas,cuda -- --save-baseline cuda
```

```sh
cargo bench --locked -p sonium-solvers --bench backend_gmres_bench --features cuda -- --save-baseline cuda
```

## Results

### `backend_gmres/poisson_2d`

Target: `backend_gmres_bench`.

| shape | `cpu_backend_cheb_K=3` | `cpu_backend_cheb_K=5` | `cpu_backend_ir_cheb_K=3` | `cpu_backend_ir_cheb_K=5` | `cpu_backend_ir_inner_K=2` | `cpu_backend_ir_inner_K=3` | `cpu_backend_poly_K=1` | `cpu_backend_poly_K=2` | `cpu_backend_poly_K=3` | `cpu_legacy_ilu` | `cuda_cheb_K=3` | `cuda_cheb_K=5` | `cuda_ir_inner_K=2` | `cuda_ir_inner_K=3` | `cuda_poly_K=1` | `cuda_poly_K=2` | `cuda_poly_K=3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 961 | 13.532 ms | 13.988 ms | 21.316 ms | 21.035 ms | 19.834 ms | 32.196 ms | 17.687 ms | 13.712 ms | 21.068 ms | 803.486 µs | 12.873 ms | 10.392 ms | 15.734 ms | 21.195 ms | 33.098 ms | 18.917 ms | 25.362 ms |
| 10000 | 116.054 ms | 101.194 ms | 144.961 ms | 155.935 ms | 162.710 ms | 222.447 ms | 272.769 ms | 157.186 ms | 234.334 ms | 50.596 ms | 47.050 ms | 34.684 ms | 56.341 ms | 68.878 ms | 105.637 ms | 73.379 ms | 98.064 ms |
| 49729 | 1.164 s | 1.001 s | 1.763 s | 1.285 s | 1.765 s | 2.784 s | 705.126 ms | 934.210 ms | 1.160 s | 1.010 s | 161.619 ms | 111.806 ms | 223.301 ms | 293.633 ms | 145.887 ms | 165.419 ms | 182.429 ms |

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

## Preconditioner setup/apply scaling

Raw seconds and convergence flags from [CUDA_PRECONDITIONERS.csv](CUDA_PRECONDITIONERS.csv). Failed convergence rows remain visible and do not establish time to tolerance.

| backend | precond | n | setup_seconds | apply_seconds |
| --- | --- | --- | --- | --- |
| cuda | point-jacobi | 103823 | 0.004025196 | 0.000044777 |
| cuda | poly-jacobi | 103823 | 0.003047043 | 0.000314212 |
| cuda | chebyshev | 103823 | 0.022467246 | 0.000144273 |
| cuda | point-jacobi | 512000 | 0.015869166 | 0.000050051 |
| cuda | poly-jacobi | 512000 | 0.016709397 | 0.000556796 |
| cuda | chebyshev | 512000 | 0.125598376 | 0.000382894 |
| cuda | point-jacobi | 1000000 | 0.030553606 | 0.000071744 |
| cuda | poly-jacobi | 1000000 | 0.032088344 | 0.000903116 |
| cuda | chebyshev | 1000000 | 0.2396787 | 0.000689107 |

## Mixed-precision GMRES-IR scaling

Raw seconds and convergence flags from [GMRES_IR_SCALING.csv](GMRES_IR_SCALING.csv). Failed convergence rows remain visible and do not establish time to tolerance.

| backend | mode | n | wall_seconds | outer_iters | inner_iters | residual | converged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | f64 | 103823 | 0.024429578 | 36 | 0 | 5.978107e-9 | true |
| cuda | ir | 103823 | 0.040877703 | 3 | 53 | 3.108247e-9 | true |
| cuda | f64 | 512000 | 0.552277156 | 200 | 0 | 2.602785e-7 | false |
| cuda | ir | 512000 | 2.074114955 | 16 | 774 | 4.600055e-9 | true |
| cuda | f64 | 1000000 | 0.996995906 | 200 | 0 | 5.545990e-8 | false |
| cuda | ir | 1000000 | 9.222278601 | 33 | 1630 | 5.158520e-9 | true |
