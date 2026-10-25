# x86-64 (Linux) — Sparse solvers + preconditioners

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
cargo bench --locked -p sonium-compute --bench block_gmres_accelerator --features bench-openblas -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench backend_gmres_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench multifrontal_blr_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench petsc_compare_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench preconditioner_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench selection_evidence_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench solver_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench sparse_lu_bench -- --save-baseline cpu
```

## Results

### `backend_gmres/poisson_2d`

Target: `backend_gmres_bench`.

| shape | `cpu_backend_cheb_K=3` | `cpu_backend_cheb_K=5` | `cpu_backend_ir_cheb_K=3` | `cpu_backend_ir_cheb_K=5` | `cpu_backend_ir_inner_K=2` | `cpu_backend_ir_inner_K=3` | `cpu_backend_poly_K=1` | `cpu_backend_poly_K=2` | `cpu_backend_poly_K=3` | `cpu_legacy_ilu` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 961 | 12.991 ms | 13.322 ms | 20.112 ms | 20.003 ms | 19.168 ms | 30.785 ms | 16.780 ms | 13.193 ms | 20.429 ms | 799.775 µs |
| 10000 | 111.593 ms | 95.525 ms | 126.908 ms | 137.810 ms | 147.116 ms | 198.639 ms | 237.286 ms | 139.457 ms | 208.004 ms | 46.547 ms |
| 49729 | 989.550 ms | 901.113 ms | 1.309 s | 1.181 s | 1.497 s | 2.214 s | 588.577 ms | 798.483 ms | 991.949 ms | 875.790 ms |

### `block_gmres/cpu/n512/rhs8`

Target: `block_gmres_accelerator`.

| shape | `block_gmres/cpu/n512/rhs8` |
|---|---:|
| — | 3.225 ms |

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

## Custom harness results

These harnesses use their own timing protocol; units and repetition counts follow their output.

### `selection_evidence_bench`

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

## CPU direct factorization and RHS solve

Seven timed repetitions after warm-up; this is a different scope from a factorization-only kernel. Full protocol: [PERF.md](PERF.md).

| Grid | N | NNZ | Simplicial (ms) | Simplicial factor (ms) | Simplicial solve (ms) | Supernodal (ms) | Supernodal factor (ms) | Supernodal solve (ms) | Reused symbolic (ms) | Reused factor (ms) | Reused solve (ms) | SuperLU (ms) | Simplicial / SuperLU | Supernodal / SuperLU | Simplicial factor nnz | Supernodal factor nnz | Reused factor nnz | Simplicial factor bytes | Supernodal factor bytes | Reused factor bytes | Modeled peak bytes | Peak RSS bytes | Max residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 256 | 1216 | 0.493 | 0.478 | 0.008 | 0.963 | 0.947 | 0.008 | 0.746 | 0.731 | 0.008 | 0.316 | 1.56× | 3.05× | 6060 | 6060 | 6103 | 48480 | 48480 | 48824 | 76480 | 126918656 | 2.58e-15 |
| 24×24 | 576 | 2784 | 1.357 | 1.330 | 0.021 | 2.500 | 2.462 | 0.022 | 2.034 | 2.002 | 0.022 | 0.837 | 1.62× | 2.99× | 17854 | 17854 | 17865 | 142832 | 142832 | 142920 | 205904 | 126918656 | 1.76e-15 |
| 32×32 | 1024 | 4992 | 2.935 | 2.873 | 0.055 | 4.743 | 4.674 | 0.057 | 3.934 | 3.823 | 0.058 | 1.552 | 1.89× | 3.06× | 38988 | 38988 | 39017 | 311904 | 311904 | 312136 | 424784 | 126918656 | 1.05e-14 |
| 40×40 | 1600 | 7840 | 4.932 | 4.818 | 0.092 | 7.685 | 7.579 | 0.095 | 6.593 | 6.398 | 0.096 | 2.448 | 2.01× | 3.14× | 65924 | 65924 | 66216 | 527392 | 527392 | 529728 | 706376 | 126918656 | 2.60e-15 |
| 64×64 | 4096 | 20224 | 17.993 | 17.644 | 0.299 | 22.139 | 21.873 | 0.329 | 19.296 | 19.040 | 0.346 | 7.026 | 2.56× | 3.15× | 218740 | 218740 | 219019 | 1749920 | 1749920 | 1752152 | 2206816 | 126918656 | 4.04e-15 |

## CPU iterative matrix

The full sweep contains 108 runs in [ITERATIVE_PERF.json](ITERATIVE_PERF.json). The table shows the largest f64 case per engine/solver/preconditioner/matrix, including convergence failures. It does not select the fastest result.

**Validation failed:** 6 convergence mismatches against PETSc (exit 1). The complete measured dataset is retained; this is not a passed matched-convergence comparison.

| solver | preconditioner | matrix | n | validation failure | Sonium iterations | PETSc iterations |
|---|---|---|---:|---|---:|---:|
| gmres | amg | poisson_2d | 10000 | Convergence mismatch: sonium=false, petsc=true | 509 | 7 |
| gmres | amg | poisson_2d | 99856 | Convergence mismatch: sonium=false, petsc=true | 510 | 7 |
| bicgstab | none | poisson_2d | 99856 | Convergence mismatch: sonium=false, petsc=true | 500 | 373 |
| gmres | none | poisson_2d | 10000 | Convergence mismatch: sonium=true, petsc=false | 1043 | 500 |
| gmres | jacobi | poisson_2d | 10000 | Convergence mismatch: sonium=true, petsc=false | 1043 | 500 |
| gmres | ilu | poisson_2d | 99856 | Convergence mismatch: sonium=true, petsc=false | 917 | 500 |

| engine | solver | preconditioner | matrix | n | setup ms | solve ms | iterations | residual | converged |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| petsc | bicgstab | none | poisson_2d | 99856 | 0.337 | 403.5 | 373 | 0.0002364 | true |
| petsc | cg | amg | anisotropic_diffusion_2d | 99856 | 157.9 | 31.62 | 5 | 5.141e-05 | true |
| petsc | cg | amg | laplacian_3d | 97336 | 356.7 | 53.98 | 7 | 0.00422 | true |
| petsc | cg | amg | poisson_2d | 99856 | 157.6 | 47.69 | 8 | 0.2098 | true |
| petsc | cg | jacobi | anisotropic_diffusion_2d | 99856 | 0.195 | 14.88 | 13 | 6.974e-05 | true |
| petsc | cg | jacobi | laplacian_3d | 97336 | 0.196 | 97.39 | 92 | 4.95e-05 | true |
| petsc | cg | jacobi | poisson_2d | 99856 | 0.196 | 492.8 | 500 | 0.0001362 | false |
| petsc | cg | none | laplacian_3d | 97336 | 0.19 | 87.4 | 92 | 0.000297 | true |
| petsc | cg | none | poisson_2d | 99856 | 0.195 | 414.7 | 500 | 0.0005447 | false |
| petsc | fgmres | amg | poisson_2d | 99856 | 161.8 | 68.65 | 12 | 0.0001468 | true |
| petsc | gmres | amg | poisson_2d | 99856 | 159.4 | 42.67 | 7 | 0.6137 | true |
| petsc | gmres | ilu | poisson_2d | 99856 | 4.056 | 1124 | 500 | 0.2528 | false |
| petsc | gmres | ilu | saddle_point_2d | 99372 | 5.121 | 63.9 | 26 | 0.001509 | true |
| petsc | gmres | jacobi | poisson_2d | 10000 | 0.034 | 54.11 | 500 | 0.02857 | false |
| petsc | gmres | none | poisson_2d | 10000 | 0.028 | 52.23 | 500 | 0.1143 | false |
| sonium | bicgstab | none | poisson_2d | 99856 | 0 | 1122 | 500 | 0.01685 | false |
| sonium | cg | amg | anisotropic_diffusion_2d | 99856 | 182.7 | 51.18 | 8 | 2.833e-07 | true |
| sonium | cg | amg | laplacian_3d | 97336 | 260.4 | 65.29 | 13 | 5.25e-07 | true |
| sonium | cg | amg | poisson_2d | 99856 | 142.1 | 79.42 | 18 | 6.654e-07 | true |
| sonium | cg | jacobi | anisotropic_diffusion_2d | 99856 | 0.4954 | 21.52 | 13 | 6.665e-07 | true |
| sonium | cg | jacobi | laplacian_3d | 97336 | 0.6124 | 129 | 92 | 9.52e-07 | true |
| sonium | cg | jacobi | poisson_2d | 99856 | 0.5076 | 587.7 | 500 | 1.724e-06 | false |
| sonium | cg | none | laplacian_3d | 97336 | 0 | 93.17 | 92 | 9.52e-07 | true |
| sonium | cg | none | poisson_2d | 99856 | 0 | 433.4 | 500 | 1.724e-06 | false |
| sonium | fgmres | amg | poisson_2d | 99856 | 127.9 | 84.15 | 17 | 6.922e-07 | true |
| sonium | gmres | amg | poisson_2d | 99856 | 154.6 | 3662 | 510 | 0.003047 | false |
| sonium | gmres | ilu | poisson_2d | 99856 | 13.5 | 2556 | 917 | 9.925e-07 | true |
| sonium | gmres | ilu | saddle_point_2d | 99372 | 15.09 | 85.52 | 30 | 7.717e-07 | true |
| sonium | gmres | ilut | poisson_2d | 99856 | 584 | 179.2 | 28 | 6.316e-07 | true |
| sonium | gmres | jacobi | poisson_2d | 10000 | 0.05269 | 551.3 | 1043 | 9.879e-07 | true |
| sonium | gmres | none | poisson_2d | 10000 | 0 | 267 | 1043 | 9.879e-07 | true |
| sonium | idrs | jacobi | poisson_2d | 99856 | 0.4857 | 1410 | 500 | 1.542 | false |
| sonium | idrs | none | poisson_2d | 99856 | 0 | 1332 | 500 | 1.542 | false |

Reference validation: 37 passed, 6 failed; 43 comparisons. Preconditioner implementations and GMRES restart policies may differ between engines.

## Preconditioner setup/apply scaling

Raw seconds and convergence flags from [CUDA_PRECONDITIONERS.csv](CUDA_PRECONDITIONERS.csv). Failed convergence rows remain visible and do not establish time to tolerance.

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

## Mixed-precision GMRES-IR scaling

Raw seconds and convergence flags from [GMRES_IR_SCALING.csv](GMRES_IR_SCALING.csv). Failed convergence rows remain visible and do not establish time to tolerance.

| backend | mode | n | wall_seconds | outer_iters | inner_iters | residual | converged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | f64 | 103823 | 0.403624159 | 36 | 0 | 5.978106e-9 | true |
| cpu | ir | 103823 | 0.470588648 | 3 | 53 | 3.033596e-9 | true |
| cpu | f64 | 512000 | 11.289184298 | 200 | 0 | 2.521072e-7 | false |
| cpu | ir | 512000 | 26.751426166999998 | 15 | 724 | 8.280905e-9 | true |
| cpu | f64 | 1000000 | 21.923344449 | 200 | 0 | 5.545990e-8 | false |
| cpu | ir | 1000000 | 117.326097665 | 34 | 1680 | 6.431864e-9 | true |
