# x86-64 (Linux) — Dense solvers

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
cargo bench --locked -p sonium-solvers --bench dense_gemv_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench dense_lu_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench low_rank_truncation_bench -- --save-baseline cpu
```

## Results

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

### `low_rank_truncation/rank8_f64`

Target: `low_rank_truncation_bench`.

| shape | `randomized` | `rrqr` |
|---|---:|---:|
| 64 | 29.058 µs | 55.040 µs |
| 128 | 92.705 µs | 231.077 µs |
| 256 | 346.285 µs | 970.241 µs |
| 512 | 3.288 ms | 4.767 ms |

## CPU direct factorization and RHS solve

Seven timed repetitions after warm-up; this is a different scope from a factorization-only kernel. Full protocol: [PERF.md](PERF.md).

| N | Sonium blocked (ms) | Sonium factor (ms) | Sonium solve (ms) | Accelerate (ms) | Sonium / Accelerate | Sonium residual | Accelerate residual | Sonium factor nnz | Sonium factor bytes | Modeled peak bytes | Peak RSS bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.209 | 0.148 | 0.009 | — | — | 7.74e-16 | — | 16384 | 131072 | 265216 | 8511488 |
| 256 | 0.643 | 0.564 | 0.031 | — | — | 1.11e-15 | — | 65536 | 524288 | 1054720 | 11689984 |
| 512 | 3.192 | 2.738 | 0.185 | — | — | 2.43e-15 | — | 262144 | 2097152 | 4206592 | 17248256 |
| 1024 | 12.428 | 7.989 | 0.565 | — | — | 2.88e-15 | — | 1048576 | 8388608 | 16801792 | 40562688 |
| 2048 | 61.001 | 56.833 | 2.933 | — | — | 3.99e-15 | — | 4194304 | 33554432 | 67158016 | 126918656 |
