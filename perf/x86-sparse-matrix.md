# x86-64 (Linux) — Sparse matrix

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
cargo bench --locked -p sonium-compute --bench roofline_preflight --features bench-openblas -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers-sparse --bench sparse_x86
```

```sh
cargo bench --locked -p sonium-solvers-sparse --bench spmv_host_scale -- all
```

```sh
cargo bench --locked -p sonium-solvers --bench numa_first_touch_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench roofline_preflight_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench spmv_bench -- --save-baseline cpu
```

```sh
cargo bench --locked -p sonium-solvers --bench two_socket_spmv_bench -- --save-baseline cpu
```

## Results

### `numa/first_touch`

Target: `numa_first_touch_bench`.

| shape | `numa/first_touch/pinned_replicated_x` | `numa/first_touch/pinned_shared_x` |
|---|---:|---:|
| pinned_replicated_x | 3.026 ms | — |
| pinned_shared_x | — | 2.831 ms |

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

## Custom harness results

These harnesses use their own timing protocol; units and repetition counts follow their output.

### `sparse_x86`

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

### `spmv_host_scale`

```text
spmv_host_scale parallelism=128 compute_threads=128 bandwidth_threads=16 rayon_current_main=16
 small rows=   4096 nnz=   102244 tier_threads= 16      0.105 ms/iter     12.3 GB/s checksum=2.408634878434498e8
{"bench":"spmv_host_scale","case":"small","rows":4096,"nnz":102244,"tier_threads":16,"unchecked":false,"ns_per_iter":105450.9,"gbps":12.26}
medium rows=  50000 nnz=  3049070 tier_threads= 32      2.880 ms/iter     13.0 GB/s checksum=8.765892281306912e10
{"bench":"spmv_host_scale","case":"medium","rows":50000,"nnz":3049070,"tier_threads":32,"unchecked":false,"ns_per_iter":2879868.8,"gbps":12.98}
 large rows= 361591 nnz= 34348889 tier_threads= 32     29.816 ms/iter     14.0 GB/s checksum=7.141351303201463e12
{"bench":"spmv_host_scale","case":"large","rows":361591,"nnz":34348889,"tier_threads":32,"unchecked":false,"ns_per_iter":29816203.3,"gbps":14.02}
```
