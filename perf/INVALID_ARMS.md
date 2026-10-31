# Invalid or misleading benchmark arms — do not quote

Phase B5 hygiene record (2026-10-31, from the `muse-20261031.md`
audit §5/§6-B5). Rows in the machine result files stay in place as
history; this file is the authority on which of them may be quoted.
Any number not listed here still needs the usual provenance check
(commit, build mode, thread counts) before use.

| Arm / record | Where | Why it is invalid | Correct reading |
|---|---|---|---|
| `sonium_bf16` GEMM | `blas3_compare` `gemm_bf16`; `cuda-blas.md`, `x86-blas.md` | Not a bf16 kernel. `sme2::gemm_bf16` widens A/B to f32 and routes through `sgemm` (aarch64 SME2) or a scalar fallback (other arches). The table therefore measures conversion + f32 GEMM (Apple) or conversion + scalar reference (x86: 2.36 s vs 1.45 ms f32 baseline at 1024³). Any "bf16 is N× faster/slower" ratio from these rows is meaningless. | Quote only as widening-overhead data, per the bench's own comments. There is currently no native bf16 GEMM to benchmark. |
| Whole-machine result files from dirty worktrees | `compute-solvers-benchmarks-2026-10-24.md` and per-arch files when their generator header does not name a clean commit | Provenance headers record `git_dirty: true` runs; the measured code is not recoverable from the record. | Treat as exploratory. Re-run on a named commit before quoting; record dirty diffs if a dirty run is unavoidable. |
| Sub-microsecond / `ns` rows for no-op-sized kernels | BLAS-1/2 sections of the per-arch files | At ns scale the rows measure launch/loop overhead and dead-code elimination boundaries, not kernel throughput; several recorded "wins" (e.g. ~97× GEMV claims in older summaries) come from this regime and from arms running with different effective thread counts. | Re-measure with `iter_batched`, explicit thread settings for every arm, and problem flops/bytes stated per row before quoting any ratio > 10×. |
| `sample_size(20)` Criterion runs | `blas3_compare` (`Criterion::default().sample_size(20)`) | 20 samples give wide confidence intervals on a shared multi-agent machine; single-run medians from these files carry no CI. | Quote trends across shapes, not single-cell ratios; re-run with larger samples for publishable numbers. |
| H-matrix BEM at 5,120 DOFs / kD = 10 | Phase B2 crossover measurement (this branch) | The H-matrix leg was killed at 237 GiB RSS without finishing, vs a 419 MB dense operator — ACA storage blow-up, not a timing. | No H-matrix time exists at this size/kD; do not extrapolate one from smaller sizes. MLFMM completed (6.5 min, 10.7 GiB). See `AUTO_MLFMM_DOF_LIMIT` docs. |

Rules going forward (audit B5 acceptance):

- Every published comparison states, per arm: commit, build mode,
  thread count/env, sample count, and whether setup/transfers are
  included. GPU rows must include transfer and setup terms or say
  explicitly that they are excluded (see the typed
  `CudaResidencyReport`).
- A ratio against a non-equivalent arm (widened, scalar-fallback,
  thread-capped, single-precision-vs-double) is not publishable as
  a kernel comparison.
- Phase B scaling/crossover measurements use the committed probe
  examples (`phase_b_hcurl_scaling`, `phase_b_auto_crossover`,
  `phase_b_lagged_amortization`, `phase_b_resident_session`) so
  the measured code is exactly the named source.
