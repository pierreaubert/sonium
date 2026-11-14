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
| H-matrix BEM at 5,120 DOFs / kD = 10, before the TBEM RHS fix | Original Phase B2 crossover measurement | The H-matrix leg was killed at 237 GiB RSS without finishing. Subsequent per-phase instrumentation traced the blow-up to the dense TBEM RHS builder's Rayon full-matrix `fold`/`reduce`, not ACA storage; that builder was fixed later. | No time exists for the killed run. Use the post-fix crossover record in `PHASE_B.md` for completed 5,120-DOF evidence. |
| `scaling_3d` FEM runs before the 2026-11-13 cavity-boundary fix | `sonium-fem/benches/scaling_3d.rs` and old `bench_machine.py` runs | The benchmark requested boundary tags 1–6, but `unit_cube_tetrahedra` marks all exterior faces 0. No Dirichlet condition was applied; the measured solve was a different problem and its manufactured-solution relative nodal error was about 30 at n=4 despite a tiny linear residual. The custom harness also rejected Cargo's `--bench` flag in machine runs. Its `PipelinedAmg` default is unsupported for complex Helmholtz systems. | Re-run the corrected benchmark on a clean commit with the supported GMRES+ILU default. Quote rows only when the reported manufactured-solution error and residual pass their stated gates. |
| Eight unconverged iterative-deck rows (2026-11-14 clean runs on both CPU classes) | Local `ITERATIVE_PERF.json` and ignored `target/phase-b5-spin-1bc2b091/ITERATIVE_PERF.json`, exact source tree of revision `1bc2b091`: 100k BiCGSTAB/none Poisson and Helmholtz; 100k CG/none and CG/Jacobi Poisson; 10k and 100k IDRS/none and IDRS/Jacobi Poisson | These cases exhausted the benchmark's iteration budget and retain `converged=false`; some true residuals are orders of magnitude over tolerance. Their times are measurements of budget exhaustion, not equal-error solves. | Exclude from speed ratios and solved-workload headlines. Both reports have 54 converged rows with residuals, seven timing samples, and intervals; see `phase-b-local-decks-2026-11-14.md` and `phase-b-spin-decks-2026-11-14.md`. |
| PETSc comparisons built with the old `petsc_reference.c` | PETSc arms in `compute-solvers-benchmarks-2026-10-24.json` and any earlier external solver report | The runner stored `KSPGetResidualNorm` as `residual`. With left preconditioning this is generally a preconditioned, absolute Krylov norm, while Sonium reports a true relative residual. The old validator also counted two nonconverged solves as a pass and accepted residuals on a one-sided 100× ratio rule. Thus `validation.passed` did not establish equal error. | Rebuild the corrected PETSc runner and rerun both arms. The runner now stops on the unpreconditioned norm, independently recomputes `||b−Ax||/||b||`, and the validator requires both arms to meet the same 1e-6 gate. |
| 99,856-unknown GMRES+ILU/ILUT PETSc diagnostic | Ignored `target/phase-b5-petsc-gmres-ilu-100k-one-worker-clean.json`, revision `d6b8047d` | PETSc stopped at its 500-iteration cap with true relative residual 4.80e-4, while Sonium ILU met 9.94e-7. The substring filter also selected Sonium ILUT, which the PETSc runner mapped to ILU, so those preconditioners are not equivalent. Validation failed. | Do not quote either speed ratio. Use the passing FGMRES+AMG comparison in `phase-b-petsc-2026-11-14.md`; a future ILU study needs matched convergence and explicit preconditioner mapping. |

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
