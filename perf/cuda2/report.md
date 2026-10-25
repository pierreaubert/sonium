# CUDA2 implementation and evaluation

Implemented in the `cuda2-optim` worktree/branch from committed main `eb67217`.
Eight workers ran in waves of three alongside the coordinator. Existing main,
`cuda`, `simperf`, and unrelated dirty changes were preserved. The archived
[plan](plan.md), [task ledger](tasks.md), [completion audit](audit.md), and
[machine-readable results](report.json) provide provenance and reproducibility.
Main advanced independently to `64798b1` during this work; benchmarks retain the
frozen `eb67217` base and have not been rebased onto those concurrent changes.

## Result and supported execution

The existing `CudaLinearSolveSession` now offers `try_enable_cuda2()` and
`disable_cuda2()`. Enabling is explicit and checked: at most 1024 rows, f64 CG
with identity, f64/c64 GMRES with identity, or c64 GMRES with ILU. Requested
periodic exact-residual checks, other actions/types, and larger shapes retain
the standard native CUDA path. Existing SPD admission, result publication,
quota, failure recovery, update invalidation, and warm-start contracts remain.

Public CG selects fused device control without replay. GMRES keeps CGS2,
Hessenberg/Givens, normalization, flexible Z vectors and backsolve on device,
with intentional small status observations. Both use the new fused stable
residual certificate; the benchmark independently recomputes host CSR residual
and normwise backward error. No default backend selection or precision changes.

| Production-assembled FEM operator | Rows | Warm application speedup [95% CI] |
|---|---:|---:|
| P1 tetrahedral Poisson, identity CG |512|1.227x [1.215,1.236]|
| P1 tetrahedral Poisson, identity CG |1000|1.232x [1.229,1.234]|
| Damped Helmholtz, complex ILU-GMRES |512|1.154x [1.152,1.154]|
| Damped Helmholtz, complex ILU-GMRES |1000|1.160x [1.159,1.160]|

Each final fixture has three interleaved rounds of ten baseline/candidate pairs,
identical zero starts and preconditioners, equal iteration counts, independent
certificates at the unchanged 1e-8 target, and zero warm device-buffer allocations.
Application timing includes public host solve/transfer/certification boundaries;
mesh/assembly, backend setup, session preparation, first solve and refresh are
reported separately. These are exact tested regimes, not universal speedups.
[Final public results and commands](p7.md) supersede earlier prototype results.

Cold setup matters. Actual fresh-session 1/10/100-solve sequences, for both same
and changing RHS, lose at 1 and 10 and first show lower candidate totals at sampled
100. These are diagnostic single trials, not statistical break-even thresholds.
The physical repeated workflow independently reassembles Helmholtz at
k=8−0.5i and8.2−0.5i, refreshes numeric ILU/values with fixed sparsity, solves
and independently certifies; structural changes are rejected until reconstruction,
which is also exercised. See [physical refresh](p7-physical-refresh.json) and
[final cold reuse](p7-v3-reuse-summary.json).

## Mechanisms, wins and rejected regimes

| Workstream | Evaluated outcome |
|---|---|
| P0 baseline | Deterministic certified resident PCG/GMRES corpus and drivers; all six historical PETSc mismatches reproduced and excluded from speedup claims. |
| P1 contracts | Monotonic control ABI, capture/error contracts and private capture streams. Concurrent foreign shared-stream submissions cannot enter prepared graphs; original-stream replay ordering, cleanup and recovery tested. |
| P2 vector fusion | Benchmark-only host-controlled fusion improves1k/10k/100k fixtures 1.39/1.49/1.37x. Device control wins the small regime but loses large cases; private custom-only replay adds no material gain. Public CG selects nongraph device control. |
| P3 GMRES | Real/complex device-control gains verified; Arnoldi per-index and masked graphs fail the 10% gate. Graph production complexity removed; reproducible test-only prototype/evidence retained. |
| P4 dense reuse | Retained c64 LU accepts matrix RHS; tested multiple-RHS local gains 1.25–5.79x. CPU/CUDA GEMV-loop versus GEMM evaluated at 256/1024/4096 and 1/4/16/32 RHS, including packing. CPU 16/32 RHS gains 1.55–12.55x, but single RHS loses; CUDA wins are nonmonotonic. No general GEMM dispatch rule. |
| P4 precision | Isolated vendor FP32-factor/FP64-refinement experiment wins cold 1024 well-conditioned 2.76x; small/ill-conditioned cases lose. Full-precision fallback verified for singular FP32 factors and exhausted refinement. Retained FP64 beats refactoring IR for repeated solves. No precision dispatch enabled. |
| P5 sparse | Fused residual/norm gains 1.88x at 1024 and 1.65–2.18x at 10k/100k tested cases. Million-row skewed CSR exceeds measured 128 MiB L2 and loses(0.771x); SpMM there also loses(0.665x). Preserve native vendor paths outside demonstrated regimes. |
| P5 BSR | Genuine 4x4 CPU blocks gain 2.30–5.70x; conversion break-even 21–66 applies. Index/payload/peak costs and checked tails with explicit padding recorded. Native CUDA BSR unavailable; no arbitrary CSR conversion. |
| P6 CPU | Explicit f32/f64 fused Jacobi-PCG workspace. Nine measured f64 cases (1024/100k/4m, 1/4/16 threads) gain 1.35–1.84x against existing SIMD baseline with independent certificates. Deterministic and scalar checks pass. |
| P7 integration | Existing session opt-in, physical FEM comparisons, repeated RHS/numeric updates and actual structural rebuild; no competing public session abstraction. |

P2-A→device-control comparisons also change the partial finalizer implementation;
do not attribute that entire delta to device control. Graph comparisons use the
same arithmetic. Old full shared-stream PCG capture timings are historical and
explicitly superseded by safe private custom-only replay measurements.

Detailed evidence: [PCG](p2-safe-graphs-report.md), [vector-only attribution](p2-vector-report.md),
[GMRES](p3-final.md), [rejected Arnoldi graphs](p3-graphs.md), [dense LU](p4.md),
[dense application](p4-dense-apply.md), [vendor refinement](p4-ir.md),
[sparse fusion](p5.md), [BSR](p5-bsr.md), [CPU](p6.md).

## Validation and limitations

- Final forced-CUDA compute/solver/preconditioner suite: 1710 passed, 0 failed, 7
  intentionally ignored tests/doctests. The manual graph experiment was executed
  separately. CPU compute: 656 passed; sparse: 217 passed/1 ignored; FEM assembly: 47 passed.
- Workspace check/Clippy and affected CUDA check/Clippy passed. Remaining warnings
  are pre-existing. Exact commands, source/log hashes and counts: [validation.json](validation.json).
- New kernels passed memory/synchronization diagnostics and custom-filtered race
  checks. A real GMRES scratch race was found, fixed and retested. Unfiltered
  cuSPARSE race hazards also reproduce in the unchanged baseline; that diagnostic
  remains unresolved and is not called a pass. Deliberately invalidated capture
  tests separately record their expected CUDA API diagnostics.
- Nsight Systems trace retained. Nsight Compute counters are denied by account
  permissions; HBM/occupancy/spill metrics remain null. Explicit submission/copy
  counters are not mislabeled as complete vendor-internal activity.
- All new solver scratch is pooled. Opaque graph/module/stream metadata is reported
  separately; a quantized zero free-memory delta is not a zero-footprint claim.
  Warm device/staging allocation counters do not establish zero host heap allocation:
  cudarc launch argument metadata can allocate on the host.
- Dx/cuDSS were unavailable. No mandatory SDK dependency was added. Cross-Arm64 and
  cross-NUMA performance are unmeasured; the host exposes one NUMA node. No broad
  default dispatch was enabled on those regimes.
- X1–X4 are explicit no-go decisions for this delivery, with evidence/triggers in
  [conditional-decisions.md](conditional-decisions.md).

## Reproduction and temporary storage

Source `perf/cuda2/env.sh` first. Following the user's request, temporary files use
`$HOME/tmp`, and the common GPU lock is `$HOME/tmp/sonium-cuda2-gpu.lock`.
[Migration records](temp-migration.json) preserve compatibility for archived commands.
Build products stay in each isolated worktree's ignored target directory. Serialize
GPU timings and keep CPU bandwidth measurements separate from builds/other benchmarks.

`python3 perf/cuda2/generate_report.py` regenerates the strict JSON evidence index
from committed task summaries and validation logs. Null metrics carry reasons;
raw samples, failures, profiler traces, exact commands and source hashes remain
available. [PR description](PR_DESCRIPTION.md) summarizes the reviewable change.
