# CUDA2 task ledger

Integration worktree: `/home/pierre/src/all_of_sonium/cuda2-optim`, branch `cuda2-optim`.
Base: `eb672174f9812e6dba24d040e50a41312c30e277` (committed main).
Existing `cuda` branch contains divergent application/operator experiments, not a necessary
shared solver dependency. Start from current committed main; preserve both original
worktrees and all dirty changes. No dirty files copied into the baseline.
Tracking: local ledger; no remote issue required by applicable repository instructions.

Eight workers run in waves because the runtime permits three children plus coordinator.
Each worker has a separate branch/worktree under `../cuda2-workers/`.

| Worker | Task | Branch | State | Exclusive ownership |
|---|---|---|---|---|
| 1 | P0 baseline/corpus | cuda2-p0 | smoke handed off; corpus pending | baseline.*, p0* helpers/artifacts |
| 2 | P1 contracts/platform | cuda2-p1 | integrated 203e9a0 | backend/shared CUDA plumbing, contracts.md |
| 3 | P4 dense/local solves | cuda2-p4 | local candidate integrated feef189; remaining scope pending | local dense helper/benchmark files, p4* |
| 4 | P2 PCG | cuda2-p2 | source integrated 8c8638a/8bb91f7; v2 timing running | pcg.rs, task-specific kernels/tests |
| 5 | P3 GMRES | cuda2-p3 | running from 203e9a0 | gmres.rs, task-specific kernels/tests |
| 6 | P5 sparse/reuse | cuda2-p5 | source integrated61e897b; first slice measured | prepared CSR helpers, p5* |
| 7 | P6 CPU | cuda2-p6 | running from ee79f90 | fused CPU helper files, p6* |
| 8 | P7 sessions/application | cuda2-p7 | queued | public session dispatch, application comparisons |

Coordinator owns this ledger, integration registrations/manifests after handoffs,
final reporting and acceptance audit. Worker commits and exact validation appear
here as they land. No default promotion before matched numerical/performance gates.

## GPU queue and environment

All GPU runtime commands must hold `/tmp/sonium-cuda2-gpu.lock` with `flock`.
Coordinator grants timing slots, and checks unrelated utilization before timings.
Sandbox `nvidia-smi` returned exit 9 because device nodes are hidden.
Escalated `nvidia-smi` succeeded: RTX PRO 6000 Blackwell, driver 610.57.04, CUDA 13.3,
no active processes. Run GPU commands with `require_escalated` and the shared lock.
Compilation alone is not runtime evidence.
Queue: P0 baseline first, then P2/P3/P4/P5/P7 isolated experiments when driver available.
CPU bandwidth timing must wait for heavy builds to stop.

## Validation policy

Read `perf/cuda2/plan.md` for the preserved execution specification.
Unrun gates remain pending. Missing driver or optional SDK is not a measured negative
optimization result. No speedup is inferred from reduced pass/launch counts.

## Integrated handoffs

- P1: worker 0b68515 -> integration 203e9a0. GPU contract/capture test passed.
- P4: worker c4b5112/229d235/3df73da -> 8768200/5fa45c6/feef189.
  Retained c64 multi-RHS solve, explicit opt-in. Runtime and memcheck passed;
  local matched gains in p4-results.json. Full local/preconditioner/app scope pending.
- P0: worker capacity error after raw GPU smoke; coordinator completed preservation
  and handoff. cf6f6d6/6246193 -> 63c291a/b829240. CPU benchmark smoke passed.
  Six historical mismatches preserved but fresh reproduction/root cause pending.

Committed-main baseline before candidate integration: compute/solver check + Clippy
(all-targets), workspace check + Clippy (all-targets), CUDA compute check passed;
655 CPU compute lib tests passed. Existing warnings retained in logs/.

- P5: worker966fa42/d95a630/f0dd6e1 ->60dfe52/61e897b/ee79f90.
  Coordinator measured24 cases n10k/100k across3families,NRHS1/4/16/32, and
  memcheck/synccheck zero errors; operation gains only, app gate pending.
- P2: worker2718379/ece4afa ->8c8638a/8bb91f7; shared export merge resolved
  preserving both PCG and residualnorm. Correctness passed; v2 timings pending.
- Post-P1/P4 full forcedCUDA compute suite:990 passed,3 intentionally ignored;
  initial missing SONIUM_OUTPUT_DIR run preserved alongside corrected passing run.
- Historical six CPU/PETSc mismatches reproduced from rebuilt binaries;
  p0-mismatch-analysis.md documents comparison differences and exclusions.
