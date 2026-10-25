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
| 1 | P0 baseline/corpus | cuda2-p0 | running | baseline.*, p0* helpers/artifacts |
| 2 | P1 contracts/platform | cuda2-p1 | running | backend/shared CUDA plumbing, contracts.md |
| 3 | P4 dense/local solves | cuda2-p4 | running | local dense helper/benchmark files, p4* |
| 4 | P2 PCG | cuda2-p2 | waiting for P1 | pcg.rs, task-specific kernels/tests |
| 5 | P3 GMRES | cuda2-p3 | waiting for P1 | gmres.rs, task-specific kernels/tests |
| 6 | P5 sparse/reuse | cuda2-p5 | queued | prepared CSR helpers, p5* |
| 7 | P6 CPU | cuda2-p6 | queued | fused CPU helper files, p6* |
| 8 | P7 sessions/application | cuda2-p7 | queued | public session dispatch, application comparisons |

Coordinator owns this ledger, integration registrations/manifests after handoffs,
final reporting and acceptance audit. Worker commits and exact validation appear
here as they land. No default promotion before matched numerical/performance gates.

## GPU queue and environment

All GPU runtime commands must hold `/tmp/sonium-cuda2-gpu.lock` with `flock`.
Coordinator grants timing slots, and checks unrelated utilization before timings.
Initial `nvidia-smi` returned exit 9: cannot communicate with NVIDIA driver.
GPU runtime/performance gates currently unavailable; compilation is not runtime evidence.
Queue: P0 baseline first, then P2/P3/P4/P5/P7 isolated experiments when driver available.
CPU bandwidth timing must wait for heavy builds to stop.

## Validation policy

Read `perf/cuda2/plan.md` for the preserved execution specification.
Unrun gates remain pending. Missing driver or optional SDK is not a measured negative
optimization result. No speedup is inferred from reduced pass/launch counts.
