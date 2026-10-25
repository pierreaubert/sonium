# CUDA2 completion audit

Audited against the preserved plan and current source, not inferred from intentions.
The implementation and required evaluations are complete; unsupported/unpromoted
regimes and unavailable optional tooling are recorded as limits, not passing claims.

| Requirement | Authoritative evidence | Resolution |
|---|---|---|
| Fresh committed-main base; preserve dirty work | tasks.md, git worktree/branch history; baseeb67217 | Complete; main/cuda/simperf untouched |
| Eight workers with separate ownership/worktrees | tasks.md and per-task commits/handoffs | Eight workers in three-child waves |
| P0 baseline/corpus and correctness | baseline.md/json, p0-harness, p0-mismatch-analysis.md | Certified seed+expanded task corpus; six historical mismatches reproduced/excluded |
| Required scalar/shape/size/RHS coverage | P2/P3/P4/P5/P6 raw artifacts and tests | Full relevant slice for promoted regimes; unsupported types keep checked standard execution |
| P1 shared state/capture/numerics | contracts.md, p1-validation.md, p1-review.md, p1-capture.md | Monotonic controls; extreme arithmetic; safe private capture with concurrent submissions and recovery |
| P2-A/B/C and optional D | p2-vector-report.md, p2-safe-graphs-report.md, currentpcg_fused.rs | Separate vector-only measurement; device/graph evaluated; custom SpMV+dot no-go, vendor action retained |
| P3 prepared CGS2/FGMRES | p3.md, p3-final.md, gmres_resident sources/tests | Device coefficients/control/backsolve, retained flexible Z; true residual and all required controls |
| P3 graph stages5/6 | p3-graphs.md/results/provenance and cfg(test) prototype | Per-index/masked graphs/reuse evaluated, fail performance gate; production complexity removed |
| P4 vendor feasibility/local dense | p4-vendor-probe.json, p4.md, cuda2_dense_block test | Dx unavailable; retained LU matrix-RHS candidate tested including pivot/transpose/tails/failure/reuse |
| P4.2.1/P6.5 dense application/packing | p4-dense-apply.md/results |48CPU/CUDA cases,2880samples; packing/preparation, wins/losses; unchanged dispatch |
| P4.2.5 refinement | p4-ir.md/results and fallback diagnostics | Separate precision variant; well/ill-conditioned comparison, backward error, fallback and memcheck |
| P5 sparse/reuse/format/invalidation | p5.md/results, p5-bsr.md/results, native tests | Residual fusion, SpMM, genuine BSR/tails/storage/conversion; values/structure boundaries |
| Beyond-cache sparse traffic case | p0-gpu-cache.json, p5-skewed-1000000-4.json | Actual matrix payload exceeds L2; measured loss retained as negative result |
| P6 CPU fusion/cache/threads | p6.md/results/environment, scalar/deterministic tests |1/4/16threads, cache/beyond-LLC;1NUMAnode, no cross-NUMA/Arm64 default promotion |
| P7 existing public sessions | cuda_session/cuda2.rs/update.rs, p7-v3-test.log | Explicit size/type/action/periodic-check fallback; idempotence, quotas, warm starts and failure publication |
| Two application integrations | p7-v3-512/1000.json and summary | Production P1Poisson and complex Helmholtz;3x10pairs, independent certificates, equal iterations |
| Repeated workflow1/10/100 | p7-v3-reuse-summary.json and p7-physical-refresh.json | Same/changed RHS; real k8→8.2Helmholtz reassembly/ILU numeric refresh; rejection/recovery and actual structural rebuild |
| Cold/warm/refresh/application scopes | Per-task raw results and report.json | Explicit scopes and unavailable metrics; no warm-start or precision effects hidden |
| GateA numerical/contracts | Full CUDA suite plus targeted/memory/sync/custom-race logs | Passed new path gates; vendor baseline race hazards explicitly unresolved |
| GateB builds/style/tests | validation.json/logs | Workspace and affected CPU/CUDA checks/Clippy and tests passed |
| GateC primary timing/profile | Paired raw samples, confidence intervals, profiles/ | Primary timings separate; NSys retained, counter permissions unavailable/null |
| GateD promotion/fallback | Current eligibility source and report.md/json | Exact warm application gates met; no broad/default promotion; setup amortization disclosed |
| X1–X4 | conditional-decisions.md | Explicit no-go decisions, no unmeasured scaling claims |
| Deliverables/clean handoff | tasks/contracts/baseline/report/PR_DESCRIPTION; commits | Complete; source/evidence indexed; temporary paths moved per user |

Seven ignored checks in the full CUDA run are explicit manual/nightly/doctest cases.
The rejected manual graph benchmark was run separately; ignored is never counted
as passed. Ordinary host launch metadata allocation remains distinct from pooled
warm device/staging allocation counters. Historical full shared-stream capture
measurements are superseded; new prepared capture is private and owned.
