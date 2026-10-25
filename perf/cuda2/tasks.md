# CUDA2 task ledger — complete

Integration: `/home/pierre/src/all_of_sonium/cuda2-optim`, branch `cuda2-optim`.
Base: committed main `eb672174f9812e6dba24d040e50a41312c30e277`.
Read-only main/cuda comparison found no necessary newer shared-solver dependency;
existing divergent CUDA experiments and all unrelated dirty work were preserved.
Tracking is local to this ledger; no remote issue requirement applied.

Eight workers were dispatched in waves because the runtime permits three child
agents plus the coordinator. Followups reused those same eight workers. Each
worker used a separate branch/worktree under `../cuda2-workers/`; shared changes
were handed to the coordinator and integrated, not edited concurrently.

| Worker | Ownership | Primary branch/worktree | Final state/evidence |
|---|---|---|---|
|1/P0|Baseline/corpus/benchmark correctness|cuda2-p0/p0|Complete: certified drivers, raw samples, historical mismatch reproduction; baseline.md/json |
|2/P1|Contracts/shared CUDA plumbing|cuda2-p1/p1; p1-review; p1-capture|Complete: control ABI, extreme arithmetic, private capture and adversarial concurrency/recovery tests; contracts.md/p1-capture.md |
|3/P4|Dense/local/vendor comparisons|cuda2-p4/p4; p4-dense|Complete: retained matrix RHS, GEMV/GEMM CPU+CUDA, vendor refinement/fallback; p4*.md/results |
|4/P2|PCG kernels/prepared execution|cuda2-p2/p2; p2-vector; p2-safe-graphs|Complete: A/B/C evaluated, private capture corrected, public B selected; p2-safe-graphs-report.md |
|5/P3|GMRES/FGMRES/device control|cuda2-p3/p3; p3-graphs|Complete: device workspace/control and graph variants evaluated; rejected graph code test-only; p3-graphs.md |
|6/P5|Sparse fusion/reuse/formats|cuda2-p5/p5; p5-bsr|Complete: stable residual fusion, SpMM, beyond-cache rejection, genuine BSR/storage/padding; p5*.md |
|7/P6|CPU fusion/cache/threading|cuda2-p6/p6|Complete: pooled reusable workspace, scalar/deterministic tests,1/4/16threads and beyond-LLC; p6.md |
|8/P7|Public sessions/applications|cuda2-p7/p7|Complete: checked opt-in/fallback/lifecycle, physical FEM operators,1/10/100reuse and wavenumber refresh; p7.md |

The P0 worker hit model capacity after producing a certified GPU smoke run.
The coordinator preserved its files and completed the baseline handoff and
historical reproductions; no evidence was discarded or invented.

## Integration provenance

Worker source/evidence commits and exact commands are retained in each task report.
Key integration source commits:

- P1 control203e9a0; arithmeticaaa0205; private capture657b720/tests c23202a.
- P2 prepared8c8638a/8bb91f7; safe custom-only capture18990eb; public nongraph8def3f7.
- P3 resident3523a43; scratch barrierfb49bfd; graph experiment e695da7 then
  production cleanup df99c2d, with negative evidence5d0b534.
- P4 retained LU8768200; dense driver81eeea6/f35c96f; vendor precision
  benchmark9b7fb85/bd731d0/f5ea732 (benchmark-only).
- P5 residual60dfe52/61e897b; BSR benchmark00ef3ad.
- P6 CPU11c46f6/db8962e.
- P7 public9781033/5c19580/de00f10/098dda7/b2bb2c7; final source selection8def3f7,
  final safe application evidence90dab32 and physical refresh5930ef1.

Intermediate single-thread full shared-stream capture timings remain historical;
new safe prepared graph capture is private, custom-only, and replayed on the
original stream. Final selected public paths use no graph replay. Do not promote
old graph measurements or precision variants implicitly.

## Resource queue and temporary paths

GPU timing queue is empty; all reported tool/process handles completed.
GPU execution was serialized with one advisory lock and process checks. CPU
bandwidth measurements used coordinated windows without other heavy builds or
CPU certification workloads. Sandbox GPU nodes were hidden; escalated execution
accessed the idle RTX PRO6000 Blackwell (driver610.57.04/CUDA13.3).

Following the user's request, current temporary storage is `$HOME/tmp` and the
lock is `$HOME/tmp/sonium-cuda2-gpu.lock`. Source `env.sh`; `temp-migration.json`
records18 moved CUDA2 paths and compatibility links. Historical commands retain
actual paths. No unrelated `/tmp` data was moved. Build targets remain isolated.

## Handoff gates

P0–P7 and X1–X4 decisions are audited in audit.md. Validation commands/counts and
source/log hashes are in validation.json/report.json. The implementation is
committed locally; it does not merge, push, or replace the user's main checkout.
