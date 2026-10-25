# B5 controlled physical repeated-source workflow

At N=1280 and kR=0.5, the explicit packed H-matrix/block-GMRES path reduces median
warm verified workflow time from **7515.53 ms to 216.755 ms**: **34.673x**, with
paired bootstrap 95% interval **[34.363, 34.807]**. Three interleaved rounds each
contain ten matched pairs; the initial warmup pair is excluded. The native GPU
monitor observed only the benchmark process during this measurement.

Each timed sample includes all four solves, host export, an independent full
TBEM residual for every RHS, and checked 19-point scattered fields for every
source against independently converged 40/80-term Mie references. Maximum field
error is **0.00770859**, below the frozen **0.01** target; maximum independent
residual is **1.31793e-8**, below the **1e-3** acceptance target. The physical
operator has **1579 low-rank blocks**, so this is a genuinely compressed case.

| Median warm component | Prepared legacy independent solves | Prepared packed block solve |
|---|---:|---:|
| Solve and download | 7467.94 ms | 169.682 ms |
| Independent residual certification | 6.116 ms | 6.708 ms |
| Field evaluation and Mie comparison | 40.085 ms | 40.186 ms |
| Total | 7515.53 ms | 216.755 ms |

The comparison combines packed operator execution with a true block Krylov
algorithm; it does not attribute the entire gain to a single kernel. Both arms
use the same constant-Tri3 geometry, Complex64 arithmetic, Burton-Miller
beta_scale=0.2, Jacobi preconditioning, 1e-8 solver controls, preuploaded source
RHS, zero starts and four plane-wave directions. No automatic default changes.

Constructor measurements are 14752.22 ms for the legacy session and 14682.01 ms
for the packed session. Common independent reference assembly costs 10084.43 ms;
the cached CPU verification matrix contains **26,214,400 bytes** of coefficients
and is never the solve operator. The common RHS and Mie-reference setup costs
are reported separately. Cold-cost models include the actual first warmup (and
its initial workspace allocations), followed by median warm repetitions. These
are arithmetic estimates from separately measured phases, **not independently
measured full startup latencies**: shared backend/pool initialization was not
isolated by these timers. No startup speedup gate is claimed. Reported pool high
water is combined pooled storage for both retained sessions, not isolated total
VRAM or host RSS.

This gain applies to this fixed-frequency, four-source, bounded verifier-cache
workflow. It is not extrapolated to matrix-free verification at every call,
other source counts, higher frequencies, larger meshes, or arbitrary source rank.
The dedicated resident-source cases separately characterize width-one regressions
and wider correlated/zero RHS handling.

Authoritative artifacts:

- `b5-physical-workflow.json`: all warmup/raw component timings, counters, residuals and fields.
- `b5-physical-runs.json`: actual frozen binary/source hashes, command, exit status and GPU monitor.
- `b5-physical-summary.json`: paired statistics and precisely scoped cost model.
- `b5-environment.json`: toolchain, hardware, affinity, NUMA and precision information.

The binary was frozen at source commit `6173282`; subsequent CPU frequency-budget
corrections do not execute in these fixed-frequency native solve paths.
