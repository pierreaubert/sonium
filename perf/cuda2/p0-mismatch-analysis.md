# Historical mismatch reproduction and admission

All six October 24 mismatch rows reproduced using binaries built in the isolated
integration worktree, production CPU sources unchanged from eb67217. Commands,
exit codes and output paths are in `p0-reproduction-commands.json`; `p0-reproduce.py`
reruns them. Six command exits of 1 are expected validation mismatches, not crashes.
The filter is substring-based and `gmres/amg` also runs FGMRES; only the requested
GMRES row is classified below. No reproduction timing is used as a baseline.

| Historical row | Fresh evidence | Classification and decision |
|---|---|---|
| GMRES/AMG 10000 | Sonium false/509, PETSc true/7; residuals 2.07e-4 vs 1.57e-2 | Comparison mismatch: distinct AMG actions and residual contracts; exclude |
| GMRES/AMG 99856 | Sonium false/510, PETSc true/7; residuals 3.05e-3 vs 6.14e-1 | Comparison mismatch: distinct AMG actions and residual contracts; exclude |
| BiCGSTAB/none 99856 | Sonium false/500, PETSc true/371 (historical 373) | Pre-existing nonconvergence reproduced; underlying implementation/algorithm cause unresolved; exclude |
| GMRES/none 10000 | Sonium true/1043, PETSc false/500 | Harness comparison error: 500 restarts versus 500 Krylov iterations; exclude |
| GMRES/Jacobi 10000 | Sonium true/1043, PETSc false/500 | Harness comparison error: 500 restarts versus 500 Krylov iterations, residual conventions also differ; exclude |
| GMRES/ILU 99856 | Sonium true/917, PETSc false/500 | Harness comparison error: unequal iteration budgets and distinct preconditioners; exclude |

Concrete source evidence:

- `GmresConfig::max_iterations` in the CPU iterative crate explicitly means outer
  iterations/restarts; the implementation loops over that many restart cycles.
- `benchmark/runner.rs` assigns 500 to that field, while the PETSc reference passes
  500 to `KSPSetTolerances` as its Krylov iteration bound. These are not equal work.
- PETSc reference returns `KSPGetResidualNorm` directly without independently
  recomputing/normalizing the physical residual; Sonium GMRES checks both physical
  and preconditioned relative residuals. Their reported residual columns are not
  interchangeable. PETSc uses PCGAMG; Sonium constructs its own AMG hierarchy.
- No fusion candidate changed the CPU BiCGSTAB implementation. Nonconvergence
  already exists on the committed base. Its root cause is not established by
  comparing two library statuses; do not label this a corrected implementation bug.

The six rows remain inadmissible. Broadly repairing the historical cross-library
benchmark stopping contract is pending; CUDA2's new driver instead compares the
same resident baseline/candidate with identical fixtures and independent residuals.
The distinct block-GMRES benchmark correctness commit fixes missing convergence
checks and physical-fixture certification, without claiming to fix these six rows.
