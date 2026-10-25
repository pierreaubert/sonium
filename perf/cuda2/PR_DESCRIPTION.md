# Add explicit prepared CUDA2 solves and fused CPU vector phases

Resident Krylov solves currently return several reduction scalars and projection
coefficients to the host each iteration. Add native device-control PCG and
CGS2/FGMRES primitives, stable residual fusion, retained complex LU matrix-RHS
solves, and an explicit fused CPU Jacobi-PCG workspace.

Integrate through the existing CudaLinearSolveSession opt-in, limited to tested
small type/action regimes; other regimes and requested periodic checks retain
standard CUDA. Private capture streams prevent foreign submissions entering
prepared graphs. Public paths select nongraph execution because replay experiments
show no material incremental gain. No precision or default backend change.

Final production FEM comparisons show 1.23x warm Poisson gains and 1.15–1.16x
Helmholtz gains at 512/1000 rows. Actual cold reuse loses at 1/10 solves and first
shows lower totals at sampled 100. Full metrics, setup costs, losses and fallback
regimes are in report.md/report.json; mixed precision remains an isolated experiment.

Validation: 1710 forced-CUDA checks passed (7 intentional skips), 656 CPU tests,
217 sparse tests and47 FEM assembly tests. Workspace/CUDA checks and Clippy passed;
new custom kernel sanitizer checks passed. Pre-existing vendor racecheck hazards,
restricted hardware counters and cross-platform limits are documented explicitly.
