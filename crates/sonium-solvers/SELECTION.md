# High-Level Solver Selection Evidence

Measured 2026-10-24; [full run provenance](../../perf/compute-solvers-benchmarks-2026-10-24.json).

## Method

Harness: `crates/sonium-solvers/benches/selection_evidence_bench.rs`
(`cargo bench -p sonium-solvers --bench selection_evidence_bench`).
Every case drives the **public facade** with `Auto` dispatch
(`solve`, `solve_complex`) unless the case names an explicit strategy.
Config: tolerance `1e-8`, max 500 iterations, GMRES restart 30.
Right-hand sides are manufactured (`rhs = A·1`) and the error column is
measured against `1`, independently of the Krylov residual estimator.

- **setup ms**: median of 5 explicit preconditioner builds through the same
  public `try_from_csr*` constructors the facade uses for the resolved
  strategy (ILU(0), AMG with `AmgConfig::for_fem`, Schwarz overlap 1).
- **total ms**: median of 5 facade solves after 1 discarded warm-up.
- **solve ms**: total − setup (derived).
- **memory**: lower-bound model, PERF.md style, never OS RSS: exact CSR
  storage + Krylov basis ((restart+1)·N·w; +1 basis for FGMRES; 5·N·w for CG)
  + 3 work vectors, plus a stated factor rule — ILU(0)/Schwarz-subdomain at
  one matrix pattern (no fill), AMG at 2× (upper-bound model; exact AMG
  complexities live in `preconditioner_bench`), saddle block factors at one
  matrix pattern (setup is internal to `solve_saddle_point`, hence `n/a`).
- **large arms**: `helmholtz-2d-large` and `laplacian-3d-large` set
  `SONIUM_LARGE_PROBLEM_ROWS=1000` / `SONIUM_LARGE_PROBLEM_NNZ=20000`
  (saved/restored around those cases) to exercise the large-problem dispatch
  arms without benchmark-scale matrices.
- A failed (`Err`) solve fails the bench loudly; non-convergence would be
  recorded with its residual rather than hidden. Convergence flags are retained in each row.

## Results

| case | class | scalar | N | nnz | assumption | resolved | setup ms | solve ms | total ms | iters | residual | backward err | mfg err | converged | peak KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| poisson-2d | SPD Laplacian | f64 | 2304 | 11328 | General | GmresIlu | 0.168 | 2.944 | 3.112 | 50 | 5.47e-10 | 7.51e-13 | 8.59e-10 | true | 984.0 |
| poisson-2d-cgamg | SPD Laplacian | f64 | 2304 | 11328 | PositiveDefinite | CgAmg | 11.018 | 38.559 | 49.577 | 8 | 3.35e-9 | 4.60e-12 | 3.11e-9 | true | 693.0 |
| convection-diffusion-2d | nonsymmetric upwind | f64 | 4096 | 20224 | General | GmresIlu | 0.297 | 10.027 | 10.324 | 88 | 6.26e-10 | 5.55e-13 | 4.08e-9 | true | 1752.0 |
| helmholtz-2d | complex indefinite | Complex64 | 1024 | 4992 | General | GmresIlu | 0.200 | 16.243 | 16.443 | 346 | 9.98e-10 | 3.17e-12 | 2.34e-9 | true | 786.0 |
| helmholtz-2d-large | complex indefinite (large arm) | Complex64 | 9216 | 45696 | General | FgmresSchwarz | 4.123 | 298.816 | 302.938 | 523 | 9.83e-10 | 4.67e-13 | 3.29e-8 | true | 7789.5 |
| laplacian-3d-large | SPD Laplacian 3D (large arm) | f64 | 8000 | 53600 | General | GmresIlu | 0.941 | 12.763 | 13.704 | 26 | 7.76e-10 | 8.05e-13 | 7.39e-10 | true | 3862.5 |
| saddle-point-kkt | KKT block (contract scale) | f64 | 4 | 10 | General | solve_saddle_point(explicit) | n/a | n/a | 0.022 | 3 | 1.25e-16 | 3.78e-17 | 1.56e-16 | true | 1.4 |
