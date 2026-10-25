# B4 preconditioner and formulation audit

Baseline: `7a80679`, generic CUDA2 already merged. This audit distinguishes
existing functionality from new work; the new implementation is checked sparse
near-field extraction, not a new block-Jacobi solver.

## Existing support and cost boundaries

| Entry point | Supported preconditioners and execution | Setup/application boundary |
|---|---|---|
| CPU dense/H-matrix public GMRES | identity, point Jacobi, lumped mass, Calderón V/W, barycentric dual mass | Jacobi uses assembled diagonal. V/W each assemble another full dense auxiliary operator; sandwich is `M^-1 X M^-1`. Dual mass retains sparse refined P1 mass and runs two real tolerance-terminated CG solves per complex application. |
| CPU SLFMM/MLFMM HILU | exact near blocks into HILU; outer residual retains complete far action | Before B4, multiple public and solver-interface paths allocated N×N dense near staging, then scanned into CSR. Near field can itself grow quadratically at low frequency. Sparse staging does not fix that algorithmic growth. |
| Native CUDA H-matrix scattering | explicit Jacobi or ClusterBlockJacobi | Host local LU and inverse columns; exact inverse uploaded as CSR, resident cuSPARSE application. Full matrix stays compressed. Constant discontinuous Tri3, rigid/impedance, GMRES. |
| Native CUDA MLFMM solve | explicit Jacobi or LeafBlockJacobi | Host self-block factorization/inversion, oriented inverse CSR; full uploaded hierarchy used by GMRES and its represented residual. Directional/shared-DOF admission remains checked. |
| Native CUDA mass/Calderón/HILU | No corresponding native public option was found in these session enums | CPU API availability must not be reported as native GPU support. Unsupported options need an explicit fallback/admission policy. |

Public CPU FMM routes are not completely uniform: some SLFMM multi-incident
paths select identity unless HILU was requested; some generic load solves use
near ILU for the default option; MLFMM Jacobi can fall back to identity when no
diagonal was passed. This is reported as current call-path behavior, not a
claim that every public enum value has a native implementation everywhere.

Sources: `core/bem_solver.rs` preconditioner builder/run_gmres and FMM match
arms; `core/bem_solver_cuda_hmatrix.rs::inverse_blocks`;
`core/assembly/mlfmm_cuda.rs::inverse_blocks`; `core/solver/fmm_interface.rs`.

## Numeric and physical contracts

All comparisons retain `exp(-iωt)`, outgoing `exp(ikr)/(4πr)`, outward normals,
constant Tri3 traces and the existing dimensioned Burton–Miller coupling.
Global real stabilization signs are canceled consistently from A and b.
No new boundary formulation or coupling policy is promoted. Calderón names do
not prove a function-space mapping beyond their actual existing lumped sandwich;
no discrete symmetry or passivity assertion is imposed on the collocation matrix.
`apply_row_sum_correction` is unchanged and diagnostics only.

Canonical B0 fixture targets are represented residual1e-8, independent operator
residual1e-3 and normalized physical field1e-2, with quadrature/discretization
budget tracked separately. B4 compares CPU preconditioners on the same full
accurate dense operator to isolate their cost and convergence. Its RHS is formed
from the physical direct-solve trace with that operator; final fields are checked
against the direct physical solution. This does not create an independent Mie
reference or imply coarse high-frequency meshes satisfy the physical mesh budget.
Native CUDA H-matrix comparisons certify the compressed and full TBEM residuals
and compare fields with the independently solved direct physical problem.

Dual mass is inexact/nonlinear because inner CG stops at a tolerance. Ordinary
GMRES's fixed-linear-preconditioner interpretation is not assumed; the study
includes FGMRES, and the coordinator owns public flexible dispatch and adjoint
admission changes. Fixed local ILU/HILU/Schwarz actions keep ordinary GMRES.

## New sparse extraction contract

`assembly::nearfield_sparse::try_{slfmm,mlfmm}_near_field_csr` validates indices,
block shapes, coefficients, thresholds, checked dimension arithmetic and
allocation reservations. It preserves the dense extractor's duplicate addition
order, shared-row ownership, and threshold-after-summation semantics. Repeated
column incidences are accumulated. Coefficients in unowned rows are validated.
Accumulation overflow is rejected. Negative thresholds are rejected because
retaining every implicit zero would reintroduce dense storage.

No frequency cache is introduced: each call reads current coefficients and maps.
The final CSR must be rebuilt whenever matrix/hierarchy/material generations
change. This helper changes preparation storage only; all outer actions and
certificates still use the complete operator, including far interactions.

The first candidate sorted individual row contributions. It was measurably
slower on actual all-near sphere cases despite large sparse synthetic wins.
That failed experiment is retained. The next candidate uses one reusable dense
row, generation markers and touched-column indices, sorting only sparse index
sets. Promotion depends on the current candidate's measurements, not the initial
synthetic speedups. No automatic preconditioner selection change is justified by
fewer iterations alone.

## Optional algorithms and SDKs

Existing geometric cluster/leaf inverses and generic geometric-partition Schwarz
are reused in the study. No duplicate block-Jacobi implementation is added.
Overlapping Schwarz is a measured candidate; its full near matrix/factor setup
and application costs count. Dense V/W auxiliaries remain explicit N² storage.
An auxiliary compressed operator or approximate hierarchical factorization is
conditional on a measured limiting dense preconditioner footprint; the bounded
study does not authorize one by name alone.

Standard cuSOLVER/retained LU is already available from generic CUDA2. Optional
cuSOLVERDx headers were absent at `/usr/local/cuda/include/{cusolverDx,cusolverdx.hpp}`
and `/opt/nvidia/mathdx/include/cusolverdx.hpp` on the execution machine. No new
mandatory SDK dependency is introduced. cuDSS does not model the full dense BEM
operator; any future use must be restricted to a genuine sparse near subsystem.

## Verification and evidence

Five sparse helper tests pass, including bitwise CSR parity against actually
assembled constant and continuous-linear/shared-DOF MLFMM. Fifteen existing FMM
solver-interface tests pass after sparse ILU/HILU forward/adjoint conversion;
full-operator residuals, non-finite RHS rejection and adjoint orientation remain.
Final build/clippy, raw measurement summaries and explicit promotion decisions
are recorded in `b4.md` and `b4-results.json` when complete.
