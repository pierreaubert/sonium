# Baseline BEM entry-point capability audit

Baseline: `7a80679a16636456cf659d0c49727a3fc6ced509`, before BEM changes.
This table describes admitted entry points, rather than inferring support from
crate features. The TokenSave index warned of stale source; the named source
slices were checked against the execution branch. Runtime rows are in
`b0-*-runs.json`; this file's static findings are not runtime pass claims.

## Producer and execution boundaries

| Entry point | Geometry / basis / continuity | Scalar and orientation/block | Execution and rejection |
|---|---|---|---|
| `build_tbem_system_stabilized` | Constant panel collocation; Tri3/Quad4 integration. Use higher-order builders for other traces. | c64 dense CPU; forward/T/H and block through dense operator | CPU assembly and CPU matrix action. Historical infallible constructor is not quadrature admission. |
| `build_tbem_system_checked`, `validate_tbem_quadrature_for_basis` | Explicit basis; self and regular pairs tested with adjacent-order policy | c64 channels; checks independent of solver tolerance | CPU quadrature check before assembly; returns pair+channel convergence failure. Checks do not silently alter historical assembly formulas. |
| `build_tbem_system_linear_stabilized`, quadratic and continuous-quadratic builders | Explicit linear/quadratic Tri3/Quad4 layouts with their own DOF maps and curved-normal behavior | c64 CPU matrix | Distinct APIs, not support implied by constant CUDA workspace. |
| Galerkin assembly module | Separate trial/test-space and singular/hypersingular assembly; includes admitted Quad4/transmission paths | c64 CPU operators and derivative APIs | Separate formulation; its existence does not admit it to constant collocation CUDA sessions. |
| `CudaTbemAssemblyWorkspace::assemble_device` | **Constant discontinuous Tri3**, consecutive panel DOFs, no evaluation panels; **N<1000** | c64 matrix/RHS; `CudaTbemDeviceSystem` has native scalar GEMV and multi-RHS GEMM | Host chart preparation; native CUDA numeric pair assembly. Rejects changed geometry, changed quadrature schedule and unsupported BC/layout. Matrix/RHS borrowed only after checked assembly. |
| `HMatrix` builders | Inferred constant/linear/quadratic basis proxies; Tri3/Quad4 and supported curved normals; continuous traces expand incidence maps | c64 arithmetic; c64 or explicitly scaled c32 far factors; CPU forward/T/H and genuine block APIs | CPU entry evaluation/compression; near dense and far `UV^T`, never `UV^H`. Rank-cap failures become dense; rank statistics alone omit those failed compression attempts. |
| `HMatrix::try_to_cuda` | Uploads the producer's explicit DOF maps and dense/factor blocks; public scattering session has narrower admission | **c64 retained action**, scalar and block forward/T/H | CPU setup then native CUDA resident action. c32 CPU factors are widened with scales during upload, so CPU mixed-storage bytes do not describe CUDA storage. Explicit orientation copies and projection scratch are retained. Baseline block action loops RHS columns and blocks. |
| `build_slfmm_system_stabilized_checked` | Constant affine Tri3/Quad4, unique complete DOF and cluster ownership | c64 CPU forward/T/H, checked row and block actions | Rejects malformed ownership/connectivity/quadrature; low-frequency guards still govern actual far work. |
| `build_slfmm_system_stabilized_with_basis_checked` | Explicit linear/quadratic continuous/discontinuous panel traces via weighted proxies | c64 CPU | Higher-order API is separate from constant admission. **No `SlfmmSystem::try_to_cuda` adapter exists at baseline**. Generic CPU execution is not native SLFMM CUDA. |
| `build_mlfmm_system_stabilized_checked` | Constant affine Tri3/Quad4 complete/unique panel DOFs and valid hierarchy | c64 CPU forward/T/H, row and block APIs | CPU hierarchy, quadrature and transfer coefficients. The class name does not prove subquadratic work: low-kr rejections add dense near blocks. |
| `build_mlfmm_system_stabilized_with_basis_checked` | Explicit linear/quadratic Tri3/Quad4; proxy incidence supports shared DOFs on CPU | c64 CPU | Basis/geometry admission validated separately; continuous row ownership must be preserved. |
| `MlfmmSystem::try_to_cuda` | Valid non-directional producer hierarchy; unique leaf global DOF incidence | **c64 resident forward/T/H**; baseline multi-RHS>1 explicitly `Unsupported`; empty block accepted | CPU construction/upload; native CUDA actions. Rejects active directional plans, duplicated shared leaf DOFs, malformed dimensions/index topology. Internal checked action synchronizes then publishes private result to output. |
| `build_directional_mlfmm_system_*` | CPU experimental directional/cone-pruned full MLFMM; explicit config and higher-order constructors | c64 CPU, forward/T/H and derivative paths | Cone pruning is not a nested/directional H2 representation or a complete wideband method. Active directional plans rejected by CUDA upload. |

## Public solve and field capability limits

| API | Admission / reuse | Actual work and certificates |
|---|---|---|
| `BemSolver::solve` | Explicit CPU methods and N-based Auto; Auto TBEM below1280, Hmatrix at/above1280 | Host setup/solve/field. Preserve method and preconditioner selection. This threshold is separate from dense CUDA's exclusive1000 ceiling. |
| `prepare_cuda` | Direct TBEM, constant discontinuous Tri3, N<1000; rejects soft-indirect/evaluation/budgeted unsupported routes | Retained CUDA matrix/RHS/LU. Source/frequency/material numeric changes allowed only with fixed geometry and chart schedule; no staged fallback. |
| `prepare_cuda_hmatrix` | GMRES, Hmatrix/Auto-resolved Hmatrix, constant discontinuous Tri3, rigid/impedance scattering, no unsupported budget | CPU tree/HCA/self-block inverse preparation; native incident RHS, operator, sparse block inverse and GMRES. Jacobi or cluster-block-Jacobi **already exist**. Optional exact-TBEM certification is explicit host assembly + solution/RHS downloads. |
| `prepare_cuda_hmatrix_linear` / `_block` | Same prepared operator limits; fixed forward/T/H; arbitrary resident RHS | Native block GMRES dependencies checked explicitly; warm workspace can allocate on first width. Baseline native operator block action is scalar-column iteration, even though block solver API exists. Result is a vector, not physical scattering metadata. |
| `prepare_cuda_mlfmm[_with_leaf_size]` | GMRES + MLFMM, constant discontinuous Tri3, rigid/impedance, no evaluation/budgeted request; positive leaf target | Host hierarchy/near/far setup, resident incident RHS and retained scalar device GMRES. Jacobi or leaf-block-Jacobi already exist. Optional exact host TBEM residual, explicit host solution export. |
| CPU `frequency_sweep` | Fresh/reused structure and configured warm/recycle policies | Previous solution and GCRO-DR differ. A(k)U refresh, frequency jump resets and numeric rebuild costs must be counted. |
| `frequency_sweep_cuda_tbem_jacobi[_device]` | Constant Tri3 N<1000, fixed geometry/orderedDOFs; explicit point Jacobi; GCRO-DR rejected | Retains charts and Krylov; updates frequency/admittance numerics, rebuilds chart workspace at schedule change. Host-output variant downloads solution; device callback runs before scratch reuse and synchronizes before next step. |
| `CudaBemFieldWorkspace` | Constant Tri3, consecutive DOFs, finite velocity/impedance traces, fixed geometry/receivers/BC | Native c64 seven-point off-surface pressure; empty points accepted, on-surface rejected. Frequency/incidents can change. Returns borrowed output after checked validation. Off-surface admission **does not certify near-target accuracy**. |
| Existing CPU postprocess / compressed fields | Explicit APIs cover higher-order, compressed and derivative paths | Must preserve their own quadrature and source/target contracts. Availability is not evidence that each path reuses solve expansions. B6 characterizes those boundaries. |

All listed native BEM operator/solver paths use c64. Generic compute support for
f32/f64/c32 does not imply a native BEM producer/session in those types. Likewise
native forward support does not automatically admit transmission, axisymmetric,
2D, Galerkin, higher-order or adjoint public scattering sessions. Those distinct
APIs remain compatibility regressions when shared source is changed.

## Checked publication and allocation

`MemoryPool` accounts pool-owned Hmatrix/MLFMM factors and scratch; existing sparse
preconditioner descriptors and older dense assembly allocations have documented
coverage gaps. Do not report whole-session quota coverage from pool counters alone.
Preflight validates extents/index arithmetic/stream identity before launch. The
MLFMM public wrapper uses private retained output, completion synchronization and
copy-publication; simply removing synchronization would change failure semantics.
Prepared graphs must use generic CUDA2 private capture and retain all buffers.

Field/solve errors unpublish successful-output state; a previous successful vector
is not evidence that a failed update produced current-frequency output. B5/B7
exercise changes of geometry/frequency/material/boundary/tolerance and recovery.

## Source evidence

- `core/assembly/tbem.rs`: `TbemQuadraturePolicy`, checked and explicit basis builders.
- `core/assembly/tbem_device.rs:25`: N<1000, GEMV/GEMM, schedule/geometry validation.
- `core/assembly/hmatrix.rs:4247`: basis proxy builder and `UV^T` compression;
  `:4478` failed-cap dense fallback; `:4789` c32-factor widening at CUDA upload.
- `core/assembly/slfmm.rs:2295`: constant and explicit basis checked constructors.
- `core/assembly/mlfmm.rs:4831`: native upload rejects directional/shared incidence;
  `:6793` higher-order CPU constructor; `:8151` tree orders/near-far guards.
- `sonium-compute/src/cuda/mlfmm.rs:183`: baseline block rejection.
- `core/bem_solver_cuda*.rs`: explicit public solve limits and certificates.
- `core/solver/frequency_sweep_cuda.rs:48`: exact reuse/rebuild and callback contract.
- `core/postprocess/pressure_cuda_device.rs:17`: fixed seven-point field admission.
- `CONVENTIONS.md`: harmonic, normals, units and transpose/Hermitian contract.

Paths above are relative to `crates/sonium-bem/src/` unless explicitly prefixed.

## Baseline full-operator direct-solve defect

The coordinator found `BemSolver::solve_fmm_system` selecting Direct for N<=2000
by extracting and solving only the near matrix, then checking against the same
near-only `DenseMatrixOperator`. With nonzero far work this is not a valid solve
of the full FMM operator. This is a baseline defect, not an admission guarantee;
B7 owns checked rejection/full-operator certification. Operator-only B0 probes
apply the full MLFMM and therefore do not share that inverse crime.


## Integrated capability changes (explicit execution choices)

This addendum describes source behavior after the B1–B7 integration. Baseline
rows above remain historical. Final CPU, native CUDA and thirteen QA gates pass;
exact commands, source fingerprints and native harness scope are in
`b7-final-gates.json`. Default-parallel compute harness safety remains unresolved
after one SIGSEGV; final native gates serialize test cases without disabling
the threads spawned inside concurrency tests.

| API or behavior | Change and limits | Evidence |
|---|---|---|
| `HMatrix::try_to_cuda_batched`, `CudaHMatrixC64::new_batched` | One coefficient orientation, prepared output ownership, native multi-RHS forward/T/H. Same producer approximation and dense fallback. | b2.md; native orientation/empty/rank-zero/quota/retry tests and memcheck/racecheck |
| `prepare_cuda_hmatrix_batched`, `prepare_cuda_hmatrix_block_batched` | Explicit public GMRES sessions; existing formulation/basis/resource admission and independent certification preserved. | tests/cuda2_b7_public.rs; b7-public-sphere-smoke.json |
| `MlfmmSystem::try_to_cuda_batched`, packed constructor | Retained target-owned level plans and genuine RHS tiling; no host-staged block fallback. Directional/shared-incidence upload restrictions remain. | b3-summary.json; native multi-level far/transpose/Hermitian/block tests |
| `prepare_cuda_mlfmm_batched` | Explicit public packed scalar solve using the native block-capable operator. | tests/cuda2_b7_public.rs (all-near public test, not far-path validation) |
| Fused dense assembly controls | Public retained solve and lower workspace enable/disable/query; idempotent pooled scratch, unchanged N<1000 ceiling. | b1.md; public fused-session test |
| Complete adaptive partitions | Incomplete historical partitions receive bounded complete fallback; checked exhaustion returns error. Legacy infallible wrapper documents panic. | b1-quadrature-raw.json; independent graded Duffy references |
| Full FMM direct solve | Rejects direct SLFMM when far translations are present; all-near direct path certifies full operator. | focused direct/far solver tests |
| Inexact dual-mass preconditioning | Uses flexible scalar/block GMRES for adaptive inner solves; exact T/H is unsupported. | nonlinear-preconditioner and mass-physical tests |
| Interior direct Cauchy fields and indirect SLP | Correct tau signs for pressure/gradient/adjoint; equivalent SLP density conversion preserves domain independence. | b4.md; checked/legacy/finite-difference/domain tests |
| Prepared field evaluator | Explicit constant-Tri3 exterior plan with tiled far samples and absolute adaptive near coefficients; pressure and optional gradient. Default rule validated through d/h=.001; deeper tests require explicit tighter bounds. No default replacement. | b6.md; native/reference/capture/sanitizer tests; matched-accuracy far workflow 14% lower warm total; near CPU cache remains faster |
| Resident solve-to-field handoff | `CudaHMatrixBemSession::prepare_accurate_field_workspace` accepts fixed targets/output configuration and a bounded correction budget; consumes the retained solution without a host trace download. | public native session tests and b6-contract.md |
| Frequency sweep preparation | Reuses immutable geometry per invocation while rebuilding numerical coefficients; Hmatrix RHS-only assembly avoids a discarded dense matrix. ACA budget follows solve accuracy; no cross-invocation stale cache. | b5.md; 27 focused tests, required-native invalidation, current-budget preparation 1.455x; source/frequency/material/BC/tolerance/failure cases |
| Near preconditioner CSR preparation | Guarded exact extraction for N≥1024 and stored near entries≤0.75N², with checked dense fallback otherwise. No full-operator approximation change. | b4.md; bitwise CSR checks, held-out preparation timing, isolated synthetic memory evidence |
| Specialized capture admission | New fused/prepared/packed numeric paths, strided gathers, host convenience upload and explicit downloads reject before device work. Read-only rejected downloads preserve published data; failed solves unpublish. | cuda2_b7_capture.rs; cuda2_b2_hmatrix.rs; cuda2_b3_mlfmm.rs; b7-review-source-proof-current.json |
| `diagnose_execution` | Reports workload, geometry, dense lower-bound memory, existing backend policy and missing calibration; initializes no GPU. | selection diagnostic tests |

No common SLFMM CUDA scattering session, native directional admission, new
higher-order CUDA admission, or automatic cost-based dispatch was introduced.
Raw operator publication checks execution status and ownership; finite-input
certification is explicit in public solves and prepared field workspaces.
