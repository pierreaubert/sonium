# Integration review (draft; source freeze and final evidence pending)

Reviewed production snapshot: worktree base `1e5f765`, including all B1–B4,
initial B5 reuse, B6 prepared field implementation, public packed controls,
Cauchy/SLP sign corrections, and the generic zero-start recovery correction.
This review does not claim that subsequent integration edits or final commands
have been verified. The expanded line index in `b7-review-requirements.json`
records the currently observed integration revision separately.

No blocking implementation defect was found in the initial snapshot. A later
review found a checked-admission capture gap in the new fused assembly and
prepared-field entry points: finite checks could enqueue before capture was
rejected. The coordinator accepted this finding and is adding early capture
preflight and focused tests. Final source review and native gates remain pending.
The new B1/B2 probes below are authored by this worker and require coordinator
review; they are not represented as independently reviewed production changes.

## Source and contract checks

| Area | Inspected proof and conclusion |
|---|---|
| Packed Hmatrix | `cuda/hmatrix_batched.rs` checks dimensions, descriptor byte arithmetic, indices, finite coefficients, stream identity and capture before allocation/launch. Row-owned dense/low-rank terms sum overlapping blocks deterministically. Forward computes U(V-transpose X), reverse swaps factors and Hermitian conjugates both. Projection/result scratch growth is transactional; a failed second allocation leaves retained state intact. Empty/rank-zero paths have valid dummy pointers. |
| Packed MLFMM | `cuda/mlfmm_batched.rs` validates level extents, active and inactive transfer metadata, phases and near blocks. Target-owned level tasks preserve dependencies. Mutex-owned unpublished arrays are overwritten to true zero before reuse, including after nonfinite actions. Public capture is rejected and completion precedes output publication. There is no captured-solver claim. |
| Interaction partition | `assembly/mlfmm.rs` descends only still-near parent pairs, assigning a pair at its highest admissible far level. This removes missing low-kr leaf pairs and ancestor duplicates while preserving geometric/wavelength guards and compensated arithmetic. Coverage regressions and native synthetic multi-level tests are explicit. The separated physical fixture remains inaccurate and no-go. |
| Near CSR | `nearfield_sparse.rs` validates topology and all coefficients, preserves original duplicate summation order and MLFMM row ownership, thresholds after summation, and uses bounded row scratch. Guarded dispatch preserves dense staging for small/all-near cases. Outer residuals retain the full near-plus-far operator. |
| Recompression | `hmatrix_recompress.rs` restores both QR permutations without conjugating V, directly reconstructs the original block before mutation, rejects failed certification transactionally, and reports c32 upcasting/storage cost. This is QR-based recompression; no small-SVD implementation is claimed. |
| Complete quadrature | `singular::try_generate_subelements` keeps a complete legacy partition or performs a bounded complete traversal with typed exhaustion. The historical infallible wrapper documents panic instead of silently returning a partial panel. Independent graded-Duffy references and the restored NumCalc workflow test cover the changed behavior. |
| Flexible preconditioning | Adaptive dual-mass inner solves use scalar/block FGMRES. Exact transpose/Hermitian capability is rejected for that inexact act. Direct SLFMM rejects nonempty far work, while its all-near path certifies the complete operator. |
| Cauchy/SLP fields | Direct interior pressure/gradient and row/column/adjoint measurement signs include tau. The indirect single-layer mapping compensates tau so fixed density remains domain independent. Independent radial Helmholtz traces, finite-difference gradients, H pairings and checked/legacy parity cover the distinction. |
| Prepared native field | The safe raw adapter validates every public CSR index before use; the checked-once workspace owns immutable metadata and calls the explicitly unsafe validated launch with documented bounds. Each receiver owns pressure/gradient outputs and all lanes reach shared-memory barriers. Retained geometry/BC/frequency/gradient choices have explicit invalidation; on-surface and interior admission remain rejected. |
| Public solve lifecycle | Explicit packed/fused choices preserve existing approximation/admission policy. Errors unpublish solution/RHS state; fused toggles preserve valid current factors/output where allowed. The new published RHS view cannot outlive a conflicting mutable update. Targeted required-CUDA tests cover factor reuse, block orientations/correlation/zero RHS, failure and retry. |
| Generic zero start | `compute/gmres.rs` copies the current finite RHS before scaling reused output/combination storage by zero, preventing NaN/Inf retention without changing BLAS semantics or adding scratch. Separate real/complex required-CUDA and CPU tests reproduce the old failure and certify recovery. |
| Frequency reuse | At the initial reviewed snapshot, geometry/incident coordinates live for one invocation and all k/BC-dependent coefficients remain freshly assembled. Hmatrix uses RHS-only assembly rather than discarding a global dense matrix. The later b152dac correction propagates requested ACA tolerance through every numeric generation while retaining independent TBEM certification. d267259 rejects overflow in all certificate multipliers before assembly. Both deltas were inspected; final runtime gates remain pending. |

The reviewed raw operator contract certifies checked execution/publication, not
universal finite-input rejection. Public solves and prepared field workspaces
perform explicit numerical certification. Array bytes and MemoryPool counters
do not imply a whole driver/module allocation peak.

## Performance and physical evidence boundaries

- B1 fusion has independent quadrature evidence and clean 3x10 guarded assembly
  samples; only seven of ten regimes meet the 10% time-reduction threshold.
- B2 native block/orientation tests and sanitizer results cover the actual packed
  path. Full represented-dense cuBLAS can be faster; this does not raise dense
  admission or justify a universal packed-kernel claim. Mixed/recompression/H2
  negative results are retained.
- B3 sphere1280 has genuine far work at one level; separated640 has two active
  far levels but fails independent accuracy. The synthetic native hierarchy
  covers three active far levels and all orientations/widths. All-near controls
  are labeled. Nsight's <0.25% exposed inter-kernel gaps apply to the measured
  packed operator, not to an unmeasured entire captured BEM solve.
- Analytic public sphere samples have genuine low-rank work and meet the
  observable/residual budgets. The contaminated long matrix-free timing run
  supplies numerical evidence only. Cached-reference experiments must include
  independent matrix setup, explicit CPU matrix bytes, every residual action,
  download and field work in their declared cost model.
- High-frequency observable refinement and fixed-points-per-wavelength growth
  were missing from the initial corpus. The coordinator is now closing these
  bounded studies; a failed physical/resource gate is a no-go, not a pass.
- C1 conditioning was initially absent. The coordinator now exports exact
  production matrices for an independent singular-value analysis. Low condition
  numbers must not be used to explain away the existing large higher-order
  physical errors. Direct TBEM has no compressed ranks; that metric is N/A.

## Existing benchmark entry points

All six named Gate C source harnesses were inspected. None selects a native CUDA
backend merely by enabling the cuda feature:

| Harness | Actual inspected path |
|---|---|
| `tbem_assembly_scaling` | CPU `build_tbem_system_with_beta_parallel`, separate Rayon pools |
| `hmatrix_matvec` | CPU HMatrix forward/transpose/Hermitian actions |
| `fmm_benchmark` | CPU TBEM and a single-cluster SLFMM/CGS demonstration; its all-near control is not fast-FMM coverage |
| `fmm_ilu_solver` | CPU TBEM/MLFMM/ILU/CGS comparison |
| `audio_fmm_sweep` | CPU dense/ILU/CGS frequency loop |
| `bem_solver_benchmark` | CPU public solver/mesh/analytic Criterion groups |

Their listing as existing entry points does not itself require pretending they
benchmark CUDA. The focused B1/B2/B3/B5/B6/B7 native harnesses are the appropriate
CUDA comparison evidence. Mandatory final Gate B commands and applicable Gate A
QA executables still require terminal results from the final source snapshot.

## Remaining proof before completion

1. Finish the B5 independently certified accuracy-budget correction and inspect
   its final source and all invalidation/refresh results.
2. Reconcile final B6 physical sphere/impedance/nonspherical/near-and-far receiver
   evidence with exact dispatch scope; kernel quadrature parity alone is not a
   physical field certificate.
3. Finish C1 conditioning/nonplanar study, high-frequency refinement/resource
   study and fixed-points-per-wavelength growth diagnostics.
4. Run/inspect the complete final CPU, required-CUDA, workspace, affected solver
   and relevant application regression gates. Speaker `product_worker` and the
   actual product-port BEM solve are focused application candidates. They are
   compatibility checks, not independent physical oracles.
5. B1 optional derivative/chart-overlap and literal grouped vendor comparisons
   are now closed as bounded prototype investigations with passing correctness
   and sanitizers. The 901-second monitored external-context wait ended without
   an idle window; timing is unavailable and no promotion is claimed.
6. Reconcile every expanded requirement, all Gate D metrics/null reasons, exact
   artifact hashes, final reports/reproduction commands and PR description.

The plan explicitly permits documented negative experiments and makes its 10%
performance thresholds selection criteria rather than promised universal gains.
The optional 20k+ corpus is resource bounded. A no-go therefore closes a bounded
investigation when supported by actual attempts and frozen budgets; it never
establishes physical accuracy, performance promotion or untested capability.

## Optional cuSOLVERDx tool gate

The B4 fused gather/solve/scatter candidate was not executed. B4 records absent
headers; `b7-review-cusolverdx.json` repeats a bounded discovery of the standard
CUDA, NVIDIA/MathDx and user include roots, with no header or LTO-library hit and
no configured MathDx include path. This is a tool-limited investigation, not an
implemented fused candidate or a speed result. The plan explicitly permits
documenting unavailable GPU/tool gates. The actual retained-cuSOLVER local-block
comparison remains separate evidence.

[NVIDIA installation instructions](https://docs.nvidia.com/cuda/cusolverdx/get_started/installation.html)
require the separate MathDx header/dependency paths and cuSOLVERDx LTO library.
No SDK installation or new mandatory dependency was introduced for this review.

## Follow-up chart fixture correction

The first B1 arithmetic probe reused identical charts across pairs and batches.
Its correctness evidence remains archived, but its timings cannot support chart
preparation overlap. Before primary timing, the fixture was changed to distinct
complete affine Tri3 charts and changed geometry for each future batch. Revised
forward/dk/mixed parity is at most 3.531e-17, finite-difference error at most
2.252e-9, and every pipelined downloaded output matches. Revised memcheck and
racecheck terminate with zero errors/hazards. Contended correctness runs are
excluded from promotion. The overlap experiment models independent changing
geometry; it does not claim fixed-mesh RHS/frequency chart reuse acceleration.
