# CUDA2 BEM: algorithm audit, accelerated operators, and solver integration

Status: investigated execution plan; no implementation or new timings performed.
Prepared: 2026-10-25. Intended executor: Sol with parallel implementation agents.
Companion: [cuda2-optim.md](cuda2-optim.md), which owns generic matrix/solver fusion and device-side Krylov control.

## 1. Objective and priorities

Reduce time and memory required to produce an accurate BEM acoustic result: assembly/preparation, linear solve, repeated sources/frequencies, and field evaluation. Improve the algorithms as well as their CUDA execution. A faster approximate matvec with an inaccurate acoustic field does not meet the objective.

The initial priorities, based on source inspection, are:

1. Batch and fuse existing CUDA MLFMM translations and H-matrix block actions; remove avoidable synchronization through a safe internal enqueue interface.
2. Replace scalar-column iteration with genuine multi-RHS H-matrix execution; investigate a native block MLFMM path, which the current CUDA adapter explicitly rejects.
3. Quantify low-frequency MLFMM dense-near-field growth and H-matrix rank-cap fallback. These can dominate scaling regardless of kernel quality.
4. Reuse geometry, quadrature, compression structure, and prepared solver state across sources and frequencies without reusing stale numerical coefficients.
5. Improve quadrature scheduling, preconditioning, and off-surface evaluation at a fixed physical accuracy target.
6. Investigate wideband FMM, nested/directional compression, and higher-order discretization through bounded prototypes with explicit promotion gates.

Separate implementation-only, algorithmic, precision, and discretization changes in every comparison. Optimize total time to a verified result, not launch count, rank, iteration count, or DOF count in isolation.

## 2. Scope, repository state, and evidence level

This file lives in the outer `all_of_sonium` repository. Unless stated otherwise, source paths and execution commands below are relative to the nested **`sonium/` repository** or an isolated worktree of it.

Planning inspected `sonium/` at HEAD `eb672174f9812e6dba24d040e50a41312c30e277`. The working tree contains unrelated user changes. Existing `cuda/` and `simperf/` directories are separate worktrees and must not be reset or reused as scratch. Recheck their current commits before implementation and compare relevant existing work to avoid duplicating it.

TokenSave reported a last sync of 2026-10-25 14:18:45 UTC and an index rebuild in progress during this investigation. Findings below were checked against source slices; graph search results alone were not treated as proof. Revalidate source and capabilities on the execution branch.

This plan focuses on 3D linear acoustic Helmholtz BEM, including exterior scattering and admitted interior/impedance problems. Existing transmission, axisymmetric, 2D, Galerkin, higher-order, and derivative paths are compatibility constraints and selected research opportunities, not authorization to rewrite all BEM formulations at once.

Performance observations below are **structural findings**, not measured bottleneck percentages. Historical timings in comments and `perf/` require reproduction before use in a dispatch decision.

## 3. Current algorithms and concrete findings

### 3.1 Formulation, discretization, and selection

The code exposes TBEM, SLFMM, MLFMM, experimental directional MLFMM, and H-matrix assembly. It contains collocation and Galerkin implementations and multiple basis/geometry orders; support differs by entry point and backend.

| Finding | Evidence | Implication |
|---|---|---|
| BEM uses `exp(-iωt)`, outgoing `exp(ikr)/(4πr)`, explicit normal and unit conventions | `crates/sonium-bem/CONVENTIONS.md` | Every reference and optimization must use the admitted convention; derive interior/exterior jump signs from the actual formulation. |
| `AssemblyMethod::Auto` chooses TBEM below 1280 DOFs and H-matrix otherwise | `crates/sonium-bem/src/core/bem_solver.rs`, `AUTO_TBEM_DOF_LIMIT`, `AssemblyMethod::resolve` | This is an N-only policy, not a backend/frequency/accuracy-aware cost model. |
| Resident dense CUDA TBEM has a separate exclusive 1000-DOF ceiling | `crates/sonium-bem/src/core/assembly/tbem_device.rs`, `CudaTbemDeviceSystem::DOF_LIMIT` | This is a resource/admission policy, not the measured CPU crossover. Do not silently raise it while tuning kernels. |
| Public preconditioner choices already include Jacobi, lumped/dual surface mass, Calderón V/W, and near-field hierarchical ILU | `crates/sonium-bem/src/core/bem_solver.rs`, `BemPreconditioner` | Audit actual supported combinations; do not propose these as entirely missing. Dense auxiliary operators can erase compression benefits. |

Do not infer all CUDA basis support from the crate description or old comments. For example, the constant-triangle CUDA TBEM workspace has narrow admission, while separate higher-order/curved H-matrix and MLFMM APIs and QA fixtures exist. B0 must produce an exact entry-point capability table.

### 3.2 TBEM and quadrature

- `assembly/tbem.rs` implements dense assembly; `TbemQuadraturePolicy` compares coarse/fine rules for regular and self interactions. `integration/regular.rs` uses distance-dependent subdivision; `integration/singular.rs` has singular/subelement policies, including `QuadratureParams::for_ka` and a subelement limit.
- `CudaTbemAssemblyWorkspace` already retains pair routes, geometry, and quadrature charts. Far-panel charts are shared across pairs in construction. Frequency changes crossing its quadrature schedule require rebuilding; this is not an unconditional frequency-invariant cache.
- Production Helmholtz workspace construction preserves a higher-order CPU chart convention for far panels. The low-level four-point regular-pair primitive is not an equal-accuracy replacement by itself.
- `CudaTbemDeviceSystem` retains matrix/RHS on device and already implements a multi-RHS dense GEMM action. Do not recreate resident dense handoff or present it as a new optimization.

Source entry points: `crates/sonium-bem/src/core/assembly/{tbem,tbem_device,tbem_gmres}.rs`, `src/core/integration/{regular,singular,duffy,gauss}.rs`; compute kernels in `crates/sonium-compute/src/cuda/{quadrature_assembly.rs,kernels/quadrature_assembly.cu,kernels/bem_kernels.cu}`.

### 3.3 H-matrix: what “HCA” currently means

- Near blocks are dense; far blocks are stored as `U Vᵀ`, **without conjugating V**.
- `AcaVariant::Hca` is the default. In `hca_with_mode`, geometric interpolation seeds choose a promising initial row/column, then the implementation calls ACA+ refinement. This is not evidence of an existing nested H² representation or a complete analytic interpolation factorization.
- Rank-cap failures are intended to become dense blocks rather than silently accept an unresolved approximation. Record dense fallback rate and why it happens before tuning the rank cap.
- CPU code already has rank statistics, lower-precision factor storage, oriented/block actions, and wavenumber derivative facilities. Inspect their actual CUDA handoff before proposing duplicate features.
- CUDA `try_apply_colmajor_kind` loops over RHS columns and then over dense/low-rank blocks. A low-rank action zeroes a projection workspace, applies the right factor, then applies/scatters the left factor. This exposes both launch batching and genuine block-RHS reuse opportunities.
- CUDA storage includes forward/transpose/Hermitian variants of some factors and dense blocks. Quantify the memory cost and repeated-use benefit before retaining or eliminating those copies.

Source entry points: `crates/sonium-bem/src/core/assembly/hmatrix.rs` (`AcaVariant`, `hca_with_mode`, builders, rank statistics), `crates/sonium-compute/src/cuda/hmatrix.rs`, and public `bem_solver_cuda_hmatrix*.rs` modules.

### 3.4 SLFMM/MLFMM: accuracy guards and execution

SLFMM represents the operator as near blocks plus `S D T`. MLFMM adds hierarchical upward/downward transfers, level-dependent plane-wave data, and near interactions. Do not claim asymptotic complexity without measuring expansion order, near-field size, and dense fallback as frequency and mesh change.

Specific MLFMM findings:

1. Leaf near/far classification uses geometric separation `distance > 3 × (radius_i + radius_j)` and a wavelength guard `k × distance > 2` for far interactions. These are accuracy/stability protections, not arbitrary performance knobs.
2. Translation construction caps its Hankel-series order per pair and uses compensated accumulation. Source comments state that a full low-frequency multipole branch is not active; low-`kr` pairs instead go to dense near-field work.
3. Consequently, an apparently machine-accurate low-frequency FMM case may be largely or entirely direct evaluation. Accuracy and fast-path coverage must be reported together.
4. `DirectionalMlfmm` currently prunes plane-wave directions into cones at large `kr`. It is experimental cone pruning, not automatically equivalent to a complete directional FMM or directional H² method with established error bounds.
5. `CudaMlfmmC64::try_apply_raw` clears level workspaces, launches per-block/per-transfer operations, explicitly synchronizes, then copies the private result to caller output. Synchronization currently supports checked publication semantics.
6. `apply_translations` issues gather, zero, phase multiply, and scatter for each translation. This is a concrete candidate for one target-owned translation kernel or a batched segmented reduction.
7. The CUDA MLFMM `DeviceOperator::try_apply_colmajor` supports one RHS, accepts an empty block, and returns `Unsupported` for a genuine multi-RHS block. Avoid the generic host-staged fallback when adding native block support.

Source entry points: `crates/sonium-bem/src/core/assembly/{slfmm,mlfmm,mlfmm_cuda}.rs`, `crates/sonium-compute/src/cuda/mlfmm.rs`, `src/cuda/kernels/fmm_kernels.cu`, and public `bem_solver_cuda_mlfmm.rs`.

### 3.5 Sweeps, solves, and fields

- `solver/frequency_sweep.rs` already distinguishes previous-solution warm starts from GCRO-DR subspace recycling. It exposes a recycle dimension and frequency-jump invalidation bound. Rebuilding `A(k)U` costs work; quantify it.
- CUDA TBEM/H-matrix/MLFMM session modules already exist. Public H-matrix solve reports can include independent exact-TBEM residual certification within a configured size range. Preserve that certification and count its cost.
- `postprocess/pressure_cuda_device.rs` retains constant-triangle geometry and field points. It documents seven-point quadrature and a need for independent near-surface convergence checks; it rejects on-surface evaluation. Off-surface admission alone is not an accuracy guarantee.
- Compressed field and higher-order field QA fixtures exist. Determine which APIs reuse the solve hierarchy and which recompute direct interactions rather than assuming every field path is accelerated.

Source entry points: `crates/sonium-bem/src/core/solver/{frequency_sweep,frequency_sweep_cuda}.rs`, `src/core/postprocess/`, `src/core/bem_solver_cuda*.rs`, `src/core/mesh/{lineage,mod}.rs`.

## 4. Numerical and physical acceptance contract

Freeze these contracts before performance tuning.

### 4.1 Define the physical regime

For every fixture record geometry/domain orientation, medium parameters, boundary condition, source, receivers, frequency, `kD` for object diameter D, distribution of `kh` for panel scale h, and target-to-panel distance ratio `d/h`. For hierarchy work also record `ka_level` or an explicitly defined cluster-size parameter. Avoid an ambiguous bare “ka”.

Record basis order, geometric order, continuity, quadrature policy, Burton–Miller coupling including units/scaling, and whether the problem is interior, exterior, or transmission. Keep physical resonances distinct from spurious nonuniqueness of an exterior formulation. Do not suppress a real cavity resonance to make convergence look better.

Helmholtz/Burton–Miller matrices are generally not SPD. Reuse GMRES/FGMRES machinery from CUDA2; do not substitute PCG merely because PCG has faster fused kernels.

### 4.2 Separate error sources

Track at least:

1. Mesh/geometry and basis discretization error.
2. Regular, near-singular, self/hypersingular quadrature error.
3. Compression/translation error and any precision error.
4. Iterative solution error for the represented operator.
5. Independent operator residual and final field/observable error.

These are an error-budget framework, not a theorem that raw tolerances add directly: conditioning can amplify them. Freeze per-fixture targets before timing, use refinement studies, and tighten each numerical component independently to determine the dominant error. Do not request `1e-8` Krylov convergence and present it as `1e-8` physical accuracy when the operator approximation is only certified to `1e-3`.

Required checks:

- Compressed and accelerated action versus high-accuracy direct quadrature on small/medium problems, using several seeded random vectors plus localized, constant, oscillatory, and solver-generated probes. Random probes are evidence, not a rigorous global norm bound.
- True residual for the represented operator **and**, where affordable, an independently assembled/evaluated accurate operator. At large N, report sampled-row checks explicitly as sampled evidence, plus mesh/order/observable convergence; never label them a full exact residual.
- Complex pressure/field error, absolute error near response nulls, and phase error only above a declared amplitude floor. Add far-field patterns, radiated power or scattering observables where applicable.
- Forward/transpose/Hermitian identities and analytic-versus-finite-difference gradient checks for modified derivative paths. The `U Vᵀ` convention must remain correct in every orientation.
- Reciprocity and passivity in their physically appropriate discrete forms. Do not demand that every collocation/Burton–Miller matrix be symmetric or have a positive Hermitian part.
- Unit/sign/normal checks against `CONVENTIONS.md`. `apply_row_sum_correction` is diagnostics-only and must not be repurposed to alter the operator.

## 5. Parallel work and ownership

Use one coordinator and up to three workers at a time on a four-slot runtime. Create isolated branches/worktrees; preserve existing dirty work. Every Rust-writing worker must invoke `ms-rust` and read relevant `AGENTS.md` instructions. Follow the TokenSave-first research rules and verify stale graph data against current source.

Share `/tmp/sonium-cuda2-gpu.lock` with the generic CUDA2 effort. GPU timings/profiling run serially on an otherwise idle device. A cooperative lock does not exclude unrelated processes: inspect utilization and postpone contaminated measurements without stopping other users' jobs. Reserve CPU bandwidth measurements similarly.

### Task ownership

| Task | Owner/edit boundary | Handoff |
|---|---|---|
| B0 baseline and algorithm audit | New `perf/cuda2-bem/` benchmark/evidence files; coordinator owns task ledger | Verified capability table, workload/error budgets, profiles, algorithm cost breakdown |
| B1 quadrature and pair assembly | New integration helpers and pair kernels; exclusive assigned edits in `integration/`, `tbem.rs`, `tbem_device.rs` | Prepared pair schedule, fused evaluation, accuracy evidence |
| B2 H-matrix compression and execution | `assembly/hmatrix.rs`, compute `cuda/hmatrix.rs`, separate H-matrix kernels | Compression diagnostics/recompression and batched/block actions |
| B3 MLFMM execution and algorithm diagnosis | `assembly/mlfmm.rs`, compute `cuda/mlfmm.rs`, separate MLFMM kernels | Batched translations, wideband diagnosis/prototype |
| B4 BEM preconditioning | New BEM preconditioner helpers, agreed `surface_mass.rs`/near-field extraction edits | Matched total-solve comparisons and eligible preconditioners |
| B5 repeated sources/frequencies | `solver/frequency_sweep*.rs`, assigned cache helpers | Correct reuse/invalidation and multi-source/sweep evidence |
| B6 field evaluation | `postprocess/` and separate field kernels | Tiled/accelerated far evaluation and accurate near correction |
| B7 public integration/selection | Coordinator owns `bem_solver.rs`, `bem_solver_cuda*.rs`, capabilities, dispatch, final reports | Public workflows, automatic selection, regression evidence |

Shared `sonium-compute` backend traits, `cuda/cublas.rs`, `cuda/mod.rs`, `lib.rs`, manifests, loader registration, and generic GMRES changes are **coordinator-only** and coordinated with `cuda2-optim.md`. Workers submit exact small wiring requests rather than concurrently editing these files. Do not let B2 and B3 both append kernels to `fmm_kernels.cu`; create separate modules or serialize those edits.

Before dispatch, record exact files, branch/base commit, prerequisites, and output filenames in `perf/cuda2-bem/tasks.md`. Large source files are not shared ownership: a second agent may analyze them read-only but edits require a handoff.

### Execution waves

```text
Wave 0: B0 baseline/audit || B1 quadrature characterization || B4 preconditioner audit
              -> freeze accuracy, task ownership, and enqueue contracts
Wave 1: B1 pair kernels  || B2 H-matrix execution           || B3 MLFMM execution
              -> integrate accepted operator primitives
Wave 2: B4 preconditioners || B5 sweeps/multi-source       || B6 field evaluation
              -> B7 public integration and workload-aware selection
Conditional follow-on: wideband FMM / H²-directional compression /
                       higher-order discretization / QBX / persistent scheduler
```

B2/B3 algorithm diagnosis starts with their core task. Production implementation of major new algorithms requires their prototype gates below. Generic CUDA2 GMRES improvements are a useful dependency but not a blocker for operator-only measurements.

Every worker delivers commits, owned files, commands, raw artifacts, capability limits, correctness outcomes, allocation/synchronization changes, speedup/regression evidence, and a promotion recommendation. A documented negative experiment is complete work.

## 6. B0 — characterize algorithms, error, and whole-workflow cost

**Deliverables:** `perf/cuda2-bem/{baseline.md,baseline.json,capabilities.md,algorithm-audit.md,tasks.md}` and a reproducible harness. No timings copied unqualified from code comments.

### B0.1 Capability and call-path audit

For TBEM/H-matrix/SLFMM/MLFMM/directional MLFMM, record:

- Supported basis/geometry/continuity, boundary formulations, real/complex precision, forward/adjoint/block actions, CPU/CUDA, device residency, and checked rejection/fallback behavior.
- Public call chain through setup, numeric update, operator application, preconditioner, Krylov, residual certification, and field evaluation.
- CPU assembly versus GPU execution boundaries, data staging, allocation, validation readbacks, and synchronization. Distinguish API availability from an optimized implementation.
- Whether SLFMM/MLFMM fixtures exercise actual far interactions; whether H-matrix fixtures contain nonzero-rank compressed blocks. All-near/all-dense fixtures are correctness cases, not fast-algorithm validation.

### B0.2 Minimum corpus

| Axis | Required cases |
|---|---|
| Geometry | Rigid/soft/impedance sphere with analytic reference; nonspherical speaker-like enclosure; separated components; thin gap/close surfaces; graded mesh; one admitted interior problem |
| Size | Roughly 80/320/1280/5120 DOFs, then 20k+ compressed-only if resources allow; CUDA dense tests stay below its current admission ceiling |
| Frequency | `kD` around 0.1/1/10/50, with mesh refinement sufficient for each case; fixed-k refinement and fixed-points-per-wavelength growth studied separately |
| Near evaluation | `d/h` around 10/1/0.1/0.01/0.001, near edges and vertices, and legitimate boundary-limit tests only on supporting APIs |
| Basis/geometry | Constant triangles first; admitted linear/quadratic and Quad4/curved cases as regression/equal-accuracy studies |
| Reuse | RHS counts 1/4/16/64; 1/10/100 frequencies or repeated solves; RHS-only, material/impedance, frequency, and geometry changes separately |
| Hierarchy | Balanced and strongly nonuniform trees; empty/partial octants; several leaf occupancies and expansion orders |

Use fixed seeds and geometry hashes. Add near-resonant exterior fictitious-frequency tests and physical interior resonance cases with appropriate damping/reference interpretation. Freeze accuracy targets per case; do not use a coarse high-frequency mesh to manufacture an easy timing result.

### B0.3 Instrument the true cost model

Measure:

```text
T_total = geometry/classification + quadrature/compression + upload/prepare
        + preconditioner setup
        + iterations × (operator + preconditioner + Krylov/control)
        + independent certification + field evaluation + required download
```

For reuse, separate one-time costs from per-frequency numeric refresh and per-RHS solve. Count actual iterations and operations rather than relying solely on the displayed formula.

Algorithm diagnostics:

- TBEM: regular/near/self pair counts, quadrature nodes, subdivision depth/cap hits, descriptor/chart bytes, and pair-channel materialization.
- H-matrix: block size/rank histograms by level and frequency; saturated ranks; dense fallback fraction and bytes; evaluated matrix entries; stored factor/orientation copies; preparation peak versus final memory.
- MLFMM: tree occupancy/depth, near blocks and their summed dense entry count, geometrically-near versus low-`kr`-rejected interactions, active far translations, sphere points/order per level, directional coverage, interpolation work and translation storage.
- Runtime: launches, H2D/D2H bytes, host synchronization, CPU task scheduling, DRAM/HBM traffic, occupancy/register spills, scratch memory, and CPU NUMA/thread placement.

Fit observed scaling against N with frequency/accuracy regime fixed. A low-frequency N² near-field fallback must remain visible in the report; do not describe it as linear merely because the class is named FMM.

Baseline comparators: current checked Sonium CPU and CUDA paths; cuBLAS/cuSOLVER for matched dense operations; optional Bempp for independent compatible formulations and FMM3D for matched point charge/dipole actions. Point FMM is not a drop-in oracle for panel singular/hypersingular quadrature. Bempp's Galerkin discretization must be reconciled at the physical-observable level when Sonium uses collocation. [Bempp operator conventions](https://bempp.com/handbook/api/boundary_operators.html), [FMM3D interfaces](https://fmm3d.readthedocs.io/en/latest/julia.html).

## 7. B1 — prepared quadrature and fused pair evaluation

**Hypothesis:** classification and geometry work can be reused, and expensive Green-function evaluation can feed all required operator channels without repeated intermediate traffic.

1. Trace existing pair classification and chart reuse. Measure duplicates before adding caches; avoid O(N²) geometry tables for compressed algorithms.
2. Prepare worklists by element/basis type, regular/near/self route, quadrature rule/node count, and boundary combination. Prefer uniform batches over divergent adaptive control inside one huge kernel.
3. Cache frequency-independent geometry, weights, Jacobians/normals, basis values, and reusable distance factors only where their storage is worthwhile. For HCA sample rows/columns, use bounded caches keyed by geometry, formulation, quadrature, and numeric generation.
4. Evaluate `G`, required source/target normal derivatives, and hypersingular contributions from shared distance/phase arithmetic; fuse boundary-condition/Burton–Miller combination into the final matrix or block output. Preserve singular subtraction/cancellation formulas and jump terms.
5. Add optional derivative channels only when requested. Compare fused versus separate derivatives; excessive register use can make the forward path slower.
6. Compare materializing the final dense/near block with tiled recomputation inside matvec. Recomputing `exp(ikr)` and quadrature every Krylov iteration can lose badly; use measured setup/action/reuse break-even, not a blanket matrix-free preference.
7. Evaluate bounded CPU/GPU overlap for preparing independent chart batches. Use pinned staging only when measurements justify it; quota accounting includes double buffers.

**Quadrature algorithm investigation:** characterize adjacent-order error-estimator reliability on oscillatory and near-singular cases. Compare higher order versus subdivision versus singularity subtraction/Duffy mapping. A fixed `kh` policy alone cannot account for arbitrarily small `d/h`. Report subdivision-cap exhaustion explicitly; do not silently accept a nonconverged integral.

Tests include self, edge/vertex-near, nearly touching surfaces, slender/degenerate admission, warped Quad4 and curved normals where supported, all operator channels and BC types, high `kh`, small k cancellation, and CPU/GPU reference parity. Revalidate chart reuse when frequency crosses a schedule boundary.

**Exit:** same integral/action/field accuracy, measured assembly or repeated-update improvement, and no unjustified expansion of dense CUDA admission. Small fast kernels may still be the winner for some pair classes.

## 8. B2 — H-matrix compression quality and GPU block execution

### B2.1 Improve execution without changing the approximation

1. Build prepared task tables grouping dense blocks and low-rank blocks by dimensions/rank and output ownership. Use contiguous arenas/offsets where this reduces descriptors and scattered allocations.
2. Compare per-block launches, grouped/batched GEMM, and custom small-rank kernels. For `y += U(Vᵀx)`, keep the rank-sized intermediate on chip when it fits; tile/fall back when occupancy would suffer.
3. Implement true multi-RHS `Y += U(VᵀX)` and dense-block GEMM. Replace the current outer RHS loop only in the admitted native path. Measure packing, tails, RHS-dependent workspace, and block-GMRES rank loss separately.
4. Accumulate by target cluster/output tile or use a two-stage segmented reduction. Define ordering and collision handling for overlapping blocks; do not introduce unsynchronized writes to shared output.
5. Compare explicit orientation copies with transpose/conjugate-aware kernels, lazy cached orientations, and views. Include repeated adjoint workloads and peak memory, not just forward speed.
6. Reuse generic CUDA2 device-scalar GMRES when available; keep H-matrix primitives independently testable.

### B2.2 Improve the current compression algorithm

1. Measure HCA seed evaluation, ACA+ pivot search, matrix-entry calls, rank saturation, and dense fallback per block.
2. Compare existing PartialPivot/Plus/Gp/Hca at equal independent action error. Do not select the fastest variant from its own stopping estimator alone.
3. Prototype batched pivot-row/column evaluation and bounded entry reuse. ACA pivot dependencies remain sequential within a block; obtain GPU occupancy across blocks instead of pretending pivots are independent.
4. Test QR/small-SVD recompression of accepted factors. Preserve `U Vᵀ` complex algebra and report build overhead, rank reduction, memory savings, and repeated-matvec break-even. Recompression is not automatically beneficial for already minimal ranks.
5. Evaluate block-specific tolerances using operator/observable diagnostics. Keep conservative bounds/fallbacks; randomized samples do not guarantee every block is resolved.
6. On failed compression, compare further subdivision with existing dense fallback. Never keep a rank-capped unresolved block merely to preserve memory targets.
7. Audit lower-precision factors already present on CPU and what the CUDA upload actually stores. Test mixed storage with stable c64 accumulation separately from same-precision fusion.

**Conditional H²/directional prototype:** if independent block bases dominate memory or rank grows with `kD`, prototype shared nested cluster bases and coupling matrices on a restricted geometry/basis case. For high frequency, evaluate phase extraction and directional admissibility, not ordinary ACA with a larger rank cap. Include construction/recompression peak memory. This is a new representation, not a rename of the current HCA mode. [Directional H² algorithm](https://arxiv.org/abs/1510.07087), [memory-aware directional recompression](https://arxiv.org/abs/2310.00111).

**Exit:** existing H-matrix semantics and adjoints preserved; native block performance measured; compression changes certified independently. The H² prototype gets an explicit go/no-go report before broad integration.

## 9. B3 — MLFMM fusion and a genuine low/high-frequency investigation

### B3.1 Batch existing stages

Replace per-translation gather/zero/multiply/scatter with a prepared target-owned action where appropriate:

```text
for each level, target cluster, angular tile, RHS tile:
    accumulate Σsource D[target,source,direction] × M[source,direction,RHS]
    write target local coefficients once
```

Use compact direction maps when needed. This is valid only if the task owns all contributions to its output or uses an explicit reduction. Reverse and Hermitian actions require reversed dependency/index tables and correct conjugation.

Then:

1. Batch leaf P2M/L2P and near blocks by shape; implement phase/interpolation transfer fusion where dimensions permit.
2. Eliminate redundant clears when a phase fully overwrites its output; retain initialization for accumulation paths and inactive directions.
3. Group M2M/L2L work by level and shape. Respect upward/downward dependencies; a level barrier is not removed merely by placing stages in one kernel.
4. Cache repeated translation/interpolation data only for genuinely equivalent displacement/level/order/k combinations. Adaptive trees may not share all tables that a uniform tree can.
5. Add a native block workspace/action with RHS tiling, building on grouped transfers. Preserve the existing explicit `Unsupported` behavior until the full block path is validated; do not route through a staged generic default.
6. Benchmark near and far stages separately and together. Explore stream overlap only when independent buffers and resource headroom make it useful; concurrent bandwidth-bound kernels can be slower.

### B3.2 Make safe enqueue/replay possible

The public MLFMM action currently synchronizes before publishing output to preserve failure semantics. **Do not simply delete that synchronization.**

Introduce or reuse a private prepared enqueue path whose output is solver-owned, unpublished scratch. The public checked wrapper still synchronizes/validates before exposing a successful result. A captured solver can enqueue stages and certify once at an agreed observation boundary; failures invalidate the unpublished solve state. Audit preflight routines and shared-workspace locking for hidden synchronization and concurrent replay hazards.

Compare batched phases first, then graph capture, then persistent scheduling only if launch overhead still matters. Share graph/error-state contracts with `cuda2-optim.md`; no duplicate backend runtime.

### B3.3 Diagnose and improve the algorithm

**Low-frequency branch:** quantify how much work the `k·distance > 2` rule moves to near blocks as the mesh is refined at fixed physical frequency. Test a stable low-frequency expansion or kernel-independent compressed far interaction below a validated regime boundary, retaining the diagonal plane-wave form where effective. Design and test conversions at transitions. Compare with the current guarded method at equal error and report near bytes, translation bytes, setup, and solve time.

The existing per-pair order cap is not a complete wideband algorithm. Do not relax the guard or compensation based on a small sphere test; study cancellation, truncation, and nonuniform clusters. Keep a checked direct fallback during prototype development, and include its fraction in every result.

**High-frequency/directional branch:** audit cone pruning against unpruned MLFMM and independent accurate action/field references. Sweep incident and observation directions, cone boundaries, rotations, and elongated geometries. Existing pruning may change directional coverage without implementing the phase-separated representation assumed by directional methods. If it fails the accuracy budget, retain it as experimental and prototype a mathematically supported directional representation instead of masking failure with a looser tolerance.

**Tree/order tuning:** jointly search a small fixed grid of leaf occupancy, expansion order, angular quadrature, and admissibility parameters. Record the near/far partition and error for every point. Tune total cost, not M2L speed alone. Validate on held-out geometries before any automatic policy change.

**Exit:** accelerated standard MLFMM, reliable native block support or an explicit negative result, preserved checked publication, and measured go/no-go decisions for wideband/directional changes. Fast-path tests must have nonzero far work at multiple levels.

## 10. B4 — BEM-specific preconditioning and formulation study

**Hypothesis:** reducing costly operator applications can outweigh kernel-level speedups, but a preconditioner that destroys compression may lose overall.

1. Audit actual CPU/CUDA support for current Jacobi, near-field HILU, surface-mass, and Calderón options. Record setup cost, application cost, extra operator calls, memory, and iteration count.
2. Build block-Jacobi/Schwarz candidates from existing geometric clusters/near blocks. Reuse local factorization work from generic CUDA2/cuSOLVERDx where applicable; factor once per valid numeric generation.
3. Compare near-field preconditioner strength versus fill/overlap and setup amortization. Keep the full BEM operator in the outer residual; solving the near matrix is not a substitute for solving the complete system.
4. Evaluate the existing surface-mass and opposite-order preconditioners with correct domain/range/dual mappings. Constant-panel uniform mass scaling may not change convergence. Dense auxiliary V/W assembly is an explicit cost, not hidden setup.
5. Prototype compressed auxiliary operators or an approximate hierarchical factorization only if dense preconditioner storage is the limiting factor. Preserve invertibility/admission checks and validate on nonuniform meshes.
6. Distinguish fixed linear preconditioners from variable/inexact inner solves; use FGMRES when needed. Do not assume a changed preconditioner remains valid across frequency/material updates.
7. Study Burton–Miller scaling and admitted formulations near problematic frequencies without changing the physical boundary problem. Any new formulation must have a derivation, function-space compatibility, jump/sign audit, and independent acoustic validation before promotion.

Use cuSOLVER for matched small/dense local factors and cuSOLVERDx for fused gather/solve/scatter candidates. cuDSS is relevant only to a genuinely sparse near-field/preconditioner subsystem; the full BEM operator is not generally sparse. [cuSOLVERDx composition](https://docs.nvidia.com/cuda/cusolverdx/get_started/introduction.html).

**Exit:** lower total certified solve time at matched physical accuracy, including setup for the declared number of solves. Report failures and narrow supported regimes. Fewer iterations alone is not a win.

## 11. B5 — sources, frequencies, recycling, and derivatives

### B5.1 Multi-source execution at fixed frequency

- Reuse one operator/preconditioner across incident fields and prescribed velocities.
- Feed B2/B3 native block actions into existing block-solver infrastructure where eligible. Compare independent solves, batched independent solves, and block GMRES at identical final residual targets.
- Report rank-deficient or correlated RHS handling. Optionally compress a source RHS set with rank-revealing factorization, solve the basis RHS, reconstruct all requested solutions, and verify each reconstructed residual. This is a separate approximation with its own error budget.
- Evaluate acoustic reciprocity to exchange source/receiver roles only for reciprocal physics and correctly transformed source/measurement functionals; do not equate a matrix transpose identity with an automatic physical source swap.

### B5.2 Frequency reuse

Build a dependency/invalidation table covering topology/geometry, quadrature, cluster tree, near/far lists, directional cones, order/rank, k-dependent coefficients, boundary admittance, preconditioner factors, solver state, and field targets.

At fixed geometry, topology may be reusable while k-dependent admissibility, quadrature, ranks, and coefficients change. A frequency step can cross a schedule/cone/order threshold even when its relative size is small. Preserve the existing rebuild rules until a new rule is independently validated.

Compare:

1. Fresh preparation and zero guess.
2. Geometry/structure reuse with fresh numeric coefficients.
3. Previous-solution warm start.
4. Existing GCRO-DR recycling, including refresh of `A(k)U` and loss-of-benefit resets.
5. Independently validated derivative/Taylor/interpolated numeric updates, only within a measured trust region.

An operator update approximation must be certified against the operator at the new frequency, not against the same Taylor model. Include material/admittance and Burton–Miller frequency dependence; differentiating only `exp(ikr)` can omit terms.

Pipeline CPU preparation of independent future work with GPU solves using bounded buffers. Warm-start/recycled solve dependencies remain sequential; multiple in-flight frequencies require separate mutable scratch and may trade throughput against recycling benefit.

### B5.3 Derivative and objective reuse

Inspect existing analytic wavenumber/material derivative and adjoint APIs. Fuse forward/derivative geometry work only when derivatives are requested. Validate derivatives away from and across cache-selection changes: an approximate operator with discontinuous adaptive ranks/routes requires careful interpretation, not an unchecked finite-difference match at one point.

**Exit:** repeated workflow improvement with refresh costs and every invalidation tested; no stale factors/charts/solutions after changed geometry, frequency, material, BC, tolerance, or failure.

## 12. B6 — accurate field evaluation as part of the workflow

**Hypothesis:** many receivers/directivity angles can dominate after the solve, and a faster solve alone leaves total runtime unchanged.

1. Profile solve-to-field handoff and receiver count scaling. Retain solved traces on device; download only requested outputs when compatible with the public API.
2. Tile receivers and source quadrature data to reuse geometry/densities. Fuse pressure/gradient or several physical outputs only when requested and numerically equivalent.
3. Reuse the hierarchy/expansions for far receivers where the representation and source density permit it; implement a source-to-target plan rather than rebuilding the solve tree for every receiver batch.
4. Separate near-target evaluation from the far path. Extend prepared adaptive/Duffy/subtraction rules first; compare with high-order direct references as `d/h` decreases.
5. Treat QBX/target-specific expansions as a conditional prototype when near-surface cost or accuracy remains limiting. Budget expansion truncation, coefficient quadrature, center placement, geometry smoothness, and FMM acceleration error separately. Smooth-surface assumptions do not automatically hold at corners or narrow gaps. [QBX error analysis](https://arxiv.org/abs/1603.08366), [target-specific GIGAQBX optimization](https://arxiv.org/abs/1811.01110).
6. Preserve boundary-limit semantics. The current constant-Tri3 CUDA workspace rejects on-surface points; do not silently reinterpret those requests as a near-offset sample.

Tests: analytic sphere near/far patterns, near edges/vertices, gaps, pressure/gradient parity, empty point sets, changing points/BCs, adjoint measurement action where exposed, and high-frequency phase accuracy. Report field accuracy separately from the linear-system residual.

**Exit:** validated field throughput plus total application benefit. The seven-point path remains bounded by demonstrated accuracy, not merely by off-surface admission.

## 13. B7 — integration, automatic selection, and CPU improvements

### Selection policy

Retain existing explicit method choices and resource admission. First introduce a diagnostic/recommendation mode; change automatic defaults only after held-out validation.

Candidate cost-model inputs: N, basis/geometry order, `kD`, distribution of cluster `ka`, near-field fraction, predicted rank, RHS/frequency count, requested tolerance, memory budget, preconditioner, backend, and available setup reuse. Train/calibrate from the bounded B0/B2/B3 sweeps, with an explainable fallback when evidence is insufficient.

Do not conflate the 1280-DOF CPU Auto crossover with the 1000-DOF CUDA dense ceiling. Any resource-policy change is a separately justified change with memory evidence, checked overflow/quota tests, and explicit documentation.

### CPU work

Carry reusable algorithmic improvements to CPU paths: geometry/chart reuse, cache-sized pair/block batches, native multi-RHS GEMM, target-owned accumulation, persistent task partitions, and bounded scratch. Reuse `sonium-compute::fmm_cpu` and existing SIMD/parallel gates. Avoid nested BLAS/Rayon oversubscription; measure NUMA-local and cross-domain placement for large operators.

Parallelism across independent blocks should not create a scheduling task for every tiny interaction. Conversely, a serial root-level tree phase may deserve CPU execution only if transfer/synchronization cost is included; no hidden host staging inside a claimed resident CUDA solve.

### End-to-end integrations

Require at least:

- One analytic scattering problem, including a real far-field compressed path.
- One speaker-like or other nonspherical production geometry.
- One repeated multi-source or frequency workflow.
- One receiver-heavy workflow with near and far targets.

Verify admitted interior/transmission/higher-order/adjoint paths affected by shared code. Use fallback for unsupported specializations. Publish exact capability changes rather than implying the whole BEM package gained native CUDA support.

## 14. Conditional discretization and scheduler studies

These require a small prototype and an evidence-based go/no-go report; they are not prerequisites for shipping core execution improvements.

### C1 — higher-order or Galerkin at equal observable accuracy

Compare current constant collocation against existing admitted linear/quadratic and Galerkin paths on smooth curved geometry and nonsmooth cases. Measure geometry error, unknown count, quadrature cost, conditioning, compression ranks, memory, and total solve/field time. Higher order may reduce N but increase per-pair work and change preconditioning requirements. Do not compare only equal N.

Audit singular/hypersingular treatment and shared-DOF maps before enabling a new accelerated combination. Existing Galerkin functionality is the starting point, not evidence that every kernel/basis combination is supported.

### C2 — persistent hierarchical scheduler

Trigger only if batched level kernels plus graph replay leave launch/control gaps material. Prototype a task queue or persistent kernel for a restricted tree/order regime. Prove readiness, output ownership, and synchronization; never spin-wait across an oversubscribed grid. Count queue traffic, atomics, register pressure, occupancy, and watchdog/runtime constraints. Compare with the same arithmetic under graph replay.

### C3 — exploratory alternative acceleration

If B2/B3 still fail the high-frequency memory/time budget, produce a scoped comparison of directional H², kernel-independent/wideband FMM, or another justified representation. Pin the formulation and target error. Do not add several new accelerators concurrently without evidence selecting one; memory at construction can exceed the final compressed operator.

## 15. Verification and performance gates

### Gate A: independent correctness

Use existing fixtures before adding new ones. Relevant QA source files include:

- `crates/sonium-qa/bin/bem_tbem_quadrature_policy_reference.rs`
- `crates/sonium-qa/bin/bem_near_singular_quadrature_reference.rs`
- `crates/sonium-qa/bin/bem_hmatrix_operator_accuracy.rs`
- `crates/sonium-qa/bin/bem_fmm_operator_accuracy.rs`
- `crates/sonium-qa/bin/bem_mlfmm_audit.rs`
- `crates/sonium-qa/bin/bem_slfmm_checked_admission.rs`
- `crates/sonium-qa/bin/bem_mlfmm_checked_admission.rs`
- `crates/sonium-qa/bin/bem_sphere_formulation_matrix.rs`
- `crates/sonium-qa/bin/bem_sphere_field_pattern.rs`
- `crates/sonium-qa/bin/bem_compressed_field_parity.rs`
- `crates/sonium-qa/bin/bem_freq_sweep_recycling.rs`
- `crates/sonium-qa/bin/bem_adjoint_compressed_backends.rs`
- `crates/sonium-qa/bin/bem_forward_frequency_batch_compressed.rs`

Resolve each actual Cargo binary name/feature from the manifest; filenames are not necessarily binary names. Include failure injection, quota exhaustion, checked index arithmetic, malformed topology, invalid stream, graph lifetime, numeric refresh failures, and output publication behavior where touched. Run Compute Sanitizer on representative new kernels when available; document unavailable GPU/tool gates.

### Gate B: build and test

From the implementation worktree, begin with focused changed-module tests, then:

```bash
cargo check -p sonium-bem -p sonium-compute
cargo clippy -p sonium-bem -p sonium-compute --all-targets
cargo test -p sonium-bem --lib
cargo check -p sonium-bem --features cuda
cargo clippy -p sonium-bem --features cuda --all-targets
SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-bem --features cuda
SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-compute --features cuda
```

Verify all new and relevant existing CUDA tests actually enforce required-backend execution. Compilation or silent test skipping is not a native-CUDA pass. At integration, run repository-required workspace checks and affected application/solver suites. Report baseline failures separately rather than masking them.

### Gate C: controlled measurements

Existing benchmark entry points:

```bash
cargo bench -p sonium-bem --bench tbem_assembly_scaling
cargo bench -p sonium-bem --bench hmatrix_matvec
cargo bench -p sonium-bem --bench fmm_benchmark
cargo bench -p sonium-bem --bench fmm_ilu_solver
cargo bench -p sonium-bem --bench audio_fmm_sweep
cargo bench -p sonium-bem --bench bem_solver_benchmark
```

Inspect each harness before assuming it times a CUDA path; enabling `--features cuda` alone does not change CPU-only benchmark arms. Add focused CUDA2-BEM cases where necessary, with explicit native-backend and convergence assertions.

Record commit/diff hashes, fixture and parameter hashes, library/toolchain versions, hardware, thread/NUMA settings, precision/fast-math modes, warmup, setup scope, and raw samples. Keep JIT/loading separate from warm resident timings. Reset RHS/initial guesses/state identically for every sample. Profiling runs are diagnostic, not primary timing results.

Use at least 10 samples and three interleaved baseline/candidate rounds for promotion; increase only when uncertainty remains. GPU work shares the generic CUDA2 lock, for example after a dedicated native harness exists:

```bash
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-bem --features cuda
```

Target at least 10% median improvement with uncertainty excluding no improvement in the declared regime, and no greater than 5% supported regression within that dispatch domain. These are selection thresholds, not promised gains. Narrow dispatch when benefits are shape/regime-specific. Include setup break-even and peak-memory changes. Major algorithm improvements should additionally show a useful scaling or capacity benefit at the same physical accuracy.

### Gate D: final evidence and promotion

Each row should include:

```text
task, commit, geometry_hash, formulation, basis, geometry_order,
backend, dtype, N, kD, kh_summary, target_distance_summary,
method, near_entries, far_translations, rank_summary, dense_fallback,
quadrature_policy, compression_budget, solver_tolerance,
nrhs, frequency_count, setup_ms, refresh_ms, apply_ms, solve_ms,
certification_ms, field_ms, total_ms, iterations,
operator_error, represented_residual, independent_residual_scope,
field_error, peak_host_bytes, peak_device_bytes,
launches, syncs, transfer_bytes, baseline_id, speedup, uncertainty, decision
```

Missing metrics are `null` with a reason, never zero. Store artifacts under `perf/cuda2-bem/` with per-task names. Preserve historical reports. Promote only after physical/numerical, runtime-contract, and performance gates pass. Keep experimental algorithms explicitly opt-in until they pass their broader regime tests.

## 16. Completion checklist and first dispatch

- [ ] B0 current-algorithm/capability audit and numerically valid baseline.
- [ ] B1 prepared/fused quadrature candidate or documented negative result.
- [ ] B2 native H-matrix block/fusion evidence and compression-quality study.
- [ ] B3 batched MLFMM execution, synchronization contract, and low/high-frequency diagnosis.
- [ ] B4 matched preconditioner/formulation comparisons.
- [ ] B5 repeated-source/frequency reuse with tested invalidation.
- [ ] B6 accurate receiver-heavy workflow evidence.
- [ ] B7 public integration, held-out selection validation, and relevant CPU results.
- [ ] Explicit go/no-go reports for wideband FMM, H²/directional compression, QBX, higher-order study, and persistent scheduling.
- [ ] Final `perf/cuda2-bem/report.md` plus machine-readable results, reproducible commands, and raw artifacts.
- [ ] Scoped commits/PR description explaining changed behavior, verified accuracy, speed/memory regimes, and unresolved limitations; unrelated work preserved.

Start three parallel briefs: **B0 baseline/capability audit**, **B1 quadrature characterization**, and **B4 preconditioner audit**. The coordinator establishes the checked enqueue/publication contract with generic CUDA2. The first implementation milestone is a matched-accuracy fused MLFMM translation action and native block H-matrix action, measured independently before being combined with GMRES changes.

## 17. Reading and research references

Read the sources relevant to the prototype rather than importing their performance claims. Version-specific vendor support must be checked on the execution machine.

- [Bempp boundary operators and function-space contracts](https://bempp.com/handbook/api/boundary_operators.html): comparison of formulations and compatible operator composition.
- [FMM3D documented interfaces](https://fmm3d.readthedocs.io/en/latest/julia.html): matched charge/dipole and multi-density reference actions; separate panel quadrature remains necessary.
- [Directional H²-matrix compression](https://arxiv.org/abs/1510.07087): structured directional representation for high-frequency problems, distinct from simply dropping angular directions.
- [Hybrid compression for high-frequency problems](https://arxiv.org/abs/1809.04384): combining analytic directional structure with algebraic compression; candidate reading for B2.
- [Memory-efficient directional compression](https://arxiv.org/abs/2310.00111): recompression workspace as well as final storage matters.
- [QBX error estimation](https://arxiv.org/abs/1603.08366): separate truncation and coefficient-quadrature errors near boundaries.
- [Target-specific GIGAQBX optimization](https://arxiv.org/abs/1811.01110): near-field expansion optimization; assess assumptions before adapting to Sonium panels.
- [cuSOLVERDx](https://docs.nvidia.com/cuda/cusolverdx/get_started/introduction.html): local factor/solve fusion for BEM preconditioners; not a replacement for the boundary-integral algorithm.
- [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/): dense/local solve and mixed-precision refinement comparators.

The code references Cheng et al.'s wideband Helmholtz FMM. B3 must read and compare an actual stable low/high-frequency formulation before implementing it; current source comments and its per-pair order cap do not constitute that algorithm or its error proof.
