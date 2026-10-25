# CUDA2: fused matrix operations and solver execution

Status: execution plan; no implementation or new performance measurements made.
Prepared: 2026-10-25. Intended executor: Sol, coordinating parallel implementation agents.

## 1. Objective and success criteria

Reduce time to a numerically verified solution for Sonium dense and sparse workloads by reducing memory traffic, CPU launch/control overhead, and repeated setup. Carry useful changes through the public solver/session APIs and at least one application workload. Include CPU execution improvements where the same fusion and data-reuse principles apply.

Treat these as separate, measurable mechanisms:

1. **Data fusion:** eliminate intermediate vector/matrix writes and rereads.
2. **Graph replay:** amortize host dispatch for a stable sequence of kernels.
3. **Device control:** retain reduction scalars, convergence decisions, and small solver state on the GPU.
4. **Reuse and batching:** reuse matrices, factors, sparsity metadata, and prepared execution across right-hand sides and solves.
5. **Algorithmic changes:** block Krylov, mixed precision, or pipelined recurrences, evaluated separately from implementation-only changes.

A single large kernel is an experimental option, not the acceptance criterion. Graph replay does not remove intermediate global-memory traffic. Persistent execution does not guarantee on-chip data residency or remove mathematical dependency barriers.

Completion means:

- Core workstreams P0–P6 below each have an implemented and evaluated candidate or a documented negative result with evidence. P7 integrates the accepted candidates.
- Every accepted path meets its numerical contract and improves a declared workload regime against a matched baseline.
- Unsupported or slower regimes retain a checked fallback; no silent precision reduction or CPU fallback reported as native CUDA.
- Reports distinguish cold setup, warm resident solves, numeric refresh, and application wall time.
- Conditional experiments X1–X4 have an explicit go/no-go decision. They are not prerequisites for delivering the core work.

Do not promise a speedup before profiling. Prefer a narrow, demonstrated optimization over a general runtime whose overhead exceeds the work it schedules.

## 2. Repository context and starting evidence

This plan lives in the outer `all_of_sonium` repository. Unless explicitly stated, paths below are relative to the **nested `sonium/` repository**, and commands run from its root or an isolated worktree of that repository.

Observed at planning time:

- `sonium/` HEAD: `eb672174f9812e6dba24d040e50a41312c30e277`, branch `main`, with unrelated local modifications.
- `cuda/` is an existing worktree at `b027286` on branch `cuda`; `simperf/` is another existing worktree. Do not repurpose or reset them.
- TokenSave became available during planning; its reported last sync was 2026-10-25 14:18:45 UTC. Index freshness and actual source must be rechecked at execution time.
- `perf/compute-solvers-benchmarks-2026-10-24.md` records an RTX PRO 6000 Blackwell and Threadripper PRO 3995WX run, but also six iterative validation mismatches, nonexclusive machine use, and differing solver setup/preconditioner scopes. Use it to locate workloads, not as a certified baseline.

### Existing facilities to extend

| Area | Source entry points | Observed behavior / implication |
|---|---|---|
| PCG | `crates/sonium-compute/src/pcg.rs`, especially `pcg_backend_preconditioned` | Resident vectors; normal iterations return `pᴴq`, `rᴴr`, and `rᴴz` to host; separate updates and `scale` + `axpy` direction update. |
| GMRES/FGMRES | `crates/sonium-compute/src/gmres.rs` | CGS2 already uses fused basis projections/updates; both coefficient passes still copy to host; norm and Hessenberg/Givens control remain host-facing. |
| Device reductions | `crates/sonium-compute/src/backend/mod.rs`, `src/cuda/cublas_blas1.rs`, `src/cuda/kernels/multi_dot_kernels.cu` | Device-output and strided-basis interfaces exist. Generic defaults may stage through host; the method name alone does not establish residency. |
| Graph replay | `crates/sonium-compute/src/cuda/cublas.rs` | `try_capture_graph_checked` and `CudaGraphReplay` exist. Capture forbids allocation, synchronization, and host-returning reductions. |
| Sparse residency | `crates/sonium-compute/src/operator.rs`, `src/cuda/csr_preprocess.rs`, `src/cuda/csr_jacobi.rs` | Persistent CSR and residual adapters already exist. Do not recreate descriptor preparation or residual APIs. |
| Small resident iteration | `crates/sonium-compute/src/cuda/small_jacobi.rs` | Existing single-block Jacobi supports up to 256 rows and 32 sweeps, with explicit unsupported-path behavior. This is a useful local execution precedent. |
| Dense retained solves | `crates/sonium-compute/src/cuda/dense_lu.rs` | Complex-double LU factors and workspace can be retained and numerically refreshed from device data. Preserve factor invalidation/error semantics. |
| Prepared public solves | `crates/sonium-solvers/src/solve/cuda_session/`, especially `prepared.rs` and `preconditioner.rs` | A session/update lifecycle already exists. Integrate through it instead of introducing another public session abstraction. |
| Preconditioners | `crates/sonium-solvers/crates/sonium-solvers-preconditioners/src/` | Existing `cuda_schwarz.rs`, `cuda_ilu.rs`, `block_jacobi.rs`, `chebyshev.rs`, and `amg/` are integration candidates. |
| CPU sparse execution | `crates/sonium-solvers/crates/sonium-solvers-sparse/src/{spmv_plan,csr,bsr,numa,partition}.rs` | Prepared traversal and NUMA infrastructure exist. Measure current dispatch before proposing replacements. |
| CPU dense/vector execution | `crates/sonium-compute/src/cpu/` and `src/sme2/` | AVX2/FMA, NEON/SME2, packing, and threading paths already exist. Do not assume a scalar baseline. |

Line numbers and capabilities can change. Confirm entry points with TokenSave search/read before editing. If the index is stale, disclose that and inspect current source; refresh only within the authorized implementation task.

## 3. Parallel execution protocol

### Roles and worktrees

Use one coordinator/integrator and up to three implementation agents at a time on a four-slot runtime. More workers are optional only if slots and resources permit. Parallelize research, code, and CPU-only validation; **serialize GPU timings and profiling across all worktrees**.

The coordinator must first:

1. Read applicable `AGENTS.md` files. Every Rust-writing agent must invoke `ms-rust` and consult its required guidelines before editing `.rs` files.
2. Inspect dirty state and `git worktree list`. Preserve all existing work. Compare relevant commits on `main` and `cuda` read-only to identify already-implemented optimizations; record the chosen base and rationale.
3. Create a fresh integration branch/worktree from the selected committed base. Default to current committed `main` unless the comparison establishes a necessary newer dependency. Do not silently copy unrelated dirty files into the baseline.
4. Record existing tracking issues if available; create a local task ledger for this plan. Follow any repository-specific issue requirements that apply. Do not block local baseline work on an unavailable remote tracker.
5. Create separate task branches/worktrees from the integration branch for each worker. Keep build outputs separate when concurrent builds would otherwise contend.
6. Establish one shared advisory GPU lock, e.g. `/tmp/sonium-cuda2-gpu.lock`, plus a coordinator queue. A lock only coordinates cooperating jobs: inspect GPU processes/utilization before timing and postpone if unrelated workloads are active; never terminate them.

### File ownership

| Owner | Exclusive edit area | Shared changes routed through coordinator |
|---|---|---|
| P0 evidence agent | New `perf/cuda2/` artifacts, new benchmark/report helper files | Existing benchmark manifests, historical reports |
| P1 coordinator/platform agent | Shared backend contracts, graph plumbing, loader wiring, capabilities | `backend/mod.rs`, `cuda/cublas.rs`, `cuda/mod.rs`, crate `lib.rs`, Cargo manifests/lockfile |
| P2 PCG agent | `pcg.rs`; new task-specific PCG CUDA module/kernel/test files | Common scalar/reduction APIs from P1 |
| P3 GMRES agent | `gmres.rs`; new task-specific Arnoldi/control module/kernel/test files | Common scalar/reduction APIs from P1 |
| P4 local-dense agent | New task-specific local solve module/kernel/tests; agreed `block_jacobi.rs` or `cuda_schwarz.rs` integration | Vendor build wiring, generic preconditioner traits, `dense_lu.rs` changes |
| P5 sparse/reuse agent | New task-specific sparse fusion module/kernel/tests; agreed prepared CSR implementation files | `operator.rs`, backend traits, shared loaders |
| P6 CPU agent | New fused CPU helpers and tests; agreed CPU implementation files | CPU dispatch registration, shared solver changes |
| P7 integrator | Public session dispatch, application adapters, final reporting | Changes to another active worker's files require a handoff |

New module names in this plan are proposals, not claims that the files already exist. During the interface freeze, assign exact paths in `perf/cuda2/tasks.md`. Prefer separate kernel files over every worker editing `local_kernels.cu`. The coordinator alone applies module registrations and shared loader changes.

### Waves and dependencies

```text
Wave 0: P0 baseline/corpus || P1 contracts/capture audit || P4 vendor feasibility
                    ↓ baseline and interface freeze
Wave 1: P2 PCG            || P3 GMRES                 || P4 local dense
                    ↓ integrate, validate, schedule GPU measurements
Wave 2: P5 sparse/reuse   || P6 CPU fusion            || P7 session preparation
                    ↓ accepted primitives and matched measurements
Wave 3: P7 application integration and full regression
                    ↓ evidence-based selection
Optional: X1 persistent execution / X2 pipelined Krylov /
          X3 matrix-free fusion / X4 sparse-direct scheduling
```

P5 and P6 may perform read-only design during Wave 1, but must not alter shared interfaces before P1 freezes them. P7 can investigate applications early; final wiring depends on accepted worker commits. Independent preparation does not authorize concurrent GPU benchmarks.

Each worker's handoff must contain: commit/base IDs, files owned, exact commands, test results including skips, raw artifact locations, supported types/shapes, allocation and synchronization changes, numerical limitations, measured wins/losses, and a merge recommendation. A negative result is a valid handoff. Never label an unrun GPU gate passed.

## 4. P0 — reproducible baseline, corpus, and measurement

**Deliverables:** `perf/cuda2/baseline.md`, `baseline.json`, `tasks.md`, and a reproducible benchmark driver with commands recorded in the report. Reuse existing fixtures and benchmark machinery where practical; keep historical reports unchanged.

### P0.1 Establish a trustworthy comparison

- Reproduce the relevant validation mismatches from the October 24 report. Classify each as harness error, pre-existing implementation error, or comparison mismatch. Fix necessary benchmark correctness checks in a distinct commit; exclude unresolved invalid rows from speedup claims.
- Require explicit convergence/status checks in solver benchmarks; legacy GMRES timing success is insufficient.
- Record repository commit and dirty diff hash, fixture hashes/seeds, GPU model/SM architecture, driver/runtime/toolkit, vendor library versions, compiler flags, CPU model, thread counts/affinity, NUMA placement, and relevant environment settings.
- Confirm available `nvcc`, Nsight Systems, Nsight Compute, Compute Sanitizer, cuSOLVER, cuSOLVERDx/cuBLASDx, and cuDSS versions. Missing optional tools become explicit limitations, not silent passes or blockers for unrelated tasks.
- Use the same fixed matrix, RHS, starting guess, preconditioner, stopping rule, and arithmetic mode for implementation comparisons. Report algorithmic or precision changes in separately labeled rows.

### P0.2 Minimum workload matrix

Start with a smoke subset, then expand accepted candidates to the full relevant slice. Fixed seeds and deterministic fixture construction are mandatory; do not generate enormous dense matrices accidentally.

| Family | Initial sizes / variants | Required characteristics |
|---|---|---|
| PCG | Approximately 1k, 10k, 100k, 500k rows; f32/f64 | SPD Poisson/elasticity-like matrices, varying nonzeros per row; Jacobi first, existing AMG separately; zero/nonzero initial guess |
| GMRES/FGMRES | Approximately 1k, 10k, 50k rows; restart 20/50/100 | Real nonsymmetric and complex Helmholtz/BEM-derived cases; f64/c64 first, f32/c32 coverage; fixed and variable preconditioners |
| Dense local solves | Order 8/16/32/64/128, batches 1/32/1024; RHS 1/4/16 | SPD Cholesky and general pivoted LU kept separate; irregular tail batches; f32/f64, complex where supported |
| Dense matrix application | Dimensions 256/1024/4096; RHS 1/4/16/32 | GEMV loop versus GEMM with equal precision; include packing and transfer scope |
| Sparse application | Regular and irregular row lengths; RHS 1/4/16/32 | Scalar CSR, genuine block structure, skewed rows, empty rows where valid; equal operator semantics |
| Repeated solves | Repeats 1/10/100 | RHS-only changes, values-only changes with fixed sparsity, then a structural change requiring invalidation |
| CPU | Cache-resident and beyond-LLC cases; 1/4/16 threads initially | Avoid nested BLAS/Rayon oversubscription; compare one NUMA domain and cross-domain execution where available |

Adapt sizes to device capacity and actual convergence; record any deviation. Include at least one real application-derived operator in each promoted solver family. Synthetic Poisson alone does not justify a general dispatch rule.

### P0.3 Metrics and timing scopes

Report separately:

- Cold preparation/upload, graph construction, first solve, warm resident solve, numeric refresh, final download, and application wall time.
- Actual iterations, SpMV/SpMM/preconditioner applications, recursively estimated residual, independently recomputed residual, normwise backward error, and termination reason.
- Kernel launch count, CPU API time, host/device transfer count and bytes, synchronization count, scratch/peak device memory, and allocation count after preparation.
- For representative cases: HBM/DRAM traffic and bandwidth, register count/spills, shared memory, occupancy, and GPU idle gaps. Profiler-instrumented runs are diagnostic, not primary timings.

Use warmups that cover JIT/module loading and library preparation. Reset mutable solver state identically for every timed solve; a previously converged solution must not accidentally become the next starting guess. Run at least 10 independent timing samples and three interleaved baseline/candidate rounds for promotion. Record medians and uncertainty; increase sampling only if results remain ambiguous.

Use matched CPU wall timing for end-to-end claims and stream events for resident GPU segments. Keep synchronization placement identical between baseline and candidate. Reinitialize state outside or inside timing consistently and disclose the choice.

**Performance gate:** target at least 10% median improvement in the declared regime with uncertainty excluding no improvement, and no greater than 5% statistically supported regression in the intended dispatch domain. These are engineering selection thresholds, not predicted speedups. If only a narrower shape regime wins, specialize the dispatch and validate the boundary. Include setup amortization: for setup penalty ΔS and warm saving Δt, report the measured break-even repeat count, approximately `ceil(ΔS / Δt)` when both are positive.

## 5. P1 — shared execution and numerical contracts

**Goal:** make P2/P3/P4/P5 implementable independently without duplicating device scalars, graph rules, or error semantics.

**Deliverables:** `perf/cuda2/contracts.md`, minimal shared implementation, capability updates, and focused contract tests. Freeze signatures and memory layouts before Wave 1; use a CUDA-private implementation initially when no portable public API is needed.

### P1.1 Define prepared execution state

Reuse the existing session/workspace ownership model. Specify:

- Device scalar buffers and reduction scratch, including complex inner products and real norms.
- A device control record with running/converged/breakdown/nonfinite/max-iterations status, completed iteration count, and first failure location. Status must be monotonic: later kernels cannot overwrite the first failure or convergence result.
- Stable buffer addresses for replay, dimensions/types/layouts, stream identity, matrix structure generation, values generation, preconditioner generation, and graph compatibility.
- All allocations charged through the applicable pool/quota contract. Count persistent graph scratch and vendor workspaces in memory evidence; preserve existing public allocation semantics.
- Validation boundaries: validate external inputs and structure at preparation/update; do not skip necessary checks on changing data just to make capture succeed.
- Safe graph/resource lifetimes. A replay handle must not outlive, alias incorrectly with, or execute concurrently against mutable buffers it depends on.

Use logical scalar operations such as device dot/norm output, device alpha/beta update, and a device convergence check; finalize names after inspecting existing APIs. A host-staged generic fallback must never enter a supposedly resident captured path.

### P1.2 Capture eligibility and stopping behavior

Audit the complete call chain, including custom-kernel preflight, failure handling, vendor pointer modes, descriptor preparation, and hidden validation readbacks. Warm/load/allocate outside capture. Reuse `try_capture_graph_checked`; preserve its failed-capture recovery behavior.

Start with one complete iteration per replay and one small status readback per iteration. This removes intra-iteration host dependencies while preserving prompt stopping. Then test guarded chunks of 4/8 iterations only if useful:

- Every later scalar/update kernel checks device status before divisions or state mutation.
- A vendor SpMV may still execute after convergence in a fixed graph, but its scratch output must not corrupt frozen solver state; count this extra work.
- No operation may consume an invalid denominator after convergence/breakdown.
- Report the true completed iteration count; cap chunks at `max_iterations`.
- Host callbacks/cancellation keep documented semantics. Use a fallback or observation boundary when per-iteration host callbacks are required.

Conditional graph/device-launch facilities are optional and version-gated; do not assume they exist on every supported CUDA installation.

### P1.3 Numerical invariants

- PCG applies only to admitted SPD/HPD operators with an appropriate fixed positive-definite preconditioner. Preserve existing breakdown guards; do not use absolute value to hide invalid curvature or a spurious complex component.
- GMRES complex dot products and Givens rotations preserve conjugation conventions. Keep CGS2 unless a separately validated algorithm change is explicitly being tested.
- Norm implementations must have an explicit scale/overflow policy. Existing `sqrt(dot(r,r))` behavior is not permission to weaken new public norm contracts. Test extreme scales and use stable accumulation/rescaling where needed.
- Convergence promotion requires an independently recomputed true residual. Use `||b-Ax||₂ / ||b||₂` for nonzero RHS and an explicitly defined absolute rule for zero RHS. Also record `||b-Ax||∞ / (||A||∞ ||x||∞ + ||b||∞)` with a defined zero-denominator rule.
- An independent verifier should avoid the exact fused code under test; use a CPU/reference or separate trusted operator path on tractable fixtures. For large cases, document the independent residual method.

## 6. P2 — fused PCG with device-side scalar control

**Hypothesis:** small/medium systems pay avoidable scalar synchronization costs, and larger systems waste bandwidth on separate vector passes.

**Owned implementation:** PCG solver module plus separate PCG CUDA kernels/wrappers/tests. P1 owns shared wiring.

Implement and measure these variants in order:

1. **P2-A vector fusion:** fuse `x += αp`, `r -= αq`, Jacobi `z = D⁻¹r`, and partial `rᴴz`/`rᴴr` accumulation. Fuse `p = z + βp`. Keep baseline recurrence and a transparent unfused comparison.
2. **P2-B device scalars:** keep `pᴴq`, `rho`, `alpha`, `beta`, norm/status on the device. Use a separate reduction/finalization phase when a grid-wide result is required.
3. **P2-C graph replay:** replay stable iteration phases under P1's stopping rules; compare per-iteration replay and guarded chunks.
4. **P2-D optional SpMV+dot:** compare cuSPARSE SpMV followed by a reduction against custom CSR SpMV producing partial `pᴴq`. Adopt only if the whole solve wins; loss of cuSPARSE efficiency can exceed saved vector traffic.

Expected dataflow for Jacobi PCG:

```text
q = A p; partial pᴴq
    -> global reduction and device alpha/breakdown check
    -> fused x/r/z update and partial rᴴz, rᴴr
    -> global reduction and device beta/convergence check
    -> fused direction update
```

Global reductions are dependency barriers. No ad-hoc inter-block spin barrier. AMG/ILU remain explicit subgraphs; do not pretend they can be fused as a diagonal operation.

Tests must cover zero RHS, converged and nearly converged warm starts, one-iteration convergence, maximum iterations, scaled matrices, nonfinite input, nonpositive curvature, HPD complex cases, tail lengths, quota failures, graph reuse with a new RHS, and operator/preconditioner refresh. Use the existing `pcg_backend` and CUDA test coverage as the starting point.

**Exit gate:** correct f32/f64 paths and c32/c64 support or explicit checked fallback; no intra-iteration host scalar reads in the resident variant; allocation-free warm iteration; whole-solve evidence against an equally prepared baseline. Do not require identical iteration counts if rounding changes them, but report the difference and enforce the same true-residual target.

## 7. P3 — GMRES/FGMRES device control and restart workspace

**Hypothesis:** coefficient readbacks and small host Hessenberg work serialize an otherwise resident Arnoldi process.

Implement in stages:

1. Preallocate the restart-window basis, flexible `Z` basis, coefficient buffers, Hessenberg matrix, Givens data, and reduction scratch within quota. Use existing strided-basis operations where they fit. Preserve the current public configuration semantics; do not reinterpret `max_iterations` as restart size.
2. Keep both CGS2 coefficient passes on device. Accumulate the Hessenberg column there; preserve coefficients before any in-place negation needed by an update kernel.
3. Move normalization, previous/new Givens rotations, residual estimate, and breakdown/convergence state to device kernels.
4. Move the small triangular solve and final basis combination to device where profitable. Retain each flexible preconditioned vector required by FGMRES.
5. Capture eligible Arnoldi segments. Because active basis size grows with `j`, compare per-index prepared graphs versus fixed-capacity masked kernels. Report graph setup and memory cost; do not assume one unchanged graph handles every Arnoldi step efficiently.
6. Evaluate graph reuse across restarts and subsequent RHS. Numeric refresh and changes in restart capacity must invalidate the right state.

Do not add block GMRES or change orthogonalization in the same initial comparison. Benchmark those separately through P5 if justified.

Tests: happy breakdown, near-dependent basis, zero RHS, real nonsymmetric and complex indefinite cases, restarts, varying preconditioner action, cancellation/observer behavior, exhausted memory quota, nonfinite arithmetic, and failed refresh recovery. Verify orthogonality and true residual on small diagnostic fixtures, plus convergence on application matrices.

**Exit gate:** no projection/Hessenberg readback in the optimized inner step except an intentional status observation; CGS2 and FGMRES semantics preserved; allocation-free prepared restart window; gains shown for at least one real and one complex eligible workload or scope narrowed explicitly.

## 8. P4 — dense batching and fused local solves with NVIDIA comparison

**Hypothesis:** local solves can retain gathered/assembled data on chip, while multi-RHS application can amortize matrix reads.

### P4.1 Vendor feasibility and reference baselines

Distinguish the products:

- **cuSOLVER:** host-callable dense factorization/solve and iterative-refinement reference.
- **cuSOLVERDx + cuBLASDx:** device-callable building blocks for custom fused kernels.
- **cuDSS:** sparse-direct comparison for X4, not a Krylov solver replacement.

Pin tested versions, architectures, operation/type/layout support, build requirements, and licensing/distribution implications of any proposed integration. Test optional vendor code in an isolated benchmark first. Do not make a new SDK mandatory for the ordinary CPU build or for existing dynamic CUDA loading. Missing Dx availability must not block P2/P3/P5/P6.

### P4.2 Candidate experiments

1. For fixed `A`, compare repeated GEMV against GEMM for multiple RHS with all packing/transposition costs declared. Use existing batched/blocked APIs where possible.
2. Prototype `gather/local assembly -> factor -> solve -> scatter` using cuSOLVERDx. Start with one independent block per thread block and SPD Cholesky; evaluate pivoted general LU separately. Do not use an explicit inverse merely to make fusion easier.
3. For repeated preconditioner applications, **factor once and reuse**. Compare fused gather/triangular-solve/scatter against unfused use of the same factors. Count factorization separately when matrix values change.
4. Integrate the best candidate into one existing block-Jacobi or Schwarz path. Respect scatter overlap: overlapping Schwarz may need atomics or a separate reduction; do not introduce races or silently change additive/multiplicative semantics.
5. Compare cuSOLVER mixed-precision refinement with the existing retained dense solve for selected well/ill-conditioned fixtures. Keep precision experiments separate, certify backward error, and preserve a full-precision fallback when refinement stagnates.

Large dense factorizations should retain effective vendor GEMM/TRSM paths. A tiled or look-ahead custom factorization is conditional on profiling evidence, not a mandatory rewrite.

Tests: singular and nearly singular blocks, SPD admission failures, pivoting, irregular batch tails, multiple RHS, real/complex layouts, conjugate/transpose modes actually exposed, repeated factor reuse, and refresh invalidation. Measure registers, shared memory, occupancy, and spills as block size grows.

**Exit gate:** matched local-operation and outer-solver timings. A faster local apply that increases outer iterations is not sufficient. Deliver a useful negative report if Dx loses after integration costs.

## 9. P5 — sparse fusion, multi-RHS reuse, and prepared structure

**Hypothesis:** sparse traffic benefits from shared traversal and reusable structure, while naive custom SpMV can lose on irregular matrices.

Implement independent candidates behind explicit eligibility:

1. Audit existing residual/Jacobi fusion and persistent descriptors. Add only missing combinations, such as producing a residual and partial norm in one traversal, with clearly specified output materialization.
2. Compare repeated SpMV with `spmm_prebaked_colmajor` for the same matrix and several RHS. Include RHS packing costs and the actual downstream solve/application.
3. Evaluate existing BSR/block paths on genuinely block-structured operators. Count padded zeros, index bytes, conversion time, and changed memory footprint; avoid converting arbitrary CSR because a synthetic block fixture wins.
4. Reuse row partitioning/inspector metadata and vendor analysis across fixed-pattern value updates. Explicitly test when updated values require vendor re-preprocessing; never assume a descriptor or preprocessing buffer remains valid after every mutation.
5. Reuse P2's optional SpMV+dot result instead of creating a competing implementation. Ownership of that kernel stays with P2 until handoff.

Use scalar CSR, skewed row lengths, structured blocks, and matrices larger than cache. Check i32/i64 index support and overflow before narrowing. Validate external structure once at the appropriate boundary, but keep invalidation checks on structure changes.

**Exit gate:** show saved traffic or launch/control cost and corresponding whole-operation benefit; amortization includes preparation. Publish exact format/shape eligibility and preserve a cuSPARSE fallback outside the winning regime.

## 10. P6 — CPU fusion, cache reuse, and NUMA execution

**Hypothesis:** the PCG/vector and local-solve fusions also reduce CPU DRAM traffic, repeated thread scheduling, and cache misses.

1. Implement CPU counterparts to the accepted fused vector phases. Reuse scalar/AVX2/NEON dispatch conventions; start with correct portable loops, then vectorize the measured bottleneck.
2. Accumulate multiple reductions in one pass with thread-local partials and a controlled final combine. Honor any reproducible-reduction mode; do not claim bitwise identity under changed fast-mode reduction order.
3. Reuse thread partitions and workspaces across iterations. Avoid constructing a fresh parallel task tree for each tiny BLAS-1 operation when a prepared phase can own the work.
4. Measure cache-resident versus DRAM-resident vectors, one versus several threads, and NUMA-local versus cross-node placement. Include first-touch in the appropriate setup scope. Avoid false sharing and nested OpenBLAS/Rayon pools.
5. Evaluate multi-RHS packing/reuse using current dense microkernels. Do not replace established GEMM kernels without a demonstrated end-to-end reason.

Keep changes in CPU helper files until P2/P3 are handed off; the coordinator wires shared solver dispatch. Existing CPU code is already SIMD-capable, so compare against that implementation and vendor BLAS at matched thread counts.

**Exit gate:** CPU-only builds pass; scalar and available SIMD outputs meet the same numerical contract; relevant CPU solves improve. Cross-architecture validation that cannot run on the current host must be reported as pending before broad default enablement.

## 11. P7 — public sessions, repeated solves, and application integration

**Owner:** coordinator/integrator after primitive handoffs.

Use the existing CUDA solve session as the integration boundary. Maintain a concrete invalidation table:

| Change | Reuse permitted | Required action |
|---|---|---|
| New RHS, same shape/operator | Factors, structure, eligible graphs/workspaces | Reset solution/control/reduction state; copy or bind RHS safely |
| New initial guess | Structure, factors, eligible graphs | Recompute true initial residual and admission state |
| New values, same sparsity | Structure only where vendor contract permits | Refresh numeric/preconditioner state; update generation; revalidate/rebuild graph if its dependencies changed |
| New sparsity, dimensions, layout, or type | Only explicitly compatible allocations | Rebuild analysis/descriptors and affected graphs |
| New tolerance/max iterations | Compatible storage | Update device controls safely; rebuild baked graph parameters when necessary |
| New preconditioner action | Compatible operator storage | Reevaluate solver eligibility; use flexible GMRES when required; invalidate dependent captures |
| CUDA failure or invalid numeric refresh | No stale successful status | Preserve existing recovery/invalidation contract before reuse |

Choose at least two end-to-end integrations:

1. An SPD FEM/elasticity or Poisson solve using PCG with the same preconditioner before/after.
2. A complex room/BEM/Helmholtz solve using GMRES/FGMRES with the same admitted preconditioner before/after.

Also evaluate one repeated-solve workflow: time integration, Newton steps, or a frequency sweep. Reuse structure and numeric state only when mathematically valid. Warm starts and Krylov recycling are separate algorithmic variants; do not hide their effect inside a fusion claim.

Pipeline independent CPU preparation with GPU solves only when data dependencies permit it. For example, prepare fixed-pattern values for an independent next frequency while the current solve runs. Dependent Newton iterations cannot assemble their next state before the required current solution exists. Measure transfer contention and the cost of double buffering.

Finalize dispatch using measured size/type/preconditioner/capability criteria. Default to the existing path when eligibility cannot be established. Keep memory quotas, public result/status contracts, and observer semantics intact.

## 12. Conditional research experiments

These run only after the core phases identify a remaining bottleneck. Each requires a small prototype and a go/no-go report before production expansion.

### X1 — persistent solver execution

Trigger: fused+graphed execution still spends a material fraction of time in launch gaps or host status exchange, or many small independent solves are available.

- First target one complete small solve per block; batch independent systems to occupy the GPU. Bucket shapes/work estimates when appropriate and account for divergence between converging systems.
- For a multi-block solve, require supported cooperative launch/grid synchronization with a proven residency bound, or a separately justified scheduler. Never spin-wait across an oversubscribed grid.
- Compare against graph replay of the same arithmetic. Include register pressure, shared-memory occupancy, spills, watchdog/runtime limits, cancellation, and total memory traffic.
- Continue only if whole-solve benefit remains after resource costs. Do not build a general megakernel compiler as part of CUDA2.

### X2 — pipelined or communication-avoiding Krylov

Trigger: profiling establishes global-reduction/communication latency as a dominant cost, especially on multi-GPU/distributed workloads.

- Treat altered recurrences as new algorithm variants, with their own vector-storage budget and stability analysis.
- Compare standard CG, fused standard CG, and the pipelined variant at equal true-residual targets; report residual gaps and attainable accuracy.
- Add residual replacement/reliable updates only with explicit semantics and tests. Extra vector passes can make pipelining slower on one GPU.
- If no distributed environment exists, document the limitation; do not claim distributed scaling from single-GPU results.

### X3 — matrix-free operator fusion

Trigger: assembled operator traffic dominates and an existing matrix-free FEM/BEM path can supply an equivalent operator.

- Prototype element gather -> local action -> scatter/reduction, optionally with residual accumulation after contributions are complete.
- Preserve boundary conditions, accumulation ordering contract, and race freedom. A residual norm cannot be finalized from incomplete element contributions.
- Compare arithmetic cost, geometry traffic, scatter contention, setup, and preconditioner compatibility. Include a real application case.

### X4 — sparse-direct/front scheduling

Trigger: sparse-direct application profiling shows many tiny fronts or repeated analysis/factorization overhead.

- Compare with cuDSS using the same matrix class, pivoting policy, RHS count, precision, and timing scope.
- Reuse symbolic analysis for allowed fixed-pattern updates; batch compatible small fronts/local solves and retain vendor dense kernels for large fronts.
- Evaluate CPU/GPU placement for low-parallelism work rather than forcing every front into one GPU kernel.
- Preserve pivoting, fill, ordering, and factor validity semantics. Evaluate mixed precision separately.

## 13. Correctness, tooling, and acceptance gates

### Gate A — contract and numerical correctness

Before performance claims, cover:

- Shape/type/layout admission; zero sizes where supported; tail dimensions; checked index arithmetic; foreign-stream rejection; unsupported architecture/type fallback.
- NaN/Inf, zero RHS, singular/indefinite inputs where relevant, near-breakdown, extreme scaling, max iterations, early convergence, and warm starts.
- Independent true residual/backward error; complex conjugation; GMRES orthogonality diagnostics; factorization/solve reference comparisons.
- Allocation quotas, graph resource lifetime, capture failure cleanup, refresh invalidation, stale status prevention, and existing injected-failure behavior.
- Race and bounds checks on representative new kernels with Compute Sanitizer when available. Run `memcheck` and appropriate synchronization/race diagnostics; tool success does not replace reasoning about global-memory synchronization.

Freeze dtype- and problem-appropriate tolerances in P0 before candidate timings. Use existing reference tolerances as the starting point, document conditioning, and never loosen a tolerance merely to admit an optimized candidate.

### Gate B — code/build validation

Run commands from the implementation worktree, starting with the affected crates. These package/feature names exist at planning time; verify target names before invoking new benchmark/test targets.

```bash
cargo check -p sonium-compute -p sonium-solvers
cargo clippy -p sonium-compute -p sonium-solvers --all-targets
cargo test -p sonium-compute --lib
cargo check -p sonium-compute --features cuda
cargo clippy -p sonium-compute --features cuda --all-targets
SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-compute --features cuda
SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-solvers-preconditioners --features cuda
SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-solvers --features cuda
```

Run focused tests first while developing. At integration, run applicable repository-required `cargo check --workspace` and `cargo clippy --workspace --all-targets`, plus relevant application/QA tests. Report pre-existing failures separately with baseline evidence. CUDA checks compiling successfully are not evidence that CUDA tests executed; forced-backend runs must fail instead of silently skip.

### Gate C — benchmark and profile

Existing entry points include:

```bash
cargo bench -p sonium-compute --bench blas1_compare --features cuda
cargo bench -p sonium-compute --bench blas2_compare --features cuda
cargo bench -p sonium-compute --bench blas3_compare --features cuda
cargo bench -p sonium-compute --bench block_gmres_accelerator --features cuda
cargo bench -p sonium-solvers --bench backend_gmres_bench --features cuda
```

These are entry points, not an instruction to rerun every suite after every edit. Add focused CUDA2 cases where existing harnesses cannot isolate the mechanism. Fix missing convergence assertions before trusting solver timing rows. Use a common lock for GPU execution, for example:

```bash
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 cargo bench -p sonium-compute --bench block_gmres_accelerator --features cuda
```

The coordinator also reserves an otherwise idle CPU/NUMA configuration for CPU bandwidth measurements. Do not benchmark memory bandwidth while other workers run heavy builds or CPU benchmarks.

### Gate D — promotion and reporting

Every final row records:

```text
task_id, commit, fixture_hash, device, dtype, arithmetic_mode,
shape, nnz, nrhs, preconditioner, tolerance, timing_scope,
setup_ms, solve_ms, refresh_ms, iterations, termination,
true_relative_residual, backward_error, peak_bytes,
launches, host_syncs, h2d_bytes, d2h_bytes,
baseline_id, speedup, uncertainty, decision
```

Use `null` plus an explanation for unavailable metrics; never replace missing measurements with zero. Preserve raw samples, logs, profiler commands, and version metadata. Keep summaries and evidence in `perf/cuda2/`, with per-task filenames to avoid parallel report conflicts.

Promote a path only after Gates A–C pass and P0's performance rule is met. If an experiment loses, retain a concise result and remove unnecessary production complexity. Before enabling automatic dispatch, exercise sizes immediately around every threshold and validate cold and repeated use.

## 14. Final deliverables and coordinator checklist

- [ ] `perf/cuda2/tasks.md`: exact owners, worktrees, dependencies, states, commits, and GPU queue.
- [ ] `perf/cuda2/contracts.md`: shared API/state/layout/capture/numerical contracts.
- [ ] `perf/cuda2/baseline.{md,json}`: reproducible, numerically valid baseline.
- [ ] Per-workstream correctness evidence, benchmark artifacts, and explicit supported/fallback regimes.
- [ ] Accepted PCG/GMRES and matrix/local-solve improvements integrated through existing public sessions.
- [ ] CPU results and relevant cross-architecture validation status.
- [ ] At least two public/application solve comparisons and one repeated-solve comparison.
- [ ] X1–X4 go/no-go decisions with reasons; no speculative speedups presented as measured.
- [ ] Final `perf/cuda2/report.md` and machine-readable results separating implementation, algorithm, and precision effects.
- [ ] Clean implementation commits/PR description stating behavior, validation, limitations, and performance scope; preserve all unrelated user changes.

The coordinator should begin with P0/P1/P4 feasibility in parallel. The first integration milestone is a correctly guarded, allocation-free, device-scalar PCG iteration plus a trustworthy baseline. GMRES device control and local dense solves follow independently after the shared contracts are frozen.

## 15. Technical references

Sources consulted during planning; verify installed-version support before implementing an API. Published benchmark numbers are motivation, not predictions for Sonium.

- [M2K: model–kernel interface verification](https://arxiv.org/html/2603.24595v2): explicit shape/layout/index and launch assumptions; this is a verification paper rather than a megakernel performance result.
- [MPK: compiler/runtime for mega-kernelizing tensor programs](https://arxiv.org/abs/2512.22219): device task graphs and cross-operator scheduling; inspiration for X1, not a required dependency.
- [NVIDIA kernel fusion discussion](https://developer.nvidia.com/blog/?p=119743): distinction between eliminating intermediate traffic and reducing host dispatch through graphs.
- [cuSOLVER documentation](https://docs.nvidia.com/cuda/cusolver/): dense factorizations, solve interfaces, mixed-precision iterative refinement, and status contracts.
- [cuSOLVERDx introduction](https://docs.nvidia.com/cuda/cusolverdx/get_started/introduction.html): device-callable solver composition and data residency.
- [cuSOLVERDx advanced examples](https://docs.nvidia.com/cuda/cusolverdx/examples/advanced_example.html): blocked Cholesky with POTRF/TRSM/cuBLASDx GEMM and cluster examples.
- [cuSOLVERDx shared memory](https://docs.nvidia.com/cuda/cusolverdx/api/other_shared.html): storage sizing/alignment when composing device operations.
- [cuDSS phases and configuration](https://docs.nvidia.com/cuda/cudss/types.html): analysis, factorization, refactorization, solve, and hybrid execution choices.
- [Ginkgo batched solvers](https://gko-project.org/1.11/user-guide/concepts/batched.html): complete small iterative solves inside one device kernel and uniform-batch constraints.
- [PETSc PIPECG2](https://petsc.org/release/manualpages/KSP/KSPPIPECG2/): reduction-overlap recurrence and fused vector operations.
- [Ginkgo PipeCG caveats](https://ginkgo-project.github.io/ginkgo-generated-documentation/doc/main/classgko_1_1solver_1_1PipeCg.html): extra storage/vector work and numerical stability tradeoffs.
