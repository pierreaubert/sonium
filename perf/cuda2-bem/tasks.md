# CUDA2 BEM task ledger

Baseline: `7a80679a16636456cf659d0c49727a3fc6ced509` (current committed main; includes generic CUDA2 merge).
Integration: `cuda2-bem`; workers use branches `cuda2-bem-bN` in sibling
`cuda2-bem-workers/bN`. Preserve main, cuda, simperf and existing CUDA2 worktrees.
All temporary data uses `$HOME/tmp`; source `perf/cuda2-bem/env.sh`.
GPU timings/tests use the shared home GPU lock, inspect unrelated utilization.

| Task | Branch | Exclusive edits | Output | State |
|---|---|---|---|---|
| B0 | cuda2-bem-b0 | perf/cuda2-bem/b0*, baseline.*, capabilities.md, algorithm-audit.md; new examples/cuda2_bem_baseline.rs | baseline/capability audit and harness | delivered; final corpus audit pending |
| B1 | cuda2-bem-b1 | BEM integration/ and assembly/tbem.rs, tbem_device.rs; compute quadrature_assembly.rs and pair kernels; new b1 tests/examples | b1* artifacts | delivered, explicit opt-in; final regression pending |
| B2 | cuda2-bem-b2 | BEM assembly/hmatrix.rs; compute cuda/hmatrix.rs; separate hmatrix kernels; new b2 tests/examples | b2* artifacts | delivered native/compression studies |
| B3 | cuda2-bem-b3 | BEM assembly/mlfmm.rs, mlfmm_cuda.rs; compute cuda/mlfmm.rs; separate mlfmm kernels; new b3 tests/examples | b3* artifacts | native/wideband evidence integrated; directional prototype active |
| B4 | cuda2-bem-b4 | new BEM preconditioner helpers; surface_mass.rs and near-field extraction by agreed handoff; new b4 tests/examples | b4* artifacts | delivered matched/physical studies |
| B5 | cuda2-bem-b5 | solver/frequency_sweep*.rs, separate cache helpers; new b5 tests/examples | b5* artifacts | source integrated; controlled studies active |
| B6 | cuda2-bem-b6 | postprocess/ and separate field kernels; new b6 tests/examples | b6* artifacts | primitives integrated; native/physical studies active |
| B7 | coordinator | bem_solver.rs, bem_solver_cuda*.rs, shared module registration/traits/manifests/backend wiring, final reports/tasks | integration/report | active |

Workers must request shared module/manifest wiring; no concurrent shared edits.
Before performance promotion freeze physical/error targets, compare independent
references, use 3 interleaved rounds x10 samples, and report regressions/setup.
Keep conditional wideband, H2/directional, QBX, higher-order and persistent
scheduler go/no-go decisions explicit. Full archived plan is authoritative.

## Checked enqueue/publication contract

Prepared internal enqueue writes exclusively to retained unpublished scratch.
Public checked wrappers validate admission and sizes, synchronize and certify
before exposing successful output. Failure poisons/discards unpublished state;
no stale output or factors may be reused. Scratch is pool accounted and guarded
against concurrent replay. Graphs must use the generic private capture helper,
retain buffers/functions through graph lifetime, and exclude foreign work.
Do not remove existing public synchronization without an equivalent guarantee.

## Wave 1 handoff

B0 foundation integrated from a6dcd40; heavy corpus process remains live under
coordinator observation (runner3933697; tool session19900). Native baseline
measurements remain pending. B1 primitives and contracts integrated through
c51fc49. B4 checked near CSR integrated through f08aa7a; public wiring awaits
matched benchmark evidence. No performance promotion has occurred.

B3 starts from the integration commit recorded by `git rev-parse HEAD` at worker
creation. Exact exclusive files: BEM assembly/mlfmm.rs, mlfmm_cuda.rs; compute
cuda/mlfmm.rs and new kernels/mlfmm_batched.cu; new b3 examples/tests and b3*
artifacts. Preserve leaf_row_is_owner pub(crate), used by B4 CSR extraction.
Shared backend/module/manifest wiring remains coordinator only. Initial targets:
matched-accuracy target-owned translations and real native block action, with
public checked synchronization/publication retained. Diagnose separated-component
8.79e-2 baseline error and fixed-lowfrequency near-field growth explicitly.

## Shared numerical corrections

Coordinator51d201d rejects DirectSLFMM with nonempty far translations instead of
certifying only its near matrix; all-near direct solves certify the full operator.
Tolerance-terminated dual mass uses scalar/block FGMRES and no exact-adjoint claim.
Focused nonlinear-preconditioner, all-near/far direct and existing physical dual
mass tests passed. Public CSR setup is still unchanged pending B4 performance
regime selection (initial sparse sorting implementation regressed dense-near cases).

B1 corrected capped partial partitions via bounded complete CPU/CUDA fallback;
65a8c6c integrated.60 converged graded-Duffy references pass<=1e-6 channelbudget;
max observed2.397e-7. Native existing NumCalc compatibility restored at1e-7.
This correctness change is algorithmic; fusion comparisons must use identical
corrected quadrature in baseline and candidate. Historical B0 base artifacts keep
their actual source hashes and production-quadrature reference limitations.

B3 primitive358a9dd integrated for test only; new constructors remain explicit.
External main GPU process4090559 contaminated early B1/B4 timings, excluded from
promotion. Correctness tests remain usable; controlled timings require idle GPU.

## B2 dispatch

B1 source/contracts/reference study delivered through c4bfc38. Fusion remains
opt-in with controlled final performance pending external GPU availability.
B2 starts from its worker-creation integration commit. Exact exclusive files:
BEM assembly/hmatrix.rs; compute cuda/hmatrix.rs; separate new hmatrix kernels;
new b2 tests/examples and perf/cuda2-bem/b2* artifacts. No shared loader/module/
manifest/backend edits. Prerequisites: baseline1280kD10 has1762lowrank blocks and
sixprobe error1.32e-7, production Octree32/depth8/interaction1.2; never reuse
MLFMM leaf near lists directly as Hmatrix input. Preserve U V-transpose algebra,
all orientations, rank-cap dense fallback and checked output semantics.

## Public indirect field correction

The analytic C1 study found checked IndirectSingleLayer field/gradient evaluation
was interpreting density as pressure trace, unlike the existing infallible
single-layer API. Coordinator now converts density to zero-pressure/equivalent
velocity data before checked integration. Constant/continuous-linear parity,
finite-difference gradients and malformed-density tests pass. Coarse80panelsoft
sphere analytic error improved1.95 to0.055; it still fails frozen1%physicaltarget,
so no new accuracy claim or discretization promotion follows from the fix.
B6 must preserve this representation correction when validating pressure paths.

## Initial integration verification

Thirteen independent GateA QA targets built and ran exit0 on initial integration
binaries; finalsource rebuild/rerun remains required. Their tests alone did not
cover the newly exposed physical higherorder/indirectfield issues.
Current CPUlibrary sweep:551passed,3ignored,1failure caused by an overlapping
thirdpanel in a rowequivalencefixture (opposite geometric normal and a source
exactly on another panel edge). Fixture now uses a nonoverlapping adjacent strip;
all original matrix/RHS/restrictedcolumn assertions retained, targetedtest passes.
Full final library rerun pending. Failure log kept as b7-mid-cpu-tests.log.

Public retained dense solve now exposes fused assembly enable/disable/query.
Native publictest passes idempotent poolallocation, factorreuse, preserved
certifiedoutput on modechanges, rejectedgeometry unpublishing and recovery.
No timing promotion is inferred from a correctness test under external GPUload.

B0 heavycorpus terminal:5120kd10/kd50 completed;20480compressed reached explicit
600s timeout (not a pass).26attempt summary retains oldbase/harness hashes.
C1corrected smoothsphere:constant1280rigid0.006749 andsoft0.003723 L2complexfield
error meet1%target; higherorder/Galerkin examples remain inaccurate and no-go.

## B4 narrow field-sign handoff

Before B6 starts, B4 additionally owns only the direct-Cauchy domain-sign fix
in postprocess/pressure.rs value/gradient helpers and the compensation inside
compute_single_layer_field. B4 analytic interior traces prove currentfield is
negated (relativeerror~2); boundarysolve itself converges andenergyispassive.
Coordinator owns matching compensation in BemSolution::single_layer_cauchy_data.
B6 inherits this patch and must verify GPU domain handling; no concurrent edits.
No new formulation, defaultcoupling or globalbackend/kernelchange authorizedby
this handoff. Existing exteriorτ=+1 and indirectSLPansatz remain unchanged.

## B6 field evaluation dispatch

B2 delivered final native/compression evidence (a2bd18f); B3 packed-only
implementation7c32678 is integrated; B4 CPU direct Cauchy sign correction
3e939d0 is integrated with coordinator SLP compensation. B4 has finished
pressure.rs production edits and owns only remaining study/evidence files.
B6 now exclusively owns postprocess/ and separate new field kernels/helpers,
new b6 tests/examples and perf/cuda2-bem/b6* artifacts. Shared backend/trait/
loader/module/manifest wiring and public bem_solver_cuda* remain coordinator.
B6 must preserve Cauchy tau sign and domain-independent SLP in all field paths,
including device admission/coefficients and adjoint measurement actions.

B7 C1 smooth and nonsmooth studies and public packed scalar/block constructors
are available in the worker baseline. Constant1280sphere and constant320nonsmooth
meet1% observable targets; linear/quadratic examples do not, so no broadened
higherorder CUDA admission. Complete adaptive quadrature has4096leaf/32depth
checked bounds; raw legacy API documents panic on exhaustion. Source snapshots
and raw failed cases are retained. Default and packed Hmatrix/MLFMM scalar
scratch now use true zero writes for nonfinite recovery. Generic GMRES zero
initialization was independently reproduced failing on NaN/Inf old output and
fixed with device copies, no new allocation or BLAS semantic change; CPU and
required-CUDA real/complex tests pass.

## B5 dispatch

B5 starts from f119d13 after the completed B4 comparisons and B3 controlled
execution evidence. It owns `solver/frequency_sweep*.rs`, separate cache helpers,
new b5 tests/examples, and b5 artifacts. Public `bem_solver*`, shared modules,
backend wiring, and manifests remain coordinator owned. B2 native block public
constructors and B3 native block adapters are integrated. Test every dependency
invalidation, numeric refresh, correlated RHS handling, recycling refresh, and
independent residual at the actual new frequency. Preserve all explicit defaults.

## Final audit and B1 experiment follow-up dispatch

B7 audit worker starts from the integration commit at worktree creation after
5dfb605. It may edit only new `b7-review*`, `b7-b1*` evidence/scripts and new
`cuda2_b7_b1*` example/probe files. Existing production and shared files are
read-only. It audits the complete plan (including nonnumbered tables/bullets),
reviews integrated source, and closes the bounded derivative-fusion/chart-overlap
comparisons still missing from B1. The coordinator reviews those new experiments.
Final audit requires a later source-frozen recheck after B5/B6 finish.

The audit worker additionally owns new `b7-b2*` artifacts and standalone probes
for the literal grouped/batched cuBLAS block comparison missing from B2. Existing
B2 sources and production kernels remain read-only. Use actual exported BEM
blocks, account gather/scatter and intermediate workspace, and retain a negative
result when grouping overhead outweighs the custom packed path.

## Integrated freeze and remaining evidence

The original plan and archived `plan.md` have identical SHA256
05868c3d8a81e69ccfc0f24ec4fac6dd34b5df1618ad934ee64aa0bfdd28778e.
The expanded audit enumerates 273 required statements; completion is unproven
until its current-source reconciliation and final gates are terminal.

B5 source and evidence are integrated through a738e54, including all seven
genuine independent Arnoldi batch cases and the dependency/invalidation study.
The root's stronger clean physical comparison rejects block-solver promotion:
198.276 ms packed scalar versus 214.608 ms block, both physically certified.
The older 34.67x result remains specifically a combined legacy-to-packed-block
comparison. The canonical normalizer preserves per-phase scope and null reasons.

B6 current absolute adaptive near coefficients and capture preflight are
integrated with 8/8 reference/native tests, capture continuation and sanitizer
evidence. The missing initial hierarchy/QBX and 128-receiver raw artifacts are
restored without replacing current 4096-receiver or Mie records. The B6 worker
owns the final four guarded current-kernel receiver comparisons and their exact
source/binary provenance; historical subtraction-kernel timings remain excluded.

The B7 worker additionally owns bounded `b7-b2-onchip*` and `b7-b2-lazy*` probes:
shared rank×4 intermediates with grouped-vendor fallback, and an actual accepted
block's on-demand Hermitian factor cache versus eager/cache-free views. These
standalone benchmark sources do not change library admission. The coordinator
reviews their arithmetic/ownership and consumes only terminal evidence.

Coordinator audit fixes cover public numeric entry points, packed strided-view
gathers, the packed MLFMM host convenience upload, and specialized public
downloads before capture work. Rejection preserves capture usability and
published downloads. Pure getters/delegates enqueue nothing. Unchanged legacy
update/dense-GMRES APIs are outside this narrow transitive audit.

Final verification attempts retain their actual source fingerprints and terminal
outcomes. Native BEM passes in integrated-v6; compute's legacy residency counter
then fails 9 versus 15 launches because native NaN-safe overwrite zeros replace
BLAS scaling. Commit 7c33b89 updates that exact expectation and strengthens zero
allocation/library-call/device-copy checks, retaining every numerical assertion.
The added allocation assertion initially used reset counters despite the retained
lifetime ledger. Commit 8ed36b2 switches this test to begin/since deltas; its native
rerun passes. Every numerical assertion is retained. The separate default-parallel
compute SIGSEGV is explicitly unresolved, with four normal debugger reruns and no
baseline/driver attribution.

Final source-frozen `audited-final` CPU and QA phases and
`audited-final-serial` CUDA phase now pass 13/13, 14/14 (build+13 QA), 4/4 commands.
All before/after/current source fingerprints match 80e36bc9e2dc6cbe147cc2cfaec310945f774f63e4015e1837feb4e29d607bd7.
The native harness records RUST_TEST_THREADS=1; internal concurrency tests remain
enabled. No earlier partial/interrupted or source-changing attempt is called the
final pass. The strict final collector validates all logs, QA executable hashes
and the external compiled P3 Rust source.

All task scratch and reservations use `$HOME/tmp`, as requested. The TokenSave
graph remains stale/rebuilding; two bounded new-file reads/searches stalled and
were terminated read-only, with actual worktree source inspection used instead.
