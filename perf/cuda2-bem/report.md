# CUDA2 BEM implementation and evidence

The branch adds explicit packed CUDA H-matrix and MLFMM execution, native block
actions, prepared fused pair assembly, reusable frequency-sweep geometry,
guarded sparse near-field preparation, and an adaptive prepared field evaluator.
It also corrects interaction coverage, incomplete bounded quadrature, stale
accuracy budgets, and capture preflight paths exposed by independent validation.
The existing CPU Auto threshold of 1280 DOFs and exclusive CUDA dense ceiling of
1000 DOFs are preserved. New compressed execution and field specializations have
explicit admission; they do not imply support for every BEM formulation.

Execution validation passes on the frozen integrated source: 13 CPU/workspace/
application commands, four native CUDA commands, and the build plus all 13 QA
binaries. Every phase has an unchanged fingerprint matching current source;
`b7-final-gates.json` independently checks log hashes, command inventory and the
external compiled Rust input. The final requirement/artifact reconciliation is
tracked separately; these execution results are not a universal performance claim.

## Result scope

| Change | Verified evidence | Admission and limitation |
|---|---|---|
| B1 prepared fused pair evaluation | Ten controlled assembly cases; seven exceed the 10% time-reduction threshold. Matrices agree bitwise with the separate-channel path; independent quadrature repairs have separate reference evidence. | Explicit constant-Tri3 workspace; assembly parity is not a physical field certificate. [B1 results](b1-results.json). |
| B2 packed H-matrix | Two target-owned kernels for nonzero-rank blocks, all column-major RHS at once, F/T/H coverage and no warm H2D/D2H. Sphere 1280 scalar action 87.603→1.334 ms; block widths and held-out ellipsoid also measured. | Resident operator comparison, not complete acoustic solve. N=20 scalar regresses; dense cuBLAS is faster at the poorly compressed sphere 1280 point. [B2 report](b2.md). |
| B3 batched MLFMM | Exactly-once interaction partition; native block RHS and target-owned hierarchy stages. Sphere 1280 resident action 959.850→11.109 ms; RHS4 44.364→11.293 ms against independent packed scalar actions. | Sphere has actual far translations. Separated-components operator error 2.88% fails the 0.1% budget; low-k timing is contaminated and excluded. [B3 report](b3.md). |
| B4 sparse near preparation | Bitwise-equivalent CSR without an additional global dense matrix. Controlled sphere 1280/held-out ellipsoid 1280/sphere 5120 preparation gains 1.130×/1.155×/1.913×. | Guard N≥1024 and stored near entries≤0.75N²; retain dense preparation otherwise. Synthetic 20k capacity evidence is not a physical acoustic solve. [B4 report](b4.md). |
| B5 verified repeated physical solve | Clean 30-pair sphere 1280, four-source workflow: 7515.53→216.75 ms; 34.67× [34.36,34.81]. Every sample includes downloaded solutions, full independent CPU residuals and analytic scattered fields. Worst field error 0.771%, residual 1.32e-8. | Combined legacy scalar→packed block improvement; the stronger packed scalar→block comparison is separate. One-time CPU reference cache 26.2 MB is verification only. [Raw and uncertainty](b5-physical-summary.md). |
| B6 adaptive prepared fields | Absolute near coefficients replace, rather than subtract from, the far quadrature contribution. Independent deep-near references and native capture/memory/race checks pass. Clean 4096-receiver warm total reductions 14.1%/13.9% on sphere/enclosure. | Exterior constant Tri3, fixed geometry/k/BC/targets; pressure may change. Bounded refinement can return a typed error. Mixed sphere loses 2.31× to accurate CPU caching; enclosure near accuracy fails. [B6 evidence](b6.md). |
| B7 integration and selection | Explicit public constructors, retained RHS/solution views, prepared field handoff and early capture rejection. Held-out cost prediction fails its frozen error budget. | No automatic accelerator or preconditioner promotion. [Selection evidence](b7-selection.json), [capture regression log](logs/b7-outer-capture-tests-v2.log). |

The 34.67× workflow result combines packed operator and block solver changes.
It does not establish the incremental benefit of the block solver against the
best packed scalar solver. All cold-plus-repetition figures in that study are
sums of measured phases, not independently repeated full-startup experiments.
Combined pool peaks do not establish per-arm VRAM savings. Retained packed
coefficient arenas and isolated host-RSS experiments are labeled separately.

![Controlled matched-accuracy warm workflow comparisons](workflow-comparisons.png)

The figure uses candidate/baseline time ratios: lower is faster. It keeps the
legacy and packed scalar baselines distinct and includes the rejected near-field
regime. [Vector figure](workflow-comparisons.svg), [hashed input data](workflow-comparisons.json).

The stronger clean comparison uses the same packed operator and Jacobi
preconditioner in both arms. Packed scalar solves take 198.276 ms versus 214.608 ms
for block GMRES: speedup 0.92390× [0.92292,0.92451], an 8.24% total regression.
Both pass the same per-sample physical and independent residual checks. This
fails the performance promotion gate; block execution remains an explicit
capability, with no automatic block-solver choice. [Current B5 evidence](b5-results.json).

## Numerical contracts and corrections

The convention is exp(-iωt), outgoing exp(ikr)/(4πr), with the existing physical
normal, jump and unit conventions. H-matrix factors represent UVᵀ; transpose and
Hermitian paths retain their distinct conjugation rules. Full operators and
independent certificates are preserved when the preconditioner changes.
Inexact dual-mass inner solves select flexible GMRES; they are not presented as
an exact fixed adjoint operator. Indirect single-layer field evaluation uses its
density representation and the appropriate interior/exterior jump convention.

The MLFMM partition previously omitted some low-frequency near interactions and
could duplicate ancestor/descendant far work. The corrected tree descends only
parent-near pairs and assigns each interaction at its first admissible far level
or at the direct leaves. Geometric separation and low-kr guards remain intact.
All-near fixtures are labeled controls, not evidence of FMM acceleration.

Bounded singular quadrature previously returned an incomplete contribution at a
subdivision cap. The checked replacement either completes the bounded rule or
returns a typed failure; the independent reference corpus distinguishes old and
corrected generations. Frequency reuse keeps immutable geometry within one
invocation and refreshes all k/material/boundary-dependent numerical data. ACA
accuracy now follows the requested sweep action budget rather than a fixed1e-4.

The new specialized public numeric paths reject capture before descriptor uploads, finite-value
device validation, scratch growth or launches. Private enqueue paths retain
explicit lifetime and unpublished-scratch obligations. The outer regression
also completes and replays a legal graph after rejection, checking that failure
does not poison the capture. Numeric publication remains checked through
completion; failed solves invalidate public solution metadata.

## Physical accuracy and conditional studies

The frozen operator/independent residual budget is 0.1%, the ordinary represented
solve tolerance is 1e-8, and the physical complex-field target is 1%. These are
different quantities. Random and localized operator probes are evidence, not a
global operator norm theorem. At large N, selected complete rows are explicitly
sampled residual evidence, never a full exact residual.

Constant-triangle low-frequency sphere refinement reaches the analytic field
target. The bounded linear/quadratic and nonplanar Quad4 studies do not establish
a better equal-accuracy regime. Independent coarse matrix SVDs have moderate
condition numbers (about 1.63–167), so the observed higher-order field failures
cannot be explained merely by claiming extreme conditioning. No new accelerated
higher-order combination is admitted. [C1 details](b7-c1.md),
[conditioning matrices and analysis](b7-c1-conditioning.json).

High-frequency/fixed-points-per-wavelength runs use an independently evaluated
scattered-only Mie series. The original total-field reference attempt failed its
own truncation check for large observation kr and is preserved as a reference
failure, not a BEM result. The replacement verifies terms, precision, Neumann
boundary residual and lossless mode unitarity. Spherical-function definitions and
recurrences follow [DLMF 10.47](https://dlmf.nist.gov/10.47),
[DLMF 10.51](https://dlmf.nist.gov/10.51), and the expansion in
[DLMF 10.60](https://dlmf.nist.gov/10.60). These independent formulas are implemented
in [the reference generator](b7_mie_reference.py); no reference-library change is
needed. All seven bounded cases are terminal. The fixed-points-per-wavelength
sequence has field errors 13.90%, 6.23%, 2.79%, 2.61%; fixed-kD50 refinement improves
20.77%→5.61% between 1280 and 5120 DOFs. These miss the 1% physical target despite
small independent linear residuals. The 20480-DOF case reaches the explicit 600 s
cap without a certified output. It began under external load, so this is not
proof of idle-device capacity. No high-frequency speedup or broader admission
is promoted. [Full outcomes](b7-highfreq.md).

| Conditional experiment | Decision |
|---|---|
| Wideband/low-frequency MLFMM | Existing low-frequency near growth and a bounded stable low-order comparison are measured; no complete wideband production algorithm is promoted. [B3 studies](b3-studies-summary.json). |
| Nested/directional compression | Restricted nested cross-block and directional interpolation prototypes have independent direct references and construction-memory accounting. Their broader error/construction gates fail; no production promotion. [B2](b2.md), [B3 directional results](b3-directional-interpolation-summary.json). |
| QBX | Target-specific expansion prototype separates coefficient and truncation convergence; narrow-gap expansion-ball admission can fail. No broad near-field QBX promotion. [B6 prototype and limits](b6.md). |
| Persistent scheduler | Measured remaining launch gaps are small (maximum about 0.245% in the diagnostic); the plan's trigger is not met. No persistent queue is added. [Profile](b3-profile.json). |
| cuSOLVERDx | Separate MathDx headers/LTO are unavailable on this host. Actual cuSOLVER local comparisons remain; no fused Dx speed claim. [Tool audit](b7-review-cusolverdx.json). |
| Combined derivative and chart pipeline | Controlled local derivative fusion gains 1.56–1.59×; the changed-geometry prepare/evaluate/download pipeline gains 1.785×. Numerical identities and sanitizers pass; register and pinned/device-buffer costs are explicit. Benchmark-only, no automatic production integration. [B1 follow-up](b7-b1.md). |
| Vendor grouped H-matrix action | Full actual HCA maps and gather/reduction costs are included. Grouping beats the packed kernel source on sphere scalar by 2.918×, but loses at RHS16 and on the held-out ellipsoid; represented-dense cuBLAS wins all tested grouped comparisons. No broad grouped dispatch. [B2 follow-up](b7-b2.md). |
| Shared-rank and lazy-orientation variants | Full-operator shared rank×4 execution includes grouped fallback, tails, indexed gather and row-owned reduction; hardened setup uploads are completed explicitly. Benefits vary by geometry/RHS and dense cuBLAS still wins these poorly compressed cases. Actual-block eager/lazy Hermitian caches and padded views pass F/T/H; no cache/default promotion. [On-chip study](b7-b2-onchip.md), [orientation study](b7-b2-lazy.md). |

## Reproduction and review

Use an isolated worktree; preserve unrelated main-worktree changes. All temporary
files use `$HOME/tmp/cuda2-bem`. Source [env.sh](env.sh) before manual commands.
GPU measurements reserve CPU then GPU through `$HOME/tmp/sonium-cuda2-{cpu,gpu}.lock`
and inspect unrelated device contexts; a cooperative lock alone is insufficient.
Do not stop external jobs. Diagnostic work under load has no timing promotion.
The host has one NUMA domain; cross-domain measurement is unavailable here.

Run the full integration gates with:

```bash
python3 perf/cuda2-bem/b7_verify.py --phase all --tag NEW_TAG
```

This resolves and builds all thirteen actual QA binary names/features, executes
the required CPU/native CUDA suites and affected application tests, records
terminal exits, rejects empty filtered application checks, and compares source
fingerprints before/after the run. CUDA is required; a silent backend skip is not
a native pass. Earlier failed builds and historical prerequisite tests remain
separate from final records.

One default-parallel compute unit run terminated with SIGSEGV; an earlier run of
the same unchanged library binary passed all 760 tests, and four bounded debugger
runs exited normally. The crashing thread and cause remain unknown. Final native
gates explicitly record `RUST_TEST_THREADS=1`, preserving every required test and
the threads spawned within concurrency tests. This proves serialized-harness
execution, not default-parallel safety. The failure, provenance and follow-up
scope remain in [the parallel-harness investigation](b7-compute-parallel.md).

Run corrected physical scaling diagnostics with:

```bash
python3 perf/cuda2-bem/b7_high_frequency_run.py --phase all --tag NEW_TAG
```

The default 600 s per-case bound is an experimental budget. A cap under unrelated
load does not establish idle-device capacity or hardware infeasibility. Use
`--diagnostic-under-load` only for numerical diagnosis, with no speed claims.

Task-specific reports contain exact source/binary hashes, raw commands, seeds,
setup boundaries, warmups, per-sample runtime counters and uncertainty methods.
[results.json](results.json) and [results.csv](results.csv) normalize the Gate D
fields; nulls have reasons. [artifact-index.json](artifact-index.json) hashes raw
and derived evidence. Regenerate these files with [b7_results.py](b7_results.py)
after any future evidence change. The expanded [requirement audit](b7-review-requirements.json)
reconciles all 273 explicit requirements with no incomplete or weak items. The
original 73-item view is mirrored in [requirements.json](requirements.json), with
its initial planning state preserved separately.
