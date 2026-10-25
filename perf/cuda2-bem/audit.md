# Completion audit (in progress)

No implementation or performance item is presumed complete. The archived
[plan](plan.md) is authoritative; [requirements.json](requirements.json) tracks
numbered requirements alongside these task-level deliverables. Tables, physical
contracts, gate commands and conditional prototype triggers also require evidence.

| Task | Required proof | State |
|---|---|---|
| B0 | Exact current capability/call paths, all required corpus axes with valid meshes, true cost profiles and reproducible native harness | active |
| B1 | Matched integral/action/field accuracy, routes/derivatives/schedule invalidation, measured prepared/fused candidate or negative | active |
| B2 | Native block/orientation execution, compression diagnostics/variants/recompression, independent probes and performance | evidence integrated in b2.md/results; final regression pending |
| B3 | Target-owned translations, real multi-level far work, safe enqueue/publication, block and low/high-frequency diagnoses | native/profile/wideband studies integrated; directional interpolation prototype active |
| B4 | Actual supported preconditioners, full-operator residual, setup/fill/memory/application and total solve comparison | active |
| B5 | Multi-source/block/recycling comparisons, numeric dependency table and every invalidation/failure tested | reuse source integrated; controlled workflow/invalidation evidence active |
| B6 | Receiver-heavy total workflow, near/far adaptive accuracy, boundary limits, gradient/parity/changed targets | prepared quadrature/kernel integrated; native and physical gates active |
| B7 | Public analytic/nonspherical/repeated/receiver-heavy cases, diagnostic selection, heldout study, CPU reuse/results | active |
| Conditional | Explicit measured/reasoned go/no-go wideband, H2/directional, QBX, higher order, persistent scheduler | pending |
| Verification | All Gate B native tests/check/clippy, workspace checks, affected solver/apps, applicable independent Gate A QA, sanitizer | pending |
| Evidence | Commit/fixture hashes, raw3x10 paired rounds for promotion, nonzero far/rank coverage, all Gate D metrics or null reasons | pending |
| Delivery | Final report.md/json, reproducible commands, scoped commits/PR description, unrelated changes preserved | pending |

The initial coordinator CPU baseline check passed. This alone establishes no
numerical or native CUDA correctness; see logs/b7-baseline-check.log.

## Current coordinator evidence and remaining proof

- Public fused dense and packed Hmatrix/MLFMM constructors are integrated.
  The native public test covers fused mode/factor lifecycle and packed solve
  publication, oriented block residuals and retry. Its small fixtures are
  explicitly all-near; far-work performance is proved in B2/B3 separately.
- The 1280-panel public Hmatrix smoke has 1579 low-rank blocks, 23 iterations,
  full independent TBEM residual about 1.3e-8 and Mie scattered-field error
  0.006749. A guarded 3x10 paired whole-workflow run is currently active.
- C1 affine smooth and nonsmooth studies are archived with their failed
  higher-order cases. The missing mapped nonplanar Quad4 arm is built and queued;
  its accuracy is not yet established. Recomputed versus retained direct action
  is implemented as a bounded CPU experiment and still requires execution.
- A resident-action calibration trained on sphere N=80/1280 was evaluated on
  held-out ellipsoid N=320. Only one of eight arm/RHS predictions met the frozen
  25% prediction-error budget (worst error 64%). Therefore no cost-based dispatch
  is promoted. See b7-selection.json; diagnose_execution preserves explicit
  choices, current thresholds and an explanation of missing whole-workflow data.
- Final Gate A/B source-frozen verification has not run. b7_verify.py records
  terminal command exits, test summaries, required-CUDA skips, source fingerprints
  and binary/log hashes. Initial QA exits are historical evidence only.
- B1 derivative-fusion and bounded preparation-overlap comparisons still need
  a final scope audit: lack of production promotion alone is not a measurement.
- Final capability/corpus audit, canonical Gate D rows, independent review,
  report.md/report.json, reproduction index and PR description remain required.
