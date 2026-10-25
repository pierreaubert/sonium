# CUDA2 BEM baseline measurements

Frozen base `7a80679`; see `capabilities.md` for entry-point limits and `algorithm-audit.md` for algorithm interpretation.

The harness compares production operators on identical geometry, formulation and six deterministic probes. Direct TBEM is a compression reference, not a claim of independently converged quadrature. Physical solve/field studies remain separate.

| Backend/fixture | N | kD | Hmatrix max error | MLFMM max error | MLFMM far / near fraction |
|---|---:|---:|---:|---:|---:|
|cpu/sphere|80|0.1|8.2e-15|8.24e-15|0 / 1|
|cpu/sphere|80|1|1.2e-15|1.19e-15|0 / 1|
|cpu/sphere|80|10|2.73e-16|2.84e-16|0 / 1|
|cpu/sphere|320|0.1|2.77e-14|3.09e-14|0 / 1|
|cpu/sphere|320|1|3.41e-15|3.54e-15|0 / 1|
|cpu/sphere|320|10|5.41e-16|4.6e-16|0 / 1|
|cpu/sphere|1280|0.1|6.63e-06|1.39e-13|0 / 1|
|cpu/sphere|1280|1|6.33e-07|1.36e-14|0 / 1|
|cpu/sphere|1280|10|1.32e-07|1.82e-10|29328 / 0.569|
|cpu/ellipsoid|320|1|4.22e-15|4.11e-15|0 / 1|
|cpu/ellipsoid|320|10|5.31e-16|5.16e-16|0 / 1|
|cpu/separated|640|1|2.08e-14|2.17e-14|0 / 1|
|cpu/separated|640|10|1.31e-15|0.0879|4016 / 0.469|
|cpu/gap|640|1|9.45e-15|9.61e-15|0 / 1|
|cpu/gap|640|10|8.04e-16|1.17e-05|4528 / 0.859|
|cpu/graded|320|1|3.16e-15|3.2e-15|0 / 1|
|cpu/graded|320|10|5.1e-16|4.64e-16|0 / 1|
|cpu/interior|320|1|1.7e-15|1.78e-15|0 / 1|
|cpu/interior|320|10|6.58e-16|5.05e-16|0 / 1|
|cpu/sphere|320|50|4.5e-16|4.15e-16|0 / 1|
|cpu/sphere|1280|1|6.33e-07|0.287|0 / 0.652|
|cpu/sphere|1280|1|6.33e-07|1.21e-14|0 / 1|
|cpu/sphere|5120|0.1|1.05e-05|4.94e-13|0 / 1|
|cpu/sphere|5120|10|1.17e-07|1.01e-10|38840 / 0.496|
|cpu/sphere|5120|50|3.28e-07|6.47e-10|38840 / 0.496|

Run `python3 perf/cuda2-bem/b0_summarize.py` after corpus completion. Every attempt, timeout and failure remains in its run manifest. Raw samples and exact fixture/harness/binary hashes are preserved. Lowest observed setup+apply cost is diagnostic only; it does not change Auto or imply whole-solve superiority.

Reproduce: source `perf/cuda2-bem/env.sh`, build `cargo build -p sonium-bem --example cuda2_bem_baseline --features cuda --release --offline`, then run `python3 perf/cuda2-bem/b0_run.py --binary target/release/examples/cuda2_bem_baseline --heavy` (add `--cuda` for native checks/timing, run on an idle GPU). CPU/GPU cooperative home locks and fixed4-thread affinity8-11 are implemented by the runner.

Initial harness bug: directly reusing MLFMM leaf near lists omitted Hmatrix self interactions. Failed `b0-smoke*.json` attempts are retained; the final harness mirrors the exact public Hmatrix Octree32/depth8/interaction1.2 producer. Those failed adapter rows are excluded from selection.
