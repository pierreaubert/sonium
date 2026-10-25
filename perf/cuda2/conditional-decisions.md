# Conditional experiment go/no-go decisions

These decisions do not represent measured negative speedups. The plan makes X1–X4
conditional on evidence of a remaining bottleneck after core work, and does not make
them delivery prerequisites. Revisit only when the stated trigger is established.

| Experiment | Decision for this delivery | Evidence/reason |
|---|---|---|
| X1 persistent solver | No-go | Core small PCG graph replay is still under application/boundary acceptance. P5 NSys trace concerns a separate sparse operation and does not prove a remaining accepted graph-PCG bottleneck. No justified multi-block persistent scheduler or cooperative residency requirement has been established. |
| X2 pipelined Krylov | No-go | One GPU, no distributed environment or communication-latency profile. Current larger PCG losses concern reduction implementation cost, not evidence supporting changed recurrences. Keep algorithm changes outside implementation comparisons. |
| X3 matrix-free fusion | No-go | No accepted application profile yet establishes assembled-operator traffic as the limiting mechanism. Existing matrix-free paths and divergent cuda-branch experiments were inspected as context, not measured equivalent application baselines. |
| X4 sparse-direct scheduling | No-go | No core sparse-direct application profile establishes tiny-front scheduling as a bottleneck; local cuDSS header/library probe unavailable in p4-vendor-probe.json. No sparse-direct implementation or scaling claim. |

The P4 missing Dx SDK is a vendor feasibility limitation. It does not block existing
cuSOLVER matrix-RHS batching, PCG/GMRES device control or the sparse/CPU workstreams.
