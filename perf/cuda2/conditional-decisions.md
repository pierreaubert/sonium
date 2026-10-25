# Conditional experiment decisions

The plan makes X1–X4 conditional on a demonstrated remaining bottleneck, not
prerequisites for the core delivery. These no-go decisions are not invented
negative speedup measurements.

| Experiment | Decision | Evidence/reason |
|---|---|---|
|X1 persistent solver|No-go|Both Arnoldi graph layouts fail the incremental10%gate; safe private PCG replay also adds no material gain over device control. Core warm FEM paths already improve. No measured application trigger justifies a new persistent/cooperative scheduler or its residency/cancellation costs.|
|X2 pipelined Krylov|No-go|One GPU, no distributed communication profile. Standard-recurrence vector fusion demonstrates medium-size gains; device finalizer cost is not evidence supporting new recurrences.|
|X3 matrix-free fusion|No-go|No accepted application profile establishes assembled-operator traffic as the limiting mechanism. Beyond-cache custom sparse fusion loses; that synthetic result does not justify a different physical operator/preconditioner.|
|X4 sparse-direct scheduling|No-go|No tiny-front application profile; cuDSS headers/libraries unavailable in the recorded probe. Vendor dense refinement was evaluated separately, without a sparse-direct scaling claim.|

Dx is unavailable, so fused device-callable local factorization is a vendor
feasibility no-go. Existing cuSOLVER retained matrix-RHS operations and isolated
precision experiments were still evaluated. No new SDK became mandatory.
