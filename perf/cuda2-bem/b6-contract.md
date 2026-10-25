# B6 frozen field accuracy and measurement contract

Frozen before native timings. The candidate is explicit, constant affine Tri3,
exterior Cauchy traces, c64, exp(-i omega t), outward normals. No default or
higher-order capability change. Existing checked on-surface rejection remains;
a near-offset sample is not a boundary-limit result. Interior remains rejected.

- Physical target: relative L2 pressure error <=1e-2 against independent outgoing
  monopole or converged rigid/soft/impedance Mie series. Report absolute Pa and
  phase above 1e-6 times maximum reference amplitude. Report near and far errors
  separately; passing a mixed norm must not hide a near-target failure.
- Fixed discrete potential/gradient integration target: <=1e-6 separately for
  `[D,S]` and all derivative coefficients, compared to an independent projected,
  graded radial/angular Duffy 48/72 rule; reference change <=1e-8. Cover d/h
  10,1,.1,.01,.001; panel center, edge, vertex, and near a corner/gap side.
- Geometry/trace errors: field on the actual faceted mesh using fixed constant
  pressure and velocity is certified separately from a smooth sphere reference.
  Use radial targets outside the true sphere for analytic comparisons. Never
  treat a facet-center normal offset inside the exact sphere as an exterior
  analytic sample.
- Adaptive defaults: leaf diameter/distance <=.125, phase <=.5, <=100000 complete
  leaves/pair, depth<=24. Exhaustion fails; partial charts are never published.
  Global correction-pair cap bounds retained storage. Reprepare after geometry,
  frequency, targets, boundary coefficients, quadrature or outputs change.
- Native action: source quadrature and traces shared across receiver tiles;
  solved pressure remains resident, derived velocity remains resident, requested
  pressure/gradient only. No host potential fallback or silent CUDA skip.
- Promotion: 3 interleaved rounds x10 warm pairs, identical physical data and
  zero solve starts, >=10% median improvement, paired confidence interval excludes
  no improvement; no >5% regression in supported domain. Include setup, memory,
  near preparation, solve, transfers and finite certification in applicable totals.
  A single correctness/smoke run never establishes a performance promotion.

TokenSave tools were absent from this agent's available tool metadata. Source
inspection used the actual isolated b6 worker checkout, not the stale graph.

Pre-timing accuracy refinement: ratio .25 failed the unchanged derivative budget
at exact d/h=.001 (center, k=.5: 1.1784e-6). Tightened to .125 before any native
performance measurements. The physical and integral targets remain unchanged.

The conditional experiments use the actual production MLFMM source hierarchy
with bounded degree0/1 source moments, and an axis-aligned target-specific
Helmholtz addition-theorem QBX prototype. Neither changes production dispatch.
QBX coefficient quadrature and expansion error are separate, following the
problem distinctions in [af Klinteberg and Tornberg](https://arxiv.org/abs/1603.08366)
and [Wala and Klöckner](https://arxiv.org/abs/1811.01110). No high-order FMM or
full smooth-surface QBX impossibility follows from a bounded prototype failure.
