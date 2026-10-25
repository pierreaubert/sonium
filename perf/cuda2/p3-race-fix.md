# P3 norm scratch race correction

Root integration racecheck of `bc9d256` reported a shared-memory RAW hazard
in `gmres_norm_f64` and an instrumented complex residual failure. The previous
uninstrumented three-test pass did not establish race freedom. Previous P3
performance evidence is superseded pending measurements of this correction.

`norm` reduced maxima in shared `s`, then every thread read `m=s[0]` before
reusing `s` for sum-of-squares partials. The reduction's final barrier preceded
those reads; it did not stop a faster warp from overwriting `s[0]` while another
warp still needed it. An additional CTA barrier after all maximum reads now
separates these phases, including the uniform zero/nonfinite early exit.

Shared scratch audit: `norm` is the only new kernel that reuses shared scratch
between reductions. `project` initializes `sums`, synchronizes every reduction
stage, then thread zero reads it without any later scratch writes. Other new
kernels have no shared arrays. Kernel boundaries on one admitted stream order
global-memory producer/consumer phases; no cross-block spin barriers exist.

Validation and replacement measurements will be recorded after rebuilding.
