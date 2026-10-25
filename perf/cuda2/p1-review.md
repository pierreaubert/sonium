# P1 numerical review follow-up

Reviewed integration base `9ed898b` read-only for PCG graph lifetime/reset/refresh,
scalar guards, iteration limits, stream admission, quota accounting, and GMRES
CGS2 conjugation, flexible basis retention, restart controls and callback scope.
No additional memory-safety or capture-lifetime blocker was found. This is a
source review, not a substitute for sanitizer/application gates.

Two concrete GMRES numerical issues were corrected:

1. Complex triangular division could overflow a numerator sum despite a finite
   quotient, e.g. `(1e308+i1e308)/(1+i)`. The device helper now evaluates each
   output component using exponent-scaled products and sums. Scaling each
   component separately also preserves `(MAX+iMIN_SUBNORMAL)/(1+i0)`; scaling
   the whole numerator to its maximum would discard the tiny component.
2. Zero tolerance previously admitted a nonzero residual when `beta/rhs_norm`
   underflowed to zero. Certification now requires `beta==0` for zero tolerance.
   Positive-tolerance behavior is unchanged. The regression uses identity A,
   b=`[1e300,0]`, initial x=`[1e300,1e-300]`: budget zero reports MaxIterations;
   an available iteration performs the exact correction and then converges.

Validation from the p1-review worktree:

- `cargo check -p sonium-compute --features cuda --offline`: passed.
- `cargo clippy -p sonium-compute --features cuda --lib --tests --offline`:
  passed with existing warnings.
- `flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 TMPDIR=$PWD/.tmp CARGO_TARGET_DIR=/home/pierre/src/all_of_sonium/cuda2-optim/target cargo test -p sonium-compute --features cuda --lib cuda_resident_gmres --offline -- --nocapture`:
  five tests passed on GPU, none skipped, 750 unrelated tests filtered out.
  Raw output is `p1-review-gpu.txt`.

These fixes add no allocation, transfer, launch, or synchronization. Ordinary
arithmetic can round differently in the small triangular solve; promotion
measurements must correspond to the final implementation. No new performance
claim is made in this follow-up.
