# P4.2.5: installed cuSOLVER mixed-precision refinement

Benchmark-only C++ source: `p4_ir.cpp`; source commits `91285d7`, `5e3752e`,
`ce582db`. No Cargo feature, production precision dispatch, or SDK requirement
changes. The installed ordinary cuSOLVER SDK supports this experiment even
though cuSOLVERDx is absent.

## Feasibility and numerical contract

`p4-ir-feasibility.json` records installed header declarations, exported library
symbols, compiler version, and actual executable linkage. SDK CUDA 13.3,
cuSOLVER headers 12.2.6.9; benchmark runtime reports CUDA 13030. RTX PRO 6000
Blackwell, driver 610.57.04; idle GPU/no compute processes before timing are
recorded in the before CSV files. `DSgesv` and expert `IRSXgesv`, including
fallback controls, are exported by the installed `libcusolver.so.12`.

The official [cuSOLVER reference](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t1-t2-gesv)
identifies DS as double input/output with single precision internal factorization.
The [fallback API documentation](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnirsparamsenablefallback)
explains that enabled fallback recomputes in main precision when refinement
fails; negative iteration counts identify that event. The live documentation is
13.4; local 13.3 headers, symbols, and runtime execution are the authority for this
installed-version experiment.

All matrices and RHS are deterministic f64 column-major data. Input A/RHS reset
occurs before each observation. The well-conditioned general matrix is strictly
diagonally dominant; the ill-conditioned matrix is `J + 1e-9 I`, with approximate
2-norm condition `(n+1e-9)/1e-9`. Conversion of the latter to f32 loses its diagonal
perturbation, producing a singular lower-precision matrix. Fixture identities
are explicit FNV-1a64 hashes over A/RHS IEEE f64 little-endian bytes.

Every output, including each retained-factor reference solve, is independently
checked against the original A/RHS using long-double host accumulation:
true relative residual and normwise infinity-norm backward error must both be
finite and <=1e-12. The same frozen threshold applies to every precision path.
Forward error against the constructed solution is also recorded, but is not
confused with backward stability on ill-conditioned systems.

## Matched scopes and results

Three warmups precede three interleaved rounds of ten observations per path for
each of four fixtures (240 primary samples). Baseline/candidate order alternates.
The primary scope is resident numeric factorization plus solve with one final
synchronization: full f64 `Dgetrf+Dgetrs` versus `DSgesv`, including refinement and
any vendor fallback. Input resets, final downloads, and certification are outside
both timers. Separate full-precision factor and solve timings are diagnostic
observations, not a sum substituted for the primary matched timer. Allocation,
workspace query, and initial upload are recorded as joint preparation, not
misrepresented as per-path setup costs.

A separate retained f64 reference reuses factors and times an input-preserving
D2D RHS copy plus `Dgetrs` and one final synchronization. DSgesv includes fresh
factorization, so the retained reference has a different scope and is not used
for the cold speedup calculation.

| Order | Fixture | Full f64 factor+solve ms | DS factor+IR ms | Cold speedup | Retained f64 solve ms | DS iterations |
|---:|---|---:|---:|---:|---:|---|
| 256 | well | 1.889017 | 2.032790 | 0.929 | 0.278482 | 3 |
| 256 | ill | 1.889989 | 3.680009 | 0.514 | 0.278773 | -5, f64 fallback |
| 1024 | well | 15.613121 | 5.654999 | 2.761 | 1.019050 | 2 |
| 1024 | ill | 15.610616 | 21.499683 | 0.726 | 1.017317 | -5, f64 fallback |

All primary outputs pass certification. Maximum IR true relative residual is
3.49e-16; maximum IR backward error is 4.78e-16. The full f64 reference maximum
backward error is 1.35e-15. Both ill-conditioned fixtures fall back in every IR
sample, preserving the full-precision result; maximum forward error at order
1024 is about 1.30e-5 despite small backward error, as expected for this condition
regime. The benchmark does not claim that small backward error restores lost
forward digits.

Results and paired seeded bootstrap intervals are in `p4-ir-results.json`.
This precision variant has a useful isolated cold-solve regime at order 1024 on
the well-conditioned fixture. It loses at order 256 and on both ill-conditioned
fixtures. Retained f64 solves are faster than refactor-and-refine in all four
repeated-solve comparisons, so no replacement of the existing retained path is
justified. These are precision/refinement results, not implementation-fusion
speedups. No automatic precision dispatch is introduced or promoted.

## Iteration exhaustion and fallback

A separate expert-API diagnostic on the order-256 well-conditioned fixture sets
classical refinement, one maximum iteration, and deliberately strict vendor
`tolerance=1e-30`, while explicitly enabling f64 fallback. This stricter control
is diagnostic only and does not alter the primary timing policy or the independent
1e-12 acceptance threshold. It returns `niters=-1`; the fallback result passes
both independent certificates. `p4-ir-iteration-exhaustion.json` preserves this
evidence. This covers iteration exhaustion independently of the lower-precision
factor failure exercised by the ill-conditioned primary fixtures.

Compute Sanitizer memcheck on that diagnostic reports zero errors, retained in
`p4-ir-memcheck.log` and its output JSON. No new custom GPU kernels exist; vendor
internal synchronization counts, launches, transfers, and total peak scratch were
not profiled. Queried workspace sizes are reported separately from unknown peak
memory. No CPU numerical fallback is reported as CUDA: the fallback is the vendor
GPU full-precision solve.

## Reproduce

From the dense worktree, with the installed SDK and an isolated GPU timing slot:

```sh
mkdir -p target-p4-ir
c++ -O3 -std=c++17 -Wall -Wextra -Werror \
  -I/usr/local/cuda-13.3/include perf/cuda2/p4_ir.cpp \
  -L/usr/local/cuda-13.3/lib64 -Wl,-rpath,/usr/local/cuda-13.3/lib64 \
  -lcusolver -lcudart -o target-p4-ir/p4_ir
# Repeat N=256/1024 and family=well/ill; all four outputs are retained.
flock /tmp/sonium-cuda2-gpu.lock target-p4-ir/p4_ir 256 well > perf/cuda2/p4-ir-256-well.json
flock /tmp/sonium-cuda2-gpu.lock target-p4-ir/p4_ir 256 well diagnostic-only > perf/cuda2/p4-ir-iteration-exhaustion.json
flock /tmp/sonium-cuda2-gpu.lock compute-sanitizer --tool memcheck \
  --error-exitcode 99 --log-file perf/cuda2/p4-ir-memcheck.log \
  target-p4-ir/p4_ir 256 well diagnostic-only > perf/cuda2/p4-ir-memcheck.json
python3 perf/cuda2/p4_ir_summarize.py
```

The source compiles cleanly with warnings treated as errors. Four primary fixture
runs, the explicit exhaustion diagnostic, and memcheck all exited zero. No Rust
or production source changes require a new crate build. Missing separate internal
IR factor/refinement timing and application fixtures preclude application-level
precision promotion.
