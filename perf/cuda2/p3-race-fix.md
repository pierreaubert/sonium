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

## Corrected validation

Source correction: `48af3c3` on worker branch; root integrated as `fb49bfd`.
Test and benchmark executables were rebuilt after the fix. All runtime commands
held `/tmp/sonium-cuda2-gpu.lock` and used escalated execution for device nodes.

- Forced CUDA tests: 3 passed, zero skips.
- Unfiltered memcheck: all 3 passed, ERROR SUMMARY 0 errors.
- Unfiltered synccheck: all 3 passed, ERROR SUMMARY 0 errors.
- **Unfiltered racecheck: exit 99**, all 3 numerical tests passed, but the
  sanitizer reports cuSPARSE `csrmv_v3_kernel` hazards (220 errors, 91 warnings;
  display capped at 100 hazards). This is not a pass. The vendor reports are
  unresolved; they are not classified as pre-existing without a baseline repro.
- Racecheck filtered to **every new `gmres_` kernel**: all 3 numerical tests
  passed, RACECHECK SUMMARY 0 hazards / 0 errors / 0 warnings. This narrower
  result establishes no reported shared-memory hazards in the new kernels on
  these cases; it does not establish whole-program race freedom.

Exact test executable commands (set `SONIUM_REQUIRE_CUDA=1`):

```sh
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  target/debug/deps/sonium_compute-ca3c6de78cf09182 cuda_resident_gmres --nocapture --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  compute-sanitizer --tool memcheck --error-exitcode 99 \
  target/debug/deps/sonium_compute-ca3c6de78cf09182 cuda_resident_gmres --nocapture --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  compute-sanitizer --tool synccheck --error-exitcode 99 \
  target/debug/deps/sonium_compute-ca3c6de78cf09182 cuda_resident_gmres --nocapture --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  compute-sanitizer --tool racecheck --error-exitcode 99 \
  target/debug/deps/sonium_compute-ca3c6de78cf09182 cuda_resident_gmres --nocapture --test-threads=1
flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 \
  compute-sanitizer --tool racecheck --kernel-name regex=gmres_ --error-exitcode 99 \
  target/debug/deps/sonium_compute-ca3c6de78cf09182 cuda_resident_gmres --nocapture --test-threads=1
```

Full logs: `p3-racefix-{test,memcheck,synccheck,racecheck,custom-racecheck}.log`.
The original root hazard report is preserved as `p3-racecheck-before.log`.

## Replacement primary measurements

The corrected release executable reran n1024, n10000, and n50000 for f64/c64,
with a separate first solve and 3 interleaved rounds of 10 matched warm pairs
per row. All samples pass independent host CSR residual/backward-error checks.
The pre-run GPU process query reported no active compute processes. Current
raw samples, executable/kernel SHA256, source commit, and matched baseline ID
are in `p3-v2-*`; original `p3-*.json` results are explicitly superseded.

Corrected n1024 speedups: f64 1.815x [1.812,1.816], c64 1.731x [1.730,1.732].
The larger-shape selection decisions remain unchanged: f64 n10000 below the
10% gate, c64 n10000 slower, both n50000 substantially slower. No automatic
threshold or application promotion follows from these fixture results.

