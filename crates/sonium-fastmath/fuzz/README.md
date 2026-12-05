# sonium-fastmath fuzzing

The `sincos_inputs` target checks signed sine, cosine, phasor, derivative,
and `f32` results for up to 64 little-endian binary64 lanes per input.
Retained MPFR inputs use the checked-in high-precision reference. Mutated
inputs use platform trigonometry and a unit-circle identity. The `f32`
comparison uses the rounded input, including conversions to infinity.

The binary seeds in `corpus/sincos_inputs` cover the 38 MPFR reference
inputs and nine values around the binary32 conversion limit and non-finite
cases. Run a bounded seeded campaign from the workspace root with:

```bash
cargo +nightly fuzz run --fuzz-dir crates/sonium-fastmath/fuzz sincos_inputs -- -seed=1 -runs=1000 -max_len=512 -rss_limit_mb=256
```

Replay the same seeds with the workspace target:

```bash
cargo +nightly fuzz run fastmath_sincos crates/sonium-fastmath/fuzz/corpus/sincos_inputs/mpfr-regimes crates/sonium-fastmath/fuzz/corpus/sincos_inputs/f32-cast-boundary
```

Report worst signed result ULPs per sampled magnitude tier and quadrant on
the active slice backend:

```bash
cargo test -p sonium-fastmath --test mpfr_golden_vectors report_signed_ulp -- --nocapture
```

Rerun with `SONIUM_FASTMATH_FORCE_SCALAR=1` or
`SONIUM_FASTMATH_FORCE_AVX2=1` to compare paths on supported hosts.
Near a trigonometric root, the absolute MPFR error gate remains the accuracy
criterion.
