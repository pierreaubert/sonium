# Compiler fuzzing

Install `cargo-fuzz`, then run from this directory:

```bash
cargo fuzz run compiler_pipeline -- -max_len=1048576
```

The target treats arbitrary bytes as lossy UTF-8, applies bounded strict
parsing, validates import paths without loading them, then crosses name
resolution, type checking, canonical lowering, and both code generators when
the previous stage accepts the input. The seed corpus represents valid and
invalid inputs at each boundary.

Keep minimized regressions in `corpus/compiler_pipeline/`. A CI smoke campaign
should use a fixed time budget and preserve corpus/crash artifacts.

The `parametric_primitives` target generates type-correct sphere assemblies
and checks the two native emitters, SI radii, and physical-volume bindings
while varying dimensions, units, and declaration order. Its three-byte seed
layout is radius A, radius B, then unit/order flags.

Set `MESHLANG_FUZZ_TRACE=1` when replaying fixed `compiler_pipeline` files to
record the deepest stage reached and whether each emitter completed.
