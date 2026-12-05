# sonium-fft fuzzing

The target checks all forward DFT bins for lengths up to 32 and selected
bins for longer transforms. A shifted complex impulse checks every bin
of a distinct batch neighbor. The target also checks caller-owned scratch
reuse, cached and fresh plans, and the unnormalized inverse convention.

The corpus contains binary selectors for lengths 23, 45, 127, 128, 129,
and 256. Each seed contains a full interleaved complex input. The largest
seed needs 513 bytes including its selector. Short mutations repeat their
payload bytes.

Run from the workspace root:

```bash
cargo +nightly fuzz run --fuzz-dir crates/sonium-fft/fuzz planner_round_trip -- -seed=1 -runs=1000 -max_len=513
```
