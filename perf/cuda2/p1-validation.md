# P1 validation handoff

Implementation base: `eb672174f9812e6dba24d040e50a41312c30e277`.
No performance claim or automatic solver dispatch change is made.

Commands from the P1 worktree:

- `cargo check -p sonium-compute --offline`: passed.
- `cargo clippy -p sonium-compute --lib --offline`: passed with one existing warning.
- `cargo check -p sonium-compute --features cuda --offline`: passed.
- `cargo clippy -p sonium-compute --features cuda --lib --tests --offline`:
  passed with existing warnings outside the new module.
- `flock /tmp/sonium-cuda2-gpu.lock env SONIUM_REQUIRE_CUDA=1 cargo test -p sonium-compute --features cuda --lib krylov_control_terminal_states_and_capture --offline -- --nocapture`:
  passed, one test executed on CUDA, 749 filtered out. Raw output: `p1-test.log`.
  Required unsandboxed device access; the sandbox's driver probe was misleading.

Initial NVRTC run exposed an unavailable system `math.h` search path. Removing
that unnecessary include uses NVRTC's built-in math functions; the recorded
final runtime test passed. The SDK is not a new build dependency.

Supported: f32/f64 real norm buffers on one exact stream, including norms from
complex solvers; four-i32 caller-owned control record. Explicit Unsupported for
other scalar types. Control submission adds one native launch, no device
allocation, host transfer, or synchronization. Prepare performs compilation and
module loading outside timing/capture. Kernels do not compute the norm and do
not certify any chosen reduction's numerical stability.

This is a contract primitive, not a promoted solver candidate. No full PCG or
GMRES iteration, application comparison, performance promotion, sanitizer or
whole-workspace validation is claimed. Those remain integration gates. The
existing solver path remains the fallback until those gates pass.
