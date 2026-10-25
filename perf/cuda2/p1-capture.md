# P1 prepared capture isolation

Shared plumbing commit: `6566092`, based on integration `2e332f4`.

## Safety correction

Private ownership of intended solver buffers is insufficient when capturing on
the shared backend stream: concurrent pool users may enqueue foreign operations
into that capture. Their allocations may then die before replay. A documentation
requirement for exclusive use cannot make a safe prepared API enforce that
resource lifetime.

New prepared paths use the crate-private unsafe
`try_capture_private_graph_checked(FnOnce(&Arc<CudaStream>))` boundary. It creates
an unexposed nonblocking capture stream in the original context. The callback
submits custom kernels with prevalidated raw `u64` addresses; pointer extraction
and cudarc event tracking happen before capture. It cannot capture vendor
handles bound to the shared stream. The prepared owner must retain every kernel
and allocation and keep graph handles private, dropped before all dependencies.

`CudaGraphReplay` now retains an explicit replay stream. Private captures replay
and upload on the original backend stream using the live executable handle,
preserving operator/preconditioner -> graph -> status-copy/free ordering. Existing
public capture constructors use their original stream for both capture/replay,
preserving their behavior. Their existing low-level caller lifetime obligations
are not upgraded by this change. No new public safe arbitrary-capture API is
introduced.

Only opaque driver stream/graph metadata is created by capture; explicit solver
scratch still comes from the existing memory pool. No artificial duplicate
quota reservation is charged for opaque metadata. Driver memory diagnostics are
separate from pooled bytes. A per-index cache retains one private capture stream
per graph because cudarc's graph owns that stream.

P2 must leave vendor SpMV on the ordinary backend stream and capture only the
custom PCG phases. P3 captures only its private Arnoldi custom-kernel segment.
Neither prepared path needs an unsafe exclusive-use promise from public callers.

## Interference and recovery

The tests explicitly enqueue cuBLAS work and a host readback on the shared
backend stream from another thread **while private capture is active**. The
accepted graph replays only its intended operation. The unrelated allocation is
then freed, and replay remains valid. The arithmetic sequence add -> ordinary
scale -> add verifies replay uses the original submission stream.

A foreign context-wide synchronization may invalidate any CUDA capture. That
is a checked error, not permission to expose a partial graph. The regression
verifies no graph escapes, the original backend's pending state remains empty,
ordinary recovery and readback work, and fresh capture/replay succeeds. The
existing native-error mapper retains actual device loss; it does not invent a
terminal backend state for local capture invalidation.

Callback errors and unwinds also close capture and never execute partial graphs.
Tests serialize fixture initialization: separate cudarc wrappers retain the same
CUDA primary context, whose initialization synchronization can invalidate another
test's capture. Explicit same-backend concurrency inside the test remains active.
Run the broader GPU suite with `--test-threads=1` when checking capture behavior.

## Validation

From `cuda2-workers/p1-capture`:

- `cargo check -p sonium-compute --features cuda --offline`: passed. The helper
  is temporarily unused until P2/P3 migrations are integrated.
- `cargo clippy -p sonium-compute --features cuda --lib --tests --offline`:
  passed with existing warnings and the same temporary helper warning.
- `SONIUM_REQUIRE_CUDA=1 .tmp/private-capture-tests private_capture_ --nocapture --test-threads=1`:
  all three tests passed on GPU, no skips.
- `compute-sanitizer --tool memcheck --error-exitcode 99 .tmp/private-capture-tests private_capture_ --skip foreign_context_sync --nocapture --test-threads=1`:
  two tests passed, zero sanitizer errors, default API error reporting enabled.
- `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 99 .tmp/private-capture-tests private_capture_foreign_context_sync --nocapture --test-threads=1`:
  the intentional context-sync interference test passed, zero memory errors.
  API diagnostics are disabled only because that regression deliberately provokes
  CUDA API failures. The default-reporting run is also preserved: all three
  tests pass, with three expected API diagnostics from forbidden synchronization
  and capture invalidation. It is not labeled a zero-error sanitizer run.

Every GPU command ran under `flock /tmp/sonium-cuda2-gpu.lock` with device access
outside the sandbox. Raw output is in `p1-capture/`. The test executable was
copied after compilation to avoid shared target replacement by another worker.
No performance claim is attached to these correctness/plumbing changes; P2/P3
must remeasure their final isolated paths.
