# Native compute parallel-harness failure

The default-parallel native compute unit process terminated with SIGSEGV during
`integrated-v7`. No Rust panic or crashing-thread backtrace was emitted. This
failure is preserved in `logs/b7-integrated-v7-compute-cuda.log`; it is not a pass.
It is separate from the deterministic legacy H-matrix counter assertion failure
in `integrated-v6`, whose native-zero launch accounting and lifetime-ledger delta
are now corrected without changing numerical assertions.

The same compute unit executable path completed 760 tests with one ignored test
in `integrated-v6`. There is no compute library/kernel or Cargo-input diff between
the V6 and V7 recorded source revisions, and V7 did not rebuild that library
binary. This establishes source identity across a passing and a failing run;
it does not establish that the fault predates this branch or identify its cause.

Four bounded debugger executions of that native library binary exited normally.
The first log is `logs/b7-compute-lib-parallel-gdb.log`; three further command,
binary-hash, terminal-exit and log-hash records are in
`b7-compute-parallel-diagnostic.json`. Debugger scheduling can change the failing
interleaving. Normal debugger exits do not explain or waive the original fault.
The host's zero core-size limit meant the failing run produced no retained core.

Source inspection identifies an existing module-local CUDA test lock documenting
primary-context/NVRTC-loader races, while capture tests have a different local
lock. Consequently independent test cases can exercise the same device primary
context concurrently. This is a concrete investigation hypothesis. The unfinished
CPU SIMD stress case also remained a possible origin until a stack could exclude
it: its roughly 2.35 billion MAC workload normally finishes last, so absence of its
completion line is not evidence that it caused the fault. No source defect or
driver-origin diagnosis is asserted from the last printed test name.

Final native verification uses an explicitly recorded `RUST_TEST_THREADS=1`.
This isolates unrelated test cases; concurrency tests still spawn and verify
their own threads. Every selected test and required-CUDA assertion remains
enabled. The plan requires native execution, not simultaneous scheduling of all
test cases. Passing this gate establishes the serialized-harness scope only.
Default-parallel harness safety remains unresolved and must not be claimed.

A follow-up reproduction should retain the final compute source/binary hash,
repeat the default-parallel library process under a debugger or retained core,
localize the crashing thread, then compare the responsible path with the base
revision. A shared primary-context test fixture may be appropriate if the trace
confirms inter-test interference. No speculative backend lock or numerical change
is introduced without that evidence.
