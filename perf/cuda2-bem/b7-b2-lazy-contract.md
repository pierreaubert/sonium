# B2 bounded lazy orientation-cache comparison

Use the largest accepted actual exported low-rank block with rank<=32, its real
global row/column maps, c64 coefficients and original CPU UV-transpose oracle.
Compare F/T/H with padded-strided and contiguous native access. The actual lazy
cache conjugates factors on first H request; T swaps factors/maps and requires
no coefficient copy. Eager-H cache builds the identical factors at setup. The
conjugate-aware arm reads only original factors. Cache construction includes
CPU conjugation, device allocation and H2D; retained factor bytes are explicit.
Eager/lazy warmed H kernels are identical by design; do not invent a steady-state
algorithmic distinction. All cache arrays coexist in this comparison, so their
combined explicit bytes are not isolated plan or process peaks.

One CTA owns block rows and4 RHS columns, with shared rankx4 intermediates and
no overlapping outputs. Each output row maps uniquely; all padding must remain
unchanged. Budgets: action error<=1e-11, exact preservation of unwritten padding.
All four arms use identical reset outside timing; include action+stream completion
inside timing and certificate D2H outside. Three warmups,3x10 interleaved samples.
Native pointer-view addressing is benchmark-only, not timing of public Rust
checked adapters. This is one accepted block, not a full represented operator or
independent physical BEM oracle. Final F/T/H tests of public views are separate.
Correctness/sanitizers may run under recorded load; primary timing requires idle
GPU/process guard and uses the same10%/paired95% selection threshold. No default
change or production cache integration follows from a bounded local result.

The bounded storage pitch/layout extent is1280 for both exports, including
actual ellipsoid N320. Sentinel reset H2D and certificate D2H are outside every
action timer. This is a declared pointer-layout microbenchmark, not complete
operator or public view-wrapper throughput.

All initial/cache uploads explicitly complete before use. Sentinel reset uses
the same action stream and completes before timing, avoiding default-stream
pageable H2D ordering assumptions with a nonblocking action stream. The first
held-out RHS16 attempt exposed that benchmark-only reset race and is retained
as a failed historical attempt; no tolerance was loosened.
