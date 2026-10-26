# B2 lazy orientation-cache decision

The actual-block F/T/H and padded-strided/contiguous comparison passes unchanged
1e-11 active-output error and exact unwritten-padding checks on both geometries.
Sphere has clean controlled3x10 primary samples; held-out ellipsoid primary was
deferred by the strict guard and has correctness evidence only. No production
cache or default promotion.

| Sphere RHS | Orientation | Lazy / conjugate-aware speedup |95% CI|
|---:|---|---:|---|
|1|F|0.9979x|[0.9963,0.9996]|
|1|T|0.9997x|[0.9988,1.0007]|
|1|H|1.0017x|[0.9998,1.0026]|
|16|F|1.0009x|[0.9990,1.0025]|
|16|T|1.0002x|[0.9985,1.0011]|
|16|H|1.0014x|[1.0001,1.0033]|

No cache comparison meets the frozen10% reduction gate. Eager-H and warmed
lazy-H kernels are identical by design. F/T do not need a coefficient cache;
T swaps factors and maps. H cache conjugates actual factors on first request,
including CPU construction, allocation, upload and explicit completion. Each
cache byte count and first-use setup observation is reported separately. Those
single setup observations are not statistically qualified startup results.

Scope is one largest admitted actual accepted block, not the whole Hmatrix.
Source global DOFs are1280/320; storage pitch/layout extent is1280 in both cases.
The kernel uses direct indexed view addressing; it does not time public Rust
view-adapter overhead. Sentinel reset H2D completes on the same action stream
before every timer; certificate D2H is outside all timers. Explicit arrays for
all comparator arms coexist, so combined bytes are not isolated plan/process
peaks. The held-out block is rectangular2×20/rank2. Its small logical size does
not justify extrapolation to full operators or other cache policies.

The first held-out RHS16 attempt failed. Diagnostic F/arm1 showed relative
error140.8946 while the CPU matrix-versus-projected oracle differed1.78e-16.
Pageable default-stream upload/reset ordering was incorrectly assumed with a
nonblocking action stream. The corrected probe explicitly completes initial
and cache uploads and resets on the action stream before timing. Both geometries
then pass, maximum active error1.128e-15, with exact padding and unchanged budget.
Historical failed source/log/manifests are retained; no failure is relabelled a
numerical pass. Final memcheck reports0 errors and racecheck0 hazards/errors/
warnings; the racecheck load observation supplies correctness, not timing.

Runtime attributes are44 registers,2048 shared bytes and0 local bytes; ptxas
reports0 stack/spill bytes. Exact successful cache4 manifests/raw samples and
failed cache2/cache3 diagnostics are indexed by b7-b2-lazy-summary.json and
b7-b2-lazy-history.json. Reproduce with b7-b2-lazy-run.py and fresh phase tags.
