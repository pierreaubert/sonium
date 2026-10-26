# B2 on-chip rank-intermediate decision

The actual complete-operator shared-rank candidate passes frozen parity, forced
fallback, memcheck and racecheck. Controlled 3x10 measurements show a local gain
over grouped vendor calls, but losses versus packed custom execution in three
of four regimes and versus whole represented-dense cuBLAS everywhere. No broad
production promotion or default change.

| Geometry/RHS | Shared-rank ms | Grouped speedup | Packed-source speedup | Dense-vendor speedup |
|---|---:|---:|---:|---:|
|sphere/1|0.3056|1.828x|5.359x|0.181x|
|sphere/16|2.3249|1.922x|0.794x|0.374x|
|ellipsoid/1|0.8176|1.138x|0.760x|0.035x|
|ellipsoid/16|8.9301|1.162x|0.071x|0.117x|

Each CTA owns one actual low-rank block and four RHS columns, with rank×4
projection in 2048 shared bytes, then disjoint private block output. Existing
row-owned reduction combines all contributions. Dense groups and ranks beyond
the cap use matched grouped vendor stages. Gather/reduction/completion count.
Cap32 admits all1762/164 low-rank sphere/ellipsoid blocks. Cap4 explicitly tests
680 fused plus1082 fallback sphere blocks; error stays1.280e-15. Main max error
is1.281e-15 below frozen1e-11. Runtime/ptxas report56 registers,0 local/stack/spill
bytes,2048 shared bytes. Memcheck0 errors; racecheck0 hazards/errors/warnings.

All explicit comparator arrays coexist, including global rank scratch used by
other arms,16MiB vendor workspace and task/pointer arrays. No isolated memory
saving or process/driver peak follows from on-chip arithmetic. Shared setup
phases stay in raw data; no full application setup break-even is claimed. The
manual2GiB bound is not production MemoryPool admission. Forward-only scope
adds no T/H specialization. Original CPU export probes certify the approximation;
the represented dense oracle certifies action algebra, not independent physics.

Exact commands/hashes/guards/raw pairs and paired confidence intervals are in
b7-b2-onchip-*-manifest.json and b7-b2-onchip-summary.json. Reproduce with
b7-b2-onchip-run.py build/correctness/memcheck/racecheck/run phases and new tags.
No public adapter or solver/field timing is claimed.

The primary1 measurements belong to the exact frozen source/binary hashes in
their manifests; b7-b2-onchip-history-primary1.cu preserves that source. A later
setup-only hardening explicitly completes shared/input/group-pointer uploads
before first execution and includes completion in setup timers. Kernels, arm
arithmetic and thresholds are unchanged. The primary2 rerun completes with controlled=True and all numerical checks in
both geometries/RHS widths. The table and summary now cite primary2 source and
binary hashes; primary1 remains separate and is never relabelled. The added
setup completions do not change the kernel source covered by memcheck/racecheck.
