# B2 bounded on-chip rank-intermediate contract

Freeze before native evaluation: same complete sphere/held-out ellipsoid exported
blocks, c64, UV-transpose forward action and inputs as b7-b2-grouped. Five arms
include the original four comparators plus shared-rank fusion. No transpose or
Hermitian specialization is added or promoted. All represented action errors
must be <=1e-11. Six independent CPU export probes remain unchanged.

Each CTA owns one low-rank block and four RHS columns, computes V-transpose X
in at most 32x4 shared complex values (2048 bytes), synchronizes all threads,
and writes disjoint private block output. Existing row-owned reduction combines
all dense and low-rank terms. Gather, dense vendor groups, rank-cap fallback
vendor groups, fused launch, reduction and stream completion all count. Larger
ranks use the same grouped vendor projection/combine as the baseline. Cap4
correctness forces fallback as a separate diagnostic. Immutable seven-word task
descriptors and all coexisting scratch/pointer/vendor-workspace bytes count
toward the same checked2GiB manual budget, not a driver/process peak or pool.

Resource admission requires rank cap1..32, 128 supported threads and static
shared memory below48KiB. Registers/local bytes are runtime attributes and
spills are taken only from ptxas. No inferred occupancy or bandwidth claims.
Every timed result is compared outside timing against the full represented
dense CPU action. New fixed inputs receive three warmups and3x10 interleaved
samples across all five arms. Memcheck/racecheck may run under recorded load
for correctness; primary timing requires no competing context/utilization>5%.
The same >=10% time reduction and paired95% interval excluding one are needed
for a local timing result. No production dispatch/default or physical solve
promotion follows from this benchmark-only investigation.

Shared coefficient/task uploads and each RHS input/group-pointer upload phase
explicitly complete before the first action. Completion belongs to the setup
phase timers, outside every arm timer; no pageable-default-stream ordering is
assumed relative to the nonblocking action stream. Primary1 source/binary/raw
records remain historical with their actual hashes; primary2 checks this setup
hardening without changing kernels, arithmetic or thresholds.
