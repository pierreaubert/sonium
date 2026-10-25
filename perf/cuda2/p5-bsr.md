# P5 genuine BSR format comparison

Scope: evaluate existing CPU `CsrMatrix<f64>` and `BsrMatrix<f64,4>` actions;
no new production format or automatic dispatch. CUDA native BSR is explicitly
**Unsupported** by the current backend surface. CUDA provides CSR SpMV/SpMM;
host BsrMatrix must not be reported as native CUDA. Source audit and hashes are
in `p5-bsr-audit.json`. Existing CUDA block/local preconditioners do not establish
a general native BSR operator.

## Fixtures and scope

Fixed full dense 4x4 node couplings on a block-tridiagonal stencil. CSR contains
all scalar entries of those blocks, not a scalar Poisson matrix labeled blocked.
Both actions evaluate the same physical rows and f64 values. Modular RHS is fixed,
fixture SHA256 covers CSR structure, values and input. The reference is an independent
host CSR traversal. Every timing sample certifies finite outputs, maximum physical
error <=1e-12, and zero artificial output on padded rows.

Native BSR requires dimensions divisible by four. The benchmark first verifies
checked rejection of physical tail cases, then explicitly zero-extends CSR and
input for conversion. Padding time, rows, zero slots, and storage are reported;
the production format is not modified to admit partial blocks. The tiny7-row check
in `p5-bsr-tail7-check.json` verifies the adapter gives8rows,15zero slots and exact
action. Its timings are diagnostic only and excluded from primary comparisons.

Matrix payload includes values and actual usize row/column indices. Allocation
footprints also include Vec capacity and structure headers. Conversion peak payload
counts original CSR + padded CSR + resulting BSR; it excludes temporary allocator
metadata and is not a measured process high-water mark. Vector padding bytes and
resident block scalar slots are separate. No hidden assumption of i32 CPU indices.

Both paths use existing public `apply_into`, including normal format validation and
existing parallel/SIMD dispatch. CSR uses the selected native kernel recorded in
rows. BSR's existing parallel `apply_into` allocates an output internally then copies;
that real API cost remains inside timing. Existing safe public storage validation
runs on each action. No unchecked shortcut or new SpMV implementation is added.

The warm operation reuses matrix/input/output; no solve, altered recurrence, or
precision change occurs. Three rounds each have ten paired samples, alternating
baseline/candidate order. Each sample repeats the operation up to32times (target
2million nonzeros) to reduce clock noise, dividing elapsed time by repeats. Every
operation overwrites its output. Warmups cover lazy pools. Host conversion and
padding are outside warm timing and included in amortization.

## Reproduce

From integration root:

```bash
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo check -p sonium-solvers-sparse --example cuda2_bsr_compare --offline
TMPDIR="$PWD/target/tmp" cargo clippy -p sonium-solvers-sparse --example cuda2_bsr_compare --offline
TMPDIR="$PWD/target/tmp" cargo build -p sonium-solvers-sparse --release --example cuda2_bsr_compare --offline
# Wait for an isolated CPU window: no other heavy builds or CPU bandwidth jobs.
# Affinity keeps physical cores0..3 on NUMA node0 and one L3 domain on this host.
for threads in 1 4; do
  if [ "$threads" = 1 ]; then cpus=0; else cpus=0-3; fi
  for n in 10000 10003 100000 100003; do
    taskset -c "$cpus" env SONIUM_BW_THREADS="$threads" SONIUM_BW_MAX_THREADS="$threads" RAYON_NUM_THREADS="$threads" \
      target/release/examples/cuda2_bsr_compare "$n" 10 > "perf/cuda2/p5-bsr-${n}-t${threads}.json" || exit
  done
done
python3 perf/cuda2/p5_bsr_summarize.py perf/cuda2/p5-bsr-*-t*.json > perf/cuda2/p5-bsr-results.json
```

The summary imports the existing P5 paired/stratified bootstrap routine: >=3rounds,
>=10pairs per round, fixed seed,5000draws. It records conversion break-even count
as ceil((padding+conversion)/(CSRmedian-BSRmedian)) only for positive warm savings.
Local operation wins do not promote whole-solver/application dispatch. No assumptions
about arbitrary CSR suitability, automatic BSR conversion, or GPU speedup follow.

## Validation and results

Check and focused Clippy passed; only the pre-existing block_krylov lint-expectation
warning remains. The release binary built. Tiny partial-tail adapter check passed.
Primary results are in `p5-bsr-results.json`, with all 480 raw operation samples
in the eight `p5-bsr-N-tT.json` files. Each row includes 30 samples per variant,
three interleaved rounds, physical certification, storage/padding and conversion.
`p5-bsr-window.json` records coordinator-granted isolation and process/CPU topology
at the start. P4 dense CPU timing began only after this process finished.

| Physical rows | Threads | CSR / BSR warm time | Paired 95% interval | Conversion break-even applies |
|---:|---:|---:|---:|---:|
| 10000 | 1 | 5.70x | 5.56–5.81x | 21 |
| 10000 | 4 | 2.64x | 2.59–2.71x | 57 |
| 10003 | 1 | 5.55x | 5.46–5.66x | 22 |
| 10003 | 4 | 2.37x | 2.31–2.39x | 66 |
| 100000 | 1 | 3.44x | 3.12–4.13x | 22 |
| 100000 | 4 | 2.30x | 2.12–2.57x | 49 |
| 100003 | 1 | 3.04x | 2.69–3.38x | 25 |
| 100003 | 4 | 3.11x | 2.77–4.17x | 37 |

The separate P5 beyond-GPU-L2 skewed matrix evaluation is coordinated by the
integrator using the existing CUDA sparse example; it is not inferred from these
CPU BSR samples. No production changes are necessary for this format experiment.


For 10000 physical rows, logical matrix payload falls from 1,999,496 bytes CSR to
1,039,736 bytes BSR. Index payload falls from 1,039,752 to 79,992 bytes; values remain
full f64. For tail cases (10003/100003 rows), explicit extension adds one row and
15 zero scalar slots; checked native conversion rejects the unpadded dimensions.
Maximum independent action error across primary samples is below 1e-12. Warm
savings include normal public per-call structure validation, which is cheaper for
BSR's smaller index arrays, plus block execution. They are not a pure instruction
throughput microkernel comparison. The 4 thread BSR path includes its existing
internal allocation/copy cost; no comparison gives BSR an unchecked shortcut.

All eight local format rows satisfy the 10% median/CI gate, but no generic dispatch
is changed. These synthetic fully dense block stencils establish a useful BSR
regime; they do not establish outer-solver/application wall time, arbitrary sparse
block filling, or native CUDA BSR support. The absence of a CUDA BSR API remains
an explicit supported-surface limitation, not a measured GPU performance loss.
