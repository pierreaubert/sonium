# Phase B scaling measurements — 2026-10-31

Provenance: branch `phase-b` on base `44e1531d` plus the uncommitted
Phase B diff in this worktree (see `PHASE_B.md`); release builds;
shared 128-core x86_64 machine with an RTX PRO 6000 Blackwell also
running other agents — treat absolute times as ±20% noisy, slopes
and ratios as the quotable content. Scratch in
`~/src/all_of_sonium/tmp`.

## FEM H(curl) assembly scaling (B1)

### Acceptance-size follow-up (2026-11-13)

`cargo run --release -p sonium-fem --example phase_b_hcurl_scaling -- --acceptance`
at commit `1530a3c1` plus the acceptance-mode example change, on `horn.home`
(Threadripper PRO 3995WX, 128 logical CPUs), measured:

| Tetrahedra | Bulk maps | H(curl) assembly |
|---:|---:|---:|
| 10,368 | 0.0158 s | 0.0651 s |
| 48,000 | 0.0793 s | 0.3045 s |
| 105,456 | 0.1831 s | 0.7324 s |

The endpoint log-log slopes are 1.06 for bulk maps and **1.04 for
assembly**, within the Phase B1 acceptance interval 1.0 ± 0.1. This is one
release-mode run on one machine; it establishes the requested size/slope
check, not a confidence interval. The named Maxwell cavity MMS integration
test passed in release at `b3f2dd00` on 2026-11-13: relative L2 error fell
from 0.592208 at 2 cells per axis to 0.314509 at 4 cells per axis
(`cargo test --release -p sonium-fem --test maxwell_cavity_mms -- --nocapture`).

Probe: `cargo run --release -p sonium-fem --example phase_b_hcurl_scaling`
(unit-cube tetrahedra, EdgeMassForm, quad order 2).

| Elements | Bulk DOF maps | Legacy per-element maps | Assembly (1T) | Assembly (8T) | Assembly (32T) | Assembly (128T) |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 0.0007 s | 0.19 s | 0.0041 s | 0.0043 s | 0.0057 s | 0.0101 s |
| 3,072 | 0.0043 s | 11.5 s | 0.0345 s | 0.0161 s | 0.0345 s | 0.0345 s |
| 10,368 | 0.0137 s | — | 0.1718 s | 0.0763 s | 0.0532 s | 0.0552 s |
| 24,576 | 0.0333 s | — | 0.6378 s | 0.1978 s | 0.1427 s | 0.1324 s |

Log-log slopes: bulk maps 0.91–0.99 (linear, the B1 fix), legacy
per-element maps 1.97–2.18 (the removed quadratic). Thread scaling
at 24,576 tets saturates at ~4.8× (128T) with most of the gain by
8T (3.2×); at 384 elements threading is a net loss (0.0101 s at
128T vs 0.0041 s serial), which is what the
`ELEMENTS_PER_THREAD = 256` gate in `parallelism.rs` exists to
avoid: measured break-even sits between 384 and 3,072 elements at
8 threads, consistent with the gate (8 × 256 = 2,048). No constant
change is justified by this data; the saturation beyond ~32
threads at this size is memory/scheduling, not gate placement.

## BEM Auto crossover (B2)

### Two-way speaker acceptance campaign (2026-11-14)

The new `sweep_scaling --phase-b-acceptance` run uses the bundled
two-way speaker, 16 Rayon threads, and three dense/compressed comparison
frequencies (200/400/800 Hz) on 1,984 panels. Dense LU took 7.324 s;
H-matrix+FGMRES took 214.287 s. Maximum receiver-field difference
was **1.953e-7**, within the 1e-6 limit. The process VmHWM after
each leg was 184,528 and 207,960 KiB, respectively; these are
cumulative process peaks. The 20,102-panel, 24-frequency H-matrix leg
completed in **9,811.272 s** with its 1e-6 residual gate passed;
process VmHWM was **6,466,300 KiB**. The sweep covered 200–800 Hz
and evaluated 19 receiver points per frequency. This was launched
from a dirty worktree at `1530a3c1` and shared the host with other
probes, so the timing is diagnostic. The saved record is
`target/phase-b-speaker-sweep.json`; a clean-commit rerun is still
needed for B5 publication and B3 setup timing.

Probe: `phase_b_auto_crossover` (rigid sphere, kD = 10, GMRES 1e-6).
1,280 DOFs: H-matrix 26.0 s, MLFMM 25.7 s (rel L2 1.1e-6).
5,120 DOFs: H-matrix killed at 237 GiB RSS; MLFMM 6.5 min,
10.7 GiB RSS. `AUTO_MLFMM_DOF_LIMIT = 5120`; see INVALID_ARMS.md
for the H-matrix non-number.

## Lagged AMG setup amortization (B3)

### Staged product optimization acceptance-size probe (2026-11-13)

`cargo run --release -p sonium-sim-speaker --example
phase_b_product_optimization -- target/phase-b-product-optimization-25-clean`
at clean commit `b3f2dd00` ran 20 product-search iterations plus the initial
candidate and four seeds. All **25/25 candidates** completed the 500/1,000 Hz
preview at 16 Rayon threads, with zero invalid geometries or failed solves.
The baseline exterior mesh had 2,622 panels; sampled candidate meshes
spanned 2,456–3,126 DOFs. Candidate wall-time median was 21.553 s, range
16.672–28.247 s, so this bounded staged product iteration meets the 60 s
preview target. Total wall was 536.615 s; process VmHWM was 984,988 KiB.
The summary marks the broadband convergence gate as **failed/not run** for
this preview, so no candidate was promoted as an optimum.

CPU operator construction summed across the two concurrent frequency lanes
was 463.233 s; H-matrix preconditioner construction was effectively zero
(dense LU path). At most two lanes overlapped, so operator assembly occupied
at least 463.233 / 2 / 536.615 = **43.2%** of total wall, and at most
86.3% by summing lane durations. The audit's B3 target concerns
preconditioner/factor setup; dense LU factor time remains inside solves
and was not separately reported. Its <15% factor-setup criterion is still
**unproven**. The run shared the machine with the 20k-panel B2 sweep, so
these are diagnostic times, not idle-machine headline numbers. Raw history
and summary are in ignored `target/phase-b-product-optimization-25-clean/`.

The probe exposed two product-path defects fixed in `efdb4fa7` and
`9765de42`: the evaluator previously constructed an invalid simultaneous
all-upper-bound cabinet/driver envelope, and independent random product
seeds produced mostly invalid geometry. Feasible one-coordinate seeds now
complete the search. At 3,016 DOFs the generic dense FGMRES+ILU path
remained active beyond 150 s before termination; the product preview now
uses LU through 3,500 DOFs, with the six-candidate crossover smoke run
completing 2,736–3,126-DOF candidates in 21.3–28.3 s under the same
shared-machine conditions.

### Dense factor reuse smoke (2026-11-14)

The CPU sweep now factors a dense direct operator once per frequency and
reuses its LU factors across the typed driver's unit-load, final-field,
and structural-feedback right-hand sides. Serial dense iterative sweeps
also cache ILU across nearby frequencies. Separate setup counters feed
simulation provenance and staged telemetry. A dirty-worktree smoke of
`phase_b_product_optimization target/phase-b-product-factor-reuse-smoke 1 16`
completed all six preview candidates at 16 Rayon threads, with candidate
times 21.045–27.840 s and zero failed evaluations. Dense LU factor setup
summed to 4.922 s over two frequency lanes, H-matrix and dense ILU setup
were zero, and total wall was 145.064 s. The summed-lane setup share was
**3.39%**, an upper bound on wall occupancy and below the 15% B3 target
for this smoke. The host also ran the B2 sweep. Raw artifact:
`target/phase-b-product-factor-reuse-smoke/phase_b_probe.json`.

### Full 20-iteration product rerun (2026-11-14)

At clean commit `2fcb7a37`, the same 20 search iterations plus five
starting candidates completed **25/25** physical evaluations with
zero failures. Candidate median was 20.979 s, range 16.901–26.840 s;
total wall was 520.718 s and process VmHWM was 1,079,484 KiB.
Two frequency lanes summed 16.194 s of dense LU factor setup and
effectively zero preconditioner setup. The summed-lane setup share,
**3.11%**, is an upper bound on wall occupancy and passes the B3
<15% target for this 20-step loop. The product preview remains
unpromoted because broadband validation was not run. The host still
shared the B2 sweep, so absolute iteration times are diagnostic.
Raw artifact: `target/phase-b-product-factor-reuse-25-clean/phase_b_probe.json`.

### H-matrix source-cluster entry reuse (2026-11-14)

The H-matrix builder now caches 256 exact matrix entries per source
cluster while assembling near blocks and ACA far blocks. The cache has
no cross-frequency lifetime. On the existing one-thread 1,280-panel
icosphere probe, HCA build time fell from 24.106 s at clean base
`5b821bc8` to 17.786 s at clean revision `aabab7c2` (1.36× throughput),
and kernel evaluations fell from 2,533,157 to 1,831,217. The
test-only 256-entry cache arm had the same matrix action and block
counts as its no-test-cache arm. An earlier 320-panel diagnostic measured
3.723 → 1.610 s for HCA. The ignored JSON artifacts are
`target/phase-b3-hmatrix-probe-1280-baseline.json` in the main checkout
and `target/phase-b3-hmatrix-probe-1280-clean.json` in the B3 worktree.
This is a sphere construction microbenchmark, not the B2 speaker sweep;
the latter still needs a clean 20k × 24 rerun to assess B3's <15%
setup-share target.

Probe: `phase_b_lagged_amortization` (~100k DOFs, 10 solves).
Stateless 18.9 s / 10 builds; lagged 15.1 s / 2 builds / 133 vs
110 iterations (0.80× wall). Cold-baseline policy variant measured
1.35× *slower* than stateless — recorded in the session docs as
the reason for the best-observed baseline.

## Resident CUDA session, end-to-end (B4)

### Assembled FEM 100k/1M comparison (2026-11-13, concurrent diagnostic)

At clean commit `8d8dd005aec9f7788ffff81c96f907776ba95fe2` on
`horn.home` (RTX PRO 6000 Blackwell, 16 Rayon threads), the release
`phase_b_gpu_fem_compare` example assembled the same symmetric
Dirichlet P1 tetrahedral Laplacian for CPU and CUDA. The manufactured
right-hand side was `A*x_exact`; both CgAmg solvers started at zero
and met a 1e-8 independently recomputed relative-residual tolerance.
Each row has three stateless CPU solves and three fresh CUDA sessions.
The end-to-end columns add shared mesh/CSR/RHS assembly to the median
solve, plus CUDA context creation to the GPU column. CUDA session
setup includes host AMG construction and matrix upload; `solve_host`
includes RHS upload, solution download, and certification.

| DOFs / tetrahedra | Assembly | CPU end-to-end | GPU end-to-end | GPU/CPU | GPU session setup | GPU `solve_host` | Process VmHWM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 110,592 / 622,938 | 2.958 s | 4.618 s | 4.252 s | 0.921 | 0.916 s | 0.043 s | 1.57 GiB |
| 1,000,000 / 5,821,794 | 29.229 s | 46.977 s | 44.333 s | 0.944 | 14.177 s | 0.590 s | 9.41 GiB |

CPU/GPU true relative residuals were 7.093e-9/7.437e-9 at 110k and
9.945e-9/6.402e-9 at 1M; solution differences were at most 7.10e-10
and 4.39e-10, respectively. The GPU session reports a resident
operator, preconditioner application, and Krylov workspace, with
`HostSetupDeviceApply` for AMG construction. Each solve transfers
0.885 MB/8 MB in each direction at 110k/1M DOFs. Raw CPU solve
times were [1.908, 1.659, 1.660] s and [18.264, 17.712, 17.748] s;
CUDA setup times [0.969, 0.890, 0.916] s and [13.994, 14.225,
14.177] s; CUDA `solve_host` times [0.049, 0.043, 0.043] s and
[0.590, 0.592, 0.577] s. Raw JSON records are in ignored
`target/phase-b-fem-{100k,1m}-3x-concurrent.json`.

The 20k-panel B2 sweep was using 16 CPU threads during these runs.
The three samples give no useful confidence interval and the process
RSS excludes device VRAM. These ratios establish equal-error
acceptance-size functionality, not uncontended performance. Repeat
on an idle machine before quoting a speedup.

The probe now defaults to seven samples per backend and records the
sample minimum and maximum around each median. Under independent
sampling, that range covers the population median with 98.44% nominal
probability. It also records a conservative GPU/CPU ratio range using
the GPU minimum divided by the CPU maximum and the GPU maximum divided
by the CPU minimum; the corresponding coverage lower bound is 96.88%
at seven samples. The idle-host seven-sample records remain to be run.

Probe: `phase_b_resident_session` (~100k DOFs, 10 solves, GMRES+AMG).
CUDA resident total 0.94 s = setup 0.39 s (host AMG build + upload,
typed `HostSetupDeviceApply`) + 0.55 s of `solve_host` calls
including per-solve RHS upload and solution download. CPU lagged
12.5 s, CPU stateless 14.6 s on the same sequence shape (CPU legs
drift matrix values per step; CUDA leg holds the operator fixed —
the residency use case). No device-only sub-time is quoted
anywhere here without its setup term.

## 110k-DOF FEM thread scaling and Dirichlet lookup (B5)

At clean commit `38b56f50` on `horn.home` (Threadripper PRO 3995WX),
`cargo bench -p sonium-fem --bench scaling_3d -- --n 47 --threads
1,8,16,32,64 --repeats 7 --solver gmres-ilu` ran the 110,592-DOF,
622,938-tetrahedron 3D Helmholtz manufactured solution. Each result
had relative solver residual 7.147e-10, nodal error 8.262e-4, and
46 iterations. Total time includes mesh, assembly, Dirichlet
elimination, and solve; it excludes thread-pool construction.

| Threads | Total median | Min/max interval | VmHWM after row |
|---:|---:|---:|---:|
| 1 | 6.544 s | 6.357–6.772 s | 2.37 GiB |
| 8 | 4.122 s | 3.939–4.332 s | 2.78 GiB |
| 16 | 3.970 s | 3.869–4.070 s | 2.78 GiB |
| 32 | 3.808 s | 3.765–3.913 s | 2.85 GiB |
| 64 | 3.750 s | 3.735–3.780 s | 3.50 GiB |

Each interval is the sample minimum and maximum, with 98.44% nominal
coverage for the population median under independent samples. The
VmHWM column is cumulative process RSS and cannot be attributed to
one row. Raw samples are in ignored
`target/phase-b-fem-110k-scaling-indexed-7x-concurrent.log`.
The 20k-panel speaker sweep was running concurrently, so these
absolute times and the 1→64 speedup of 1.75× are exploratory.

The previous legacy `apply_dirichlet` scanned every constrained node
for each constrained matrix column entry. Indexed boundary values and
diagonal flags now make both COO elimination passes linear in matrix
nonzeros. A same-size 16-thread single run saw the BC stage fall from
2.45 s to 0.364 s and total time from 6.18 s to 4.12 s; residual and
nodal error were unchanged. The seven-sample post-fix median BC time
was 0.360 s at 16 threads. The nonzero-value regression test checks
both corrected RHS and eliminated matrix against the column-elimination
equations. A clean idle rerun is needed before calibrating a thread
crossover or quoting the absolute speedup.

### Clean 10,000-panel BEM full-solve scaling (2026-11-14)

The release `phase_b_auto_crossover` example ran on clean commit
`e2e2ebd9` on `horn` (AMD Ryzen Threadripper PRO 3995WX, 64 cores,
128 logical CPUs). A `51×100` sphere grid produced exactly 10,000
constant panels. At `kD=10`, a rigid scattering problem used
Burton–Miller stabilization, GMRES tolerance `1e-6`, and the production
`AssemblyMethod::Auto` policy, which resolved to MLFMM. Mesh creation
took 1.081 s outside the timed solves. Each worker count ran seven
fresh full solves, including assembly and preconditioner setup, in a
Rayon pool of that size. The harness checked every pressure vector
against the one-worker result at a relative L2 tolerance of `1e-5`.

| Workers | Median solve | Min/max median interval | Speedup vs 1 | Max relative L2 difference | Cumulative VmHWM |
|---:|---:|---:|---:|---:|---:|
| 1 | 307.657 s | 304.071–327.699 s | 1.00× | 0 | 43.77 GiB |
| 8 | 201.772 s | 192.595–213.396 s | 1.52× | 3.404e-13 | 43.83 GiB |
| 16 | 188.318 s | 187.187–191.551 s | 1.63× | 3.424e-13 | 43.88 GiB |
| 32 | 185.573 s | 183.454–187.515 s | 1.66× | 3.425e-13 | 43.88 GiB |
| 64 | 186.796 s | 182.529–193.981 s | 1.65× | 3.511e-13 | 46.36 GiB |

Each interval is the sample minimum and maximum, with 98.44% nominal
coverage for the population median under independent samples. `VmHWM`
is cumulative across the one-process campaign and cannot be attributed
to one row. The result shows little end-to-end benefit past 16 workers
for this problem; the earlier 2.79× H-matrix *matvec* result measures a
different workload. All 35 solves completed. The ignored raw log is
`target/phase-b-bem-solve-10k-seven-repeat-local.log` (SHA-256
`5d9c90fc57f6ecf28e9654c69273ac9fc8ddbcbe15af8b79f277d0ead07069be`).
The second-machine-class run remains outstanding.
