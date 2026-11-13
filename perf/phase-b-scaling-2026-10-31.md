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
check, not a confidence interval or a Maxwell MMS result.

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

### Two-way speaker acceptance campaign (2026-11-13, in progress)

The new `sweep_scaling --phase-b-acceptance` run uses the bundled
two-way speaker, 16 Rayon threads, and three dense/compressed comparison
frequencies (200/400/800 Hz) on 1,984 panels. Dense LU took 7.324 s;
H-matrix+FGMRES took 214.287 s. Maximum receiver-field difference
was **1.953e-7**, within the 1e-6 limit. The process VmHWM after
each leg was 184,528 and 207,960 KiB, respectively; these are
cumulative process peaks. The 20,102-panel, 24-frequency H-matrix leg
is running and has no completed timing yet. This is an exploratory
dirty-worktree run; the saved record is
`target/phase-b-speaker-sweep.json`, and clean-commit publication is
still needed.

Probe: `phase_b_auto_crossover` (rigid sphere, kD = 10, GMRES 1e-6).
1,280 DOFs: H-matrix 26.0 s, MLFMM 25.7 s (rel L2 1.1e-6).
5,120 DOFs: H-matrix killed at 237 GiB RSS; MLFMM 6.5 min,
10.7 GiB RSS. `AUTO_MLFMM_DOF_LIMIT = 5120`; see INVALID_ARMS.md
for the H-matrix non-number.

## Lagged AMG setup amortization (B3)

Probe: `phase_b_lagged_amortization` (~100k DOFs, 10 solves).
Stateless 18.9 s / 10 builds; lagged 15.1 s / 2 builds / 133 vs
110 iterations (0.80× wall). Cold-baseline policy variant measured
1.35× *slower* than stateless — recorded in the session docs as
the reason for the best-observed baseline.

## Resident CUDA session, end-to-end (B4)

Probe: `phase_b_resident_session` (~100k DOFs, 10 solves, GMRES+AMG).
CUDA resident total 0.94 s = setup 0.39 s (host AMG build + upload,
typed `HostSetupDeviceApply`) + 0.55 s of `solve_host` calls
including per-solve RHS upload and solution download. CPU lagged
12.5 s, CPU stateless 14.6 s on the same sequence shape (CPU legs
drift matrix values per step; CUDA leg holds the operator fixed —
the residency use case). No device-only sub-time is quoted
anywhere here without its setup term.
