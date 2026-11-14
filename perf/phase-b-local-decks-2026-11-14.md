# Phase B5 local clean-commit performance run — 2026-11-14

Source revision `1bc2b091eeace8fb8ff8c4ffcd58a0447fba872e` was clean
throughout measurement. Host `horn.home`: Linux x86-64, AMD Ryzen Threadripper
PRO 3995WX, 128 logical CPUs, 251.5 GiB RAM, Rust 1.99.0. `RAYON_NUM_THREADS=16`.
The machine was not isolated from other users, so these times describe this
run rather than an uncontended hardware baseline.

## Canonical direct and iterative decks

Command: `CARGO_BUILD_JOBS=4 RUSTUP_TOOLCHAIN=1.99.0 RAYON_NUM_THREADS=16 just phase-b-perf-decks`.
The direct and iterative decks ran sequentially between 03:33:26 and
03:42:56 UTC. Their generated reports are [PERF.md](PERF.md) and
[ITERATIVE_PERF.json](ITERATIVE_PERF.json). Raw reports, logs, and source
provenance are retained under ignored
`target/phase-b-perf-decks/1bc2b091eeac-20261114T033326Z-horn/`.
The direct report SHA-256 is
`53db350c0e67fe5067fe0eb43be82254c7a247f5b56890b598d44bcf88eb3e78`;
the iterative report SHA-256 is
`ab6a555d9b9c79601e47a52215e21d2f273281992ffbb54bfdc19e0d8f220c59`.

Both decks used seven setup-and-solve repeats per case. The direct report
contains 5 dense sizes (128–2048) and 5 sparse grids (256–4096 unknowns),
true residual gates, each timing sample, process peak RSS, and exact
order-statistic median intervals. The iterative report contains 62 cases at
requested 1k/10k/100k sizes, 16 Rayon workers, seven raw samples per case,
and 98.4375% nominal min/max median intervals. Its maximum cumulative
`VmHWM` is 554,672 KiB. Of those 62 cases, 54 converged; the eight failed
rows retain `converged=false` and `time_limited_by="convergence"` and must
not be quoted as equal-error performance comparisons. The report's
`validation.total_comparisons=0` means no external baseline comparison was
performed.

Examples of **converged** 100k-class rows, with seven-sample median total
time and min/max median interval:

| Problem and solver | Actual unknowns | Median ms | Interval ms | True residual |
|---|---:|---:|---:|---:|
| Poisson 2-D, GMRES+AMG | 99,856 | 264.41 | 240.72–273.36 | 8.27e-7 |
| Poisson 2-D, FGMRES+AMG | 99,856 | 230.58 | 226.82–235.19 | 6.92e-7 |
| Helmholtz 2-D complex, GMRES+ILU | 99,856 | 44,859.54 | 44,538.56–45,937.30 | 9.96e-7 |
| Laplacian 3-D, CG+AMG | 97,336 | 353.88 | 331.51–368.75 | 5.25e-7 |

These are different matrices and tolerances from the direct deck. No
cross-deck solver speed ratio is inferred from this table. A second machine
class is still required by B5.

## 10,000-panel BEM H-matrix matvec

Command: `CARGO_BUILD_JOBS=4 RUSTUP_TOOLCHAIN=1.99.0 RAYON_NUM_THREADS=16 cargo run --release --locked -p sonium-bem --example phase_b_bem_matvec_scaling`.
The H-matrix build used 16 threads and took 128.743 s. Each matvec timing is
the median of seven samples of eight applications at kD=10 and ACA tolerance
1e-6. The process reached 1,899,072 KiB `VmHWM`. Output was exactly equal
to the one-thread result at every worker count.

| Rayon workers | Median matvec ms | Min/max median interval ms |
|---:|---:|---:|
| 1 | 448.815 | 446.457–451.275 |
| 8 | 448.173 | 445.000–453.349 |
| 16 | 449.442 | 445.375–454.920 |
| 32 | 447.939 | 441.278–450.006 |
| 64 | 447.150 | 445.932–450.050 |

All intervals have 98.44% nominal median coverage. The near-flat timings
show no throughput gain at this size. The current H-matrix matvec parallel
gate uses 65,536 output entries per thread; 10,000 entries cannot enable
parallel work under its default policy. This is a serial-path measurement,
not evidence of multicore H-matrix scaling. Raw timing SHA-256:
`1d101f902fcb31f36a242d5311cc0c4f4dea15bb7fbdf049d0e249ff23d67d67`.
