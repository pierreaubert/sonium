# Phase B5 second-machine performance decks — 2026-11-14

The second machine class is `spin` (Intel Core i9-9900K, 8 physical/16
logical CPUs, 125.7 GiB RAM, Linux x86-64, Rust 1.100.0). It ran with
`RAYON_NUM_THREADS=8`. The local `horn` deck used a Threadripper PRO
3995WX, 16 Rayon workers, and Rust 1.99.0; compare solved cases and
resource use, not raw cross-machine speed ratios.

The source snapshot was exported from clean local revision
`1bc2b091eeace8fb8ff8c4ffcd58a0447fba872e` without Git history.
The remote snapshot's `git write-tree` was
`443cd78d408f115775e3f128b6ef06fadf7a993e`, exactly the source
revision's tree. A temporary remote Git commit
`70806876b0d4b1a65a4d40791fcd3ffa5484a265` provided the deck's
clean-tree/provenance check; its different commit ID reflects this
snapshot procedure. The source worktree was clean before the full deck
and before and after the SuperLU-enabled direct rerun.

The full deck ran from 17:33:29 to 17:42:20 UTC with
`CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=8` and native CPU code generation.
`spin` has Just 1.21, which cannot parse this repository's `group`
attribute, so the identical recipe body was run as
`bash scripts/phase_b_perf_decks.sh`. The checkout's default linker flag
also assumes `mold`, which is absent on `spin`; an environment-only
`RUSTFLAGS='-C target-cpu=native -C symbol-mangling-version=v0'`
selected the installed linker. A preliminary 16-worker run was stopped
before completion after a 10k Helmholtz case became abnormally slow;
a bounded 8-worker probe completed that case in 4.496 s. Neither
incomplete run contributes a published timing.

The full run's direct report lacked SuperLU development headers. A
private overlay supplied matching SuperLU 6.0.1 headers and a linker
symlink for the already-installed 6.0.1 runtime library. The release
package was cleaned and the **direct deck only** rerun from the same
clean source tree, five dense sizes, five sparse grids, and seven
samples per case. The accepted direct report is `PERF-superlu.md`;
the original `PERF.md` is retained as an unavailable-backend diagnostic.
The iterative report is from the completed full deck.

The accepted direct report includes per-case true residuals, raw
seven-sample timings, and exact min/max order-statistic median intervals.
At the 64×64 nonsymmetric convection-diffusion grid (4,096 unknowns),
Sonium simplicial LU took 19.103 ms median (19.062–19.184 ms interval),
and SuperLU took 6.805 ms (6.643–6.880 ms); both solved the same system
with maximum reported residual 4.04e-15. The direct process reached
133,185,536 bytes peak RSS. Missing Apple Accelerate and GPU adapters
remain marked unavailable in the report.

The iterative report has 62 cases, seven setup-and-solve samples each,
eight Rayon workers, and maximum cumulative `VmHWM` 423,344 KiB.
Fifty-four cases converged; the eight nonconverged rows have the same
solver/problem/size identities as the local report and must not be
quoted as equal-error comparisons. Its
`validation.total_comparisons=0` means no external iterative-solver
baseline was run. Selected converged medians and exact min/max median
intervals are:

| Problem and solver | Unknowns | Median ms | Interval ms | True residual |
|---|---:|---:|---:|---:|
| Poisson 2-D, GMRES+AMG | 99,856 | 242.91 | 217.91–256.27 | 8.54e-7 |
| Poisson 2-D, FGMRES+AMG | 99,856 | 219.98 | 215.79–230.88 | 6.86e-7 |
| Helmholtz 2-D complex, GMRES+ILU | 99,856 | 52,210.29 | 51,307.11–53,053.05 | 9.96e-7 |
| Laplacian 3-D, CG+AMG | 97,336 | 295.63 | 284.65–298.35 | 5.25e-7 |

All raw reports, logs, and the source provenance are retained under
ignored `target/phase-b5-spin-1bc2b091/`. The accepted direct and
iterative report SHA-256 hashes are respectively
`d8a05b60e6f7a269e47d28b2305a5ee5a1b6050afd8f6470b10ec89f7565a2d9`
and `ec73386ffc011011f05a46742d08efdf128f040dda1a597203b2f2c7d2634ef7`.
The raw-file `SHA256SUMS` manifest hashes to
`61bdceff1b9b76756229fb2c74e9361a880143d76040a8bea35327661667b292`.
Both hosts were shared with other workloads, so the intervals describe
these runs rather than uncontended hardware baselines.
