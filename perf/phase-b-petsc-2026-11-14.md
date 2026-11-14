# Phase B5 external solver comparison — 2026-11-14

These are two clean-commit, equal-error PETSc comparisons on `horn.home`, an
AMD Ryzen Threadripper PRO 3995WX host. The 97,336-unknown run used clean
revision `f5b5295b`; the 1,000,000-unknown run below used clean revision
`989af1d4`. In the first comparison, release Rust 1.99.0 and PETSc 3.19.6
solved the same 97,336-unknown, 668,656-nonzero 3-D Laplacian with CG and AMG, a right-hand
side of ones, a zero initial guess, and a 1e-6 true relative residual limit.
PETSc used one MPI rank. The matched run set `RAYON_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`.

Both arms had seven setup-and-solve samples. The interval is the sample
minimum and maximum, with 98.44% nominal order-statistic coverage for the
population median under independent continuous samples. Matrix construction,
RHS generation, and PETSc Matrix Market loading were outside each timed
region; AMG setup and the solve were inside. The residuals below are
independently checked true relative residuals. PETSc now uses the
unpreconditioned norm for stopping and recomputes `||b−Ax||/||b||` after
`KSPSolve`; the benchmark validator requires both arms to pass 1e-6.

| Arm | Workers / ranks | Median total (ms) | Median interval (ms) | Setup / solve at median (ms) | True residual | Process VmHWM (KiB) |
|---|---:|---:|---:|---:|---:|---:|
| Sonium CG+AMG | 1 Rayon worker | 584.412 | 579.097–660.813 | 448.798 / 135.615 | 5.252e-7 | 260,076 |
| PETSc CG+GAMG | 1 MPI rank | 434.273 | 433.024–439.352 | 370.457 / 63.816 | 5.364e-7 | 101,216 |

The matched one-worker median ratio Sonium/PETSc is **1.346** on this case.
The intervals do not overlap. Sonium's `VmHWM` is the cumulative parent
benchmark process high-water mark; PETSc's value is the maximum of seven
separate child-process high-water marks. Treat these memory figures as
process-footprint diagnostics, not an isolated AMG allocation ratio.

For the production-style parallel setting, the same clean commit was also
measured with `RAYON_NUM_THREADS=16`: Sonium median 376.527 ms, interval
370.384–568.640 ms, true residual 5.250e-7, cumulative parent `VmHWM`
558,228 KiB. The PETSc arm remained one MPI rank (median 522.673 ms,
interval 519.052–529.529 ms, true residual 5.364e-7, child `VmHWM`
109,256 KiB). That row shows parallel Sonium behavior and is not a
matched-thread speed comparison.

Reproduction, after `just bench-petsc-build` on a host with PETSc and MPI:

```bash
ITERATIVE_PERF_PETSC="$PWD/target/petsc_reference" \
  ITERATIVE_PERF_SIZES=100000 ITERATIVE_PERF_FILTER='cg/amg/laplacian_3d' \
  ITERATIVE_PERF_REPEATS=7 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 bash scripts/iterative_solver_perf.sh \
  target/phase-b5-petsc-100k-one-worker-clean.json
```

Raw ignored reports:

- `target/phase-b5-petsc-100k-one-worker-clean.json`, SHA-256
  `976a7f4f66f50f1ae193252cbc3b197ca4bd5755e27662559919e026956fcfdd`.
- `target/phase-b5-petsc-100k-seven-clean.json`, SHA-256
  `7dc43eeec65f5f6df31708964fd234f44c7d5a1167d43d8d4f248f7398656c07`.

## 1,000,000-unknown follow-up

At clean revision `989af1d4`, the same local one-worker/one-rank setup
ran seven samples per arm on a 1,000,000-unknown, 6,940,000-nonzero
3-D Laplacian. Both arms passed the independently recomputed 1e-6 true
relative residual gate; the validator recorded one passed comparison.
The timed scope and median-interval convention match the 97,336-unknown
case above. Open MPI needed local access outside the filesystem sandbox
for its shared-memory setup; no source or data was transferred to another
machine.

| Arm | Workers / ranks | Median total (ms) | Median interval (ms) | Setup / solve at median (ms) | True residual | Process VmHWM (KiB) |
|---|---:|---:|---:|---:|---:|---:|
| Sonium CG+AMG | 1 Rayon worker | 7,467.658 | 7,343.092–7,748.316 | 5,849.035 / 1,618.624 | 5.486e-7 | 2,119,660 |
| PETSc CG+GAMG | 1 MPI rank | 5,664.037 | 5,612.078–6,339.492 | 4,786.911 / 877.125 | 3.672e-7 | 562,520 |

The matched median ratio Sonium/PETSc is **1.318**. The conservative
ratio range from the opposite sample extremes is 1.158–1.381. This is
one matrix family on one host, with no machine-to-machine interval.
The Sonium `VmHWM` is cumulative parent-process memory; PETSc's is the
largest child-process high-water mark across the seven samples.

Reproduce from revision `989af1d4` after `just bench-petsc-build`:

```bash
RUST_LOG=warn ITERATIVE_PERF_PETSC="$PWD/target/petsc_reference" \
  ITERATIVE_PERF_SIZES=1000000 \
  ITERATIVE_PERF_FILTER='cg/amg/laplacian_3d' \
  ITERATIVE_PERF_REPEATS=7 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 RUSTUP_TOOLCHAIN=1.99.0 \
  bash scripts/iterative_solver_perf.sh \
  target/phase-b5-petsc-1m-one-worker-complete-clean.json
```

The ignored JSON report has SHA-256
`26bf2f346140bd3a01b9519c9d02f5a12e4fdbf3364e2d9d9e26ed96cddf028a`.
An earlier sandboxed attempt emitted only a Sonium row because Open MPI
could not initialize. Revision `989af1d4` changes the benchmark to exit
unsuccessfully if a requested PETSc arm is missing. The sandboxed
Sonium-only JSON is not an external comparison and must not be quoted.

## 99,856-unknown FGMRES+AMG follow-up

At clean revision `d6b8047d`, the same host ran seven samples per arm
on a 99,856-unknown, 498,016-nonzero 2-D Poisson matrix. Sonium used
one Rayon worker and PETSc one MPI rank. Both passed the 1e-6 true
relative residual gate; the validator recorded one passed comparison.
The timing scope and interval convention are the same as above.

| Arm | Median total (ms) | Median interval (ms) | Setup / solve at median (ms) | True residual | Process VmHWM (KiB) |
|---|---:|---:|---:|---:|---:|
| Sonium FGMRES+AMG | 381.639 | 379.175–422.609 | 215.658 / 165.980 | 6.855e-7 | 150,888 |
| PETSc FGMRES+GAMG | 240.656 | 237.254–246.730 | 168.400 / 72.256 | 4.646e-7 | 103,576 |

The matched median ratio Sonium/PETSc is **1.586**. The conservative
ratio range from the opposite sample extremes is 1.537–1.781. The
same parent-versus-child `VmHWM` scope applies. Reproduce from
revision `d6b8047d`:

```bash
RUST_LOG=warn ITERATIVE_PERF_PETSC="$PWD/target/petsc_reference" \
  ITERATIVE_PERF_SIZES=100000 \
  ITERATIVE_PERF_FILTER='fgmres/amg/poisson_2d' \
  ITERATIVE_PERF_REPEATS=7 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 RUSTUP_TOOLCHAIN=1.99.0 \
  bash scripts/iterative_solver_perf.sh \
  target/phase-b5-petsc-fgmres-amg-100k-one-worker-clean.json
```

The ignored JSON report has SHA-256
`675f29d57772ed3546663841e4055b48522bce59b1280cee93675e6efd490b64`.

These remain focused local external baselines, not the second-machine
canonical deck or an external baseline for every solver family.
