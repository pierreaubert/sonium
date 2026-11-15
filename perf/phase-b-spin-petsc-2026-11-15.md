# Phase B5 PETSc comparison on the second CPU class — 2026-11-15

The `spin.local` host has an Intel Core i9-9900K (8 physical, 16 logical CPUs),
125.7 GiB RAM, Linux x86-64, and Rust 1.100.0. A history-free archive of clean,
SSH-signed local revision `e6aedea3` was unpacked into a temporary Git checkout.
Its temporary commit is `6f544d8db6b4cd0e5f940fa846451219b4ca974a`; its tree
`fb58b2f6de7dc477fd79f8e382aa3b0a477c32d2` exactly matches the local
revision. The remote source worktree was clean before and after the runs.

The Sonium release benchmark was built on `spin` with Rust 1.100.0 and
`RUSTFLAGS='-C target-cpu=native -C symbol-mangling-version=v0'`. Sonium and
the repository's PETSc reference both ran inside the same Ubuntu 24.04
container (`sonium-phase-b5-petsc:noble`, image
`sha256:8218e082a54779c0e892f28a9a80bbfc4398d31ade499e115379ac7808d0c422`).
The image contains the Ubuntu PETSc 3.19.6 runtime and Open MPI; it did not
install packages on the host. The PETSc reference was compiled from the
snapshot's `petsc_reference.c` against PETSc 3.19.6 and has SHA-256
`7ffc9d5c47c4cdeb46c24cd6d8045409256b55441f6012159f8f48efe093ceda`.
The container used host networking and IPC for the one-rank MPI runtime.

Both engines solved the same matrix and right-hand side from a zero initial
guess. The benchmark used one Rayon worker, one PETSc MPI rank,
`OMP_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`. Matrix construction and
Matrix Market loading were outside the timed region; preconditioner setup and
the solve were inside. Each arm retained seven independent setup-and-solve
samples. Intervals are the sample minimum and maximum, with 98.44% nominal
order-statistic coverage for the population median. Both arms had to pass an
independently recomputed 1e-6 true relative residual. Sonium uses its AMG;
PETSc uses GAMG, so the table compares matched solver tasks and accuracy,
not identical preconditioner implementations.

| Solver and matrix | Unknowns | Sonium median (interval), ms | PETSc median (interval), ms | Sonium / PETSc | True residual, Sonium / PETSc | Peak process VmHWM, KiB, Sonium / PETSc |
|---|---:|---:|---:|---:|---:|---:|
| GMRES+AMG, 2-D Poisson | 99,856 | 378.590 (377.044–410.418) | 223.489 (223.148–226.133) | 1.694 | 8.542e-7 / 4.646e-7 | 157,616 / 81,464 |
| FGMRES+AMG, 2-D Poisson | 99,856 | 350.647 (342.175–352.792) | 221.765 (221.503–222.431) | 1.581 | 6.855e-7 / 4.646e-7 | 157,892 / 89,364 |
| CG+AMG, 2-D Poisson | 99,856 | 327.070 (316.055–332.056) | 213.081 (212.687–214.765) | 1.535 | 6.617e-7 / 5.902e-7 | 157,940 / 79,908 |
| CG+AMG, 2-D anisotropic diffusion | 99,856 | 327.578 (315.134–330.819) | 172.444 (172.181–177.292) | 1.900 | 2.833e-7 / 4.470e-7 | 157,940 / 79,864 |
| CG+AMG, 3-D Laplacian | 97,336 | 512.487 (499.291–515.169) | 377.491 (376.557–382.956) | 1.358 | 5.252e-7 / 5.364e-7 | 254,760 / 86,936 |
| FGMRES+AMG, 2-D Poisson | 1,000,000 | 5,367.210 (5,298.200–5,395.485) | 2,597.600 (2,591.773–2,614.672) | 2.066 | 4.415e-7 / 5.854e-7 | 1,261,360 / 677,756 |

The 100k deck validator recorded five passed comparisons, zero failed, and
zero warnings. The one-million-unknown deck recorded one passed comparison,
zero failed, and zero warnings. The process memory scopes differ: Sonium's
`VmHWM` is cumulative for the parent benchmark process, whereas PETSc's is
the maximum child-process high-water mark over the seven samples. These
figures describe process footprints, not isolated AMG allocations. The host
was shared with other workloads; the intervals describe these runs rather
than uncontended hardware baselines.

The raw ignored files are under `target/phase-b5-spin-petsc-e6aedea3/`:

- `phase-b5-spin-petsc-amg-100k-clean-e6aedea3.json`, SHA-256
  `8858eb2aacf7dd6bc8745b1f766209c347298a607614f48bfe9ee1f1abd258cc`.
- `phase-b5-spin-petsc-fgmres-amg-1m-clean-e6aedea3.json`, SHA-256
  `e26ac2fd92c0330b13766970071ae4195d7d7133040fe8cac55a4ecf3654fcba`.
- `sonium-phase-b5-spin-petsc-amg-100k.log`, SHA-256
  `a53abf68a12619c0c2020c6339d64572fb96f3da66fbdfe4a809fba436d14f8f`.
- `sonium-phase-b5-spin-petsc-fgmres-amg-1m.log`, SHA-256
  `bbb89492c7f31733866d7bdf9aeb3f7f17a41c5f0488ebd55bc7d3c5f147b2bd`.

The first deck invoked `sonium-benchmark` with `--sizes 100000 --rhs-count 1
--repeats 7 --filter '*/amg/*' --petsc /work/target/petsc_reference`; the
second used `--sizes 1000000 --rhs-count 1 --repeats 7 --filter
fgmres/amg/poisson_2d` with the same PETSc reference. Both wrote ignored
JSON outputs and were run from the same clean snapshot.
