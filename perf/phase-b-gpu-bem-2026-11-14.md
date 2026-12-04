# Phase B4 compressed BEM CPU/CUDA sweep diagnostic — 2026-11-14

This is a **rigid-sphere scattering size proxy**, not the product speaker
with typed driver coupling and prescribed-driver loading. The product
speaker uses a separate H-matrix solve path. This probe exercises the
compressed BEM frequency refresh and measures the entire solve path.
It does not establish the product-speaker B4 acceptance result.

Host: RTX PRO 6000 Blackwell workstation, 16 Rayon threads. The source
tree was clean for each run. Both arms used the same 5,120-panel sphere
and frequencies 200 and 400 Hz. Mesh creation was outside the timed
region. Each CPU frequency built and solved a fresh H-matrix. The GPU
arm kept one CUDA session and refreshed its frequency-dependent host
H-matrix and device factors between frequencies. GPU total includes
backend initialization, host H-matrix construction, uploads, Krylov
solves, and surface-pressure downloads. CPU and GPU solutions passed
the example's 1e-5 relative surface-pressure parity gate; GPU
compressed relative residuals passed 1e-6 at both frequencies.

| CUDA representation | Clean revision | CPU total | GPU total | GPU host build + upload, 200 / 400 Hz | GPU solve, 200 / 400 Hz | Max CPU/GPU surface relative L2 |
|---|---|---:|---:|---:|---:|---:|
| Unpacked H-matrix | `85a0f3e3` | 185.973 s | 237.331 s | 82.113 / 92.159 s | 32.218 / 30.496 s | 1.037e-6 |
| Packed H-matrix | `8a5fd3fb` | 175.524 s | 166.374 s | 78.649 / 87.021 s | 0.175 / 0.156 s | 1.037e-6 |

| CUDA representation | Host-to-device bytes, 200 / 400 Hz | Device allocation operations, 200 / 400 Hz | Live device allocation bytes, 200 / 400 Hz | Compressed residual, 200 / 400 Hz | Cumulative process VmHWM |
|---|---:|---:|---:|---:|---:|
| Unpacked | 1,094,693,252 / 1,120,997,552 | 885,287 / 884,669 | 1,100,595,983 / 1,127,146,059 | 6.655e-7 / 7.983e-7 | 2,021,428 KiB |
| Packed | 508,856,780 / 518,112,860 | 99 / 21 | 518,196,135 / 527,854,871 | 6.655e-7 / 7.983e-7 | 2,076,756 KiB |

The two packed GPU solves took 0.331 s together, versus 62.714 s
unpacked. The packed path substantially reduced allocation operations
and transfers without changing the measured pressure or compressed
residual. End-to-end improvement is smaller because host H-matrix
reconstruction and upload still occur at each frequency. These are
single, sequential runs on a shared host; the wall times have no
confidence interval and are not a hardware speedup claim. `VmHWM` is
the whole process high-water mark, including the earlier CPU arm, so it
is not GPU-only memory. Device live allocation bytes describe the
CUDA allocator's retained allocations after each frequency, not GPU
peak memory.

Reproduce at the indicated revisions on a CUDA-capable host:

```bash
PHASE_B_GPU_SUBDIV=4 PHASE_B_GPU_FREQUENCIES=200,400 \
  PHASE_B_GPU_OUTPUT=target/phase-b-cuda-hmatrix-sphere-5k-clean.json \
  RAYON_NUM_THREADS=16 RUSTUP_TOOLCHAIN=1.99.0 cargo run --release --locked --features cuda \
  -p sonium-bem --example phase_b_cuda_hmatrix_sweep
PHASE_B_GPU_PACKED=1 PHASE_B_GPU_SUBDIV=4 \
  PHASE_B_GPU_FREQUENCIES=200,400 \
  PHASE_B_GPU_OUTPUT=target/phase-b-cuda-hmatrix-sphere-5k-packed-clean.json \
  RAYON_NUM_THREADS=16 RUSTUP_TOOLCHAIN=1.99.0 cargo run --release --locked --features cuda \
  -p sonium-bem --example phase_b_cuda_hmatrix_sweep
```

The ignored raw JSON artifacts are
`target/phase-b-cuda-hmatrix-sphere-5k-clean.json` (SHA-256
`5121d8720c0bcb7eac1841ed829338bb1a12bee5cddc01733c46305a575db834`)
and `target/phase-b-cuda-hmatrix-sphere-5k-packed-clean.json` (SHA-256
`32e35e7df1ea377c889d6a6049c8cb21e66ca1c16f2ffff830f29fe2298370fc`).

Both unpacked and packed 20,480-panel attempts completed their CPU arms
but stopped during the first CUDA frequency with
`CUDA_ERROR_OUT_OF_MEMORY`; neither wrote a JSON report. The GPU had
7,471 MiB free of 97,887 MiB because of another live workload, as
measured after the packed attempt. These failures do not establish an
intrinsic size limit. The packed attempt's ignored log is
`target/phase-b-cuda-hmatrix-sphere-20k-packed-clean.log` (SHA-256
`f008eb88e0e8384c7a4b3edf369d728c2b80425112f6bdc70891229d56d64aa9`).

## 100,000-panel physical MLFMM scale follow-up

The new `phase_b_cuda_mlfmm_sphere` probe uses a conforming, closed
100,000-Tri3-panel sphere of radius 0.5 m with rigid scattering at 400 Hz.
This is a physical BEM operator, not the product speaker. On the Threadripper
PRO 3995WX host, a clean release run at `9488922a` (Rust 1.100.0,
16 Rayon workers, 80 GiB virtual-memory cap) used GMRES at tolerance 1e-6
with explicit surface-mass preconditioning. Mesh generation was outside the
CPU solve timer. The single CPU arm completed in **179.243 s** and reached
**30,938,612 KiB** process `VmHWM`; the mesh took another 23.357 s.
The ignored JSON report is
`target/phase-b4-mlfmm-100000-panel-400hz-cpu-compact-clean-9488922a.json`
(SHA-256 `51f53b0725b6f56a024efa0208b7fc590db0b986f88024150262d9e4f5613802`).
It records `worktree_clean: true`, `gpu_measurement: false`, and
`diagnostic_only: true`. The CPU solver checks convergence and recomputes
the compressed-operator residual, but this report does not expose its
numeric residual. No repeated timing interval or 100,000-panel CPU/GPU
ratio is established.

The same source tree was transferred to `spin.local` as a signed,
single-commit snapshot (`96cbe6df`; tree
`ae01343c35d39f4d341c71a96f5b2c69c874f9d8`, identical to local
`da032ba7`). The clean i9-9900K run used Rust 1.100.0, eight Rayon workers,
the same 80 GiB virtual-memory cap and surface-mass preconditioner, and
`RUSTFLAGS="-C target-cpu=native"` with the system `cc` linker because this
host has no `mold`. The CPU arm took **383.864 s**, with **30,473,724 KiB**
process `VmHWM`; mesh generation took another 17.940 s outside the timer.
Its ignored copied JSON report is
`target/phase-b4-mlfmm-100000-panel-400hz-cpu-spin-clean-da032ba7.json`
(SHA-256 `81d4527eb5795fedb031fd5e86db60f4fa5960416f7f0dda3c8e48e62d74c269`).
The remote checkout was clean and the result records `gpu_measurement: false`
and `diagnostic_only: true`. These two single CPU samples have different
processor classes and worker counts; they do not yield a CPU speedup
estimate or a GPU/CPU ratio.

Before `9488922a`, nonleaf MLFMM T/S transfers were stored as dense
`P × (children·P)` matrices even though only one diagonal phase per child
is used. A bounded 400 Hz diagnostic rose from 13,431,416 KiB RSS after
near-field assembly to 82,637,076 KiB during T-matrix assembly, then hit
its 80 GiB virtual-memory cap. The fix retains the already-computed compact
M2M/L2L phase plans and omits redundant dense fallbacks when their combined
estimate exceeds 256 MiB. Focused CPU forward, transpose, Hermitian, and
selected-row actions match the dense representation; a native CUDA solve
from a manually compacted small hierarchy passes its host-operator residual
check. The dirty phase-trace log is
`target/phase-b4-mlfmm-100000-panel-400hz-cpu-compact-dirty.log`
(SHA-256 `5821ed2a98a3d94ce7896b7d805afc86b9713693fdd40776b39486c95af3dbcc`).

Other bounded ≥100k preflights produced no solve report: a 101,400-panel
Quad4 H-matrix 200 Hz arm exhausted a 150 GiB virtual-memory cap; a
100,000-panel Tri3 MLFMM 200 Hz arm failed to allocate near-field CSR
storage under an 80 GiB cap; 400 and 600 Hz Tri3 arms before the compact
transfer fix also exhausted 80 GiB. The tree-only probe estimated 50.76 GB
of near coefficients at 200 Hz, 12.80 GB near plus 14.92 GB translation
diagonals at 400 Hz, and 6.04 GB near plus 44.48 GB diagonals at 600 Hz.
These are lower bounds that exclude preconditioners, workspaces, copies,
and allocation overhead. The failed arms are listed in `INVALID_ARMS.md`.

A separate clean 1,000-panel CPU/CUDA smoke at `88654772` used the same
physical mesh family at 200 Hz. Its surface-pressure relative L2 difference
was 9.998e-7, and the GPU compressed relative residual was 4.671e-7.
CPU total was 4.563 s; GPU total was 5.771 s including backend init,
host build, upload, solve, and download. The GPU arm transferred
368,728,764 bytes host-to-device and 22,516 bytes device-to-host and
retained 370,340,659 bytes of live device allocations. This is one
diagnostic sample. The ignored JSON report is
`target/phase-b4-mlfmm-1000-panel-cpu-gpu-mass-clean-88654772.json`
(SHA-256 `1233ea12269b46f37ee48d0495ff3717ef2d3c2080d09de35455f9c37203f676`).

The shared RTX PRO 6000 still had only 7,469 MiB free of 97,887 MiB;
another workload used 89,873 MiB. That November run ended before the 100,000-panel CUDA measurement. The 1,000-panel device allocation is not a reliable
extrapolation of the larger case.

Reproduce the clean CPU preflight at `9488922a`:

```bash
ulimit -v 83886080
PHASE_B_MLFMM_THETA=201 PHASE_B_MLFMM_PHI=250 \
  PHASE_B_MLFMM_FREQUENCY_HZ=400 \
  PHASE_B_MLFMM_CPU_MASS_PRECONDITIONER=1 PHASE_B_MLFMM_CPU_ONLY=1 \
  PHASE_B_MLFMM_OUTPUT=target/phase-b4-mlfmm-100000-panel-400hz-cpu.json \
  RAYON_NUM_THREADS=16 cargo run --release --locked --features cuda \
  -p sonium-bem --example phase_b_cuda_mlfmm_sphere
```

## Packed MLFMM on the 10,000-panel rigid sphere (2026-12-04)

Each row is one clean CPU/CUDA pair on the Threadripper PRO 3995WX with
eight Rayon workers and the RTX PRO 6000. Both arms use the same 0.5 m
equal-area Fibonacci sphere with nominal resolution (51, 100), constant Tri3 basis,
and a relative solve tolerance of 1e-6. CPU uses surface-mass scaling
and CUDA uses leaf-block Jacobi. GPU wall time includes backend setup,
host assembly, upload, solve, certification and pressure download.

| Revision | Hz | Packed coefficients | CPU s | GPU s | Live GPU bytes | H2D bytes | D2H bytes | Relative pressure L2 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `1b9dfd42` | 400 | f64, shared M2L | 16.537 | 23.717 | 1,134,952,375 | 1,095,896,100 | 205,492 | 9.2443e-7 |
| `8da0098d` | 400 | f64, compact interlevel phases | 16.355 | 21.515 | 966,726,951 | 927,670,676 | 205,492 | 9.2443e-7 |
| `6c7a97ae` | 600 | f32, host f64 correction | 29.519 | 40.695 | 714,324,095 | 653,166,012 | 689,560 | 4.7538e-7 |

Both 400 Hz solves reached a device residual of 8.130e-7. The initial
600 Hz rounded-coefficient trial missed the original host operator's
1e-6 residual target at 2.519e-5. The corrected run used 31 GPU iterations
in total and one host f64 defect correction, obtaining a host residual of
4.062e-8. Peak process VmHWM was 18,449,372 KiB on that run. The 600 Hz
GPU arm stages the RHS and pressure through host memory and includes
those transfers and host actions in its totals.

Raw report SHA-256 digests in table order are
`de74e37f8a3391b56fd1d988b8c1859ee5fec133411401a2b6a9dd8f7d3e51ab`,
`2391cdbfb6e5e446437a26da0fb0ba6b1b4ab8d63985bcb445afe34df06c98f5`,
and `acdf6628514aaeb80222bc2f3f38d2512de0c24298a3e110fae8b3c0165b0ff4`.

## 100,000-panel matched CPU and hybrid CUDA solve (2026-12-04)

Clean revision `86d88e66` solved a 0.5 m rigid sphere at 600 Hz on the
Threadripper PRO 3995WX and RTX PRO 6000. Both arms used the same 100,000
physical Tri3 panels, incident field and full-precision MLFMM target
of 1e-6. The CPU used surface-mass preconditioning with 16 Rayon workers.
CUDA used leaf-block Jacobi, resident GMRES vectors, f32 coefficient
storage and f64 arithmetic. It transferred pressure and RHS data to the
host for f64 residual certification and applied one defect correction.
The CUDA wall time includes these host actions and all transfers. Shared
mesh generation took 28.716 s outside the timed arms.

| Quantity | Matched result |
|---|---:|
| CPU wall | 117.911 s |
| Hybrid CUDA wall | 190.781 s |
| Hybrid CUDA / CPU wall | 1.618 |
| CUDA init / assembly and upload / solve / final download | 0.341 / 162.552 / 27.872 / 0.016 s |
| Total CUDA GMRES iterations | 49 |
| Final device inner residual / independent host f64 residual | 7.968e-8 / 1.879e-7 |
| CPU/GPU relative pressure L2 | 7.650e-7 |
| H2D / D2H | 6,073,757,068 / 6,821,816 bytes |
| Live device allocation / pool high water | 6,597,906,371 / 6,551,457,048 bytes |
| CPU-only / cumulative process VmHWM | 55,231,828 / 120,343,916 KiB |

The 100,000-panel preparation on `6c7a97ae` exhausted device memory.
The measured revision reuses index lists for common clusters and stores
row metadata in 32 bits when every value fits. Identical cluster
displacements share the CPU computation of their translation diagonal.
At 10,000 panels the new 600 Hz comparison used 598,886,159 live GPU
bytes and 537,728,076 H2D bytes, with the same host residual to four
significant digits. The 100,000-panel result is one end-to-end pair on
a shared machine. The measured GPU arm was slower than the CPU arm.

```sh
PHASE_B_MLFMM_THETA=201 PHASE_B_MLFMM_PHI=250 PHASE_B_MLFMM_FREQUENCY_HZ=600 \
PHASE_B_MLFMM_BATCHED=1 PHASE_B_MLFMM_COEFFICIENTS=f32 \
PHASE_B_MLFMM_DEVICE_CAP_BYTES=7280000000 PHASE_B_MLFMM_CPU_MASS_PRECONDITIONER=1 \
PHASE_B_MLFMM_OUTPUT=target/packed-100000.json RAYON_NUM_THREADS=16 \
cargo run --release --locked --features cuda -p sonium-bem --example phase_b_cuda_mlfmm_sphere
```

SHA-256 of the 100,000-panel report is
`12fd8594e5bc82e7538d0ef9a86dc7330ea5aae5f9db94b1b61afcefba540c36`.
The 10,000-panel report has SHA-256
`4340639ea163562b7218079f9cd264821e83314e62a070d58f1c196f656f9030`.
