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
