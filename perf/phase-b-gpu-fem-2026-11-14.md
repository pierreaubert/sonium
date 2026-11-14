# Phase B4 assembled FEM CPU/CUDA comparison — 2026-11-14

Clean source revision: `f150e714c23f3aef8925fc0e0ac9d12aa4ba942b`.
Host: RTX PRO 6000 Blackwell workstation; 16 Rayon threads. The Linux
sandbox did not expose `/dev/nvidia*`, so the already-built benchmark
binary ran with direct local GPU access. Both source trees were clean.

The fixture is a tetrahedrally assembled 3-D P1 Laplacian with symmetric
Dirichlet elimination. CPU and GPU receive the same CSR matrix and RHS,
start from zero, use CG+AMG at relative tolerance `1e-8`, and recompute
the relative residual on the host after each solve. Seven samples were
collected per backend. End-to-end time includes mesh and matrix assembly;
GPU time also includes backend creation, host preconditioner setup, CSR
upload, RHS upload, device solve, and solution download. `VmHWM` is the
whole-process high-water mark across both backend arms.

| P1 DOFs | Nonzeros | CPU median end-to-end | GPU median end-to-end | GPU/CPU | Conservative ratio range | Max true residual CPU/GPU | Process VmHWM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 110,592 | 1,604,158 | 4.569 s | 5.589 s | 1.223 | 1.160–1.261 | 7.09e-9 / 7.44e-9 | 1,693,120 KiB |
| 1,000,000 | 14,761,198 | 45.635 s | 42.850 s | 0.939 | 0.926–0.957 | 9.94e-9 / 6.40e-9 | 9,868,480 KiB |

The range divides the minimum and maximum GPU end-to-end samples by the
opposite CPU extremes. Each seven-sample min/max interval has 98.44%
nominal population-median coverage under independent sampling; the
ratio range has at least 96.875% nominal joint coverage by the union
bound. These are intervals on repeated runs, not a model of machine-to-
machine variability.

| P1 DOFs | Assembly | GPU backend setup | CPU median solve | GPU median session setup | GPU median `solve_host` | GPU RHS upload / solution download | Max CPU/GPU solution difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 110,592 | 2.895 s | 1.796 s | 1.674 s | 0.855 s | 0.043 s | 884,736 / 884,736 bytes | 7.09e-10 |
| 1,000,000 | 28.251 s | 0.331 s | 17.384 s | 13.699 s | 0.571 s | 8,000,000 / 8,000,000 bytes | 4.38e-10 |

The GPU residency report says: operator, preconditioner application,
and Krylov workspace are device-resident; AMG preconditioner setup is
host work. The 110k case is slower on GPU end-to-end because backend and
session setup exceed the solve-time gain. The 1M case is modestly faster
end-to-end under this scope.

Reproduce from the named revision on a machine with a visible CUDA device:

```bash
RAYON_NUM_THREADS=16 cargo run --release --locked -p sonium-fem --features cuda --example phase_b_gpu_fem_compare -- 47 7 > target/phase-b-gpu-fem-110k-7-clean.json
RAYON_NUM_THREADS=16 cargo run --release --locked -p sonium-fem --features cuda --example phase_b_gpu_fem_compare -- 99 7 > target/phase-b-gpu-fem-1m-7-clean.json
```

The ignored raw JSON files have SHA-256 digests
`5678322c3ae7ac34459cb8092346f07c491ec2bc898f0656187c3522e4c1f6d7`
and `17f8aafaa4c205a5c81ba53bf52e27b97b28ba60837ae8758d5552b4a48a2651`,
respectively. Their fixture digests are
`4ac9b2c2543b9e7a1064c4e91adbad82d7150270e0a8ab592c5b5abade49127e`
and `656a97c1fdaa8efde398d2510e81292cf05b6bcdc013b9b342db0eaf05e9a81f`.
