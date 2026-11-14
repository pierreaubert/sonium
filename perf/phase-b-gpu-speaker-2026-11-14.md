# Phase B4 product speaker CPU/CUDA H-matrix comparison — 2026-11-14

The serial speaker sweep can now solve its **caller-assembled** H-matrix on
CUDA. This uses the actual prescribed-velocity TBEM right-hand sides, and
the typed-driver path reuses the operator for every radiation-matrix unit
load and final coupled pressure solve. The CPU builds the H-matrix, block
inverse, right-hand side, and receiver field; compressed matvecs, block
inverse application, and GMRES use CUDA. Every downloaded solution passes
an independent host H-matrix residual check. The exact uncompressed TBEM
sentinel retains the existing speaker policy.

The matched product-size diagnostic used clean revision `f9b53db8`, the
bundled two-way speaker, 20,102 panels, 19 receivers, 200 and 800 Hz,
ACA tolerance `1e-6`, and 16 Rayon workers. CPU and CUDA each ran one
fresh release process. Both arms built a frequency-dependent operator at
each frequency. The CUDA arm retained its Krylov workspace and released
old device factors before each refresh. Timings cover the complete
simulation call, including backend creation, host assembly, upload,
solve, download, and receiver evaluation; mesh generation preceded the
timed call. The receiver-error calculation uses the same pointwise scale
floor as `sweep_scaling` (`max(|p_ref|, 1e-6 max|p_ref|, 1e-30)`).

| Arm | Two-frequency wall | Host operator build | Preconditioner/setup and upload | Setup share | Process VmHWM |
|---|---:|---:|---:|---:|---:|
| CPU H-matrix | 180.620 s | 122.335 s | 0.031 s | 67.75% | 5,380,148 KiB |
| CUDA packed H-matrix | 165.606 s | 127.942 s | 24.259 s | 91.91% | 14,971,192 KiB |

| Frequency | CPU true compressed residual | CUDA host true compressed residual | Maximum complex receiver error |
|---:|---:|---:|---:|
| 200 Hz | 8.870e-8 | 7.794e-8 | 1.298e-8 |
| 800 Hz | 9.977e-8 | 9.374e-8 | 2.639e-8 |

The maximum receiver error was `2.638659e-8`, below the `1e-6` parity
gate. CUDA/CPU wall ratio was `0.917` for these **single** runs. It has
no confidence interval and does not establish a hardware speedup. The
CUDA backend reported 11,455,295,696 host-to-device bytes, 910,040
device-to-host bytes, and 5,830,985,159 bytes at its allocation
high-water mark. The process VmHWM includes host packing/staging and is
not device memory. Only about 7.5 GiB was free on the shared 97.9 GiB GPU
before the run; the session released its allocations after completion.
The 91.91% setup share confirms that B3's broad <15% target remains open.

A separate clean `fd051df1` 1,984-panel, three-frequency check compared
CUDA compressed output against the dense CPU reference and passed with
maximum receiver error `3.015339e-7`. The ignored artifact is
`target/phase-b4-product-cuda-coarse-clean.json` (SHA-256
`46267b0dd747f85fd12aee645062b587e09bccc2659452be57281bed130386b6`).
The clean native test `typed_driver_cuda_hmatrix_matches_cpu_coupling`
passed at 500 and 1,000 Hz on a 2,582-panel typed-driver speaker,
checking receiver pressure, radiation matrix, and loaded electrical
impedance within `1e-4`. It performed six CUDA solves across the two
frequencies. The product-size two-frequency probe used prescribed driver
velocities; the typed-driver test is the direct coupling-path check.

Reproduce the matched product-size pair and fail-closed parity report:

```bash
cargo build --release --locked -p sonium-sim-speaker --features cuda --example sweep_scaling
RAYON_NUM_THREADS=16 target/release/examples/sweep_scaling \
  --phase-b-operator-probe --frequencies 2 --max-frequency 800 \
  --mesh-frequency 5800 --aca-tolerance 1e-6 \
  --output target/phase-b4-product-cpu-20k-parity-clean.json
RAYON_NUM_THREADS=16 target/release/examples/sweep_scaling \
  --phase-b-operator-probe --speaker-cuda-hmatrix --frequencies 2 \
  --max-frequency 800 --mesh-frequency 5800 --aca-tolerance 1e-6 \
  --output target/phase-b4-product-cuda-20k-parity-clean.json
python3 scripts/phase_b_compare_speaker_probes.py \
  target/phase-b4-product-cpu-20k-parity-clean.json \
  target/phase-b4-product-cuda-20k-parity-clean.json \
  --output target/phase-b4-product-cuda-parity-clean.json
```

The ignored CPU, CUDA, and parity JSON SHA-256 hashes are respectively
`ef56f84d6e614376dd5b3597a50e0667c482186a5df102f61a070a86c94c2566`,
`6a4970fa1900b6180866f173a1d8ff18026d08c41c43399eb38d9391f8c1ab13`,
and `1bde5792d25ee4255d8974fee513b866f045dbc71fb8afd01819fc6a92235ec8`.

The first clean product-size 24-frequency CUDA sweep completed at revision
`1875897f` (20,102 panels, 19 receivers, 200–1,750 Hz, ACA tolerance
`1e-6`, 16 Rayon workers). Its built-in 1,984-panel, three-frequency
dense/compressed receiver check passed at `2.295e-7` maximum relative
error against the `1e-6` limit. All 24 product compressed solves passed
their independently recomputed host residual gate; the largest logged
host residual was `9.950e-8`. The scheduled exact uncompressed TBEM
sentinels at frequencies 10 and 20 passed at `1.168e-7` and `9.987e-8`.
The report records `accepted=true`, `status=complete`, full-sweep wall
`1,905.336 s`, operator build `1,401.563 s`, CUDA preconditioner setup
and upload `181.104 s`, setup share `83.06%`, and cumulative process
`VmHWM` `15,720,712 KiB`. These are one shared-host run's measurements,
not a CPU/GPU speedup estimate. The raw JSON and log are ignored files
`target/phase-b4-product-cuda-20k-24freq-1875897f.{json,log}` with
SHA-256 hashes `6dee0629004db29bea31740b13c7d2c0d9c1f1f5c71c678159d8f93910ff94e8`
and `cd6b610d850c28920f72680df84be0aff12045619d9ff309422d4541947c27d3`.
The first report did not copy the full sweep's CUDA transfer and
allocation counters from its provenance into JSON. The clean rerun at
`561f0651` did: `accepted=true`, `status=complete`, 24 product frequencies,
full-sweep wall `1,850.803 s`, operator build `1,348.956 s`, preconditioner
setup and upload `183.804 s`, and setup share `82.82%`. Its coarse
dense/compressed check passed at `2.295e-7`, and both exact uncompressed
sentinels passed at `1.168e-7` and `9.987e-8`; all product host residuals
remained below `1e-7`. Process `VmHWM` was `15,832,332 KiB`. The copied
full-sweep CUDA counters report peak allocation `5,924,972,039 bytes`,
staging peak `80,412 bytes`, host-to-device `137,635,474,120 bytes` in
479 operations, device-to-host `10,915,744 bytes` in 4,076 operations,
and device-to-device `1,448,932,320 bytes` in 8,529 operations. The
allocation snapshot was taken before device teardown, so its live-byte
field is not a post-teardown leak measurement. The ignored JSON and log
`target/phase-b4-product-cuda-20k-24freq-561f0651.{json,log}` have SHA-256
hashes `0bc01822d1999358f62448d0b19bee767083790f5c6a543a83f63a3f0448a210`
and `f62af641cb34f5461f14fc4b1161bc7491d4562445bfe369938f92481015f911`.
Both full runs are single shared-host measurements; no 24-frequency
CPU/GPU speedup follows from them.

Seven matched two-frequency product probes then ran from clean revision
`561f0651` with one immutable release binary, 20,102 panels, 200/800 Hz,
ACA tolerance `1e-6`, and 16 Rayon workers. Each arm was a fresh process.
The arm order alternated by pair (CPU first in odd pairs, CUDA first in
even pairs). All seven parity reports passed the `1e-6` receiver limit;
each reported maximum relative receiver error `2.638659e-8`. Every host
true residual gate passed. Wall time includes host assembly and all CUDA
setup, transfers, solves, and receiver evaluation.

| Pair | CPU wall (s) | CUDA wall (s) | CUDA/CPU |
|---:|---:|---:|---:|
| 1 | 167.979 | 133.856 | 0.7969 |
| 2 | 167.144 | 132.977 | 0.7956 |
| 3 | 165.218 | 136.867 | 0.8284 |
| 4 | 164.843 | 133.127 | 0.8076 |
| 5 | 167.143 | 133.988 | 0.8016 |
| 6 | 164.343 | 132.810 | 0.8081 |
| 7 | 165.817 | 133.326 | 0.8041 |

The paired median CUDA/CPU ratio is `0.8041`; the exact seven-sample
min/max order-statistic interval is `0.7956–0.8284` (nominal 98.44%
coverage under independent samples). Arm medians are 165.817 s CPU and
133.326 s CUDA. The maximum CPU/CUDA process `VmHWM` values were
5,421,096/15,080,048 KiB. Each CUDA probe reported 11,455,295,696
host-to-device bytes and at most 5,830,985,159 live CUDA allocation
high-water bytes. The shared GPU also hosted unrelated workloads: two
CUDA launch attempts failed during allocation when that workload consumed
the remaining free memory. Those failed launches are retained as `*-oom.log`
and excluded from the seven complete pairs; the matching CPU arm for pair
3 was rerun next to its successful CUDA arm. This interval describes this
shared-host campaign, not an isolated-machine guarantee.

The ignored raw artifacts are under
`target/phase-b4-product-20k-repeats-561f0651/`. `SHA256SUMS` lists the
21 accepted CPU, CUDA, and parity JSON files and has SHA-256
`d34e85b95977f01c5c887211b672d92b49617536a1b7c080486265c6b2fa60d9`.

The two-frequency pairs and 2,582-panel typed-driver test above establish
product receiver and coupling parity. A ≥100k-panel BEM run remains
unmeasured. The separate FEM B4
comparison covers assembled 110,592- and 1,000,000-DOF matrices with
seven samples.
