# Phase B3 full speaker setup probe on the second CPU class — 2026-11-15

The `spin.local` host has an Intel Core i9-9900K (8 physical, 16 logical
CPUs), 125.7 GiB RAM, Linux x86-64, and Rust 1.100.0. A history-free archive
of clean, SSH-signed local revision `5d19cb7b` was unpacked into a temporary
checkout. Its temporary commit `bc63be30e5e1c6d5bd15137ee369e077fd7b618e`
also has a verified SSH signature. The temporary commit's tree
`765576ef2b514dd541fe9fb0e17a4227199eca60` exactly matches the local
revision. The remote worktree was clean for the probe.

The release `sweep_scaling` operator probe ran 24 frequencies from 200 to
800 Hz on the 20,102-panel physical speaker mesh, with eight Rayon workers,
ACA tolerance `1e-6`, and the opt-in hierarchical target partition. The
command used `RUSTFLAGS='-C target-cpu=native -C symbol-mangling-version=v0'`
to select the available linker on `spin`:

```sh
RAYON_NUM_THREADS=8 cargo run --release --locked -q -p sonium-sim-speaker \
  --example sweep_scaling -- --phase-b-operator-probe --frequencies 24 \
  --max-frequency 800 --mesh-frequency 5800 --aca-tolerance 1e-6 \
  --hierarchical-targets --output target/phase-b3-spin-24freq-hier-5d19cb7b.json
```

| Measure | Result |
|---|---:|
| Full sweep wall | 2,800.014 s |
| Operator build | 2,114.892 s |
| H-matrix preconditioner build | 0.180 s |
| Setup share lower bound | **75.538%** |
| Peak H-matrix allocation | 3,394,576,960 bytes |
| Process peak `VmHWM` | 3,625,208 KiB |
| Maximum of 24 logged true relative residuals | 9.997e-8 |

All 24 compressed solves passed their `1e-7` true-residual check. The two
additional exact uncompressed TBEM checks in the log were 1.587e-7 and
1.095e-7. The output marks this operator probe `diagnostic_only` and
`accepted: false`; it does not replace the separate dense/compressed receiver
parity check. The measured setup lower bound is five times the B3 target of
less than 15%, so the broad setup acceptance remains unmet. This is one run
on a shared host, without a timing interval or cross-machine speedup claim.

Ignored local copies of the raw output:

- `target/phase-b3-spin-24freq-hier-5d19cb7b.json`, SHA-256
  `a87aa06bc47ec93f55d5eb349011734ad9d102df2f4e6dbc8e4e9d5b10d8fa93`.
- `target/phase-b3-spin-24freq-hier-5d19cb7b.log`, SHA-256
  `dc442b77ceba19d523542bb04c5b714aa0e2f8d3c170fabcde34150593cc0267`.
