# Sonium QA test ownership

The migration places 912 of the original 1,040 executable checks under their owning crates, including all 167 `qa-solvers-*` commands. The 128 executables in `sonium-qa` cover shared references, cross-crate checks and combined release reports. Of 99 original integration-test targets, 80 moved intact, one reused the FFT crate’s existing FFTW test, four split across packages and 14 stayed in QA.

The [complete test map](test-ownership.csv) records paths before and after the move. `owner_sources` gives current paths relative to the workspace root. The original QA-relative path, action, Cargo settings, release IDs and existing test implementation are retained for comparison.

## Inventory

| Original target | Move | Reuse existing owner test | Split | Keep in QA | Total |
|---|---:|---:|---:|---:|---:|
| Cargo binary | 851 | 61 | 13 | 115 | 1,040 |
| Cargo integration test | 80 | 1 | 4 | 14 | 99 |
| **Total** | **931** | **62** | **17** | **129** | **1,139** |

Counts refer to the original Cargo targets. A binary can emit several case IDs, and a test file can contain many assertions. The main validation manifest has 859 cases across 826 binaries. The map also covers the 214 binaries outside that manifest and all 12 test cases in the audio manifest.

The CSV separately inventories all 151 examples, the QA library and its modules, 263 included binary modules, and 18 Python evidence scripts. Embedded unit tests follow the containing source. The 55 tests inside the mixed `tests/qa_contract.rs` also have individual rows. These entries add no targets to the totals above. External decks, goldens and oracle scripts are fixtures for the mapped cases.

## Destinations

The last two columns count whole targets. Each mixed target appears once in the split row. The package `sonium-roomsim` lives in `crates/sonium-wasm`.

| Destination package | Binaries | Integration tests |
|---|---:|---:|
| `sonium-fem` | 302 | 60 |
| `sonium-bem` | 195 | 5 |
| `sonium-solvers` | 171 | 1 |
| `sonium-compute` | 37 | 0 |
| `meshlang-compiler` | 31 | 0 |
| `sonium-sim-propellers` | 29 | 0 |
| `sonium-sim-room` | 27 | 0 |
| `sonium-sim-pcfan` | 23 | 0 |
| `sonium-sim-speaker-modeling` | 20 | 2 |
| `sonium-sim-structural-mechanics` | 22 | 0 |
| `sonium-wave` | 18 | 1 |
| `sonium-audio` | 0 | 10 |
| `meshlang-ast` | 6 | 0 |
| `sonium-mesher` | 6 | 0 |
| `sonium-sim-speaker` | 6 | 0 |
| `meshlang-parser` | 5 | 0 |
| `sonium-xem` | 5 | 0 |
| `sonium-fft` | 2 | 2 |
| `sonium-sim-jlr` | 3 | 0 |
| `sonium-roomsim` | 2 | 0 |
| `sonium-bench` | 1 | 0 |
| `sonium-fastmath` | 1 | 0 |
| `sonium-qa` | 115 | 14 |
| Split across packages | 13 | 4 |
| **Total** | **1,040** | **99** |

## Running the checks

```bash
cargo test -p sonium-fft
cargo test -p sonium-solvers --features qa-binaries --example qa-solvers-iterative
python3 scripts/qa_targets.py run qa-bem-basic --release
just qa-manifest
```

Crate-owned executable checks live under `tests/qa/` and are registered as Cargo examples so their command-line arguments, exit codes and structured release records remain available. Most require the `qa-binaries` feature. Ordinary integration tests live directly under the owner’s `tests/` directory. The QA recipes resolve both target kinds from the Cargo manifests.

The shared OpenCourant corpus, external-engine drivers, independent oracle self-checks and release policy live in `sonium-qa`. For example, FEM owns the native ALE invariants and QA owns the OpenCourant history comparison. The combined command runs both. BEM and speaker modeling own their respective conservative-transfer and power-ledger checks, while QA emits the combined release record.

`sonium-qa-support` supplies common result types, artifact reporting, numerical comparisons and oracle helpers. The audio, FFT and optimization Wolfram tests keep their scripts and goldens with their owners.
