# sonium-qa

## Large validation corpus

The checked-in fixtures, including `goldens/miniqa/`, support baseline QA
in a standalone Sonium checkout. Two optional directories link to the
matching paths under `../sonium-reference/crates/sonium-qa/` (relative to
the Sonium repository root): `goldens/miniqa-refined/` and
`decks/type25_original/`. Dedicated generators live in that sibling's
`scripts/` directory and are also accessible through `sonium/scripts/`.

The `qa-data.sha256` manifest records the exact bytes of the optional corpus.
Run these commands from the Sonium repository root to populate the sibling
directory and verify the files.

```bash
python3 scripts/qa_data.py hydrate --source /path/to/qa-data
python3 scripts/qa_data.py verify
```

The source directory must contain `goldens/miniqa-refined/` and
`decks/type25_original/`. Store the corpus in durable artifact storage and
publish its location with the release or QA run. The manifest protects against
silently mixing data from different runs.

Quality assurance suite for Sonium. Its checked-in
[manifest inventory](manifest-inventory.md) is generated from the release
manifest, so validated-case and binary counts cannot drift from the source.

Crate-specific checks live under the owning crate’s `tests/`. QA retains shared reference data, cross-crate comparisons and release reporting. The [test ownership map](test-ownership.md) lists each target and its source. Run the commands below from the Sonium workspace root.

## QA Tiers

```bash
just qa-smoke       # Fast pre-merge physics smoke validation
just qa-deep        # Convergence, analytical scattering, WaveHoltz, Schwarz-PML
just qa-expensive   # Full room/speaker application pipeline validation
just qa-full        # The complete standalone QA binary sweep
just qa-manifest    # Validate release-critical case metadata
```

`just qa-opencourant` discovers a local installation in
`~/src_3rdparties/OpenCourant/exec/`, or uses `OPENCOURANT_EXE` (legacy
`RADISS_EXE`) when supplied. It configures the sibling reader libraries,
configuration files and H3D libraries before launching the starter and
engine. Complete per-case logs are saved in `target/qa-opencourant/`; set
`SONIUM_QA_LOG_DIR` to change that location. The optional Python QA feature
is built and tested explicitly, so compilation errors are reported as
failures rather than being mistaken for unavailable Python libraries.

The [OpenCourant coverage audit](miniqa-coverage.md) distinguishes vendor
miniqa goldens, material replay, and native spatial parity. It also documents
the full Scordelis-Lo, rail-crush, and necking-bar comparison gates.

## macOS Compute Evidence

The release-evidence producer benchmarks preallocated f32 BLAS-1 (AXPY),
BLAS-2 (GEMV), and BLAS-3 (GEMM) buffers against Accelerate across empty,
unit, tail, cache, square, tall/wide, and memory-oriented regimes. It writes
versioned JSON, Markdown, and SVG artifacts; it does not claim Metal/MPS or
energy measurements when those were not collected.

```bash
RAYON_NUM_THREADS=1 cargo run -p sonium-bench --release --bin bench-compute-macos-evidence
RAYON_NUM_THREADS=<production-thread-count> cargo run -p sonium-bench --release --bin bench-compute-macos-evidence
```

Set `SONIUM_COMPUTE_EVIDENCE_DIR` to archive the bundle outside `target/`.

Each Just recipe enforces:

- Binary exits with `SUCCESS` and zero exit code
- Output never contains `FAILED`
- Run completes within an explicit timeout

## Running a Single Binary

```bash
cargo run -p sonium-bem --release --features qa-binaries --example qa-bem-basic
cargo run -p sonium-fem --release --features qa-binaries --example qa-fem-analytical-validation
cargo run -p sonium-solvers --release --features qa-binaries --example qa-solvers-iterative
cargo run -p sonium-qa --release --features legacy-sims,qa-binaries --bin qa-pipeline-physics-validation
```

## Cargo Test Harness

Post-October-11 FEM features have an additional
[Wolfram reference suite and coverage map](wolfram/fem_extensions.md).
Run `cargo test -p sonium-fem --test wolfram_fluid_dynamics`,
`--test wolfram_rotating_machine` and `--test wolfram_solid_mechanics`
(each named after its `wolfram/*.wls` oracle) for the analytical path, or
set `WOLFRAMSCRIPT` to require the live engine comparisons.

```bash
cargo test -p sonium-qa --release
```

This runs the shared QA contracts. Use `just qa-smoke` for the executable smoke suite.

## Library Helpers

`sonium-qa` also exposes a small library used inside the binaries:

- `relative_error`, `l2_norm`, `residual_norm`, `relative_residual_norm` — error norms with explicit zero-reference handling
- `convergence_rate(errors, sizes)` — order estimation from error/element-size pairs
- `check_symmetry`, `check_spd` — cheap necessary-condition screening
- `sphere_mesh_points`, `cylinder_mesh_points`, `spd_tridiagonal`, `generate_rhs`
- `analytical_1d_laplacian_eigenvalues`, `analytical_1d_laplacian_eigenvector`
- `fixtures::*` and `validation::*` modules

Tolerances: `REL_TOL = 1e-2`, `ABS_TOL = 1e-8`, `RESIDUAL_TOL = 1e-8`, `GRADIENT_TOL = 1e-8`, `KKT_TOL = 1e-6`.

## Notes

- `check_spd` is a *necessary* screening check (positive diagonal + symmetry), not a full SPD proof. Use Cholesky for actual validation.
- The explicitly reference-only wave binaries compare analytical models with
  themselves and now emit structured records; they are excluded from BEM
  solver coverage by the manifest. `qa-bem-3d-sphere` is the production Mie
  solver evidence path.
- Binaries that take long-running real BEM/FEM solves only run in `qa-expensive` and `qa-full`.
- Release-facing `QaResult` records must declare threshold direction with the
  `minimum` or `maximum` builder. The runners fail closed when a threshold has
  no metric, no explicit direction, or an unsatisfied bound.
