# sonium-bem: Boundary Element Method Library

A high-performance, memory-efficient Boundary Element Method (BEM) library in Rust for solving acoustic scattering and room acoustics problems.

## Overview

This crate provides a pure Rust BEM implementation with Fast Multipole Method (FMM) acceleration and multiple solver options. The library is designed to be:

- **Reusable**: General-purpose BEM solver for acoustic problems
- **Memory-efficient**: Careful memory management for large-scale problems
- **Parallel**: Uses Rayon for data parallelism
- **Validation-oriented**: Analytical, parity and convergence tests; coverage
  and runtime qualification vary by operator/backend combination

## Features

The optional `meshlang` feature enables MeshLang compilation and Gmsh mesh
loading through `sonium-mesher`; it is used by the end-to-end BEM smoke gate.

### Current implementation

#### Core BEM
- Pure Rust BEM implementation with Burton-Miller formulation
- Collocation method with adaptive Gaussian quadrature
- Support for triangular and quadrilateral elements
- Near-singular and singular integration handling

#### Solvers
- **Direct solver**: LU factorization for small problems (N < 1000)
- **GMRES + ILU**: Iterative solver with ILU preconditioning
- **FMM + GMRES**: Fast Multipole Method with O(N log N) complexity
- **FMM + GMRES + near-field ILU**: FMM with the checked near-field ILU path
  where the operator contract admits it
- **FMM + Batched BLAS**: Optimized FMM using batched matrix operations (recommended for large problems)
- Unsupported FMM preconditioners are rejected by checked admission; there is
  no silent identity or hierarchical fallback.

#### Room Acoustics Application
- Room geometry parsing (rectangular and L-shaped rooms)
- Multi-source acoustic simulations
- Frequency sweep with parallel processing
- SPL computation at listening positions
- Spatial field visualization (pressure slices)

#### Optimizations
- Batched BLAS operations for efficient matvec
- Pre-allocated workspaces to minimize allocations
- Rayon-based parallel assembly and solving
- Frequency-adaptive mesh refinement

### Additional implemented paths and limits

- `AssemblyMethod` exposes TBEM, H-matrix/ACA, SLFMM and MLFMM; directional
  MLFMM is experimental. Selection and measured crossover notes live in
  `src/core/bem_solver.rs` and are not universal platform timing guarantees.
- `core::coupling::CoupledTraceOperator` composes conservative acoustic/interior
  traces through `LinearOperator` without a dependency on FEM. Application
  geometry, material coupling and end-to-end validation remain separate work.
- Optional `cuda` and `metal` features enable selected native operations through
  `sonium-compute`, not an entirely GPU-resident BEM solve. Generic wgpu solver
  acceleration is not implemented by these features.

## Mathematical Background

The solver-wide sign, normal, phasor-amplitude, and transpose/Hermitian rules
are documented in [`CONVENTIONS.md`](CONVENTIONS.md). XEM-driven entry points
validate those rules before assembly; compatibility constructors use the same
canonical acoustic convention.

### Boundary Element Method

The Boundary Element Method solves boundary value problems by reformulating them as boundary integral equations. For acoustic scattering problems, we solve the Helmholtz equation:

```
nabla^2 p + k^2 p = 0
```

where:
- `p` is the acoustic pressure
- `k = 2*pi*f/c` is the wave number
- `f` is frequency, `c` is speed of sound

### Burton-Miller Formulation

We use the **Burton-Miller formulation** to avoid spurious resonances at interior eigenfrequencies:

```
integral_dOmega [G(x,y) dp/dn(y) - dG(x,y)/dn(y) p(y)] dS(y) +
i*alpha integral_dOmega [dG(x,y)/dn(x) dp/dn(y) - d^2G(x,y)/(dn(x)dn(y)) p(y)] dS(y) = p_inc(x)
```

where:
- `G(x,y) = exp(ik|x-y|) / (4*pi*|x-y|)` is the Helmholtz Green's function
- `alpha` is a coupling parameter (typically `1/k`)
- `dOmega` is the boundary surface
- `p_inc` is the incident field

### Fast Multipole Method

For large problems (N > 1000 elements), the **Single-Level Fast Multipole Method (SLFMM)** reduces complexity from O(N^2) to approximately O(N log N) by:

1. **Hierarchical decomposition**: Octree spatial subdivision
2. **Far-field approximation**: Multipole expansions for distant interactions
3. **Translation operators**: Efficient propagation of expansions

The FMM implementation includes:
- Adaptive octree construction
- T-matrices (element DOFs to multipole expansion)
- D-matrices (translation between clusters)
- S-matrices (local expansion to field DOFs)
- Batched BLAS operations for efficient matvec

## Solver Selection Guide

| System Size | Solver Method | Configuration |
|-------------|---------------|---------------|
| N < 1000 | Direct LU | `"direct"` |
| N < 5000 | GMRES + ILU | `"gmres+ilu"` |
| N < 20000 | FMM + GMRES + near-field ILU | `"fmm+gmres+ilu"` when admitted |
| N > 20000 | FMM + Batched BLAS | `"fmm+batched"` or `"fmm+gmres+batched"` |

These size ranges are historical heuristics, not per-platform benchmark
results. Use the checked near-field ILU path only when admitted; the method
name does not imply a hierarchical preconditioner. Compare time and peak memory
at the same physical error before choosing a solver.

## Validation case matrix

Independent-analytic coverage per assembly family (rigid-sphere Mie series
from `sonium-wave`, not parity against dense). All rows below run in the
default `cargo test -p sonium-bem` gate unless marked nightly.

| Frequency | Mesh / order | Formulation | Backend | Accuracy evidence |
|---|---|---|---|---|
| ka 0.25–0.75 (5-pt sweep) | default sphere discretization, constant panels | Burton–Miller | TBEM, H-matrix, SLFMM, MLFMM | scattered power vs Mie ≤ 7.5% (measured 4.7–6.0%); backscatter parity vs dense ≤ 1e-8 H-matrix / 1e-4 FMM (`sphere_reciprocity_passivity::bem_sphere_frequency_sweep_matches_mie_v1`) |
| ka 0.5 | default sphere discretization, constant panels | Burton–Miller | TBEM | scattered power vs Mie ≤ 7% (measured 5.4%); field pattern vs Mie L2 ≤ 5% (2.7%), pointwise ≤ 10% (4.9%); reciprocity ≤ 1e-4 (measured 0) (`sphere_reciprocity_passivity`) |
| ka 0.5 | default sphere discretization, constant panels | regular + Burton–Miller | H-matrix, SLFMM, MLFMM | scattered power vs Mie ≤ 7%; parity vs dense ≤ 5e-5; reciprocity ≤ 1e-4 (measured ≤ 6.4e-6) (`bem_sphere_backend_formulation_matrix_v1`) |
| ka 0.01–5 qualified envelope | icospheres (320/1280), cube, sphere pairs | Burton–Miller (plain measured for contrast) | TBEM | Phase C1 campaign: dense eigenfrequency sweeps, conditioning vs `ka`, thin-gap/near-surface studies, Bempp cross-check — see "Qualified regime" below (`tests/qualification_envelope.rs`, `qualification/`) |
| convergence series | refined spheres / Quad4 | Burton–Miller, Galerkin–Müller, transmission | TBEM, Galerkin, higher-order | `continuous_quadratic_mie_convergence`, `galerkin_muller_mie_convergence`, `penetrable_sphere_mie_convergence` in the test gate; `continuous_quadratic_quad4_transmission_mie_convergence` in the QA tier (case `bem.transmission-continuous-quadratic-quad4-mie-convergence.v1`, ~48 min sweep) |
| production resolution | 320-element icosphere and above | Burton–Miller | SLFMM, MLFMM | nightly only (`#[ignore]` slow gates, see TESTING.md); same Mie/power checks at higher cost |

Not yet established: time/memory to equal error against an external BEM
implementation (accuracy cross-check exists, see below; equal-error
performance does not); high-`kD` directional-MLFMM accuracy beyond the
experimental `DirectionalMlfmm` path; browser/Windows backend execution. The
size ranges in the solver-selection table remain heuristics until measured
against this matrix per platform.

## Qualified regime (Phase C1 qualification campaign, 2026-10-31)

Measured with `examples/bem_qualification_probe.rs` (each section prints the
CSV behind one table below) and pinned as executable bounds in
`tests/qualification_envelope.rs` plus `tests/fictitious_frequency_sweep.rs`.
Errors are relative L2/max errors against the independent Mie series unless
stated otherwise. The first tables are constant panels,
`AssemblyMethod::Tbem`, direct solve, Burton–Miller with the production
coupling `optimal_beta_scale(ka) * i/k` unless the plain formulation is
named; later tables extend the same campaign to compressed backends,
higher-order bases, soft/impedance/transmission/interior problems and
external cross-checks.

### Error vs `ka`, rigid sphere (icosphere subdivision 3, 1280 panels)

| Regime | Far-field err | Surface err | Notes |
|---|---|---|---|
| `ka = 0.01–0.1` (subdiv. 2) | 1e-6–2.3e-5 | 6.8e-4 at 0.01, 8.5e-4 at 0.05, 1.8e-3 at 0.1 | production coupling caps `|beta|` at the characteristic length for `ka <= 0.05` and blends back to 0.2·`i/k` by `ka = 0.1`; with the former unbounded 0.2·`i/k` coupling the surface error at 0.01 was 1.35e-2 (plain formulation 6e-5) |
| `ka = 0.5–1` (subdiv. 2) | 3.9e-4–5.9e-4 | 4.7e-3–7.6e-3 | |
| `ka ≈ 2.08` (interior Neumann eig.) | 4.4e-4 | 4.9e-3 | no feature at the eigenfrequency |
| `ka = π` (interior Dirichlet eig.) | 8.2e-4 | 7.5e-3 | bracketing samples at ±0.1 within 2% of these values |
| `ka ≈ 3.342` (interior Neumann eig.) | 7.2e-4 | 8.0e-3 | |
| `ka ≈ 4.4934` (interior Dirichlet eig.) | 2.3e-2 | 1.13e-2 | far error here is mesh-resolution growth shared by both formulations, not an eigenfrequency spike; refine for `ka > 4` far-field work |

**No fictitious-eigenfrequency failure mode exists in the Burton–Miller
sweep**: at all four eigenfrequencies below `ka = 5`, the error sits between
its bracketing off-eigenfrequency samples (asserted, dense sweep, fixed
mesh). The plain formulation shows only mild surface pollution for this
right-hand side on the sphere, but its failure is unambiguous in the
conditioning and on the cube (next tables).

### Conditioning vs `ka` (icosphere subdivision 2, dense TBEM matrix)

| Quantity | Plain | Burton–Miller |
|---|---|---|
| `σ_min` at `ka = 1.5` (baseline) | 0.48 | 0.57 |
| `σ_min` near `ka = π` (window 3.06–3.22) | **0.030** (dip) | 0.21–0.25 (no dip) |
| `σ_min` near `ka = 4.4934` (window 4.41–4.57) | **0.010** (dip) | 0.20–0.25 (no dip) |
| cond₂ at `ka = 0.01 / 0.1 / 0.5 / 1` | 2.1 / 2.1 / 2.2 / 2.5 | 7.2 / 13.6 / 4.0 / 2.3 |

Discrete dips sit slightly above the analytic eigenvalues (mesh shift).
The Burton–Miller column uses the production coupling: validated
0.2·`i/k` for `ka >= 0.1`, capped at the characteristic length for
`ka <= 0.05` with a cubic blend between. The unbounded textbook coupling (`i/k`, scale 1) measured
cond₂ = 679 at `ka = 0.01` through `σ_max` growth; the cap removes
that growth (`σ_min = 0.94` at `ka = 0.01`) without giving up the
nonzero imaginary coupling that removes the irregular frequencies.

### Non-spherical body: cube (QoI error vs refined Burton–Miller reference)

Interior Dirichlet eigenvalues `kL/π = √3, √6, 3`. Coarse mesh 320 panels,
reference 1280 panels, QoIs are pressures at 16 near/far points.

| `kL/π` | Burton–Miller (at eig. / bracket at ±0.08) | Plain (at eig. / bracket) |
|---|---|---|
| √3 ≈ 1.732 | 1.4e-2 / 1.2e-2–1.7e-2 | **1.29e-1** / 2.0e-2–2.4e-2 (spike) |
| √6 ≈ 2.449 | 3.2e-2 / 3.1e-2–3.4e-2 | **1.62e-1** / 3.8e-2–4.7e-2 (spike) |
| 3.0 | 3.4e-2 | 3.6e-2 (no spike for this mode/RHS) |

### Thin gaps and near-surface evaluation

Two distinct results; do not conflate them.

*Assembly pair quadrature* (`regular_integration`, facing panels,
`kh ∈ {0.1, 1}`, aligned and offset): relative error ≤ 8.4e-7 in all four
kernel channels against composite overkill quadrature (self-converged) for
`gap/h` down to **0.01**. Solve-side thin-gap quadrature needs no special
regime restriction at these ratios.

*Field evaluation* at points close to a panel was the actual thin-gap
failure this campaign found: the fixed 7-point evaluator measured relative
errors of 3.0e-2 (distance/`h` = 0.25), 2.1e-1 (0.1) and 4.3 (0.01), e.g.
reading a two-sphere gap-midpoint pressure of 0.50 where the converged
value from the same surface solution is 1.43. Field evaluation now
subdivides the reference element until distance/size ≥ 2
(`postprocess/pressure.rs`); measured evaluator error ≤ 3.6e-7 down to
distance/`h` = 0.01, and the two-sphere QoI error against a refined-mesh
reference is 1.1e-3–3.1e-3 across `gap/h ∈ [0.05, 1]` at `ka = 1`.

Points exactly on a panel are also qualified for total pressure:
evaluation returns the exterior surface trace (the representation
integral itself converges only to the half-trace principal value
there; measured pre-fix value was exactly half the trace).
Constant-panel traces at shared edges/nodes average the containing
panels.

The checked-assembly gate `TbemQuadraturePolicy::default()` was
recalibrated in the same campaign: constant-panel regular pairs are
now validated by adjacent orders on the production adaptive
subdivision (whole-panel fixed rules differ by ~10% on
edge-adjacent near-singular pairs and cannot estimate the
production composite quadrature), the singular coarse schedule is
the medium (5,6,8,3) parameter set, and the relative budget is
5e-4 against a measured worst adjacent-order difference of
3.7e-4. The default policy admits plain sphere meshes (triangular
and latitude-quad) and still rejects tighter user budgets that the
quadrature cannot meet (`tests/tbem_quadrature_policy_reference.rs`).

### External cross-check (Bempp-cl 0.4.2, independent Galerkin BEM)

Identical 320-panel mesh, BCs and incident field; combined-field P1
Galerkin vs sonium constant-panel collocation. Case + script +
results: `qualification/` (`bempp_crosscheck.py`, rerunnable).

| `ka` | Surface Δ sonium–Bempp | Far-point Δ | Surface err. vs Mie (sonium / Bempp) | Far err. vs Mie (sonium / Bempp) |
|---|---|---|---|---|
| 0.5 | 4.3e-3 | 6.3e-5 | 4.3e-3 / 1.2e-3 | 2.5e-4 / 2.9e-4 |
| 1.0 | 9.2e-3 | 2.3e-4 | 9.8e-3 / 4.6e-3 | 4.8e-4 / 6.1e-4 |
| π (eig.) | 4.1e-2 | 1.1e-3 | 3.2e-2 / 2.9e-2 | 2.2e-3 / 2.2e-3 |
| 4.4934 (eig.) | 7.8e-2 | 1.4e-3 | 4.4e-2 / 5.5e-2 | 1.5e-2 / 1.6e-2 |

The sonium–Bempp deltas sit at each code's own discretization-error level on
this mesh (different discretization families), at the eigenfrequencies as
elsewhere: no kernel or convention discrepancy beyond discretization.

### Backends, bases and boundary conditions (extended envelope)

Far-field L2 vs Mie at `r = 2.4` (probe `extended-envelope`, pinned in
`tests/qualification_envelope.rs`):

| Configuration | `ka = π` | `ka = 6` |
|---|---|---|
| Constant H-matrix / SLFMM / MLFMM / Auto (subdiv. 3) | 5.7e-4 (all four) | 1.21e-2 (all four) |
| Continuous linear, latitude 12×24 (266 DOF) | 3.8e-2 | 5.8e-2 |
| Continuous quadratic, latitude 12×24 (1058 DOF) | 2.7e-3 | 1.6e-2 |
| Soft constant (subdiv. 2, indirect) | 3.3e-3 | 1.1e-2 |
| Matched-impedance constant (subdiv. 2) | 1.1e-2 | 5.2e-2 |

Notes: the soft sphere stays accurate through `ka = 2.0816` (2.4e-3),
its irregular family, via the indirect single-layer formulation. The
12×24 latitude mesh is *not* qualified at `ka = 10` for either
continuous basis (measured far error > 1). Subdivision-4 constant
panels (5120) with MLFMM/SLFMM/H-matrix at `ka = 6` measure
far 1.16e-2 / near (`r = 1.05a`) 3.3e-3; those assemblies currently
need thread/memory caps on this 251 GiB host (an uncapped
subdivision-4 H-matrix run was OOM-killed at ~230 GiB; with
`RAYON_NUM_THREADS=4` and a 64 GiB virtual-memory cap all three
backends complete at `ka = 6`). At `ka = 8`, subdivision-4
MLFMM/SLFMM/H-matrix all measure near-field error 6.0e-3 but
far-field error 0.69 (identical across backends), so that mesh
resolution is not qualified for far-field work at `ka = 8` even
though its near field is accurate. The reduced axisymmetric path is spectral at `ka = 6`
(far 9.6e-9, 40 meridional points) but not at `ka >= 8`
(8.2e-2 at 8, 8.6e-1 at 10, invariant to its parameters).

### Interior and transmission

Standalone interior (rigid spherical cavity, centre point source,
subdivision 3): surface error 3.7e-3–8.3e-3 and interior-field
error 7.6e-3–1.1e-2 at `ka = 0.8, 1.7, 2.6` against the radial
analytic solution, converging ~4× per refinement level
(`interior_rigid_cavity_matches_radial_solution`). Interior
Burton–Miller remains rejected at admission; this qualifies the
plain interior formulation away from cavity resonances.

Transmission (fluid sphere, interior 240 m/s / 2.4 kg/m³,
subdivision 2): interface pressure/velocity trace errors
9.0e-3/2.3e-2 at exterior `ka = 0.75` and 6.7e-2/6.7e-2 at
`ka = 2`; exterior field 5.5e-4 / 6.2e-3. The Bempp PMCHWT
cross-check on the identical mesh (below) agrees at the same
discretization level.

### External cross-checks beyond the sphere

`qualification/bempp_rigid_cases.py` compares the solvers on identical
meshes. For the single cube the combined-field solve gives far-QoI Δ 7.5e-3 /
1.6e-2, surface-trace Δ 1.0e-1 / 1.9e-1 (edge singularities on a
320-panel faceted cube dominate the centroid traces);
rectangular enclosure at 1 kHz — QoI Δ 9.4e-3; thin-gap sphere
pairs — QoI Δ 2.4e-3 (`gap/h = 0.25`) and 1.8e-2 (`0.05`, with
composite subdivided potential evaluation on the Bempp side;
without it Bempp has the same whole-panel near-evaluation failure
sonium fixed). For the two cubes the original 640-panel comparison gave a
27.94% five-receiver relative L2 difference. On the same faceted geometry,
analytic integration of the static inter-body double layer in a nonresonant
Bempp P1 direct solve gives 2.92% against the archived Sonium field.
With uniform refinement to 2,560 panels in both solvers the five-receiver
difference is 1.02%, and the gap-midpoint difference is 1.70%. The
regression compares the complex pressures at a fixed 5.224 mm gap. For the
sphere–slab pair the Sonium midpoint changes by 0.05 under mesh refinement.

`qualification/bempp_transmission.py` gives interface-trace
Δ 1.9e-2/2.5e-2 (pressure/velocity) at `ka = 0.75` and
1.0e-1/8.5e-2 at `ka = 2`; exterior QoI Δ 1.5e-3 / 1.2e-2, with
both codes at 5.5e-4–8.7e-3 against Mie on the exterior QoIs.

### Qualified regime (summary)

Qualified, at the resolutions and configurations measured above:
rigid/soft/impedance exterior scattering for `ka ∈ [0.01, 6]`
(constant panels, compressed backends included; continuous
quadratic to `ka = 6` on the 12×24 latitude mesh; reduced
axisymmetric path to `ka = 6`), transmission through a fluid
sphere at exterior `ka ∈ {0.75, 2}`, and the standalone interior
cavity at `ka ∈ [0.8, 2.6]` away from cavity resonances. Thin
gaps are qualified to `gap/h = 0.05` for sphere pairs and 0.1 for
the flat-gap geometries at the stated resolutions (pair
quadrature itself to 0.01); total-pressure field evaluation is
qualified from on-surface (distance 0, exterior trace) through
the far field. Explicitly not qualified: `ka = 8` far-field
accuracy at subdivision-4 constant-panel resolution (all
compressed backends; near field remains accurate) and the
reduced axisymmetric auxiliary-source path at `ka >= 8`,
subdivision-4 compressed assembly without thread/memory caps,
the 12×24 latitude mesh at `ka = 10`, on-surface *gradient*
evaluation, and interior Burton–Miller (rejected at admission by
`BemProblem::validate` rather than silently degraded to plain
CBIE). Everything outside the measured configurations — other
geometries, material contrasts, and resolutions — inherits these
numbers only as guidance, not as a guarantee.

## Usage

### Command-line binaries

`numcalc` is a minimal replacement for the Mesh2HRTF NumCalc CLI: it reads a
Mesh2HRTF project (`NC.inp`), runs the BEM frequency sweep, and writes
`be.out.json` with per-frequency surface and evaluation-grid pressure.
`output2sofa` converts that JSON to SOFA/HRTF output.

```bash
# Build
cargo build --release -p sonium-bem --features cli --bin numcalc

# Run a Mesh2HRTF project sweep (writes <project>/be.out.json by default)
./target/release/numcalc -- path/to/Project/NC.inp --out path/to/be.out.json

# Convert a sweep to SOFA (requires the `sofa` feature at build time)
cargo build --release -p sonium-bem --features cli,sofa --bin output2sofa
./target/release/output2sofa path/to/be.out.json --out path/to/output.sofa
```

Room simulation itself is a library API (`room_acoustics`), not a JSON-config
binary; see `examples/room_simulator_config.rs` (`rectangular`, `lshaped`,
`multi-source`) for the configurable room-simulation entry points.

### Room-simulation configuration

Room simulations are configured in code through `room_acoustics`
(`RectangularRoom`, `Source`, `FmmSolverConfig`, `solve_bem_fmm_gmres_ilu`;
see the Library API example below and `examples/room_simulator_config.rs`).
There is no JSON-config room-simulator binary in this crate. Solver-method
selection for sweeps uses the `AssemblyMethod` / `SolverMethod` builder API
on `BemSolver` (`src/core/bem_solver.rs`), not method-name strings; the
`"fmm+gmres+ilu"` style names below are shorthand used in prose and sweep
tooling.

### Solver Methods

Method shorthand used in prose (configured via the `AssemblyMethod` /
`SolverMethod` builder API on `BemSolver`, not parsed from strings):

- `"direct"`: `AssemblyMethod::Tbem` + `SolverMethod::Direct` (LU)
- `"gmres+ilu"`: dense assembly + `SolverMethod::Gmres` with ILU preconditioning
- `"fmm+gmres"`: `AssemblyMethod::Slfmm`/`Mlfmm` + `SolverMethod::Gmres`
  (no preconditioning)
- `"fmm+gmres+ilu"`: FMM assembly + GMRES with the checked near-field ILU path
- `"fmm+batched"` or `"fmm+gmres+batched"`: FMM assembly with batched BLAS matvec

### Library API

```rust
use sonium_bem::room_acoustics::{
    FmmSolverConfig, Point3D, RectangularRoom, Source, solve_bem_fmm_gmres_ilu,
};
use sonium_mesher::RoomSurfaceMeshing;

let room = RectangularRoom::new(4.0, 5.0, 2.5);
let sources = vec![Source::omnidirectional(Point3D::new(1.0, 1.0, 1.0), 1.0)];

// Solve at a specific frequency
let frequency = 200.0;
let k = 2.0 * std::f64::consts::PI * frequency / 343.0;
let mesh = room.generate_mesh(2);

let solution = solve_bem_fmm_gmres_ilu(
    &mesh,
    &sources,
    k,
    frequency,
    &FmmSolverConfig::default(),
    1000,  // max iterations
    50,    // restart
    1e-6,  // tolerance
)?;
```

### Batched BLAS Operations

For large-scale problems, use the batched BLAS solver:

```rust
use sonium_bem::core::solver::{
    gmres_solve_fmm_batched_with_ilu, GmresConfig
};
use sonium_bem::room_acoustics::build_fmm_system;

// Build FMM system
let (fmm_system, elements, nodes) = build_fmm_system(
    &mesh, &sources, k, frequency, &fmm_config
)?;

// Solve with batched operations
let gmres_config = GmresConfig {
    max_iterations: 1000,
    restart: 100,
    tolerance: 1e-6,
    print_interval: 1,
    ..GmresConfig::default()
};

let result = gmres_solve_fmm_batched_with_ilu(
    &fmm_system,
    &fmm_system.rhs,
    &gmres_config,
);

println!("Converged: {}, Iterations: {}", result.converged, result.iterations);
```

## Architecture

```
sonium-bem/
├── src/
│   ├── lib.rs                  # Public API (flat re-exports per domain)
│   ├── bin/
│   │   ├── numcalc.rs          # Mesh2HRTF-compatible CLI (needs `cli`)
│   │   └── output2sofa.rs      # SOFA/HRTF conversion (needs `cli`, `sofa`)
│   ├── core/
│   │   ├── bem_solver.rs       # High-level BemSolver/BemProblem API
│   │   ├── types.rs            # PhysicsParams, mesh, BCs, conventions
│   │   ├── coupling.rs         # CoupledTraceOperator (no FEM dependency)
│   │   ├── assembly/           # tbem, hmatrix, slfmm, mlfmm, galerkin, …
│   │   ├── solver/             # frequency_sweep, fmm_interface, batched_blas
│   │   ├── integration/        # regular/singular (Duffy), Gauss, Lebedev
│   │   ├── mesh/               # mesh types, generators, octree
│   │   └── postprocess/        # pressure and far-field evaluation
│   ├── room_acoustics/         # Room-simulation library API
│   ├── materials.rs            # Impedance/admittance models (try_* checked)
│   └── numcalc/                # Mesh2HRTF project loading and sweep runner
├── tests/                      # Integration tests (Mie, parity, contracts)
├── benches/                    # Criterion benchmarks (incl. fmm_slow_validation)
└── examples/                   # Library usage examples (room simulator, diagnostics)
```

Analytical references live in the `sonium-wave` crate and are re-exported
for validation. `CONVENTIONS.md` documents the single acoustic convention
(`e^{-iwt}`, `G=e^{ikr}/4pr`, outward normals).

## References

### Primary Research

1. **Burton, A.J., & Miller, G.F. (1971)**
   "The application of integral equation methods to the numerical solution of some exterior boundary-value problems"
   *Proceedings of the Royal Society of London A*, vol. 323, pp. 201-210
   [DOI: 10.1098/rspa.1971.0097](https://doi.org/10.1098/rspa.1971.0097)

2. **Gumerov, N.A., & Duraiswami, R. (2009)**
   "Fast multipole methods for the Helmholtz equation in three dimensions"
   *Elsevier Series in Electromagnetism*
   ISBN: 978-0080531595

3. **Sauter, S.A., & Schwab, C. (2011)**
   "Boundary Element Methods"
   *Springer Series in Computational Mathematics*, vol. 39
   ISBN: 978-3-540-68092-5

4. **Marburg, S., & Nolte, B. (2008)**
   "Computational Acoustics of Noise Propagation in Fluids - Finite and Boundary Element Methods"
   *Springer*
   ISBN: 978-3-540-77447-1

## Build Instructions

### Prerequisites

```bash
# Rust toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# BLAS library (platform-specific)
# macOS: Accelerate framework (included)
# Linux: OpenBLAS
sudo apt install libopenblas-dev
# Windows: Intel MKL or OpenBLAS
```

### Build

```bash
# Build library and binary
cargo build --release

# Run tests
cargo test --release

# Build documentation
cargo doc --open
```

## Performance Notes

### Memory Efficiency

- **Batched workspaces**: Pre-allocated buffers for FMM matvec
- **Sparse near-field**: Only store near-field blocks
- **Parallel assembly**: Rayon-based parallel matrix construction

### Solver Selection

- For N < 1000: Benchmark the direct solver as a candidate
- For 1000 < N < 20000: FMM+GMRES with the checked near-field ILU path when
  its validity conditions pass
- For N > 20000: FMM+Batched BLAS for reduced memory pressure

### Parallel Execution

```bash
# Control thread count with Rayon
RAYON_NUM_THREADS=8 ./target/release/numcalc -- path/to/Project/NC.inp
```

## License

BUSL-1.1 (workspace license; see the repository root).

## Citation

```bibtex
@software{sonium_bem,
  title = {sonium-bem: Rust Boundary Element Method Library},
  author = {Sonium Contributors},
  year = {2026},
  url = {https://github.com/pierreaubert/sonium/tree/main/crates/sonium-bem}
}
```
