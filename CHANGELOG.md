# Changelog

Coordinated Sonium workspace releases and OpenCourant parity milestones. Dates are UTC.

## 2026-12-05 — December review release

The 40 crates below received minor version bumps. Their changelogs cover the
numerical fixes, API changes and validation results for each package.

| Version | Crates |
| --- | --- |
| 0.2.0 | `sonium-qa-support`, `sonium-sim-motor` |
| 0.3.0 | `meshlang-compiler`, `meshlang-parser`, `sonium-audio`, `sonium-compute`, `sonium-coupling`, `sonium-demo-workers`, `sonium-fastmath`, `sonium-fft`, `sonium-materials`, `sonium-mesher`, `sonium-qa`, `sonium-roomeq`, `sonium-sim-jlr`, `sonium-sim-propellers`, `sonium-sim-speaker`, `sonium-sim-structural-mechanics`, `sonium-topology` |
| 0.4.0 | `meshlang-ast`, `sonium-bench` |
| 0.6.0 | `sonium-bem`, `sonium-roomsim`, `sonium-sim-pcfan`, `sonium-sim-room`, `sonium-solvers`, `sonium-solvers-core`, `sonium-solvers-direct`, `sonium-solvers-eigen`, `sonium-solvers-iterative`, `sonium-solvers-nonlinear`, `sonium-solvers-optimization`, `sonium-solvers-preconditioners`, `sonium-solvers-sparse`, `sonium-solvers-sys`, `sonium-solvers-time-integration`, `sonium-xem` |
| 0.7.0 | `sonium-wave` |
| 0.8.0 | `sonium-fem`, `sonium-sim-speaker-modeling` |

The workspace scheduler fuzz target now checks quota, refund and device-loss
behavior against an independent model. The speaker port’s independent 3D
linear reference passed refinement, and its first nonlinear step converged.
Full nonlinear port convergence and the 8 kHz speaker mesh qualification remain open.

## 2026-10-31 — Phase B remaining parts (audit §6 follow-up)

Patch bumps: `sonium-bem` 0.5.2, `sonium-fem` 0.7.2,
`sonium-solvers` 0.5.2, `sonium-mesher` 0.2.1, `sonium-sim-room`
0.5.1. Record: `PHASE_B.md` (remaining-parts section).

- Fixed a defect-class memory blow-up in parallel TBEM assembly:
  the stabilized builders folded full dense `TbemSystem`
  accumulators through rayon's `fold`/`reduce` (one N×N system
  per task split; 8.6 GiB live at 1,280 DOFs, OOM at 5,120).
  Rows are now evaluated independently and scattered once.
  TBEM build at 1,280 DOFs: 5.94 s → 0.21 s; speaker product
  iteration (2,624 DOFs): 77.8 s → 2.27 s; H-matrix crossover
  completes at 5,120 and 20,480 DOFs.
- `FunctionSpace::num_components_for_mesh` (additive API):
  dimension-agnostic H(curl)/H(div) spaces report the mesh
  dimension instead of the ambient 3.
- Canonical order-independent face normal in `MeshTopology`
  (ascending-node traversal, `canonical_face_sign`); 3-D H(div)
  tabulation no longer builds topology for face signs.
- `PreconditionerReuseController` extracted from
  `LaggedAmgSession` and adopted by both room-FEM sweep loops
  (scheduled cap preserved; best-observed iteration baseline
  replaces the creep-blind trailing-median spike test).
- Rotating-machine A_z CUDA ILU path consolidated onto one
  resident `CudaLinearSolveSession` across Newton iterations
  (was: fresh backend/pool/session per step).
## 2026-10-31 — Phase C1: BEM qualification envelope

Patch bumps: `sonium-bem` 0.5.3, `sonium-wave` 0.6.1.

- BEM qualification campaign: dense Burton–Miller sweeps pinned
  through sphere interior eigenfrequencies (no error spike),
  plain-formulation σ_min collapse documented against flat
  Burton–Miller, cube fictitious-frequency spike quantified,
  thin-gap pair quadrature certified to `gap/h = 0.01`, and
  near-surface field evaluation bounded. Qualified regime
  published in the sonium-bem README; measurements regenerate
  with `examples/bem_qualification_probe.rs`.
- External cross-check against Bempp-cl 0.4.2 on identical
  mesh/BCs (QoI deltas at discretization level), recorded under
  `crates/sonium-bem/qualification/`.
- Wolfram arbitrary-precision Mie golden certifying the
  sonium-wave sphere references the qualification gates rely on
  (coefficient agreement 7.3e-11).
- Checked-quadrature policy recalibrated for constant panels
  (adjacent orders on the production adaptive-subdivision
  topology; default relative budget 5e-4 from the measured
  worst self-panel difference 3.7e-4).
## 2026-10-31 — Phase C2: held-out speaker validation

Patch bumps: `sonium-sim-speaker` 0.2.1,
`sonium-sim-speaker-modeling` 0.7.1.

- Held-out measured validation campaigns for the speaker product
  spine: calibration/held-out dataset split, SHA-256-frozen model
  input with per-prediction attestation, dB error budgets as
  bias + |ΔdB| percentiles per ISO 266 third-octave band (fail
  closed on missing evidence). Klippel NFS spinorama ingest
  (`spinorama_ingest`) with the held-out fixture campaign under
  `fixtures/heldout/`.
- Thiele–Small extraction from measured free-air / added-mass
  impedance sweeps (Tier C characterization), with lumped-model
  fit residuals so a bad extraction is visible, never silently
  trusted.
- Tier B/C fixture protocol updates and a room held-out case
  example in sonium-sim-room.
## 2026-10-31 — Phase C3: CAD interchange (STEP/STL in, CLF out)

Patch bumps: `sonium-mesher` 0.2.2, `sonium-sim-speaker` 0.2.2.

- Mesher CAD import: deterministic STL/OBJ surface repair
  (vertex welding, T-junction stitching, outward orientation,
  hole filling, self-intersection gating) with counted
  `RepairReport`; pure-Rust STEP (ISO 10303-21) reader for
  single-solid enclosures (planar/quadric B-rep, faceted B-rep,
  AP242 triangulated faces; B-spline/assembly input fails
  closed); Rivara longest-edge bisection re-meshing to a target
  edge length.
- Speaker interchange: `stl_enclosure` imports an STL/STEP
  cabinet, re-meshes it to the simulation edge target conforming
  to driver apertures, and solves on the imported surface;
  `clf_export` writes and strictly parses CLF1/CLF2 authoring
  text balloons with a provenance sidecar. `speaker-sim` gains
  the `--enclosure-stl`/`--export-clf` flag family; CI smoke
  test covers STL/STEP → solve → CLF end to end.
## 2026-10-31 — Phase C4: coupled drift–diffusion device driver

Patch bump: `sonium-fem` 0.7.3.

- Coupled steady Poisson/drift–diffusion semiconductor driver
  (`semiconductor::solve_drift_diffusion`): Scharfetter–Gummel
  transport in Slotboom variables, Gummel iteration (default)
  and full-Newton coupling with analytic SG Jacobians, midgap
  SRH recombination, ohmic contacts, residual-certified
  convergence. Validated on a short-base pn diode against the
  analytic Shockley I–V law (~1% forward, mesh-convergent).
- Scale-free legacy P1 mass/stiffness assembly: the absolute
  1e-15 entry threshold silently zeroed micrometre-scale
  meshes; nonzero entries are now always kept. `bernoulli_function`
  uses `exp_m1` (no cancellation near zero).

## 2026-10-31 — Phase C5: viscothermal narrow sections, microperforated panels, Biot poroelasticity

Patch bump: `sonium-fem` 0.7.4.

- Arbitrary cross-section Stinson viscothermal model: exact
  eigenfunction-series kernel for rectangular ducts and
  DC-permeability-anchored shape-factor kernels for
  elliptical/equilateral-triangular/generic sections, validated
  against finite-difference cross-section solves and the slit/DC
  limits. Johnson–Champoux–Allard–Lafarge six-parameter volume
  material (reduces exactly to JCA at the cylindrical-pore
  thermal permeability).
- Microperforated-panel transfer impedance: Maa closed form plus
  exact Crandall tube reference with Fok end correction,
  perforate–cavity coupling for empty and porous-filled
  cavities, validated Maa-vs-Crandall across the
  perforate-constant band and against the Maa/Sakagami published
  specimen family.
- Biot poroelasticity: rigid/limp (Panneton–Atalla) equivalent-fluid
  reductions, Biot P/Q/R/N coefficients with fast/slow/shear
  dispersion, mixed displacement–pressure (u–p) elastic-frame FEM
  with isotropic/orthotropic/general-Voigt drained moduli,
  monolithic multilayer trim assembly with air-gap/panel layers
  and MPP-sheet interfaces, and SEA-consumable damping reports.
  Validated against analytic Biot-wave oracles and held-out
  thicknesses of the open FOAM-02 impedance-tube dataset
  (Zenodo 15407780; subset + extraction script under
  `sonium-qa/goldens/foam02/`).

## 2026-10-17 — Coordinated minor release

Bumps: every crate in the `sonium` workspace received a minor version bump (patch reset to zero). Crate changelogs were released or introduced to match, and crates that had no `README.md` gained one. No API break is implied by the coordinated bump itself; per-crate entries carry the substantive notes.

## 2026-10-13 — Follow-ups: RSS measurement, wolfram flake, QA rerun

No version bumps (harness + QA-only changes).

- `qa-oc-bench` sonium-arm peak RSS now reads `VmHWM` from
  `/proc/self/status` on Linux: `getrusage(RUSAGE_SELF)` kept
  the launcher's `ru_maxrss` across `fork` + `exec`, so every
  `cargo run` cell reported cargo's ~83 MB peak instead of the
  binary's own footprint (true: 4-13 MB per cell; proven with a
  120 MB balloon parent). Sonium matrix cells republished;
  ns/dof/cycle and correctness unchanged.
- `wolfram_audio` ETXTBSY flake fixed: fixture scripts now
  live in per-process temp dirs (pid-suffixed, matching the
  sibling harnesses), and engine launch retries a bounded
  number of times on `ExecutableFileBusy` — std `Command`
  spawns of a script intermittently return ETXTBSY under
  thread contention (~10% per spawn; raw fork+execve: 0%).
  Verified 0/48 concurrent test processes (was 44/48) and
  0/40 suite runs (was 6/30).
- `just qa-opencourant` re-run clean after the perf edits:
  24 passed, 0 failed, 1 by-design skip. (A first run showed
  one leg failing to compile `sonium-fem` mid-run under a
  concurrent worktree edit; the clean rerun passes it.)

## 2026-10-12 — Perf goal: hertz beats engine (linear bulk)

No version bumps (harness-only changes).

- Precomputed linear Q1 stiffness for small-strain LAW1 decks
  (`linear_hex_stiffness`, `qa-oc-bench`): one dgemv per
  element replaces the finite-strain kernel (Jacobians,
  determinants, logarithms at 8 Gauss points), proved
  equivalent to Neo-Hookean at small strain by unit test.
- Gated to `hertz_sphere`: taylor_bar impact (~10% strain)
  misses DZ by 5.5% under linearization, so finite-strain
  stays the default elsewhere (`eval_law1_internal_finite`).
- Hertz native: 9.1 s / 60 ns/dof/cycle, beating engine serial
  (25.6 s / 128 ns) 2.8x wall and 2.1x per-cycle; DZ exact to
  7 digits. Matrix republished (taylor/hertz/rail/necking).
- Taylor native: 0.003 s / 216 ns/dof/cycle at 21 bulk-CFL
  cycles (was 0.027 s / 317 ns at 127 penalty-capped cycles),
  9.8x per-cycle over engine serial; probes green again after
  the multiplier-contact refactor converged.

## 2026-10-12 — Perf reporting: OC plastic matrix + regen plumbing

No version bumps (harness + QA-only changes, no library API breaks).

### OpenCourant explicit matrix extended to plasticity (49 cells)

- Native LAW2/LAW36 arm (`qa-oc-bench`) green on `taylor_plastic`
  and `plasticity_thick_cylinder` (both arms, all probes).
- Linear bulk viscosity off (c1 = 0) in the plastic arm: the
  compression-only kink chattered under velocity-Verlet on
  quasi-static ramps (55%/step from roundoff into a 13 mm limit
  cycle); the C1-smooth quadratic term stays on for shocks.
- Probe sampling mirrors each deck's engine leg: taylor_plastic
  FNZ plateau mean, thick-cylinder transient DX (50 MPa crossing
  + dilatational transit) and residual means.
- `th_to_csv` vendor workaround: bare filename when the T01 sits
  in the run dir (absolute paths over ~80 chars SIGFPE the
  converter, CommitID 33e68517); unblocks the thick-cylinder leg.
- `law36_caps_at_tabulated_yield` expectation corrected to the
  constrained uniaxial-strain mark (mean stress K·1% over the
  capped deviator, not uniaxial stress).

### Perf regen tooling

- `scripts/perf_oc_matrix.sh` runs the (deck × side × flavor ×
  threads) matrix serially; `scripts/perf_oc_publish.py`
  republishes `perf/oc-explicit.md` tables (failing rows stay
  unpublished by policy).
- Just recipes: `perf-oc` (full 6 decks), `perf-oc-elastic`,
  `perf-oc-plastic`, `perf-oc-deck <deck>`; `PERF_OC_QUICK=1`
  smoke protocol, hertz stays quick by default (cost).
- Solver reports moved under `perf/` (`perf/PERF.md`,
  `perf/ITERATIVE_PERF.json`) with `just perf-solvers` regen.

## 2026-10-12 — Phase 7: audit follow-ups + OpenCourant naming

Bumps: `sonium-qa` 0.1.5 to 0.1.6, `sonium-fem` 0.6.0 to 0.6.1,
`sonium-compute` 0.1.6 to 0.1.7, `sonium-bench` 0.2.0 to 0.2.1.
No API breaks: `RadCase` stays as a deprecated alias of
`OpenCourantCase`, and `RADISS_EXE` stays as a legacy fallback
for `OPENCOURANT_EXE`.

### Naming unification (radioss/openradioss to OpenCourant)

- 15 QA binaries renamed `fem_radioss_*` to `fem_opencourant_*`
  (`qa-fem-opencourant-*`); `RadCase` renamed to
  `OpenCourantCase` with a deprecated alias.
- Engine resolution prefers `OPENCOURANT_EXE`, falls back to
  `RADISS_EXE`; skip/defer messages updated.
- Vendor facts stay verbatim: `#RADIOSS` deck magics, the
  `OpenRadioss` engine banner word, golden `engine` stamps,
  `hm_cfg_files` sections, manual titles, the `.rad`
  extension, and `rad.*` file-format module names.

### Audit follow-ups (one lane each)

- 7A explicit plasticity: generic `hex_explicit_forces<M>`
  material wiring plus `hex_plastic.rs` (Johnson-Cook/plastic
  update, erosion via `ductile::ErosionSet`); Taylor
  bar with contact + plasticity + erosion holds energy
  (drift 1.7e-5) and stable dt.
- 7B explicit shells: `shell/explicit.rs` central-difference
  shell dynamics on the existing element/mass/elastoplastic
  kernels; Ishell 12/24 + Ish3n 30/31 flags; thick-shell
  build/defer verdict recorded with dated defers.
- 7C native laws + rupture: `foam_explicit.rs` native foam
  LAW driver (LOI50 corotational full-stress replay, LOI76
  TRUE-strain path, LOI68 identities), `Law66Shell` port,
  `coupled.rs` native coupled rupture solve (LAW36 +
  FAIL_TAB + Wierzbicki with golden erosion stamps).
  Formulation bands tightened from 0.05 to measured 0.002
  (2x headroom over the 0.001 knee, re-measure after regen).
- 7D kernels + replays + FUNCT_PYTHON: `q4_*`
  Flanagan-Belytschko kernels mirroring hexa8 with a W-tier
  triple; `--series` + `--replay` for SPH (194 channels /
  8730 samples) and ALE (93 channels / 74400 samples) at
  vendor tolerance; native-vs-engine fidelity gap honestly
  reported (native replay exits 1 by design); `pyo3` 0.23
  `/FUNCT_PYTHON` evaluation behind the `funct-python`
  feature (off builds print a loud `DEFERRED`).

### QA runner

- New `just qa-opencourant` recipe: runs the OpenCourant
  subset in `--release` (engine-free native/golden legs,
  `sonium-qa` lib suites with and without `funct-python`,
  and the 15 live-engine legs, which skip loudly without
  `OPENCOURANT_EXE`). Fails on any `FAILED` leg or suite;
  skips never fail.

### Gate evidence (coordinator-observed, real engine)

- Legs: taylor-plastic, shell-explicit, foam-native (6/6),
  rupture-native, `qa-fem-sph`, `qa-fem-ale` all exit 0
  `SUCCESS`; `qa-fem-opencourant-rail-crush` PASS + SUCCESS
  against `exec/engine_linux64_gf`.
- Suites: qa lib 225/0 (240/0 with `funct-python`), compute
  629+, fem 1753+, bench green; rustfmt clean on all new
  files; QA inventory regenerated and fresh.
- `qa_contract` is 54/55: the one failure is pre-existing
  on HEAD (proven via `git show`) with 25 committed 5%
  gates plus scanner false positives (`5.0e-3`, `5.0e-5`,
  `0.0508186` mass values); Phase 7 adds zero new flags.
- `just clippy` is red only on 2 peer-owned Stokes
  collapsible-ifs (0 mentions of Phase 7 files); the fem
  `#[ignore]`d Poiseuille test is peer-owned nightly
  scope. Both recorded as follow-ups, not Phase 7 scope.

### Standing deferrals

- XFEM/IGE (since Phase 3); P5C3 `/FUNCT_PYTHON` on
  default builds (loud deferral until `--features
  funct-python`); native SPH/ALE formulation fidelity vs
  the engine (machinery proven, physics is future work);
  dated 7C small items (LAW36 leg edit, PENTA6 fixture,
  LOI50/LOI76/LAW68 goldens beyond the legs, `Fad_exp`).
