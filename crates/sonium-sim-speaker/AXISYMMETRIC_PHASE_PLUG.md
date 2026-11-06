# Resolved axisymmetric guide and phase-plug component

`waveguide_acoustics::AxisymmetricGuideStudy` solves a scalar P1/P2 fluid Helmholtz
problem on an actual meridional mesh. It consumes the product-owned
`ProductWaveguideDesign`, including its optional `phase_plug`. The central body
has a zero-radius tip, exponential growth and a mouth radius; zero growth gives
a straight cone. An optional annular solid has independently tapered inner and
outer radii and two axial cap positions. Geometry and source travel clearances
are explicit assumed inputs, not dimensions measured from the L150 paper.

The solver resolves radial pressure variation and scattering around the ring.
It does not replace the multidimensional guide interior by a 1D horn equation.
Its default **local matched mouth impedance is rho*c**, so it is a component
reference rather than a free-space radiation/directivity calculation. The optional
uniform rigid duct continuation below is another explicit component boundary model. That
boundary is exact for a normally travelling plane wave, not arbitrary higher
radial modes. Above modal cutoffs it can reflect modes and affect the comparison.
A mesh-converged answer to this boundary problem would still require a qualified
exterior map before being used as a speaker prediction.

## Geometry and conventions

The source is a prescribed flat piston at local z=0; the mouth is z=guide depth.
The product baffle is the mouth plane, so product axial coordinates are
`z_product = z_local - depth` before the product's placement transform. Guide
profile parameter t=1 is the source, t=0 the mouth. The present executor requires
identical H/V profiles. Asymmetric profiles and non-axisymmetric supports need 3D.
A distributed titanium dome, its clearance to the plug, and feedback into its
motion are not represented by this planar prescribed source.

Exact feature stations include profile knots, central-body tip and ring caps.
Roundoff-close uniform stations defer to these exact positions. Distinct physical
features below the coordinate separation envelope are rejected. Radial bands
follow the actual central/guide/ring profiles; ring interiors and orphan nodes
are removed. Fluid gaps are checked on prepared stations. The actual piecewise
linear geometry has ordered nonintersecting cross-sections; this is not a proof
of the continuous spline's clearance between samples. Curved-shape refinement
remains part of qualification.

The mesh retains physical groups `guide-fluid`, `source`, `matched-mouth`,
`guide-wall`, `phase-plug/central`, `phase-plug/ring` and `symmetry-axis` where
present. Source/mouth areas and the revolved fluid volume are computed from the
same mesh and r-weighted FEM matrices. No port or solid volume is added back
implicitly. Legacy cabinet BEM and product meshes reject the new phase-plug
field explicitly, rather than executing geometry with the plug dropped. Guides
without that optional field preserve their serialized JSON bytes.

All phasors are RMS exp(+i omega t). Using per-radian FEM matrices, the system is

```
(K - k² M + i k B_mouth + i omega rho Y_wall B_wall) p
    = i omega rho B_source 1 v_source
```

The existing Sonium axisymmetric volume forms are reused. Boundary mass
matrices include all trace unknowns for the selected pressure degree. Full physical integrals multiply by 2*pi. Input
impedance is source-average pressure divided by inward volume flow. The returned
mouth transfer is average pressure divided by source velocity, in Pa s/m; it is
not far-field sensitivity. RMS source work equals matched-mouth outflow plus
declared wall dissipation, with no peak-amplitude half factor.

Rigid surfaces use zero admittance. The optional real resistive wall model uses
the product guide's declared specific resistance on guide, central and ring
surfaces. This is not a thermoviscous boundary-layer model. Narrow-gap losses,
material dispersion, nonlinear flow, supports and full driver coupling require
separate implementations and evidence.

## Resource and validity envelope

The legacy dense component reference admits at most 900 prepared nodes,
2–128 base axial intervals, 1–32 radial intervals per band and 1–128 frequencies.
Feature stations count against capacity before node or matrix allocation.
Speaker-scale coordinate inputs are bounded to 10 nm–10 m; medium and frequency
bounds protect finite arithmetic rather than certify physical validity. The
prescribed source must be nonzero and at most Mach 0.01; this source condition
does not establish local gap-flow linearity. The returned assumptions remain
authoritative. This changes no production BEM storage or loading gate.

Every affine element passes fallible FEM geometric preflight before assembly.
Every frequency must pass finite-state, independently recomputed equation
residual and RMS-work closure gates of 1e-8. No partial successful sweep is
returned if a later frequency fails. These are algebraic gates; they do not
prove mesh, curved-shape, frequency, wall-model or termination accuracy.

## Reproduction

Build the component command, then run a frozen JSON study:

```bash
cargo build --manifest-path sonium/Cargo.toml -p sonium-sim-speaker --example axisymmetric_waveguide_reference --offline
sonium/target/debug/examples/axisymmetric_waveguide_reference STUDY.json > RESULT.json
python3 tests/speaker-contract/run_waveguide_reference.py --output /tmp/new-guide-reference
```

The command preserves exact input JSON and SHA-256, original typed study, actual
mesh and all complex nodal pressure states. The campaign compares guide-only,
guide plus central body, and guide plus central body/ring at three meshes over
1.8/5/10/15/20/22 kHz. These are assumed component geometries. Its independent
Python checks reconstruct fluid volume, source/mouth areas and ring exclusion,
audit RMS work, and retain successive complex input-impedance/mouth-transfer
changes. All frozen source and executable identities are checked after execution.

Analytical circular and annular matched-duct tests check absolute impedance,
propagation phase, physical volume and RMS work. Additional tests cover complex
source scaling/rotation, wall loss, ring caps/solid exclusion, source travel,
clearance/asymmetry/capacity rejection, old JSON compatibility and explicit
unsupported-lowering rejection. This supplies an initial resolved phase-plug
building block; native study integration, free-space fields/beamwidth, a bare-dome
reference, 3D supports and full-band physical qualification remain open. No
original paper-example status or existing failed loading gate is promoted.

## Retained component results

The [nine-case campaign](../../../reference/speaker/validation/axisymmetric-phase-plug-v1/report.json)
completed all 54 frequency states with frozen producers. Independent P1
volume/edge reconstruction gives maximum equation residual 2.25e-13 and RMS-work
closure defect 8.78e-15. This verifies algebraic/component consistency, not the
termination model or high-frequency accuracy.

All three mesh criteria fail. Final complex impedance changes are 5.6865%,
2.8865% and 5.0523% for guide/central/ring. Relative mouth-transfer changes reach
1023.975%, 170.100% and 49.811%. The guide-only 20 kHz candidate transfer magnitude
is just 1.6391 Pa s/m while its absolute complex change is 16.7840 Pa s/m. Keep
both values when interpreting the ratio. The
[absolute-change artifact](../../../reference/speaker/validation/axisymmetric-phase-plug-v1/absolute-refinement.json)
and [reviewed figure](../../../reference/speaker/validation/axisymmetric-phase-plug-v1/comparison.png)
retain that distinction. No qualified design advantage or paper acceptance is
established by these curves. A scalable refined reference and qualified exterior
termination are the next numerical requirements.

## Sparse refinement path

The optional study field below selects exact sparse supernodal LU with nested
dissection and strict partial pivoting:

```json
"solver": {
  "backend": "sparse_lu",
  "max_prepared_nodes": 32768,
  "max_factor_bytes": 134217728
}
```

Omitting `solver` preserves the original dense path and its 900-node admission
limit. Explicit `dense_reference` also selects that path; sparse execution never
falls back to dense allocation. Old study JSON serializes without adding a
solver field. Sparse studies permit up to 512 axial cells and 128 cells per radial
band, subject to their explicit prepared-node cap (hard maximum 65536).

The source operator is assembled in COO and compressed to CSR. No square dense
operator is constructed in the sparse branch. Each frequency retains actual CSR
entry/payload counts, factor entry count and solver-reported factor bytes.
Residuals are independently reconstructed from the original FEM volume and
boundary forms, rather than trusting either backend's assembled operator or
factor diagnostics. The existing 1e-8 residual and RMS-work gates remain fixed.

`max_factor_bytes` accepts at most 512 MiB and is enforced by the configured
solver **after numeric factorization**, before accepting its result. This is not
an allocation-time or peak-process memory cap. CSR payload, reported factor
payload, temporary workspaces and observed process RSS are different quantities.
Node/cell bounds apply before geometry allocation; retained GNU-time records
measure the component processes independently. No BEM capacity or gate changes.

Run the sparse campaign and independent audit with:

```bash
python3 tests/speaker-contract/run_waveguide_sparse_reference.py --output /tmp/new-sparse-guide
python3 tests/speaker-contract/audit_waveguide_reference.py /tmp/new-sparse-guide
python3 tests/speaker-contract/export_waveguide_sparse_reference.py /tmp/new-sparse-guide
```

The retained four-level campaign reaches 17794/17876/16030 nodes for guide,
central and ring. It still does **not** meet the combined 1% criterion: final
complex impedance changes are 0.2240%, 0.3220%, 0.8410%, while corresponding
mouth-transfer changes are 4.6490%, 7.0011%, 14.3858%. Passing the load-only change
would hide the unresolved observation channel. This does not establish higher-mode
mouth termination accuracy, frequency-grid convergence or free-space radiation.

## Quadratic pressure on the same geometry

`pressure_degree: 2` opts into quadratic pressure (Tri6/Line3). Omitting the
field retains degree 1, including its original serialized study representation.
Only degrees 1 and 2 are admitted. Shared edge midpoints are counted against the
explicit prepared-node budget before allocation. The promoted mesh preserves the
original affine triangles, physical groups and piecewise-linear boundary; this
changes pressure approximation, not curved-shape accuracy.

Quadratic volume forms use degree-consistent quadrature. All quadratic boundary
terms include endpoint and midpoint pressure unknowns, using three-point Gauss
integration of the r-weighted trace products. The legacy P1 boundary helper alone
would omit those unknowns. Tests check the full trace integral, analytical
circular/annular propagation, dense/sparse field agreement and resistive RMS work.

Explicit sparse policies can now request up to **65536 pressure nodes**. Existing
32768-node policies retain that bound and dense defaults remain 900. The retained
quadratic campaign requests 65536 nodes and a 256 MiB reported-factor bound. This
bound is checked after numeric factorization; observed process RSS reached
804072 KiB (about 785 MiB), whereas the largest reported factor payload was
100001120 bytes. It is not an allocation-time or process memory guarantee.

The retained `reference/speaker/validation/axisymmetric-phase-plug-p2-v2` campaign
contains ten cases at the same six saved frequencies. Guide/central use three
meshes; ring uses four, with the same 1.5× interval refinement ratio. The initial
three-level ring result failed the non-increasing impedance-change condition and
is retained separately as `axisymmetric-phase-plug-p2-v1`, with its original
producer sources. The additional ring mesh reaches 63326 pressure unknowns.

Final maximum successive complex impedance changes are **0.003753%, 0.007283%,
0.042939%** for guide/central/ring; corresponding mouth-transfer changes are
**0.024320%, 0.055443%, 0.264611%**. All meet the existing sampled 1% criterion,
with neither final change increasing. These are sampled differences, not error
bounds or continuous-band convergence. Independent Python P2 volume/edge
reconstruction audits all 60 states: maximum equation residual 7.93e-12 and
RMS-work defect 7.30e-15. Six actual legacy P1 reruns preserve the serialized study,
mesh, nodal pressure, impedance, transfer and RMS powers bit for bit.

Controlled P1/P2 comparisons on identical affine geometry still differ in mouth
transfer by **8.17%, 12.03%, 12.34%** at the respective finest shared geometries.
This is an unresolved pressure-discretization sensitivity, not an absolute error
estimate. Earlier P1 failures remain valid historical evidence. Higher-mode mouth
termination, frequency-grid/shape refinement, free-space radiation, dome feedback,
thermoviscous gaps, native integration and measurements remain open. No original
paper status, failed aperture-loading gate or full-product qualification changes.

```bash
python3 tests/speaker-contract/run_waveguide_p2_reference.py --output /tmp/new-p2-guide
python3 tests/speaker-contract/audit_waveguide_p2_reference.py /tmp/new-p2-guide
python3 tests/speaker-contract/compare_waveguide_orders.py --help
python3 tests/speaker-contract/export_waveguide_p2_reference.py /tmp/new-p2-guide
```

## Multimode uniform rigid duct continuation

The optional study field below replaces local matching by a **different declared
boundary problem**: an infinitely long uniform rigid circular/annular duct with
the actual mouth's inner/outer radii. It does not model an aperture opening into
free space, a finite baffle or a cabinet. All guide surfaces must currently be
rigid; a lossy continuation needs a different transverse spectral problem.

```json
"mouth_termination": {
  "model": "uniform_rigid_duct",
  "max_transverse_dofs": 256
}
```

Omitting the field preserves local matching and old serialized studies. An
explicit `{"model":"local_matched"}` selects that same default. The transverse
budget admits 2–256 pressure DOFs and is checked before allocating dense radial
matrices. It is separate from the sparse volume-node and factor-payload policies.
The mouth must be a connected affine radial interval in one axial plane.

The radial FEM problem uses `K_t phi = lambda M_t phi` with natural rigid/axis
conditions and the selected P1/P2 trace basis. Three-point Gauss integration
includes the radial Jacobian. Symmetric mass whitening and the existing Sonium
symmetric eigensolver produce all discrete transverse modes. Their normalized
residual and mass-orthogonality defects must each be at most 1e-9. No truncated
subset is silently substituted. The result exports global mouth indices, both
radii, squared transverse wavenumbers, normalized pressure shapes and their mass
weighted duals. The constant-mode eigenvalue is fixed at zero after checking the
spectrum and the independently recomputed generalized residual.

For RMS exp(+i omega t), outgoing fields are `phi exp(-i beta z)` with
`beta=sqrt(k²-lambda)` for propagating modes and `beta=-i sqrt(lambda-k²)` for
evanescent modes. The weak boundary operator is

```
T = sum_m (i beta_m) (M_t phi_m) (M_t phi_m)^T
```

Thus propagating modes carry nonnegative power, evanescent modes decay and carry
no net axial power, and cutoff has zero modal admittance. Mouth power is
`2*pi/(omega*rho) sum Re(beta_m) |phi_m^T M_t p|²`. The original-form volume
residual applies the modal projection separately from dense/CSR operator
assembly. The original 1e-8 volume-residual and RMS-work gates remain unchanged.
This is a discrete transverse DtN map; it does not remove volume dispersion or
prove continuum modal convergence. The spectral/outgoing-boundary construction
is consistent with [Demkowicz, Gopalakrishnan and Heuer's waveguide analysis](https://web.pdx.edu/~gjay/pub/imped_waveguide_stability.pdf),
with the outgoing signs adapted explicitly to this component's phasor convention.

Tests check the first two nonzero circular axisymmetric Neumann cutoffs
(`J1(alpha)=0`), full trace completeness, propagating/evanescent branch and RMS
power, circular/annular plane waves, dense/sparse plugged fields and admission
rejections. Independent qualification additionally requires radial/volume/grid
refinement and comparison of declared boundary models. A change between these
models is sensitivity to an assumption, not an absolute error estimate or a
physical improvement of the speaker.

```bash
python3 tests/speaker-contract/run_waveguide_duct_reference.py --output /tmp/new-duct-guide
python3 tests/speaker-contract/audit_waveguide_duct_reference.py /tmp/new-duct-guide --receipt /tmp/new-duct-guide/independent-verification.json
python3 tests/speaker-contract/export_waveguide_duct_reference.py /tmp/new-duct-guide
python3 tests/speaker-contract/check_waveguide_duct_rejections.py --output /tmp/duct-rejections
```

The independent auditor requires NumPy/SciPy and records their versions. It
rebuilds P2 volume/edge matrices and solves the generalized transverse problem
independently with SciPy, rather than trusting the exported mode vectors. No
native phase-plug UI acceptance, free-space directivity or paper qualification is
implied by these headless component studies.

The retained `reference/speaker/validation/axisymmetric-phase-plug-duct-v1`
comparison runs ten duct cases at three guide/central meshes and four ring meshes,
plus three finest local-matching replays. All three complete local result objects
replay identically, including serialized study, mesh, complex fields, observables,
RMS powers and diagnostics. Final duct impedance changes are **0.006852%,
0.021839%, 0.037189%** for guide/central/ring, with mouth-transfer changes
**0.043897%, 0.048338%, 0.129389%**. All meet the same sampled criterion; no
continuous-band or physical-error bound follows.

On identical finest meshes, changing only the termination changes complex input
impedance by up to **45.61%, 29.13%, 31.21%**, and mouth transfer by **32.89%,
80.95%, 46.28%**, respectively, relative to the duct result magnitude. Maximum
absolute mouth-transfer changes are **25.23, 15.65, 15.43 Pa s/m**; the retained
CSV/report also preserve each original complex value. These controlled results
show why algebraic and sampled mesh gates cannot qualify an assumed mouth model.
They do not identify either boundary problem as the actual speaker exterior.

Independent NumPy/SciPy reconstruction audits all 60 duct states, with maximum
volume equation residual **1.15e-10**, RMS-work defect **1.15e-11**, modal-action
difference **1.02e-10**, and observable replay difference **1.63e-15**. The largest
observed duct-process peak RSS is **845260 KiB (~825 MiB)**, versus a largest
reported factor payload of **105788336 bytes** and CSR payload **18463752 bytes**.
Factor acceptance remains a post-factorization payload check, not a process cap.

## Canonical service and native component view

`guide_workbench::execute` adapts the portable resolved-guide request to this
product-owned solver, preserving its scientific controls and full numerical
result. `solve_with_control` reports only completed frequencies and checks
cancellation before preparation and around each solve. Direct factorization is
not internally interruptible; no partially completed successful sweep is returned.
The existing product worker publishes `guide::GuideRun` through the same immutable
snapshot, persistent supervisor, exact-job cancellation and atomic-result path
as other native studies. It does not run guide physics in the UI or create a
second execution service.

The native reference project is
`reference/speaker/l150/guide-phase-plug-demo.json`. This is a standalone component
project, with empty physical assembly fields and six explicit assumed studies.
The native view binds saved fields to the exact project/study, displays the
meridional fluid section and complex observables, and compares opposite mouth
models only when all other controls and geometry agree. It does not attach this
prescribed planar source to a physical dome/cabinet or supply free-space results.
