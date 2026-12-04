# FEM extensions since October 11, 2026

Three test files, each named after its Wolfram script, add 35
production-API regression tests. Three physics-specific Wolfram scripts
independently compute the references with exact inputs and 40-digit
evaluation:

- [`fluid_dynamics.wls`](fluid_dynamics.wls) /
  `tests/wolfram_fluid_dynamics.rs`: time integration, turbulence,
  compressible flow, ALE and FSI mortar (17 cases).
- [`rotating_machine.wls`](rotating_machine.wls) /
  `tests/wolfram_rotating_machine.rs`: electromagnetic fields,
  windings, drive, torque, losses, demagnetization and thermal mechanics (14 cases).
- [`solid_mechanics.wls`](solid_mechanics.wls) /
  `tests/wolfram_solid_mechanics.rs`: viscoelasticity, foam,
  plasticity, rupture, shells, solid elements, joints and contact (18 cases).

The scripts use polynomial interpolation, symbolic differentiation,
integrals, linear solves, tensor algebra and Fourier sums, without importing
Sonium results. Each script runs independently and emits its own JSON.

Run from the Sonium workspace:

```sh
# Analytical regression path; also included in qa-wolfram-confidence-fast.
cargo test -p sonium-fem --test wolfram_fluid_dynamics
cargo test -p sonium-fem --test wolfram_rotating_machine
cargo test -p sonium-fem --test wolfram_solid_mechanics

# Require live Wolfram comparisons for the same production computations.
WOLFRAMSCRIPT=/usr/bin/wolframscript cargo test -p sonium-fem --test wolfram_fluid_dynamics
WOLFRAMSCRIPT=/usr/bin/wolframscript cargo test -p sonium-fem --test wolfram_rotating_machine
WOLFRAMSCRIPT=/usr/bin/wolframscript cargo test -p sonium-fem --test wolfram_solid_mechanics

# Equivalent strict Just recipe, using the configured executable or PATH.
just --justfile crates/sonium-qa/Justfile qa-wolfram-fem-extensions-live

# Inspect the reference JSON directly.
wolframscript -file crates/sonium-qa/wolfram/fluid_dynamics.wls
wolframscript -file crates/sonium-qa/wolfram/rotating_machine.wls
wolframscript -file crates/sonium-qa/wolfram/solid_mechanics.wls
```

An unset `WOLFRAMSCRIPT` selects analytical references. Once it is set, a
missing executable, license failure, script error, malformed JSON, missing
case, nonfinite value, or numerical mismatch fails the test. The engine is
launched once for each script per test process. Errors are cached so waiting
tests cannot repeatedly launch a broken oracle. Duplicate case names and
unexpected case counts also fail initialization. The tests always check analytical references
as well as any live output. No unverified Wolfram golden file is checked in.

## Added coverage

| Changed area | Reference and regression behavior |
|---|---|
| Variable-step Navier–Stokes BDF2 | Derivatives of nonuniform quadratic interpolants at four step ratios |
| Adaptive flow stepping | CFL limits, timestep floor and growth limit across a speed sequence |
| Algebraic SST and Newton closure | Viscosity and active/capped speed derivatives |
| Sloshing LES | Smagorinsky scaling, WALE tensor contractions and zero laminar-shear viscosity |
| Compressible transport | Sutherland viscosity and Prandtl conductivity at three temperatures |
| DG P1/P2 | Assembled freestream residuals and integrated conservative quantities |
| ALE | Moving-face Euler flux, swept area, geometric conservation, uniform-field donor remap |
| Motor winding/drive | Park/inverse-Park transforms and step-integrated Faraday voltage |
| Motor field materials | Magnetic field, tangent, energy and coenergy from differentiated energy |
| Motor planar A_z solve | Four-triangle P1 field solution and stack-integrated energy/coenergy |
| Motor transient solid conductors | Backward-Euler eddy solve and floating net-current constraint |
| Motor torque | Spectral terminal work and the finite-frame flux-work polygon correction |
| Motor losses | Bertotti terms, copper temperature/parallel-path scaling, zero-drive resistance |
| Measured iron losses | Log-surface interpolation, W/kg conversion and Bertotti extrapolation |
| Harmonic loss extraction | DC rejection, sinusoidal peak amplitudes, frequencies and Nyquist scaling |
| Irreversible demagnetization | Analytical load-line/knee intersection and remanence-loss latch |
| Motor thermal twin | Uniform heating with an anisotropic operator, shaft sink and watt balance |
| Rotor mechanics | Free thermal expansion and zero thermal stress |
| Frequency-dependent viscoelasticity | Prony spectrum at four positive frequencies; constant and tabulated moduli |
| LAW33 foam | Trapped-air pressure, principal cap and committed compressive stress |
| LAW76 SAMP | Independently calibrated pressure-sensitive quadratic yield surface |
| Explicit foam kinematics | Polar rotation/stretch factors and rotated tensor history |
| Plastic H8 | Reduced/objective and full-Gauss affine stresses and face tractions |
| EAS H8 | Affine strain energy and a rigid-translation null mode |
| Shell section and explicit dynamics | Thickness-integrated stiffness/mass/inertia and free acceleration |
| Corotational quad shell | Affine membrane energy and small-rotation objectivity |
| Coupled plasticity/rupture | Native plastic history transfer, damage integration, erosion threshold and frozen stress |
| Bilinear joint | Both signed knees and hardening branches |
| FSI mortar | Trace integration, opposite interface forces and virtual work |
| Explicit rigid contact | Penalty force magnitude, direction and inactive separated node |

## Interpretation and limits

The audit used changes after October 11 through the October 26 checkout.
Existing Wolfram suites for acoustics, heat transfer, plasticity loading,
multiphysics and eigenproblems remain in place. Existing motor Python
oracles and accelerator parity tests remain complementary checks.

These are bounded independent reference problems, not validation of every
production geometry or backend. Uniform thermal balance does not establish
anisotropic radial-profile accuracy. The H8 check is elastic-limit behavior
of the plastic element, not every yield/history branch. Rotor thermal
expansion does not establish centrifugal failure-speed accuracy. DG
freestream preservation does not establish shock or boundary-layer
convergence. The quad-shell rotation check uses the formulation's
small-rotation DOFs; finite-angle objectivity is not established. Native
motor/sliding-band meshes, full drive/PWM circuits, contact friction and
all GPU dispatch combinations still rely on their separate existing tests.

After local engine activation, all 35 tests passed against the live Wolfram
oracle (49 reference cases). The oracle also produced independently parsed
JSON with no Wolfram diagnostics. No generated golden artifacts are checked
in; the strict live recipe computes fresh references.
