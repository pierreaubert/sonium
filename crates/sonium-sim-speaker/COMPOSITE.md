# Composite diaphragm MVP

This opt-in linear reference study models an orthotropic carbon/resin
diaphragm on its full three-dimensional triangle mesh. It is available for
woofer, tweeter, and additional-driver patches through `composite`, with a
woofer/tweeter entry point in `speaker-sim`.

## Physics and conventions

- FEM: CST membrane + DKT thin-shell bending, using all laminate A/B/D
  blocks. Unsymmetric stacking retains extension/bending coupling.
- Material: explicit E1, E2, G12, nu12, thickness, angle, and density for
  each ply, listed from the negative to positive thickness coordinate.
  Positive moduli/densities and stable plane-stress coupling are required.
- Orientation: the supplied global reference vector is projected into each
  facet; ply angles are measured from that projection. This is a specified
  orientation field, not a simulation of fabric draping. A reference parallel
  to a facet normal is rejected. Triangle winding defines the positive
  thickness direction and acoustic front normal.
- Inertia: thickness-integrated density moments include rotary inertia
  and translation/rotation coupling for asymmetric density distributions.
- Electromechanics: the supplied nodal force-per-ampere vector also
  determines back EMF, preserving reciprocal motor work.
- Acoustics: the actual facet normal velocity drives the existing exterior
  TBEM. Its full condensed pressure map loads the shell through the
  area-weighted transpose trace. The pressure load is solved together with
  structural displacement and coil current, rather than prescribed afterward.
- Modeling outputs are RMS phasors with exp(+i omega t). The BEM boundary
  uses conjugated RMS phasors with exp(-i omega t); there is no peak/RMS scale
  factor here. Average powers have no extra factor of one half.
- Acceptance: structural/electrical residual, exterior true residual,
  condensed/final pressure agreement, passive response, and power balance
  must pass. A small algebraic residual alone is insufficient.

The structural importer welds exactly coincident acoustic normal-seam nodes
before identifying the rim. The cone/dustcap seam therefore stays connected
and does not acquire an artificial clamp. The exported groups retain all
original acoustic node identities.

## Run the demonstration and layup search

From the `sonium` workspace:

```bash
cargo run -p sonium-sim-speaker --example composite_driver > composite_driver.json
```

The example evaluates four symmetric balanced layups, `[theta,-theta,-theta,theta]`,
at equal total thickness for illustrative woofer/tweeter geometries. It records
all candidate configurations, complex responses, impedance, nodal displacement,
facet velocity, powers, residuals, and the best candidate index. Its explicit
toy objective combines a 75 dB on-axis target at 1 V RMS with an azimuthal
mismatch penalty. The coarse demonstration and illustrative carbon/epoxy
constants are not a measured driver design or a converged optimization result.

## Use the standard speaker simulator

First export the driver patch from the exact model and mesh settings you
intend to solve:

```bash
cargo run -p sonium-sim-speaker --bin speaker-sim -- \
  --model speaker.json --composite-driver woofer \
  --export-composite-patch woofer_patch.json
```

Construct a `CompositeDiaphragmConfig` JSON with:

- `plies`: each ply has `e1_pa`, `e2_pa`, `g12_pa`, `nu12`, `thickness_m`,
  `angle_rad`, and `density_kg_m3`.
- `reference_direction`: a global three-component vector.
- `loss_factor`: nonnegative, frequency-independent structural loss.
- `fixed_dofs`: local six-DOF node indexing `[ux,uy,uz,rx,ry,rz]`; the
  exported `clamped_rim_dofs` provides a clamped-diaphragm reference.
- `force_per_ampere`: one global three-component nodal force vector per
  exported structural node. Its sum defines the illustrative motor BL.
- `coil_resistance_ohm` and `coil_inductance_h`.

Then run:

```bash
cargo run -p sonium-sim-speaker --bin speaker-sim -- \
  --model speaker.json --composite-driver woofer \
  --composite-config carbon.json --composite-voltage 1 --output results
```

The result is `results/composite_response.json`, including the configuration,
patch mapping, evaluation points, per-frequency pressure and structural
responses. Use `--composite-driver tweeter` for the other driver. Configuration
node/DOF arrays must be regenerated when geometry or mesh settings change.
This mode is CPU-only and rejects incompatible legacy optimization/export modes.

## Verification

```bash
cargo test -p sonium-fem --test composite_shell
cargo test -p sonium-sim-speaker-modeling --test composite_diaphragm
cargo test -p sonium-sim-speaker --test composite
cargo test -p sonium-sim-speaker --bin speaker-sim composite_
cargo test -p sonium-sim-speaker-modeling --test wolfram_composite_diaphragm
WOLFRAMSCRIPT=/usr/bin/wolframscript \
  cargo test -p sonium-sim-speaker-modeling --test wolfram_composite_diaphragm
```

QA always compares against the checked-in Wolfram golden. Setting
`WOLFRAMSCRIPT` additionally requires successful live evaluation; launch,
kernel, or numerical failures do not silently skip the comparison. The
Wolfram script derives transformed stiffness using stress/strain tensors,
integrates thickness moments and shell energy, and independently integrates
a voltage-driven triangle's Kirchhoff curvature field to predict displacement,
current, and impedance with a synthetic passive acoustic load. This verifies
the material/shell/electromechanical kernels; it is not an independent exterior
BEM or measured-hardware validation.

## Deliberate bounds

The dense path admits at most 600 free shell DOFs and 800 exterior BEM
triangles. One driver is active; all other exterior surfaces are rigid.
There is no rear cavity, compliant surround/spider, added coil/former mass,
nonlinear motor, thermal coupling, or simultaneous two-driver crossover solve
in this MVP. Those mechanisms remain available in other modeling paths and
are not silently substituted here. Damping is a uniform structural loss factor.
Drilling rotations use the existing shell's small artificial stiffness/inertia.
Thin-shell theory omits transverse shear, delamination, and ply failure.

Before design decisions, use measured material/assembly data and refine both
structural and acoustic meshes. Coarse collocation can yield an active acoustic
response, particularly for weakly radiating motion; this study rejects it.
The MVP does not establish mesh convergence or measured speaker accuracy.
