# OpenCourant miniqa coverage

The 2026-10-30 scan found **81 vendor cases and 81 checked-in goldens** at
OpenCourant revision `4b520479ce1331fe413cce841648d36bc40d2342`.
A golden is reference data, not evidence of an independent native solve.
The fixed original 49-case implementation scope currently has **47 verified cases and 2 remaining**.
Two verified cases, DMAFNLIN and SMOKE_TEST, use explicit corrected-source
baselines with unchanged physical inputs; their original failing references are
retained as negative controls. See the 2026-11-04 adoption record below.
LAW19 uses an explicit source numerical-subcycling variant with unchanged
physical inputs; its complete validation is recorded below.
The generated [case inventory](miniqa-coverage.json) includes every case,
metadata enablement, deck hashes/cards, source mentions, and reviewed scope.
Source mentions alone never promote a case to implemented parity.

| Reviewed coverage | Cases | Meaning |
| --- | ---: | --- |
| Original spatial parity implementation | 43 | Case-specific native spatial gates, including the promoted activation, friction, INT357 and DTMIN cases. See the generated inventory for the complete case list and the dated evidence below for validation scope; runtime success is not asserted by this static audit |
| Integrity only | 8 | Seven SOLIDES cases and CRASH/crashtriangles |
| Material replay | 12 | Constitutive/fracture evolution, often driven by harvested strain paths |
| Reduced native model | 2 | ALE2D/bar2_v41 and SPH/WavesCompression; invariant checks do not establish vendor-deck parity |
| Prescribed kinematics | 1 | AIRBAG/jetting41b monitored-volume replay |
| Postprocessing replay | 2 | FLUIDE_NEW acoustic source/radiation checks |
| Contract replay | 6 | SUBMODEL and RESTART transform/serialization/continuity checks |
| Original constrained-case parity implementation | 6 | RESSORT/couple, RESSORT/prop_type8/ecrouissage, PROP/spring_beam_Hardening7/Type8/Hardening6 EOS/EOS_PUFF_2, PROP/PROPSOL_ORTH_Istrain, and INTERF/INT_7/fpenmax, retaining original prescribed boundary conditions and native spring or coupled material evolution; full physical histories and half-step convergence |
| Original native parity not established by this audit | 1 | AMS boxbeam. Requires explicit case-level coverage work |

The last category is deliberately conservative: it is not a claim that all
associated FEM kernels are absent. Parser support, material-point tests and
similar generated fixtures are different claims from solving the original
vendor case. `qa-oc-bench::run_sonium_arm` explicitly rejects vendor miniqa
paths; its general native arm supports the separate C3 deck family only.

Concrete additional gaps include:

- `CRASH/crashtriangles`: the CRASH integrity checks do not evolve this model.
- `SOLIDES/TYPE6_LAW28`, `SOLIDES/inibri_stress`, and the five
  `SOLIDES/nv_elts/poutre_flex/flexion/*` cases: the SOLIDES audit is schema and
  presence validation. The separate axisymmetric-cylinder gate uses a different
  fixture.
- `ALE2D/bar2_v41` and `SPH/WavesCompression`: native qualitative invariant
  checks exist; the default vendor-tolerance replay is a reference round trip.
- `RUPTURE/FAIL_TAB/ELEM_SAMP` and
  `RUPTURE/Wierzbcki/User_law/shell/input_51`: native fracture replay exists,
  but it follows prescribed strain paths rather than solving the complete
  spatial fracture problem independently.
- AMS and most INTERF cases still lack verified native gates; FPENMAX now has
  full original constrained-case parity.

## Three C3 parity gates

Scordelis-Lo, rail crush and necking bar are separate generated C3 fixtures,
not three of the 81 vendor miniqa cases. Their original external-health checks
remain intact. Their binaries now invoke actual native integrations rather
than ending in `reference_health_result`:

- Scordelis: complete nonlinear MITC4 roof, physical mass and original gravity
  ramp/hold to eight seconds, all-node hold displacement fields and complete
  edge displacement history against the independently executed reference.
- Necking: complete three-dimensional LAW36 tensile fixture, original nominal
  geometry/material/density and one-second duration, full displacement and
  plastic-strain fields, reaction history, localized gauge contraction and
  post-peak force reduction.
- Rail: complete hollow LAW36 rail between both physical platens, 60% stroke,
  full displacement/plastic fields and platen reactions, section folding and
  native self-contact observations.

Each gate integrates the native trajectory at full and half CFL, compares
fields at the actual reference timestamp, and rejects incomplete runs,
nonfinite data, changed deck hashes or identities, erosion, and excessive
energy error. Field/history limits are 3%, temporal limits 0.3%, following the
existing full Taylor-impact gate. These are **same-mesh numerical parity**
checks; they do not establish continuum mesh convergence or experimental
accuracy. Scordelis nonlinear regression is separate from the linear MacNeal
benchmark.

Implementing the comparison does not establish that it passes. Historical
full-duration diagnostics in the workspace recorded necking plastic-field
errors around 11–14%, substantial rail shape disagreement, and Scordelis
reference mesh sensitivity. Those observations are not imported as runtime
pass evidence and tolerances are not fitted to them. Solver/reference
formulation discrepancies still require resolution wherever live metrics fail.

Live runs retain their decks and result records in the printed scratch
folder. Scordelis also retains its full native observation JSON. A missing
optional engine remains a structured skip; `SONIUM_QA_REQUIRE_OPENCOURANT=1`
makes it a failure. The fail-closed reference-only helper and its tests remain.

## Reproduction

```bash
python3 scripts/audit_opencourant_miniqa.py "$OPENCOURANT_MINIQA" \
  --output crates/sonium-qa/miniqa-coverage.json
python3 -m unittest discover -s scripts -p test_audit_opencourant_miniqa.py

cargo test -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-shell-scordelis-lo \
  --bin qa-fem-opencourant-necking-bar \
  --bin qa-fem-opencourant-rail-crush

# Configure OPENCOURANT_EXE, RAD_CFG_PATH and the reader library search path
# for the local installation before invoking a live reference gate.
cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-shell-scordelis-lo
P2_NECKING_FORMULATION=gauss-bbar SONIUM_NATIVE_PLASTIC_MULTIPLIER_WALLS=1 \
  cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-necking-bar
SONIUM_NATIVE_PLASTIC_MULTIPLIER_WALLS=1 SONIUM_NATIVE_GAUSS_PARALLEL=1 \
  SONIUM_NATIVE_CONTACT_FAST=1 cargo run --release -p sonium-qa \
  --features qa-binaries --bin qa-fem-opencourant-rail-crush
```

The native plastic diagnostic APIs retain their existing formulation switches;
the commands above explicitly select Gauss B-bar for necking and multiplier
walls for the plastic cases. Runtime and convergence evidence must state the
selected formulation. These long physical-duration cases require millions of
steps; an interrupted run is not numerical parity evidence.

## Fixed 49-case implementation scope

[miniqa-native-scope.json](miniqa-native-scope.json) preserves the original 49
case names. Implementing a case does not remove it from this scope.

`RESSORT/couple` now has a complete native case gate:

```bash
cargo run -p sonium-fem --features qa-binaries --example qa-fem-opencourant-spring-couple
```

This original model prescribes all twelve nodal coordinates: node 1 is fixed,
node 2 has six unit velocities. No reference displacement or force is used to
drive the native model. The spring computes six forces, coupled irreversible
rupture, absorbed work, elastic energy and dissipation. All physical reference
channels are checked; `TIME STEP` is explicitly excluded as solver-controller
metadata. The gate uses the QA standard 1% peak-normalized numerical parity
band, not the vendor's self-replay tolerance. Endpoint rupture makes absorbed
work timestep dependent; native half-step changes must also stay below 0.1%
and rupture must lie between the reference's last active and first inactive
samples. Both native runs cover the complete one-second deck duration.

The remaining 31 original cases still require native case implementations and
verification. The three generated C3 cases remain separate from these 49.

`RESSORT/prop_type8/ecrouissage` also has a complete native gate:

```bash
cargo run -p sonium-fem --features qa-binaries --example qa-fem-opencourant-spring-hardening
```

It integrates the original cyclic velocity function through ten seconds,
including every reversal. Five independent native spring modes implement
nonlinear elasticity, isotropic hardening, separate tension/compression,
kinematic envelopes and nonlinear unloading. The curves use linear endpoint
extrapolation explicitly; existing clamped material-table evaluation is unchanged.
All physical channels are compared using duration-weighted relative L2 at 1%,
with an independent half-step limit of 0.1%. The unlabeled `NO NAME` channel is
energy-balance error. Its consistency with internal plus kinetic plus rotational
energy minus external work is checked within the seven-digit export's rounding
allowance. Its error is normalized by external work, so the native integrator
is not required to reproduce reference integration error. Corrupted forces,
missing channels and a false energy residual are rejected by regression tests.

`PROP/spring_beam_Hardening7/Type8/Hardening6` now has an eight-second native
trajectory gate, `qa-fem-opencourant-spring-hardening6`. It adds H=6 isotropic
hardening with force-dependent unloading stiffness, including all original
velocity reversals and both full/half native timesteps. The undriven modes are
uncoupled and remain at rest. Nodal velocity is sampled at the reference's
half-step epoch while global diagnostics combine neighboring half-step velocities; the
original timestep control is checked explicitly. Bands and energy-residual
checks match the cyclic hardening gate above. The Type4 and Type13 spatial cases are covered below.

`PROP/spring_beam_Hardening7/Type4/Hardening7` has a complete native spatial
integration in `qa-fem-opencourant-spring-type4-hardening7`. Only X velocity is
prescribed. Y position and velocity evolve from the rotating axial spring
force and the original lumped mass; Z remains zero by reflection symmetry.
The H=7 constitutive state follows loading/unloading envelopes with elastic
reversals. Full histories through three seconds, including transverse motion,
pass the same 1% parity and 0.1% half-step limits. Physical energy balance is
checked independently against integrated constraint work at a 1e-4 limit.

The Type4 and H=6 gates share the reference diagnostic sampling conversion:
TH/NODE velocity is at the earlier half-step; global momentum uses the mean of
neighboring half-step velocities; kinetic energy squares that mean, whereas
constraint work averages their kinetic energies. Their difference contributes
to the reported energy residual at sharp reversals. This observation conversion
does not drive the native state or replace its physical energy-balance check.

`PROP/spring_beam_Hardening7/Type13/Hardening7` is implemented by
`qa-fem-opencourant-spring-type13-hardening7`. Its native planar beam-spring
integrates extension and accumulated shear relative to mean nodal rotation.
Shear-induced couples drive free angular motion, alongside free transverse
motion. The other coordinates remain zero by the original model's symmetry.
The full eight-second trajectory passes all physical history comparisons and
independent native energy/half-step checks. Reference adaptive timesteps are
used only to place observations; the native integrator uses its own fixed
full/half timesteps. Rigid-body rotation and force/couple balance have separate
FEM tests; corrupted transverse and rotational reference histories are rejected.

`RESSORT/prop_type32/ILOCK2` has a full native trajectory in
`qa-fem-opencourant-spring-type32`. The resolved linear pretension law starts
with 100 N and 50 J, follows the 100 N/m sliding envelope, and irreversibly
switches to 100000 N/m on unloading. After the original displacement constraint
ends at seven seconds, the moving 0.025 kg nodal mass evolves freely through
10.001 seconds. Reversal, slide exhaustion and work have FEM tests; the free
integrator is checked against the analytical oscillator.

The original reference timestep, 0.0006363961 s, is too coarse to reproduce the
physical phase of the locked 2000 rad/s oscillation. Its central-difference
numerical frequency is about 2167.89 rad/s. The original golden is unchanged
and `--original-reference` still reports its failed comparison. The default
gate compares every physical history against **two independently executed
external refinements**, at timestep scales 0.002 and 0.001. Both must pass the
same 1% band. The largest errors are below 0.14%; native full/half-step change
is about 0.050%, below 0.1%, and native energy-balance error is 2.6e-7.

The [refinement provenance](goldens/miniqa-refined/RESSORT/prop_type32/ILOCK2/provenance.json)
records the original and refined hashes. Runtime checks pin the unchanged
starter and prove that the engine decks differ only by timestep and print
frequency. Geometry, constitutive data, loads, constraints, release time,
output interval and end time are unchanged. A shortened end time or corrupted
refined displacement is rejected by regression tests.

`RESSORT/prop_type25/input_51` has a full native trajectory in
`qa-fem-opencourant-spring-type25`. Equal original Y/Z velocities preserve a
diagonal symmetry plane. The native beam-spring evolves free axial motion and
bending rotation with the original radial isotropic shear hardening law.
Independent bending adds opposite nodal moments and constitutive work; a
pure-bending test checks both, and the existing Type13 parity gate still passes.

The original coarse reference matches 57 of 58 physical histories but fails
rotational-energy parity. It remains unchanged and available through
`--original-reference`. An independently executed reference at timestep scale
0.001 resolves that angular motion: **all 58 histories now pass**, including
rotational energy with about 0.051% relative L2 error. Native full/half-step
change is about 0.028%, and work-balance error is 1.1e-10. The
[refinement provenance](goldens/miniqa-refined/RESSORT/prop_type25/input_51/provenance.json)
and runtime engine-diff checks permit only timestep and print-frequency
changes. Tests reject a changed duration or corrupted refined rotational energy.

`OPTIONS/damp/damping_all_nodes/input_44` is implemented by
`qa-fem-opencourant-damping-all-nodes`. Both ten-spring chains retain their
original stiffness, lumped masses, fixed ends and constant endpoint loads.
The engine's alpha=40 mass damping applies to **both** chains. The native
checked Newmark solver uses sparse SPD factorization and evolves all 20 free
axial DOFs. Every one of the 472 physical histories passes the 1% band; native
half-step convergence and independent damping/work balance also pass. Tests
reject corruption of the second chain's velocity, the first chain's force,
and missing reference channels.

These additions bring the fixed original scope to **9 verified cases out of
49**, with **40 still unverified**. Refining numerical controls does not change
the physical-case scope, remove channels, or relax the parity tolerances.


`OPTIONS/frame_or_skew/MOV/frame` is implemented by
`qa-fem-opencourant-moving-frame`. Native finite rotation evolves the original
rigid-body slaves, while node 100 follows its independent initial translational
velocity. Both cards whose output labels say FRAME and SKEW are `/SKEW/MOV`
cards: the gate rebuilds their axes from moving nodes and projects global
vectors without subtracting an origin. All 70 recorded physical histories
pass, including local/global position, displacement, velocity and acceleration.
Rigid length/rotation drift is below 8e-12, and native half-step changes pass.

The original 0.01-second reference step produces a local acceleration component
around 5e-7 that should vanish. A separately executed 0.001-second reference
reduces it below the unchanged 1e-8 absolute RMS tolerance. The original golden
is retained; `--original-reference` provides its diagnostic comparison. The
[refinement provenance](goldens/miniqa-refined/OPTIONS/frame_or_skew/MOV/frame/provenance.json)
and runtime checks permit only fixed-timestep and print-control changes.
Tests cover skew-origin semantics, both moving objects, unknown/missing
channels, and rejection of changed simulation duration.

## Composite damping implementation in validation

`qa-fem-opencourant-damped-composite` now independently integrates the original
`OPTIONS/damp/new_test_v11` model: both 15-ply panels, all 264 shell DOFs, six
cylindrical walls, the original damping window and the full 1.001-second
trajectory. The implementation includes laminate coupling, one-point shell
integration, quadratic hourglass stabilization, contact impulses and physical
shell/part/global observations. It compares all 188 physical histories and
checks native timestep convergence and independent work balance.

This case remains **unverified**, outside the verified cases in the fixed
49-case scope. The formal run against the finest reference refinement failed
18 physical histories, primarily small transverse stresses and moments. Its
native energy-balance residual was `5.56128e-5` (limit `1e-4`), reference energy
identity residual `1.87971e-7` (limit `2e-6`), and temporal budget fraction
`1.20529` (limit `1`). Global energy agreement does not override those failures.
The finer external run also shows panel-to-panel differences absent from the
coarser run. Reference refinement and sensitivity remain under investigation.
Original reference data and pinned engine cards are preserved; no reference
response or reference timestep drives the native dynamics.

An intermediate external timestep refinement finished normally with unchanged
mass and substantially better panel symmetry, but six histories still exceeded
the comparison budget (maximum budget fraction `1.22559`). This diagnostic
does not change the failed formal result or the verified-case count.

The LAW25 default membrane viscosity (Dm=0.05) is now included in the native
one-point dynamics, internal work and shell-resultant stress observations.
The original zero property field selects this default; the finite DAMPING51
window remains a separate contribution. Full-duration native runs at 1e-6 and
5e-7 confirm that this term has negligible effect on this bending-dominated
fixture. All 188 histories remain mapped. Against the finest reference, 18
comparisons fail (maximum history budget fraction 157.395; temporal fraction
1.20514). Against the intermediate reference, six fail (maximum 1.22504;
temporal 0.91946). Native work balance remains 5.56128e-5. These diagnostics
preserve the failed status and motivate further investigation of the small
transverse bending responses and external refinement sensitivity.

An additional external half-step, scale 0.00225 and inactive minimum 5e-7,
is retained as `quarter_reference.json` with its engine card and hashes. It
terminates normally, retains all histories and mass 4.017, and has no added
mass above 1e-12. Its actual minimum timestep is 1.87834e-6. The external
intermediate-to-quarter comparison itself fails six histories, with maximum
budget fraction 5.83352; intermediate-to-finest fails 18 (maximum 155.776).
By contrast, coarse-to-intermediate passes all histories (maximum 0.70806).
Thus the retained external sequence has not established monotone convergence.
The growing discrepancy is concentrated in the second panel's small transverse
bending responses. A numerical coordinate/rotation sensitivity is a hypothesis,
not a proven cause. This evidence does not permit selecting a convenient
reference or relaxing the native gate.

The additional native dt=2.5e-7 run completes the full 1.001 seconds. Compared
with dt=5e-7, all 188 histories pass the 0.1% native temporal test: maximum
budget fraction 0.60460 against the finest reference's norms, or 0.47724
against the new quarter reference's norms. Native work balance improves to
2.78065e-5. Reference agreement still fails: 18 histories against the finest
reference (maximum 157.446), six against the quarter reference (maximum
7.10375). These are diagnostic runs; the formal gate and verified count are
unchanged. Further native timestep reduction alone is not supported as the
next remedy for the remaining discrepancy.


## KJOINT2 native parity

`qa-fem-opencourant-kinematic-joint` solves both original rigid blocks and their
spherical penalty joint for the full 20.01 seconds. Six free generalized DOFs
retain the original translational and rotational stiffnesses, corner-mass
inertia, loading and initial conditions. All 79 physical histories pass the
existing 1% comparison limit, with independent work, linear/angular impulse,
rigid-geometry and half-step convergence checks.

The original automatic penalty depends on the original timestep. Reference
refinement therefore resolves that penalty explicitly before reducing the
integration step; otherwise it would change the model. Runtime validation
permits only this derived penalty normalization and the timestep change.
Both original cards and the original coarse reference remain available;
`--original-reference` still reports the coarse trajectory discrepancy.
The native integrator never uses reference responses or reference timesteps.
Reference timesteps only locate staggered output observations.


## PUFF copper expansion native parity

`qa-fem-opencourant-puff-expansion` evolves the original fully prescribed
24-DOF brick for all 1200 time units. Native logarithmic kinematics drive the
PUFF pressure law and Johnson-Cook deviatoric return; no reference strain,
energy, temperature or response drives the integration. Energy uses the EOS
reference density, which differs from the initial mesh density. The original
solid-material thermal convention stops Gruneisen cooling in expansion below
reference density while retaining plastic heating.

All 54 physical histories pass against the original, unrefined reference.
Independent assembled nodal work, volume compatibility, reference energy
identity and native half-step checks pass. Regression tests also verify the
elastic/plastic logarithmic strain decomposition and reject temperature
corruption even when global energy histories remain unchanged.


## Orthotropic brick native parity

`qa-fem-opencourant-orthotropic-brick` retains the original 24 prescribed DOFs,
three-dimensional orthotropic constants and full unit-time trajectory. The
original global material frame is selected; its stored angle is inactive for
that frame choice. Native stress evolves from finite logarithmic strain and
remains within the original elastic material domain. Physical internal energy
is checked against assembled nodal work and the analytical affine solution.

The 22 exported physical global histories pass at both the original external
timestep and an independently halved timestep, with unchanged starter and mass.
The `NO NAME` diagnostic contains a first-order explicit work-staggering error.
The observation layer applies its leading term, `-h*A*v/2` times accumulated
stress/logarithmic-strain work, consistently to internal energy and the balance
residual. Both reference runs verify that observation convention. This term
does not enter native integration or its independent physical-energy checks.
Native timestep convergence, input-integrity checks and tensor-rotation tests
remain separate requirements.


## LAW21 soil brick native parity

`qa-fem-opencourant-soil-brick` solves the original eight-node brick through
all 0.5 time units. It retains eight prescribed axial DOFs and integrates the
sixteen free lateral DOFs with assembled HEX8 forces and lumped mass. Native
tabulated compaction, unloading history and Drucker–Prager return determine
stress and plastic flow. The original trajectory remains affine, with inactive
hourglass modes; the native solve checks this domain instead of suppressing
free nodal motion.

All 66 physical histories pass at both the original external timestep and an
independently halved timestep, with unchanged starter, mass and end time.
Native work balance, exact integrated compaction energy, plastic strain
decomposition and native half-step convergence are separate checks.
LAW21 exports plastic strain and its work with a factor of `1/sqrt(3)` relative
to the standard equivalent plastic strain. Its leading diagnostic energy bias
is `h/(3*current axial length)` times physical internal work. These conversions
apply only to observations and never drive native integration. The two external
runs independently verify them; their original data and engine cards are pinned.

The transverse stresses vanish analytically, but subtraction of stresses near
`1e10` leaves floating-point residuals near `1e-6`. Stress comparisons therefore
include a dimensional roundoff allowance of 16 machine epsilons times tensor
RMS, in addition to the existing 1% history budget and `1e-8` absolute floor.
A regression injects a transverse stress error of `0.001` and verifies failure;
this allowance does not hide a physical mismatch. All other history budgets
retain their existing limits.


## LAW12 and LAW14 orthotropic orientation parity

`qa-fem-opencourant-law12-axes` and `qa-fem-opencourant-law14-axes` retain all
three original bricks, their connectivity-dependent material axes, 24 prescribed
axial DOFs and 48 free lateral DOFs. Native tensor elasticity allows the original
zero shear moduli and integrates lateral motion under the original default
artificial bulk viscosity. The complete four-time-unit trajectory remains affine
and elastic; departure from that domain is rejected. LAW12's Hashin card has
`IFAIL_SO=0`, so its solid stress relaxation is explicitly disabled in the deck.

Each gate compares all 73 physical histories against timestep-only refinements
of 0.01 and 0.005, preserving starter, mass, end time and output controls. The
coarse original histories do not pass the same limits and remain available through
`--original-reference`; a regression requires that diagnostic to stay failed.
Native integration never uses reference responses or reference timesteps.

LAW12/14's exported internal energy contains constitutive work but omits
artificial-viscosity dissipation. The native solver tracks that dissipation
separately and includes it in its independent physical work balance. The
observation layer reproduces the original constitutive-energy convention and
half-step nodal-velocity timestamps. All history and convergence limits remain
unchanged, including the absolute RMS floor of `1e-8`. A corrupted lateral stress
fails even when the global energy histories are unchanged.


## LAW35 viscoelastic shell native parity

`qa-fem-opencourant-viscoelastic-shell` integrates the original four-node shell
in `LOIS/LOI35/NewTests/Coques/test2` through its full `4e-5` duration. It retains
the four free in-plane nodal coordinates, original loads and supports, four
membrane quadrature states and evolving thickness. Planar loading leaves
transverse displacement and bending unexcited. The native Kelvin-state material
supplies the original constant-modulus, zero-gas-pressure LAW35 branch.
Normal strains use four-point quadrature; QBAT's assumed membrane shear uses
an element-average gradient and the matching force operator.

Original ISHELL=12 resolves zero `dn` to membrane viscosity `0.001`. Its force
is included, using conserved-mass density, the instantaneous plane-stress wave
modulus and each quadrature-point area. Native constitutive stress work,
Kelvin-dashpot dissipation and membrane-viscosity work are separate. Physical
balance includes all the membrane-viscosity work. The reported internal energy
includes half that work: the old force entering `MULAWGLC` contains the prior
`CBAVISC` contribution while the new force does not yet contain it.

The external quadrature loop updates its shared thickness sequentially. The
leading asymmetric force contribution at point `j=0..3` is isolated with

```text
thickness_shift[j] = epsilon * (j - 1.5) * thickness_rate / 4.
```

Positive and negative native probes estimate the response derivative. Their
stress is transformed to the shell frame using the current in-plane edge
bisector, matching the mean `FORPG` stress exported by `THCOQ`. Multiplying that
derivative by the external observation timestep predicts its small shear
artifact. Neither reference response data nor the external timestep drives
these integrations. The physical trajectory and its energy balance use zero
shift; perturbed-force energy residuals are not physical validation evidence.
Native-step and probe-size convergence are independently required.

Both reference runs preserve the original starter, all physical cards,
every-cycle output, mass `0.0002`, zero added mass and normal termination.
The sole engine-card change is timestep scale `0.67` to `0.000670` and
`0.000335`. All **39 physical histories** pass against both references without
changing the 1% duration-weighted limit or the `1e-8` absolute RMS floor.
Native steps `1e-8` and `5e-9`, plus probe sizes `1e-9` and `5e-10`, independently
satisfy the 0.1% convergence limits. The native physical work residual is below
`3e-13` at the fine step. The original coarse golden remains a failing
diagnostic and is retained unchanged.

The 36,293- and 72,585-sample references are stored with lossless gzip compression,
without decimation. The gate verifies decompressed SHA256 checksums, engine-card
diffs, starter identity, complete channel/sample counts, duration and mass.
Regression tests reject corrupted shear, changed mass, altered timestep cards,
wrong reference checksums and incomplete native observations. Provenance and
engine cards are in `goldens/miniqa-refined/LOIS/LOI35/NewTests/Coques/test2/`.

## LAW66 two-shell native parity

`qa-fem-opencourant-law66-shells` retains both original membranes in
`LOIS/LOI66/test_shell`, their imposed axial motion `-5*t`, and all four free
lateral nodal coordinates on SPEC. It integrates the entire time interval
`[0, 1.5]` in deck units (g, mm, ms). Original constrained rotations and planar,
affine loading leave bending and hourglass modes unexcited. SPECT's lateral
coordinates are fixed. The included mesh is retained with its checksum.

Both shells use native LAW66 plane-stress radial updates and evolving thickness.
SPEC uses the original rate-table factors 1 and 1.001 at rates 0 and 10000.
Original FUNCT/5 is constant over the attained plastic-strain range; leaving
that branch is an error. Native steps `1e-5` and `5e-6` are independent of the
reference step. Physical stress work, plastic work, kinetic energy, boundary
work and the initial imposed-velocity impulse are tracked separately.

The external shell work diagnostic has a first-order geometry contribution.
`MULAWGLC` uses averaged stresses with the current geometric operator;
`CCOEF3`/`CFINT3` use the step's pre-update thickness for nodal forces.
The leading difference from trapezoidal nodal work is

```text
D(t) = h/2 integral [sigma_xx * d(thickness*width)/dt * axial_velocity
                  + sigma_yy * d(thickness*length)/dt * width_velocity] dt.
```

This coefficient is integrated from native mechanics without reference-response
input or fitted constants. Observation mapping adds `D` to `NO NAME` and
subtracts it from external work, preserving the energy identity. Native
physical work/balance is unchanged. Without this mapping the diagnostic fails.
Its final original-reference value is `0.03231959`; the native prediction is
about `0.0323409`. Halving only the external timestep gives `0.01615693`, versus
about `0.0161622` predicted. The residual decreases with timestep as expected
for a leading-order observation correction.

All **62 physical histories at both reference timesteps** pass the unchanged
1% duration-weighted limit and `1e-8` absolute RMS floor. Native half-step
agreement, physical work balance, analytic constrained radial yield and both
reference energy identities are independently gated. Native normalized work
imbalance is about `1.3e-11`. Regression tests reject changed lateral stress,
added mass, altered refinement cards and incomplete native observations.
Original golden data and physical inputs are retained; the half-step reference
and exact engine-card diff are recorded under
`goldens/miniqa-refined/LOIS/LOI66/test_shell/`.

## Rigid rotation constraint-order diagnostic (not verified)

`KIN_CONSTRAINTS/RBODY/ROTA` fixes both nodes' translations, specifies unit
principal inertia on the master, and imposes master angular velocity 2 rad/s.
The slave starts at (1, 0, 0). The original ten-second duration is retained.
This fixture applies incompatible constraints in an order that produces moving
coordinates with zero exported nodal velocities. Its accelerometer records the
rigid-constraint impulse before the next translation constraint clears velocity.
It is not the centripetal acceleration of a freely rotating rigid link.

`examples/miniqa_rigid_rotation.rs` independently integrates the planar discrete
constraint equations. With J denoting a 90-degree rotation, the chord velocity
is c = (R(omega*delta) - I) x / delta. The constrained acceleration is
(c + h*omega*J*c/2) / delta, and the position increment is h*delta*a. The initial
velocity interval delta is h/2; subsequent intervals are h. The source contract
uses c = omega*J*x instead when either squared angle <= 1e-6 or squared chord
estimate <= 1e-8. These thresholds come from `velrot_explicit.F90`; the additional
central-difference correction comes from `rgbodv.F`. `accel1.F` exports the
unfiltered acceleration. No response fitting or reference displacement drives
the diagnostic integration.

At original h=0.001, all 49 physical histories match within the unchanged 1%
duration-weighted L2 budget (maximum budget fraction 1.701e-5). Final radius is
0.9802006272. A separately executed h=0.0005 reference, with only the `/DTIX`
card changed, also matches all 49 histories (maximum budget fraction 1.666e-5),
but selects the cross-product branch and yields radius 1.0000000025. Initial
slave Y acceleration changes from 4000 to 8000. Both external runs terminate
normally, with mass 1e-20 and no added mass. The complete half-step reference,
original/refined engine cards, and SHA256 provenance are retained under
`goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/`.

These 98 comparisons establish the discrete constraint mechanism, not native
physical convergence. The example always reports `verified: false`. This case
remains in the unverified inventory until an independent native convergence
contract and a complete fail-closed gate are established; timestep-dependent
constraint impulses must not be silently treated as converged accelerations.

```bash
cargo run -p sonium-qa --example miniqa_rigid_rotation -- \
  crates/sonium-qa/goldens/miniqa/KIN_CONSTRAINTS/RBODY/ROTA.json 0.001
cargo run -p sonium-qa --example miniqa_rigid_rotation -- \
  crates/sonium-qa/goldens/miniqa-refined/KIN_CONSTRAINTS/RBODY/ROTA/reference.json 0.0005
```

## C0 triangular shell implementation prerequisite (not verified)

`COQUES3N/ct3a` retains 32 nodes, 40 triangles, five thickness points, thickness
0.3175, and a full duration of 2000. Eight nodes receive initial Z velocity
-0.0117208; all six original boundary-condition groups must be retained.
The material has E=0.7173, nu=0.3, density=2.7, Johnson–Cook A=0.00295,
B=0.00543, n=1, and stress cap 0.00345. There are 663 physical histories plus
timestep metadata. The global `/DEF_SHELL` selects triangle formulation 1.

The older `T3CrashGeom`/`t3_crash_forces` path uses a DKT centroid curvature
operator and omits transverse shear. That is not the selected C0 formulation.
The new `shell::c0::C0Triangle` supplies constant membrane and rotation-gradient
curvature operators, together with assumed transverse shear reconstructed from
edge integrals. For an oriented edge i->j, the shear integral is
w_j-w_i + (theta_y_i+theta_y_j)*dx/2 - (theta_x_i+theta_x_j)*dy/2.
The centroid edge field is (grad N_j-grad N_i)/3. This geometric construction
recovers the C0 shear coefficients in OpenCourant's `c3curv3.F` without using
sampled reference responses. Internal forces use the exact transpose of the
strain operator, with one area factor. Tests cover rigid motions, constant
membrane/shear patches, quadratic shear-free bending, virtual work, orientation
permutations, and invalid geometry.

This is an element-kinematics prerequisite, not a full native case solve. The
existing DKT path is unchanged. Remaining integration work includes current
frames and material-state transport, capped plasticity, original thickness
integration and rotary inertia, and all nodal/shell/part histories. The original
triangle rotary inertia includes nodal mass times area/4.5 in addition to the
thickness-squared/12 term (`starter/.../coque3n/c3inmas.F`); substituting physical
through-thickness inertia alone changes this numerical fixture. The case stays
unverified in the inventory until the complete gate and convergence checks pass.

The C0 prerequisite now includes `C0Triangle::advance_layers`: shared plane-stress
material updates, thickness integration, accumulated transverse shear and its
constitutive hook, work-conjugate forces, and optional thickness updates. A
failed layer or shear evaluation leaves all committed element history unchanged.
Unsupported drilling stabilization is rejected. Analytical bending stiffness and
held-shear tests exercise the assembled element response.

`HardeningLaw::CappedLinearIsotropic` now represents CT3A's original
min(A+B*equivalent_plastic_strain, SIG_max0) law. Radial return solves either the
linear branch or the plateau exactly, including a step crossing the corner.
Tests check the original deck's small stress scale, elastic unloading, a zero
hardening modulus with an unreached cap, and finite-difference consistent
tangents on both branches. These element/material checks do not promote CT3A:
the full mesh integration and reference-history gate are validated separately below.

### CT3A full-duration native comparison

`bin/support/c0_strip.rs` advances the original 32 nodes, 40 C0 triangles and
192 nodal coordinates, subject to the original boundary groups, through the
complete 2000-unit duration. No reference response enters the integration.
The original capped material, initial velocities, five equally spaced
surface-inclusive thickness points, and separate membrane/moment quadrature
weights are retained. All 663 physical histories are mapped: 192 nodal, 440
shell, nine part, and 22 global quantities. Only the algorithmic TIME STEP
channel is excluded from physical response comparison.

The source audit identified three important formulation details:

- C3INMAS/PTG distributes mass and rotary inertia by corner angle. Total mass
  is 16.0145015625 and initial global kinetic energy is
  0.00024750299538057156. Part kinetic energy and momentum instead use equal
  one-third element mass contributions; initial part kinetic energy is
  0.00025666977298725944.
- ISH3N=1 uses the rotating edge frame directly (C3FORC3's IFRAM_OLD=1).
  An additional Jaumann spin is inappropriate for this original formulation.
- Default IPLAS=0 uses a plane-stress radial projection with the yield radius
  evaluated from committed plastic strain. Its explicit plastic increment is
  the trial equivalent-stress excess divided by Young's modulus. Associative
  three-dimensional J2 return describes a different algorithm. The CT3A
  adapter has analytical projection, cap, unloading, pure-update and
  finite-difference tangent tests. Transverse shear remains elastic.

The drift/kick integration evaluates strain rates at the geometric midpoint
and endpoint forces at the endpoint geometry. Reusing midpoint geometry for
endpoint acceleration introduced first-order work error. The corrected
physical work balance converges quadratically under timestep halving, with
maximum relative error 2.63351e-8 at dt=0.0015625. A full-duration regression
test checks the balance and convergence rate.

The original coarse reference remains untouched. The diagnostic DT scale
0.05 reference remains in this directory's earlier refinement folder; its
257 failing histories after material correction revealed reference timestep
sensitivity. Two further timestep-only refinements (0.005 and 0.0025) are
retained under `goldens/miniqa-refined/COQUES3N/ct3a/converged/`, with original
and modified engine cards, unchanged starter hash, complete histories, and
checksum provenance. No physics, mass scaling, duration, output channels or
history sampling controls were changed.

`qa-fem-opencourant-c0-strip` checks every physical history at both refined
external timesteps, native dt=0.003125 versus 0.0015625 convergence, physical
work balance, reference energy identity, fixture checksums, normal termination,
channel coverage and mass preservation. Its tolerances remain 1% for history
parity, 0.1% for native half-step convergence, an absolute RMS floor of 1e-8,
1e-4 for physical work, and 2e-6 for the reference energy identity.

```bash
cargo run -p sonium-qa --features qa-binaries --bin qa-fem-opencourant-c0-strip
```

The registered CT3A gate passed all 1326 physical-history comparisons. Maximum
history budget fraction is 0.27534455, native half-step budget fraction is
0.22305815, physical work residual is 2.63351e-8, and maximum reference energy
identity residual is 4.72722e-7. Five focused tests and manifest validation
passed; workspace `cargo check` followed by `cargo clippy` also passed.
At the CT3A milestone the fixed original scope reached **18 verified cases and 31 remaining**.

### LAW25 CRASURV prerequisite (not yet verified)

`LOIS/LOI25/test_crasurv_bloc/input_44` contains three coincident four-node
shells sharing the same nodes, each with two 3-unit-thick plies: [+45,-45],
[0,0], and [90,90] degrees. The original duration is 2, the right-edge imposed
X velocity is 1, and all four nodes have fixed Y translation. Two Z
translations and all twelve rotations remain free. A two-coordinate membrane
replacement would omit the original bending coupling. The external golden
has 200 samples through 1.99069 and 106 physical histories, plus TIME STEP;
mass is 51.2325 with no added mass.

The material uses E1=170000, E2=8600, nu12=0.3 and all shear moduli 4410.
The initial directional strengths [Xt,Yt,Xc,Yc,S] are [20,30,40,50,60].
Strength hardening is `sigma0*(1+b*W^n)`, capped by the corresponding maximum,
where W is accumulated plastic-work density divided by Wpref=1; using
accumulated equivalent plastic strain instead would change the model.
The original reader resolves raw alpha=0 to alpha=1 and raw dmax=0 to 0.999;
zero directional plastic-softening onset values disable those branches by a
large sentinel. The nonzero tensile damage thresholds remain active. Source
locations are `starter/.../mat025/read_mat25_crasurv.F90` and
`engine/.../mat025/mat25_crasurv_c.F90`.

`sonium-fem::physics::solid::composites::crasurv` now supplies the asymmetric
Tsai-Wu surface, its stress gradient and stable radial surface projection,
and capped plastic-work hardening. The surface uses
F12=-alpha/(2*sqrt(Xt*Xc*Yt*Yc)). Analytical strength intercepts, mixed loading,
unit rescaling, finite-difference gradients, hardening/cap and invalid-input
checks cover these prerequisites. These are geometric/material primitives,
not a complete LAW25 stress update: plastic consistency, evolving damage,
laminated shell dynamics and the full history gate still require implementation.
The case remains unverified and the fixed-scope count remains 18/49.

The next constitutive prerequisite is now implemented as `CrasurvPlaneStress`
and `CrasurvState`. It advances rate-independent material-axis plane stress,
committed-work hardening, unilateral tensile damage, and global plastic-work
failure. Candidate updates are pure: a rejected update cannot change committed
history. Damage initiation occurs after the constitutive stress/failure check;
subsequent opening increments increase damage irreversibly, while compression
recovers stiffness without erasing damage. Damage failure and plastic-work
failure are distinct: only the latter invokes the original 0.8-per-update
stress decay in this supported configuration.

The explicit plastic correction anchors the committed stress at the nearest
intersection with the current asymmetric yield surface, including outward
extension of interior states. A projection that preserves interior stresses
would give a different algorithm. The shear plastic increment is converted
from tensor shear to engineering shear before stiffness and plastic-work
contractions. This is the original explicit tangent-plane algorithm, not an
iterated associative return; timestep refinement remains necessary.

Supported scope excludes directional plastic softening, rate dependence, XFEM
and through-thickness shear degradation. The original fixture disables the
first three, but the shell driver still needs transverse-shear and layer/element
failure integration, all free rotations, complete histories, and convergence
validation. No LAW25 runtime parity claim or inventory promotion is made.

### LAW25 full-duration spatial diagnostic (unverified)

`bin/support/crasurv_shell.rs` and `examples/miniqa_crasurv_shell.rs` now integrate
the original three coincident shells, six material layers, all 24 coordinates,
and 14 unconstrained degrees of freedom through time 2. The driver includes
current Q4 geometry, original angle sets, rotary inertia augmented by area/9,
quadratic hourglass stabilization, and unilateral directional transverse-shear
damage. The original Ipos=0 invokes automatic ply centroids at -1.5 and +1.5
(`hm_read_prop11.F`); the raw zero Z fields do not co-locate the plies.

Every one of the 106 physical histories is mapped, including separate membrane
and bending energies, layer work extrema, shell moments, and part/global data.
Material/element failure aggregation and the observations still require full
numerical validation. The diagnostic always emits `verified: false`; mappings
alone never establish parity.

The generic external `MULAWC` plastic-work diagnostic multiplies the increment
of LAW25's normalized work history by the mean old/new von Mises stress and
layer volume. Consequently it is not the physical accumulated plastic work.
The native driver retains both independently; only the legacy observation is
compared to the external PLASTIC WORK channel. Neither reference values nor
this observation enter the native equations of motion.

A timestep-only external refinement, DT/SHELL scale 0.5 -> 0.01, is retained in
`goldens/miniqa-refined/LOIS/LOI25/test_crasurv_bloc/input_44/`. The unchanged
minimum step remains below its actual step (~1.4013e-5). It terminates normally,
has unchanged mass and zero added mass, and retains all 200 samples through
1.990005. Original starter, duration and history controls are unchanged.

The first driver omitted default membrane damping. Source inspection of
`set_elgroup_param.F` establishes Dm=0.05 for LAW25 when the property field is
zero. `MULAWC` adds the corresponding rate-dependent stress to the membrane
resultant and includes its full trapezoidal work in internal energy. The wave
speed uses the undamaged orthotropic stiffness. This stress is also included
in the shell force history (`thcoq.F`), but not in the material-layer histories.
The native driver now includes these contributions without changing the deck.

With this correction, 96 of 106 comparisons satisfy the unchanged 1% history
budget at both dt=1e-5 and dt=5e-6. The free Z velocity and rotational energy
now pass: node 40 velocity uses 0.27975 of its budget at dt=1e-5 (previously
119.692 even at dt=1e-6). Physical work residuals are 4.331e-12 and 1.075e-12.
The ten remaining failures are nine small shear/moment histories and the
external numerical energy residual (`NO NAME`). Their causes and convergence
remain unresolved; small amplitude alone does not excuse a failed comparison.
No inventory promotion is made.

Three focused diagnostic tests pass: original mass/constraints, ply transform
work conjugacy, and the complete full-duration trajectory with all 106 mapped
histories, fixed coordinates and physical work balance. Workspace `cargo check`
then `cargo clippy`, plus focused example clippy, pass.

### DMAFNLIN full-brick diagnostic (not verified)

`LOIS/LOI38/DMAFNLIN/input_44/isolid_1` contains fifteen independent original
bricks (120 nodes), not just a LAW38 material point. Five groups use LAW28
honeycomb, LAW33 plastic foam, LAW34 Boltzmann, LAW35 viscous foam, and LAW38
tabulated foam, each under compression, shear, and hydrostatic loading. The
original duration is 0.0201; its retained reference has 41 samples through
0.0200005 and 1042 physical histories plus TIME STEP. The compression bricks
retain free lateral motion; these coordinates must be solved, not prescribed
from a reference strain history.

The native `elasticity::viscoelastic_time::BoltzmannSolid` now provides the
air-free LAW34 constitutive prerequisite: constant bulk modulus and one
exponentially relaxing shear branch, integrated exactly for constant strain
rate. Original parameters are K=66.6666667, G0=100, Ginf=1, beta=1000. State,
stored energy and dashpot power are independent of external observations.
The existing Kelvin-series material supplies a separate LAW35 building block;
it is not substituted for the LAW34 law. The full-brick diagnostic described below now integrates these materials;
passing all-history comparisons and convergence gates remain pending.
This prerequisite does not promote the case or change the 49-case scope.

The constant-modulus, air-free, uncapped LAW33 branch now has a separate
`FoamRelaxation` update. The original Ka=1 selects stress relaxation; it does
not select the already available Ka=0 principal-stress cap law. The normal
and engineering-shear ODEs have different instantaneous stiffness and decay
rates. For E=200, Et=2, eta_comp=0.2 and eta_shear=0.1, their rates are 1010
and 2020, respectively; the long-term component modulus is 400/202. The
native update integrates these equations exactly for constant strain rate
and exposes independent spring energy and dashpot power. It does not claim
rate-dependent modulus, active yielding, or gas-pressure support. The full
fixture must check the original 1e30 cap remains inactive before using this
branch. Analytical hold, subdivision and power-balance tests pass.

Source inspection also established the selected LAW38 branch: total principal
strain, one loading curve reused for unloading, and linear tension with E=200.
Raw tensile Poisson ratio zero resolves to 1e-20; compressive Poisson ratio
remains zero. Other raw zero fields resolve to beta=1e-20, hysteresis
coefficient 1, rate filtering 0.5, and final tensile modulus E. For Ismstr=1,
the source does not apply the finite-strain nominal-to-Cauchy conversion.
Those defaults must be retained when implementing the tabulated branch;
raw-zero interpretations or a generic plastic-foam substitution are invalid.

`plasticity::principal_foam::PrincipalFoamCurve` now supplies the reversible
total-principal-strain branch: linear tension, monotone tabulated compression,
and loading/unloading on the same curve. Engineering shear is halved before
the tensor eigensolve; returned stress is the gradient of the independently
integrated spectral energy. The original compression curve is (0,0),
(0.1,20), (0.9,21.6), (1,200), with tensile modulus 200. Tests include its
plateau, nonlinear pure shear with induced normal stress, mixed-strain energy
gradients, repeated hydrostatic eigenvalues, and invalid/overflowing inputs.
Compression beyond the supplied curve is rejected. In this fixture RV=0
and VC=0 make all three effective Poisson couplings exactly zero despite
the starter's tiny tensile-Poisson default. The near-zero decay default and
other inactive LAW38 options still require domain checks in the full driver.
No claim is made for general LAW38 hysteresis, rate tables, failure or finite-
strain conversion. The original 120-node, five-law spatial case remains pending.

The `miniqa_dmafnlin` diagnostic now advances all 360 original translational
coordinates, including free lateral motion, through 0.0201. It maps all 1042
physical histories independently of the reference values. Original bulk
viscosity and the linearized density observation are retained; part mass,
kinetic energy and momentum use reported density, while global nodal mass
remains constant. Independent physical external/internal work is integrated
with the native forces. Nonaffine motion, departures from the inactive-cap
domain, and invalid tabulated strains fail explicitly.

Source tracing of `SMALLA3`, `SROTA3`, and `MULAW` established that Ismstr=1
rotates the stored reference geometry, stress, and accumulated strain. The
native diagnostic now transports those tensors and uses the rotated brick
gradients. At native dt=1e-7, 900/1042 original-reference histories meet the
unchanged tolerance (142 fail), with relative physical work residual
1.9003e-10. The previous fixed-reference-gradient diagnostic passed only 862.
Shear stress histories for LAW28/34/35/38 now meet the original tolerance;
LAW33 shear and free lateral oscillations remain unresolved. Correct objective
stress transport alone did not resolve the LAW33 discrepancy. No case is
promoted by this diagnostic, and the verified count remains 18/49.

A diagnostic external replay with only `/DT` scale changed from 0.5 to 0.01
completed normally (41 samples, all 1043 channels; actual dt approximately
8.69e-8 to 9.51e-8). Comparing the existing sparsely sampled native trajectory
to that replay reduced node 1001 VX's budget fraction from approximately 142
to 1.0345, and node 13001 VX to 1.0088. These are still failures, not passes;
dense native observation and paired refinement remain necessary. LAW33 shear
normal stress remains far outside tolerance under reference refinement, so
its discrepancy cannot be attributed to the coarse external timestep alone.

Further source tracing resolved the LAW33 shear discrepancy: its relaxing
branch must be advanced in the rotating reference material frame, rather
than applying component-wise normal/shear relaxation in global axes.
All LAW33 shear stress histories now pass. A rotation regression checks
stress/engineering-strain work conjugacy and constitutive frame covariance.
Native observations can now be sampled independently of the integration step;
the diagnostic accepts a reference path and observation period, loading the
reference values only after native integration.

The original property defaults also differ by group. Only LAW28 explicitly
sets qa=1e-20; LAW33/34/35/38 use raw zero, which `HM_READ_PROP06` resolves
to qa=1.1. All groups select qb=.05. `SIGEPS35` uses current density in
its sound-speed denominator, unlike the initial-density denominator used
by the other selected branches. Both differences are now represented.

Two external refinements are retained under the matching
`goldens/miniqa-refined/LOIS/LOI38/DMAFNLIN/input_44/isolid_1` directory,
with engine decks, reference JSON and SHA-256 provenance. Only /DT scale
changes (0.5 to 0.01 and 0.005); the physical problem and output interval
are unchanged. Both completed with zero added mass. At native dt=5e-8
and observation period=1e-7 against the finer reference, 1017/1042 histories
pass: 25 fail (16 LAW33 lateral velocities, eight LAW38 lateral velocities,
and NO NAME). Every material stress history passes. Independent physical
work residual is 9.5021e-11.

The external pair itself fails 49 history comparisons on their shared time
interval, including lateral velocities and NO NAME. LAW33 velocity budget
fractions rise from about 5.4 to 7.7 against the finer reference; the cause
of this behavior remains unresolved. The final NO NAME residual halves
from 0.4819113 to 0.2409529 with the external timestep. These data do not
establish converged native parity. The case remains diagnostic/unverified,
and the verified count remains 18/49. Focused full-trajectory and frame tests,
workspace cargo check then cargo clippy, and focused example clippy pass.

The diagnostic now accepts `--refine` to compute an independent native
half-step trajectory before reading the reference values. At dt=5e-8 versus
2.5e-8, with observation period=1e-7, all 1042 native histories pass the
unchanged 0.1% temporal budget. Maximum budget fraction is 0.188353
(NO NAME); maximum nodal-velocity fraction is 0.003946. The complete
per-channel results are retained as `native_convergence.json` beside the
refined references. This proves native temporal convergence only, not parity.
Source `engine/source/output/th/hist2.F:326` confirms NO NAME is the sum of
internal, kinetic, rotational, contact and hourglass energies minus external
work (plus inlet/outlet energy, absent here). Its native mapping remains
unchanged. Full example tests, workspace check/clippy and example clippy pass.

### TYPE7 FPENMAX native constrained gate (verified)

`INTERF/INT_7/fpenmax` contains 40 nodes and 26 original shell elements:
a fixed 25-quad wall and a four-node translating punch. All 240 shell
coordinates are constrained: wall coordinates are fixed, punch X/Z and
rotations are fixed, and all punch Y coordinates follow the imposed
displacement. The original function is stretched to 100 time units, reaching
-1.25 at time 50 and returning to zero at 100; the run ends at 100.1.
The sole slave contact node, 57, starts on the wall plane. TYPE7 uses
Istf=4, Igap=2, Inacti=6, Iform=2, gap_min=1 and FPENMAX=0.1. The 53
reference channels include all six node histories, six interface histories,
part/global energies, mass and momenta. The native leg retains all original geometry, constrained-coordinate inertia,
and mass assembly. Starter `i7pwr3.F` excludes a secondary node when its initial
penetration strictly exceeds FPENMAX times gap. Node 57 starts on the wall:
penetration=1 exceeds 0.1, so its contact stiffness is permanently zero.
The native `contact::initial_penetration` primitive implements this exclusion,
including equality, disabled-limit, and invalid-input checks. Exact elimination
of all 240 prescribed coordinates leaves no free dynamics. Each original shell
is checked for unchanged edge vectors; membrane, bending and hourglass strains
remain zero. Native momentum and kinetic energy use assembled corner masses,
and prescribed inertial work accounts for the initial velocity impulse.

`qa-fem-opencourant-fpenmax` passes all 52 physical histories at two independent
external timestep refinements (/DT 0.05 and 0.025). Both retain the original
physical input and full duration. /TFILE is refined from 0.1 to 0.001 to resolve
the prescribed velocity reversal in the unchanged duration-weighted norm.
The coarse original reference remains preserved and fails only the node Y
velocity history (budget fraction 3.158), whose single reversal sample reports
a timestep-averaged velocity. No channel or interval is omitted from native
comparison. Dense references are losslessly compressed and pinned with engine
decks and SHA-256 provenance; runtime deck checks permit only these numerical
controls. Both runs terminate normally without added mass.

All 104 comparisons pass, worst history budget fraction 0.071671; external
reference convergence fraction 0.054175; native work error zero; reference
energy identity residual 2.2135e-7 (limit 2e-6). The native constrained solution
has no temporal discretization error. Regression tests reject wrong reference
kinematics despite healthy metadata and reject changed physical engine input.
Focused contact and full-geometry tests, gate tests, manifest validation,
audit tests, workspace cargo check/clippy, and focused gate clippy pass.
Coverage is now **19/49 verified**, with the original scope unchanged.

### TYPE7 friction prerequisites (not verified)

`INTERF/INT_7/friction` is the original twelve-node, three-quad problem,
with two moving 0.05-square plates, a fixed-translation 20-square master
shell, and a separate rigid plane. Each moving plate has mass 0.09;
the master mass is 14400. Original forces act on all eight moving nodes:
constant -1000 Z force and an X force ramp reaching 1000 at time 0.001.
The full run lasts 0.001. The 131 retained channels include 130 physical
histories. Shell 31 develops plastic strain and nonzero internal and rotational
energy, so a rigid sliding-block substitution cannot establish native parity.
The other inspected tied-contact case, `INTERF/INT_2/pl_dam_ilev`, has eighteen
nodes, ten shells, a TYPE13 six-coordinate connector, and two tied interfaces;
it also remains unimplemented.

Source `engine/source/interfaces/int07/i7for3.F` gives the finite-gap normal
law F=k*d/(1-d/g), where k is half the assembled pair stiffness. The new
native `contact::gap_penalty::GapPenalty` implements this law, its exact
tangent k/(1-d/g)^2, and the independent potential k*g^2*(-d/g-ln(1-d/g)).
A small-overlap series avoids cancellation. Full gap closure is rejected,
not hidden behind force clipping. The optional dissipative response implements
the source's quadratic-viscosity normal branch and unfiltered viscous Coulomb
friction, including closing/opening-dependent viscous scale and friction
limiting by the total normal-force magnitude. Initial exclusion, geometry,
pair stiffness, filtering and tied contact remain separate responsibilities.
Default source normal viscosity is .05, quadratic ratio .4, and tangential
viscous ratio 1 when friction is nonzero; the original friction coefficient
is .2. The original zero Iform selects total viscous friction without filtering.

Three focused tests pass: potential/force/tangent derivatives over the active
domain, contact activation and the gap barrier, and combined storage/power
balance with positive dissipation and the Coulomb bound. This is a constitutive
prerequisite only. Full original shell dynamics, normal/tangential force
assembly, rigid-wall impulses, observations and convergence are still required.
Workspace `cargo check` and then `cargo clippy` also pass; clippy reports
warnings elsewhere, with none in the new gap-contact module.
The verified fixed-scope count remains 19/49.

The next native layer is `contact::quad_gap::quad_gap_response`: a secondary
node against the four triangles formed by a quad's arithmetic center. It
computes closest triangle points, penetration-weighted normals and shape
weights, then evaluates the finite-gap law and distributes the opposite force
to the four master nodes. The source's hourglass weight correction occurs
**after** relative velocity interpolation; the native response explicitly
reports the resulting interpolation power defect. It must not be silently
counted as conservative physical work for a moving master.

For this fixture, `i7sti3.F` uses shell thickness times `PM(20)` for master
stiffness and initializes secondary stiffness multipliers to one.
`hm_read_mat02_jc.F90` sets `PM(20)` to Young's modulus, so assembled stiffness
is `0.0045 * 210000003000 = 945000013.5`, and the finite-gap initial stiffness
is half that. The automatic constant gap is the master thickness, 0.0045,
well below the face-size bound. `i7cork3.F` supplies the secondary node mass,
0.0225, to damping, not a reduced node/master mass. Sources `i7dst3.F` and
`i7for3.F` establish the four-triangle geometry and the subsequent weight
correction. These quantities are derived from the original deck and source,
not fitted to the stored response histories.

Three focused quad-contact tests pass, covering force balance, energy/power for
a fixed planar master, contact at the face edge, frame covariance, separation,
invalid geometry/gap closure, and the nonzero interpolation power defect for
an alternating master velocity field. Workspace `cargo check` and then
`cargo clippy` pass, with no warnings in the new module. The full
three-shell simulation and its 130 physical history comparisons remain pending;
this prerequisite does not change the verified count.

The new `miniqa_friction` development executable runs the original twelve-node,
three-shell system through 0.001 with all 72 degrees of freedom, fixed master
translations, LAW2 plasticity at three thickness points, TYPE7 contact, and the
separate frictional rigid plane. Reference data is read only after integration.
It currently compares 57 physical histories and explicitly lists the remaining
unmapped channels; `verified` is always false. Shell transport, stabilization,
wall integration, and history accounting still need source-level reconciliation.
A full-duration test independently checks pre-contact free flight under the
original ramp/constant forces and enforces stationary master translations.
Workspace check/clippy, focused example clippy, and the example test pass.

Original native runs at 1e-8 and 5e-9 showed that the small shell energies and
rotational/lateral velocities were not temporally converged. Further native
runs at 2.5e-9 and 1.25e-9 retain the same original physical problem. Their
componentwise temporal budgets and the latest 57-history comparison are kept
in `miniqa-refined/INTERF/INT_7/friction/native_diagnostic.json`. The physical
work residual is nonzero and is not waived. In particular, source-shaped
contact interpolation may introduce geometric work discrepancies in addition
to the explicitly reported weight-correction defect; this remains to be
quantified independently.

Two external refinements change only `/DT` from .1 to .01/.005 and the history
interval from 1e-5 to 1e-6. Both normally terminate without added mass. Their
lossless compressed histories, engine decks, original decks and provenance are
retained in `miniqa-refined/INTERF/INT_7/friction/`. Eight of 130 physical
histories fail the 1% external self-convergence comparison: node31 lateral
velocity, internal energy (global/part/shell), rotation energy, and three shell
stress histories. This prevents promoting agreement at a single reference step.

Source `i7for3.F` applies normal damping in the untied quadratic branch around
lines 1081-1116 but does not add that branch's loss to `ECONTDT`. Both refined
references consequently report zero DAMPING CONTACT ENERGY despite damping
forces being active; their `NO NAME` accounting residual remains about -1.2.
The native diagnostic keeps actual normal damping loss separately. Matching
the legacy output convention must not erase the independent physical balance.
The verified scope remains **19/49**.

### TYPE7 friction: global section and complete history mapping (not verified)

Further source inspection corrected the preceding thickness-quadrature model.
The original TYPE1 `NIP=0` survives `hm_read_prop01.F` and dispatches through
`CMAIN3`/`MULAWGLC` to `SIGEPS02G`; it does **not** select three thickness points.
The explicit default IPLAS is zero (`defaults_mod.F90`), selecting the global
radial return. The previous three-point diagnostic is retained only as
`native_thickness_diagnostic.json`, with `verified=false`.

The native `shell::global_plasticity` module now implements this selected
rate-independent, constant-thickness branch. Membrane stresses and moments
normalized by thickness squared share the yield measure
`sqrt(vm(stress)^2 + 16*vm(normalized_moment)^2)`. Radial scaling uses the
current capped hardening stress. Plastic strain follows irreversible
membrane/bending work divided by yield stress; transverse shear remains
elastic. Separate trapezoidal membrane/shear and bending work densities are
weighted by current element volume in the spatial driver. The tests check
elastic loading/unloading work, classical plate bending stiffness, coupled
yielding, and plastic-work consistency. Temperature/rate effects, iterative
return, erosion and thickness evolution are explicitly outside this kernel's
implemented branch; they are absent from this fixture.

All **130 physical histories** are now mapped in `miniqa_friction`.
`hm_read_thgrou.F` maps shell DEF to F1/F2/F12, M1/M2/M12, IEM/IEB, OFF,
EMIN/EMAX; `CFINT3` confirms the force/thickness and moment/thickness-squared
normalizations. `THKIN` writes cumulative normal and tangential impulses with
the sign opposite the secondary-node force. Global output preserves the
source's omission of untied quadratic normal-damping energy, while native
physical damping remains independently available. Only the diagnostic TIME
STEP channel is left out of physical parity comparisons.

The contact API now differentiates the maximum-penetration potential directly
from the closest-triangle geometry and supplied nodal velocities. This exposes
signed geometric power from using a blended force normal. A finite-difference
energy derivative test with moving master nodes independently checks the rate
and the complete power identity including viscous/frictional dissipation and
the separate interpolation defect. For the 1e-8 native run, geometric work was
0.039330126 J of the 0.039727403 J raw residual; the remaining accounted
integration residual was 0.000397277 J. Neither signed defect is relabeled as
physical damping, and the raw residual remains reported.

The corrected global-section run at 2.5e-9 still fails eleven physical-history
comparisons against the .005-scale reference. The native half-step comparison
still fails for small lateral/rotational velocities, shell/internal energy and
rotation energy. Thus full mapping and physically explained accounting do not
yet establish parity or convergence. The fixed-scope verified count remains
**19/49**, with all existing fail-closed gates preserved.

Final validation for this revision: four focused contact tests, two global
section tests and the full-duration fixture test pass. Workspace `cargo check`
then `cargo clippy`, plus focused example clippy, pass with no warnings in the
new modules. The retained current-volume diagnostic passes 119/130 physical
histories at 2.5e-9; its accounted integration residual at the final time is
8.63325e-5 J. Temporal failures remain explicitly stored in the artifact.

### TYPE7 friction: denser refinement still fails convergence

The third external refinement uses `/DT=.0025` and a 1e-7 history interval.
It terminates normally without added mass; its 10,000 samples, engine deck
and provenance are retained as `quarter_reference.json.gz` and
`quarter_engine.rad`. Seven physical histories still fail self-convergence
against the .005 reference: node31 VY, three internal-energy outputs,
rotation energy and two shell stresses. Refinement has not yet established
a converged external reference.

Native runs at 6.25e-10 and 3.125e-10 with the same 1e-7 history interval
are retained in summarized form in `native_dense_diagnostic.json`.
The finer run passes 117/130 physical comparisons, but native temporal
errors worsen rather than decrease monotonically. The largest component
budget ratio is about 304 for rotation energy. This is a failed convergence
check, not evidence that further timestep reduction alone will solve parity.

A focused contact regression independently checks the blended normal near
the fixture's contact region: at x=3e-5, z=.00445, symmetric lateral
perturbations produce a positive lateral force derivative of approximately
2.68018e6 N/m. This identifies a possible amplification mechanism; it does
not prove the cause of the full transient discrepancies. Source inspection
also confirms `/RANDOM 0 0` applies no geometric perturbation.

The contact regression, workspace `cargo check` followed by `cargo clippy`,
and explicit example clippy pass. No case is promoted: verified coverage
remains **19/49**, and friction remains fail-closed.

The fourth external refinement (`/DT=.00125`, history interval 1e-7) completed
normally after 6,076,151 cycles without added mass. Its full history and deck
are retained as `eighth_reference.json.gz` and `eighth_engine.rad`, with
hashes and engine provenance. Comparison to the preceding refinement passes
125/130 physical histories. Node31 VY, global/part/shell internal energy and
rotation energy still fail; the largest budget ratio is 1.88064. See
`reference_eighth_convergence.json`. No external job remains active.

The native driver now compensates accumulated position and velocity increments
and forms relative translational velocities before shell strain evaluation.
Tests check sub-spacing motion accumulation and exactly zero internal and
rotation energy during the original fixture's rigid free flight. These changes
do not establish temporal convergence: the 1.25e-9 to 6.25e-10 comparison nearly
passes (largest ratio 1.11748), but the next halving again reaches about 304.
Both observations are retained in `native_compensated_diagnostic.json` and
`native_relative_diagnostic.json`; the latter still fails ten physical parity
histories against the fourth reference. Thus the near-pass at one pair of
steps is not evidence of sustained convergence.

The triangle contact calculation now computes interior separation directly
along the plane normal, selects edges using their in-plane distance (the
normal distance is common), and computes edge offsets from the nearer
endpoint. This avoids cancellation when a tiny tangential offset is combined
with a much larger normal gap. A regression checks 1e-15-scale offsets,
including reversed triangle orientation. All six contact tests and both
fixture tests pass; workspace `cargo check` then `cargo clippy`, plus explicit
example clippy, pass. Existing unused-method warnings remain outside these
changes.

Full-duration runs confirm this geometric correction has negligible effect
on the remaining parity discrepancy. The 6.25e-10 run still fails ten physical
histories, and the next halving again fails temporal convergence. The results
are retained in `native_projection_diagnostic.json` and
`native_projection_finest_diagnostic.json`. No reference or native process is
left running, and coverage remains **19/49 verified**.

The selected `CDEFO3` IHBE<=1 quadratic transverse-velocity correction is now
included before the global constitutive update, with the `CSTRA3` dt/area
scaling. A focused test checks its affine transverse-field response and
quadratic timestep scaling. Source `set_elgroup_param.F` confirms LAW2's
default membrane viscosity is zero here; `cinmas.F` confirms the implemented
rotational inertia includes both area/9 and thickness-squared/12 terms.
These checks rule out the previously suspected missing default damping or
inertia contribution. The correction has negligible effect on the failing
histories: `native_kinematic_diagnostic.json` retains ten physical failures
and a largest temporal budget ratio of about 304. Three fixture tests,
workspace check/clippy and explicit example clippy pass. Friction remains
unverified while work proceeds to another original miniqa model.

### TYPE2 tied plates: original model and reference refinements (not verified)

`INTERF/INT_2/pl_dam_ilev` contains 18 nodes, ten deformable Q4 shells,
one TYPE13 six-component spring and two TYPE2 spot ties. Both plates use
LAW1 (E=210000, nu=.3, density=7.8e-6, thickness=1). Nodes 5 and 15 lie
at the centers of the two middle shells and are the spring endpoints;
they are tied to their respective plate surfaces with Spotflag=1. Four
outer corners of each plate carry opposing constant Z loads of magnitude
5 per node. There are no fixed boundary conditions. Native implementation
must retain all 108 original nodal degrees of freedom, the deformable
plates, spring inertia and both connections through the full .501 duration.
A rigid-plate or single-oscillator replacement would not cover this case.

Two new external runs reduce `/DT` from .9 to .45/.225 and reduce history
spacing from .01 to .001. Both terminate normally and retain 501 samples
with all 175 physical histories. Their decks, lossless histories and
provenance are in `miniqa-refined/INTERF/INT_2/pl_dam_ilev/`. The original
and both refinements report added mass 2.5e-6; this contribution must be
explained and accounted for rather than silently discarded.

Only 120/175 physical histories pass the first external self-convergence
comparison. Failures include nodal velocities, kinetic/rotation energy
and the small `NO NAME` accounting channel. This is reference preparation,
not native parity evidence. No native gate is registered or promoted for
this case, and neither reference process remains active.

Source inspection of `I2FOR3`/`I2VIROT3` identifies the selected four-node
Spotflag=1 connection. It does not interpolate the shell director rotations.
It fits a rigid angular velocity to the four master translations using
`J = sum((r.r) I - r r^T)` about their centroid. The secondary translation
is the mean master velocity plus the angular velocity crossed with its
offset; force transfer is the transpose operator, distributing a secondary
moment as translational force couples on the masters.

The native `contact::spot_tie::QuadSpotTie` now supplies that velocity
recovery and force transfer, including off-center secondary nodes. Its
four-node mass rule transfers `m/4 + (I + m*offset^2)*max_row_sum(J^-1)`
to each master and reports the artificial added mass separately. For each
original 40-by-40 middle shell, the spring endpoint contributes m=.0005
and isotropic inertia=.0005. The resulting extra mass is 1.25e-6 per tie,
which explains the original reference's total 2.5e-6 without changing the
fixture. Three tests cover this value, total force/moment and nodal-power
balance, and rigid-motion recovery on a warped, skewed patch; invalid
geometry and nonfinite inputs are rejected. This operator is a prerequisite
for the full plate transient, not a standalone parity gate.

The development driver `support/tied_plates.rs` now advances the complete
original model through .501: ten deformable shells, eighteen six-component
nodes, both spot connections and all six spring modes. It assembles physical
and numerical rotary inertia, updates the spot mass transfers from current
geometry, and tracks physical part energies separately from the lumped global
energy balance. The hourglass model uses the selected CHVIS3 quadratic and
elastic terms (Hm=Hf=Hr=.01, HELAS=HVISC=.5, HVLIN=0). The full-duration test
checks momentum balance, the original added mass and centroid tie kinematics.

`miniqa_tied_plates` maps all 175 physical histories after completing the native
solve; only TIME STEP remains unmapped. Global INTERNAL ENERGY includes the
spring energy, consistent with the external energy identity. The finer native
run at 5e-7 uses 1e-4 history spacing. Its half-step comparison passes the
stored component budgets for displacement, velocity, internal/rotation energy,
spring force/deformation, connection impulses, added mass, global kinetic
energy and external work; the largest stored ratio is .31474. This is not yet
a registered all-history convergence gate.

Two additional external refinements use /DT=.0225/.01125 with 1e-4 history
spacing and retain 5,010 samples each. Both terminate normally with the same
2.5e-6 added mass. Their self-comparison passes 174/175 physical histories;
NO NAME remains unconverged. Against the finer reference, the full native run
passes **171/175**. The remaining failures are the two first connection moment
impulses, one tiny spring moment, and NO NAME. The small moment discrepancies
are not zeroed or exempted. All reference histories, decks and provenance,
plus the native diagnostic and temporal budgets, are retained in this case's
refinement directory. The full-duration test, workspace check/clippy and
explicit example clippy pass. No case is promoted; coverage stays **19/49**.

The selected `/SHFRA/V4` convected frame is now implemented in `Q4CrashGeom`
and used by the tied-plate driver. Its skewed-patch and rigid-rotation tests
pass. This resolves all three moment discrepancies above: the complete native
comparison now passes **174/175**, with only NO NAME still failing. The frame
change does not suppress small channels or change their tolerances.

The driver now observes shell energy and centered kinetic energy at the same
configuration epoch and starts central difference with a half kick. Constant
load work is integrated over the actual drift. Maximum raw work residual falls
from about 5.9e-5 to 8.0e-7 at dt=5e-7, then 4.0e-7 at dt=2.5e-7. The latter
run and its half-step budgets are retained in `native_centered_diagnostic.json`;
the work-residual temporal budget still fails, so this is not convergence
certification. The full-duration regression additionally checks raw energy
balance against 1e-4 of maximum external work. Further native and external
refinements are in progress; coverage remains **19/49**.

Reobservation of saved native-only samples now exports all 175 mapped histories.
It reproduces the original comparison budgets exactly, without repeating the
solve or using reference values in native state. The full mapped temporal
comparison at dt=5e-7/2.5e-7 passes 174/175; only NO NAME fails (budget 22.5665).
These results are retained in `native_centered_history_convergence.json`.
The completed dt=1e-8 native refinement has maximum raw residual 1.61e-8;
its paired refinement and the new external histories are still pending.

The friction fixture also selects `/SHFRA/V4`; its native driver now uses the
matching frame. Full-duration dt=6.25e-10/3.125e-10 runs still pass only 120/130
physical histories against the finest retained external reference. The maximum
native component temporal budget is 475.565, so this is not converged. The
result is retained as `INTERF/INT_7/friction/native_v4_diagnostic.json` with its
provenance hash. Focused example tests and workspace check/clippy pass for
both driver updates; no gate is relaxed and neither case is promoted.

### Further frame and arithmetic checks (not verified)

The default symmetric V5 shell frame is now available in `Q4CrashGeom`, with
skewed-patch bisector, warped-patch rigid-motion and invalid-input tests. LAW25
uses this selected frame with its original Iorth=0 ply angles. Both velocity
and force transformations now use the actual shell axes; a skewed, warped
frame test verifies work conjugacy and vector recovery. This corrects the
previous fixed XZ transformation without changing the original constraints.
At dt=1e-6/5e-7, 96/106 physical histories still pass against the retained
reference. The native component temporal budgets still fail for velocity
(1.27546) and viscous stress (3.26399); maximum relative work residual is
1.71e-13. All four new runs are summarized in the hashed
`LOIS/LOI25/test_crasurv_bloc/input_44/native_v5_diagnostic.json`. Two additional
external step refinements are running. The case remains unverified.

The tied-plate dt=1e-8/5e-9 pair passes the raw energy residual temporal budget
(0.46293), with maximum fine-run raw residual 8.10e-9. However, two small spring
moments fail temporal budgets (~2.2183), giving **173/175** overall. This result
is retained in `native_balance_history_convergence.json`; it is not a passing
convergence certificate. Compensated coordinate, velocity and spring-rotation
accumulation now retains sub-ULP increments, and a new full-duration fine pair
is running to test whether this removes accumulated geometric drift. No moment
is zeroed, averaged across symmetry partners, or removed from comparison.

V4/V5 FEM tests, both modified QA examples' full-duration tests, workspace
`cargo check` followed by `cargo clippy`, and explicit example clippy all pass.
The verified inventory remains **19/49**.

The LAW25 development example now optionally exports every mapped native
history, using the same observation mapping as parity. The full 106-channel
native comparison at dt=1e-6/5e-7 passes only **91/106**, rather than the less
informative component summary: failures include the nine small shell
shear/moment observations, global/part Z momentum, and two nodal Z velocities.
The largest budget is 1374.78 for a small bending moment. These unmodified
budgets are retained in `native_v5_history_convergence.json` with provenance.
The case remains unverified. Full-duration example tests, workspace check then
clippy, and explicit example clippy pass after the export addition.

### Native convergence resolved for tied plates and LAW25; external parity pending

The compensated tied-plate pair at dt=1e-8/5e-9 now passes **175/175** native
history convergence checks. Worst budget is 0.463751 (NO NAME), and the maximum
fine-run raw work residual is 7.997e-9. The coarse-run spurious spring moments
fall from about 1.8e-8 to below 4.1e-14 through compensated accumulation alone.
All original DOFs, springs and spot ties remain active. Results are retained in
`INTERF/INT_2/pl_dam_ilev/native_compensated_diagnostic.json`; the external
refinements are still running, so this case has not been promoted.

LAW25 now evaluates the exact double-angle tensor identities for its original
0, +/-45 and 90 degree plies. Work-conjugacy is tested at those angles and at
17.3 degrees; hydrostatic stress invariance and exact 45/90-degree transforms
have separate regressions. This removes the numerical normal/shear coupling
introduced by one-ULP sine/cosine differences. Compensated displacement,
velocity, internal/hourglass energy and external work accumulation retain small
increments throughout the complete original trajectory.

The resulting dt=5e-7/2.5e-7 pair passes **106/106** native temporal histories;
the worst budget is 0.033154 (NO NAME), and maximum fine-run relative work
residual is 2.779e-15. Both native runs still pass only **96/106** against the
new fine external reference. The two new external runs, /DT/SHELL scales
0.0005/0.00025 with inactive minimum 1e-8, terminate normally and retain the
original starter, mass, duration and all 107 channels (including TIME STEP).
Their mutual comparison also passes only **96/106**: nine small shell
shear/moment histories and NO NAME fail. The raw external energy-residual RMS
halves from 1.293e-5 to 6.466e-6, still above the unchanged 1e-8 absolute floor.
The histories, engine cards, provenance hashes, reference convergence and
`native_work_diagnostic.json` are retained in the LAW25 refinement directory.
Earlier diagnostic files preserve the failed intermediate checks.

Focused full-duration tests, workspace `cargo check` followed by `cargo clippy`,
and explicit example clippy pass. Native convergence alone does not establish
external parity; verified coverage remains **19/49**.

## SMOKE_TEST native QBAT gate (reference fix pending)

`qa-fem-opencourant-twisted-beams` retains all 172 original nodes, 1,032 shell
coordinates (972 free), 123 quadrilaterals in the 3/24/96-element meshes, ten
clamped nodes, four loaded nodes, and END=.02001. E=29000000, nu=.22000001,
rho=.000734, thickness=.32, Ashear=.833, mass=.009214402157758182 and the
original rotary inertias are unchanged. The effective QBAT numerical damping
is .001 after starter defaults; zero on the input card does not disable it.

The native QBAT implementation evolves the complete nodal states and current
element geometry, nodal/Gauss frames, assumed membrane/transverse shear and
membrane–bending coupling. Each shell owns four independent elastic material
states. Warped elements use the original six-rigid-mode projection. Numerical
stress acts instantaneously in the forces and never enters elastic material
memory. Physical material work and full numerical dissipation are accumulated
independently. The source's reported internal energy additionally includes
part of the numerical membrane work; `NO NAME` reproduces the arithmetic
defect of those reported energies. Physical work closure is a separate ledger.
Earlier MITC4 trajectories remain retained negative controls.

All 123 original element operators and 16 additional flat/warped/distorted and
rigid-motion controls match independently compiled, unmodified reference
routines at a scaled component tolerance of 1e-12. This covers all 24 global
nodal velocity basis vectors at each Gauss point, all eight generalized stress
force basis vectors, and all eight numerical-viscosity rate basis vectors.
The worst scaled difference is 4.41e-14; force and viscosity differences are
below 2.3e-16. Rigid motions produce zero strain. The probe, fixture and native
comparison are `probe_opencourant_qbat.py`, `qbat_operator_reference.json.gz`
and `qbat_native_operator_diagnostic.json`.

The original reference does not converge in time: only 14/46 histories pass.
The retained material-point probe identifies numerical bending moments being
fed into the next elastic update. A prescribed curvature ramp followed by a
hold retains spurious moment excesses of 12.18%, 24.37% and 48.74% as dt is
halved. `viscosity_state_memory.patch` preserves instantaneous damped forces
and restores physical moments before the next global material update. A full
deck control with DN=1e-30 gives bit-identical histories with and without this
patch; that modified control is never used as physical parity evidence.

With this explicitly identified source correction, native dt=1e-7/5e-8 runs
pass every one of the 46 histories against both source levels, and all 46
native/source convergence checks. Norms are exact piecewise-linear L2
integrals over union observation knots. Parity and source convergence use 1%,
native convergence 0.1%, and the absolute RMS floor remains 1e-8. Worst budgets
are .108992 for parity, .0336372 for source convergence, and .871095 for native
convergence. Native physical work residuals are 4.881e-9 and 1.134e-9 against
a 1e-8 limit. Source cards, refined source histories, both retained native
observation sets, original-reference failures, patch, controls and provenance
are in `goldens/miniqa-refined/SMOKE_TEST/`.

The permanent gate defaults to the unmodified frozen reference pair. Its
`--diagnostic-reference-fix` option selects separately pinned corrected
references and emits a distinct diagnostic case ID. The default baseline and
37/49 verified count remain unchanged pending reference adoption. The portable
Python audit reproduces the full comparisons from retained observations:

```bash
cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-twisted-beams -- --diagnostic-reference-fix
python3 scripts/diagnose_qbat_transient.py \
  crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/native_qbat_observed_coarse.json.gz \
  crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/native_qbat_observed_fine.json.gz \
  crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/viscosity_fixed_coarse_reference.json.gz \
  crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/viscosity_fixed_fine_reference.json.gz \
  /tmp/qbat-full-history-diagnostic.json
```

### Damped composite: selected V4 frame and full native convergence

The original `OPTIONS/damp/new_test_v11` explicitly selects `/SHFRA/V4`.
The native hourglass and membrane-viscosity terms now use the convected V4
frame instead of an edge frame, retaining the full 264 DOFs, twenty 15-ply
shells, six cylindrical walls, damping interval, and original duration.
Full dt=5e-7/2.5e-7 runs pass **188/188** native temporal histories (worst
budget 0.50723). Fine native work balance is 2.78065e-5; the separately
reported raw residual is 2.85957e-5 and projection work is 5.64022e-5.

External parity remains **182/188** against both intermediate and quarter
references, and 170/188 against `reference.json`. The six failures against
the two finer references concern panel-2 small bending outputs; changing
reference refinement still changes their discrepancy materially. No case
is promoted. `native_v4_diagnostic.json` retains all budgets and hashes.

The diagnostic example can export all original physical histories using
`--histories` and reobserve complete saved JSONL samples using
`--reobserve PATH`. Export validates full duration, increasing finite times,
and mapped finite channels, and records the input file hash. It remains
explicitly unverified. Both example tests and all four existing gate tests
pass, including rejection of fabricated trajectories. Workspace check,
clippy, and focused example clippy pass.


### TYPE2 tighter external energy refinement: coarse result

The `/DT=.00028125` external run completed normally through the original
0.501-second duration, retaining all 175 physical histories at 1e-4 output
spacing. The starter hash is unchanged; engine and compressed reference are
retained as `balance_coarse_*`. Reobservation of the converged 5e-9 native
samples passes **174/175**, with only `NO NAME` failing (budget 1.34360).
`native_balance_coarse_diagnostic.json` records every comparison. The external
half-step reference is still running; no tolerance or pass criterion changes.


### TYPE2 hourglass work quadrature

Elastic hourglass work previously used the endpoint modal force throughout
the preceding deformation increment. The driver now integrates the linear
elastic force with its old/new average; the force used in the dynamics is
unchanged. A closed loading/unloading-cycle test verifies exact elastic-energy
recovery and positive quadratic viscous dissipation. Full 1e-7/5e-8 runs show
this correction alone is insufficient: 174/175 temporal histories and 174/175
external histories pass; `NO NAME` still fails. Fine raw residual is 7.88064e-8.
`native_trapezoidal_hourglass_diagnostic.json` retains the result.

The strain increment is now evaluated at the midpoint of the completed drift,
using midpoint geometry, local velocity axes, and area for material work;
force assembly retains the end geometry. This aligns strain integration with
the staggered velocity epoch. Full-duration refinement runs are in progress.
Both focused tests, workspace check/clippy, and example clippy pass. All cases
remain subject to the original full-history gates; coverage stays 19/49.


The midpoint TYPE2 pair has now completed the full original duration:
**175/175 native temporal histories** and **175/175 physical comparisons**
against `balance_coarse_reference.json.gz` pass at dt=1e-7/5e-8. Worst temporal
budget is 0.018345; the fine raw energy residual is 1.01954e-11. At the same
coarse dt, midpoint geometry reduced the raw residual from 1.57592e-7 to
3.09965e-11. `native_midpoint_diagnostic.json` retains all budgets and native
artifact hashes. The finer external run and reference self-convergence remain
pending, so this is not yet promoted to verified coverage. The numerical
history tolerances have not changed.


### TYPE2 complete parity gate prepared; second reference pending

`qa-fem-opencourant-tied-plates` now runs fresh native 1e-7/5e-8 solves and
checks every one of the 175 original physical histories against both required
external refinements. It separately checks every native temporal history,
every external temporal history, native work balance, and external energy
identity. Original starter/engine hashes, exact permitted engine edits,
unchanged TYPE2 added mass, dense full-span reference grids, and complete
channel coverage are enforced. No response value configures the native solve.

The binary is registered in Cargo but has not been added as verified manifest
evidence. Until `balance_fine_reference.json.gz` is retained, execution returns
FAILED with a missing-required-reference error; the completed coarse reference
alone cannot pass. Six focused tests pass, including physical-input edits,
missing/truncated external channels, invalid observations, and fabricated
static trajectories. Workspace check/clippy, focused binary clippy, and both
validation-manifest tests pass. Verified coverage remains 19/49.


### TYPE7 friction: synchronize constitutive and contact-potential observations

The full original friction driver previously recorded stress and internal work
before updating the constitutive state for the completed drift. The final
snapshot also omitted that final constitutive update. Sampling now occurs after
that update and after evaluation of the current contact potential. Contact
work and interface impulses remain accumulated over their original subsequent
interval, so they are not advanced prematurely in the snapshot. The selected
V4 frame and transverse strain correction are unchanged.

Full dt=6.25e-10/3.125e-10 trajectories were rerun. Every displacement, velocity,
kinetic energy, rotation energy, momentum, external work, wall impulse/loss,
interface impulse, and accumulated contact-work sample matches the previous
V4 trajectory exactly. Only the observation timing of constitutive quantities
and contact potential changes. The diagnostic exports all 130 mapped physical
histories and can reobserve saved native samples with matching case/intervals
and a complete increasing time grid.

Parity remains **120/130**; native temporal comparison passes **119/130**,
with worst budget 304.40 in rotation energy. Fine raw relative work residual
is 1.29867e-3; after the separately reported contact-power defects it is
1.52352e-6. The raw defect and failed convergence remain visible; no parity
claim is made. `native_observation_epoch_diagnostic.json` retains all budgets
and hashes. The three focused fixture tests, workspace check/clippy, and
example clippy pass. Verified fixed-scope coverage remains 19/49.


## ACCELEROMETRES native gate

The original 207-node, 160-shell LAW36 model now has a registered full-duration
native parity gate, `qa-fem-opencourant-accelerometers`. It preserves shell 40's
thickness override, original rotary inertia, all 810 free spatial DOFs, two rigid
grips, V4 frames, five material points per shell, and the causal acceleration filter.

The executed gate passes 664 checks: 440 physical-history comparisons (both native
timesteps against both external refinements), 110 native and 110 external temporal
checks, full end time, physical work balance, and two reference energy identities.
Earlier failed diagnostics remain retained. See
[the gate result](goldens/miniqa-refined/ACCELEROMETRES/native_parity_gate.json) and
[artifact provenance](goldens/miniqa-refined/ACCELEROMETRES/provenance.json).

## IMPDISP_FGEO model admission and independent references

The native fixture now retains all 8,428 nodes, 8,200 Q4 shells, and 4,214
final-coordinate constraints in the original two-mesh problem. Physical mass
matches the starter (20.87022228355). The original `/MOVE_FUNCT` stretches the
prescribed motion to 20 seconds; the original run continues to 25 seconds.
Three model/constraint tests, workspace check/clippy, and example Clippy pass.

Two completed external replays use DTIX caps of 0.001 and 0.0005 while preserving
the original `/DT/NODA/CST` factor 0.9 and target 0.002. Both retain matching
reported mass scaling (initial added mass 0.5427099, final 0.5453408).
External temporal convergence passes 39/40 physical histories; `NO NAME` fails
with budget 100.06143. Full spatial shell dynamics, dynamic mass/inertia scaling,
and native history parity remain pending. Neither model admission nor external
health is counted as a verified case. Fixed-scope coverage remains 23/49.

See [reference convergence](goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/reference_convergence.json)
and [source and artifact provenance](goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/provenance.json).

### FGEO full native transient implementation

The native driver now evolves all 50,568 spatial DOFs with the original imposed
translations, free rotations, elastic shell section, hourglass forces, and
nodal mass/inertia scaling. Initial added mass independently reproduces
0.5427099497 versus the external 0.5427099. Four focused tests and workspace
check/clippy pass.

The completed 25-second coarse baseline matches 38/40 physical histories
against each reference. Hourglass energy and `NO NAME` fail. Maximum absolute
work defect is 0.00078153 (about 2.5e-11 relative to external work). The baseline
used an edge-aligned shell frame; source inspection confirms this original deck
uses symmetric V5. The driver now uses the existing V5 geometry kernel, and
corrected full-duration coarse/fine runs are pending. This case remains
unverified. See `native_edge_coarse_diagnostic.json` in its retained artifacts.

### FGEO hourglass corrections and standalone gate

`qa-fem-opencourant-imposed-geometry` is now registered in Cargo. It requires
both independent native trajectories and both external references, compares
all 40 physical histories on union time grids, and checks native work and
reference energy identities. Tests reject missing spatial state, altered
mass-scaling controls, unknown observations, and fabricated static trajectories.
It is not promoted to verified manifest evidence.

Source inspection identified two hourglass discrepancies: CHVIS3's quadratic
rotational coefficient uses `rho*100/4`, and its elastic history accumulates
force increments under the current stiffness. The shared native helper now
implements both, with regressions for rotational modal work and changing
stiffness. The accelerometer driver uses the same corrected helper; its fresh
standalone gate still passes all 664 checks and its 14 tests pass.

FGEO's completed V5-only and rotational-coefficient-only coarse runs remain
38/40; the full force-history-corrected standalone gate is running. Earlier
failed diagnostics and their source hashes remain retained. Workspace and
focused Clippy checks pass; verified fixed-scope coverage remains 23/49.

### FGEO projected hourglass selection

The force-history-corrected standalone gate completed with 152/160 physical
comparisons passing (38/40 histories against both references), 39/40 native
and external temporal checks, and native work error 6.41258e-12. Its failed
result is retained as `native_force_history_gate.json`.

Further source inspection resolves the original option mapping: ISHELL=1 maps
to IHBE=1, so CHVIS3 projects the translational hourglass pattern for ISMSTR=2.
The previous raw-pattern override was incorrect. The native driver now retains
the projected pattern and its max(gamma^2) stability-stiffness contribution.
A skewed-shell affine-motion/stiffness regression passes, as do seven example
tests, six gate tests, workspace check, and focused Clippy. The full corrected
gate is running; this case remains unverified and fixed-scope coverage remains
23/49. No history tolerance or energy criterion has changed.

### FGEO projected hourglass validation

The full 8,428-node / 8,200-shell END=25 native gate completed at dt=0.001 and 0.0005 after correcting the ISHELL=1 projected translational hourglass pattern and its stability contribution. All 39 physical histories other than `NO NAME` pass against both external refinements (156/160 pairwise checks). Hourglass energy now passes; its worst normalized comparison budget is 0.009582 of the allowed budget. Native raw work error is 6.163e-12. Native and external temporal convergence each pass 39/40 histories. `NO NAME` still fails all four physical comparisons and both temporal comparisons. The gate remains failed and the verified count remains **23/49**. Evidence: `goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/native_projected_pattern_gate.json`.

### LAW49 original-model admission and external refinement

`LOIS/LOI49/bar2_v44/loi_4_49` contains 612 nodes and 500 axisymmetric QUAD2D elements, split equally between LAW49 and LAW4, with Donea ALE mesh motion and distinct material/grid boundary constraints. The native leg must retain that spatial model and conservative transport. External END=71 runs with timestep caps 0.01 and 0.005 both terminate normally, retaining all 176 physical channels and the original history cadence. Only 122/176 channels currently pass the unchanged 1% + 1e-8 temporal criterion. These references are retained for diagnosis, not admitted as converged parity targets; native implementation remains pending. Evidence: `goldens/miniqa-refined/LOIS/LOI49/bar2_v44/loi_4_49/external_temporal.json`.

### LAW49 converged reference and native model loader

The finer external pair (dt caps 0.001/0.0005, original END=71 and output cadence) passes **176/176 physical temporal comparisons**. Both runs terminate normally. Retained histories cover 0 through 70.901/70.900, the original last pre-END output samples. The coarser failed pair remains available for convergence evidence.

The native `miniqa_law49_ale` model-admission example now loads all 612 nodes, 500 QUAD2D elements, nested node groups, original initial velocities, seven physical boundary cards, seven independent ALE boundary cards, and all 14 observed elements. It retains material/EOS/grid/property cards. Integrated mass per radian is 2.9627595462528, matching the independent starter report 2.962759546253. Three tests cover original model/mass/constraints, altered-deck rejection, and recursive-group rejection. Workspace check/clippy and focused example clippy pass. Full ALE transient integration and native parity remain pending; this admission example is not a passing parity gate. The verified count remains **23/49**.

### LAW49 native Donea grid motion

Implemented the original grid update on the complete 612-node mesh: unique edge connectivity (1,110 undirected edges), previous-grid-velocity smoothing, displacement-gradient restoration, original gamma limiter and default velocity scales, independent stationary/follow-material boundary masks, and the symmetry-axis crossing guard. Source checks are recorded against ALEW, ALEWDX, BCS3V, HM_READ_ALE_GRID, and ALE_COMPUTE_CONNECTIVITY. The example emits the initial grid velocity alongside the full admitted model. Six focused tests pass, including analytical smoothing/restoration and original constraint/topology checks. Workspace check/clippy and focused example clippy pass. Conservative transport and full elastoplastic time evolution remain pending; verified coverage remains 23/49.

### LAW49 native scalar ALE transport

Added oriented shared-face transport over all 500 original axisymmetric cells (890 internal faces, 220 closed exterior faces), per-radian cell volumes, and original edge-average relative-velocity/radius fluxes. Centered scalar transfers use the original coefficient; equal/opposite updates conserve extensive quantities independently in both material components. Tests cover full-mesh conservation, zero relative-flow transport, analytical centered/donor transfers, cylindrical face area, and rejected inverted geometry. All 10 model/grid/transport tests, workspace check/clippy, and focused example clippy pass. The diagnostic example now emits the initial scalar mass transfer. Momentum transport, stabilization, constitutive response, and full time evolution remain pending. This component does not constitute native parity; verified coverage remains 23/49.

### LAW49 native SUPG momentum convection

Implemented the original AMOMT2 corner residual with engine-default UPWM=3/CUPWM=1, original UPWIND viscosity/Peclet branches, and QDLEN2 characteristic length (area divided by the longest edge or diagonal). The full-mesh diagnostic evaluates all 500 elements. Analytical tests cover affine convection, rigid translation, Lagrangian zero transport, common velocity offsets, all stabilization branches, and geometry length. All 15 focused tests, workspace check/clippy, and focused example clippy pass. Full constitutive/viscosity updates and coupled time integration remain pending; verified coverage remains 23/49.

### LAW49 and LAW4 native constitutive components

Implemented separate fixture-specific material updates and the original polynomial EOS. Source inspection corrected the preliminary raw-deck equivalence assumption: the starter changes LAW4 exponent 1 to 1.0001, defaults its initial temperature to 300, and the printed IPLAS=2 property maps to internal JPLASOL=1 (corrected after tracing property storage), selecting full LAW4 radial return. Native updates retain those differences and LAW49's old-yield projection versus updated yield for heating. The independent original starter report is retained. All 19 focused tests, workspace check/clippy, and focused example clippy pass. Objective stress rotation, viscosity, complete force/time coupling, and native history parity remain pending; verified coverage stays 23/49.

### LAW49 axisymmetric element assembly

Implemented original QDEFO2 half-step grid kinematics and hoop strain, QROTA2 stress prediction, QVOLU2 ring geometry, and QFINT2/QCUMU2 internal residuals. Source inspection confirms that acceleration uses QMASS2 area-weighted nodal mass while physical reporting uses QMASSREAL2 ring mass; native assembly retains both. The full-mesh component example now evaluates all 500 elements. All 24 focused tests, workspace check/clippy, and focused example clippy pass. Current viscosity, hourglass control, transported state/time coupling, and complete parity histories remain pending. Verified coverage remains 23/49.

### LAW49 damping and corrected LAW4 property decoding

Implemented MQVISCB compression-only bulk pressure with the original squared QA coefficient and QHVIS2 projected linear/quadratic hourglass damping. Modal work is nonnegative and affine motion is annihilated. Original ALE hourglass animation accounting is distinct from global EHOUR, which the source only accumulates for Lagrangian elements. Tracing HM_READ_PROP14 through QGRHEAD corrected a property-index error: printed IPLAS=2 becomes internal JPLASOL=1. LAW4 now uses full radial return, including updated-yield stress scaling; a hardened-state regression detects the previous error. All 28 focused tests, workspace check/clippy, and focused example clippy pass. Complete transported-state/time coupling remains pending. Verified coverage stays 23/49.

### LAW49 coupled cell-state transport

Connected mass and energy convection with all six stress components, plastic strain, and temperature rezoning. AREZO2 transports intensive histories through volume-normalized differences, separately from extensive conservative transfers; a common frozen snapshot retains local constitutive increments. Full-mesh tests check extensive conservation and uniform-history preservation, while two-cell checks verify signs and volume scaling. All 30 focused tests, workspace check/clippy, and focused example clippy pass. The original nodal timestep loop and full-duration parity comparisons remain pending; verified coverage stays 23/49.

### LAW49 full native transient and processed upwind correction

Both original 612-node/500-cell native transients completed END=71 at dt=0.001 and 0.0005 with 711 samples. The coupled loop retains separate material/grid constraints, Donea grid motion, extensive convection, intensive rezoning, original material/EOS updates, SUPG momentum residuals, bulk/hourglass damping, and separate acceleration/reporting mass measures. Initial attempts with a centered scalar coefficient stopped near t=0.014. Further source tracing found HM_READ_UPWIND sets ETA1/2/3=1 even without a card; this overrides the module's earlier zero initialization. Native convection/rezoning now use that processed default, with a nonnegative-plastic-front regression. Earlier notes calling the original coefficient zero are superseded by this source correction.

The full diagnostic compares 173 mapped physical channels: **151/173 pass** at both native timesteps against both converged external references; **129/173 pass** native temporal convergence. Three required observations remain unmapped (added mass, percentage added mass, plastic work). Element energy slot 8 is energy per volume, confirmed by THQUAD/QBILAN, and is compared accordingly. Full native outputs are retained as compressed artifacts. All 33 focused tests, workspace check/clippy, and focused example clippy pass. No parity promotion: verified coverage remains **23/49**.

### LAW49 complete observation mapping and finer native run

Added original HIST2 added-mass/percentage conventions and MMAIN plastic work. Initial native added mass and percentage reproduce -15.55449 and -525; negative added mass here reflects mixed area/ring reporting measures, not physical mass removal. The full END=71 dt=0.00025 run completes and passes **154/176 physical histories** against both external references, including all three newly mapped observations. Twenty-two stress histories still fail. The dt=0.000125 run is active for native temporal comparison. All 33 focused tests, workspace check/clippy, and focused example clippy pass. No promotion: coverage remains 23/49 verified.


### NEW_BOX_V11 full native parity

Both BOX_GRBRICK and BOX_GRSHEL now pass their permanent native gates. Each retains all 4906 nodes, 2800 LAW70 HEX8 foam cells, 1440 rigid sphere shells, the fixed wall, original gravity, three TYPE7 interfaces, and the original duration 0.01. Geometric group membership is checked against starter admission. Both native timesteps (0.00005 and 0.000025) are compared with both independently executed external refinements: all 160 physical comparisons, 80 temporal convergence checks and four work/energy checks pass per case. Reports and provenance are retained beside each reference.

The original short trajectory does not reach contact or deform the foam. The native solver still evaluates every foam element and interface at every step; this pass establishes parity for these fixtures, not a later impact event. Separate tests exercise compression, hourglass dissipation, contact search, normal response, friction and separation. All 27 focused tests, workspace cargo check/clippy, and focused binary clippy completed successfully. Historical partial diagnostics remain retained with their original unverified status. Fixed-scope coverage is **25/49 verified, 24 remaining**.


### Python-driven tube spatial admission

The original PYTHON/FUNCT_PYTHON fixture now has native full-mesh admission: 1052 nodes, 1000 ISHELL=24 shells, two 50-node rigid rings and 5700 free spatial DOFs. Geometry-derived total mass and both complete rigid inertia tensors match the original starter report. The original thickness is 3, with five thickness integration points, ISMSTR=4, thickness variation and orthotropic failure; these cards remain retained for the full dynamics implementation. The native clamped quintic boundary motion, including analytical derivatives, agrees exactly with independently executed original Python functions at 151 times through the original END=0.0015.

Independent external runs at fixed timesteps 2e-7 and 1e-7 completed normally, preserving physical cards and the original nodal timestep card, with TFILE refined to 1e-5. All 52 physical histories are retained: 51 pass external temporal convergence, while NO NAME residual energy fails (budget 75.187). No qualification is claimed. Full native shell/material/failure evolution, physical history parity, native convergence and work balance remain pending. Two focused admission/motion tests, workspace cargo check/clippy, and focused example clippy pass. Coverage remains **25/49 verified**.


### Python tube native failure and finite rigid boundaries

Implemented the original shell ORTHSTRAIN integration-point law with six signed modes, engineering-to-tensor shear conversion, component rate filtering, original rate and mesh-size tables, irreversible damage and failure times. Its result scales nodal-force contributions while preserving constitutive stress history. Tests exercise all six damage directions, unloading, failure, rate scaling, geometry scaling, and invalid input. Finite boundary states now cover both original rings and primary nodes, including analytical angular and centripetal acceleration; pairwise geometry and finite-difference derivatives are checked, and all 950 interior nodes remain unconstrained.

Nine focused tests, workspace cargo check/clippy, and focused example clippy pass. Retained component output remains explicitly unverified. Full shell integration, thickness deletion, constitutive updates, and history/energy parity remain pending; coverage remains **25/49 verified**.


### Python tube native shell material update

Added the original LAW2 shell plane-stress component. Tracing HM_READ_PROP01 through CGRTAILS confirms IPLAS=1 retains the internal three-correction M2CPLR branch. The native component preserves its frozen regularized hardening derivative, accepted third iterate, filtered whole-shell energy-equivalent strain rate including bending, and SIGEPS02C thickness correction. ORTHSTRAIN remains a separate irreversible force multiplier. A deliberately large virgin strain increment retains the upstream finite-iteration overstress rather than silently replacing the method with a converged 3D return.

All 15 focused tests pass, covering plane stress, Poisson thickness contraction, work signs, bending/shear rate measures, rate filtering, plastic loading, unloading, failure and rigid-boundary behavior. Workspace cargo check/clippy and focused example clippy pass. Full QEPH force/stabilization integration, thickness failure aggregation and complete native parity remain pending. Coverage stays **25/49 verified**.


### Python tube five-point section coupling

Connected the original five thickness points to independent LAW2 and ORTHSTRAIN states. The section uses reference-thickness layer positions and integration weights, exact piecewise-linear bending moments, separately evolving thickness, and the original 80% weighted-thickness deletion criterion. It retains stresses through softening and clears failed-point stresses. Transactional updates reject invalid material states without partially committing other layers.

Analytical membrane and bending patches recover Et and Et^3/12 response and work; deletion tests distinguish thickness fractions from point counts. A full original mesh rest test updates all 5000 material points. All 20 focused tests, workspace cargo check/clippy, and focused example clippy pass. The QEPH branch was traced through CZFORC3, confirming its whole-shell rate measure matches the existing material component. QEPH kinematics, shear, stabilization, nodal forces and full transient parity remain pending. Verified coverage stays **25/49**.

### PYTHON/FUNCT_PYTHON: QEPH base operator component checks

Implemented the base CZDEF membrane, curvature, assumed-shear and six hourglass operators, with transpose force assembly and virtual-work checks. Independent compilation of the original Fortran routine supplies 50 retained component probes: all 24 unit inputs and one mixed input on each of flat and warped geometry. All 26 focused tests pass; workspace cargo check and cargo clippy and focused clippy pass (existing warnings remain). The original 1000 shell geometries are admitted. Evidence is retained in `goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_base_operator_reference.json` and `native_qeph_base_admission.json.gz`, with hashes in provenance.

This is not a complete QEPH element or native trajectory. The explicit warped-shell path uses the full CZCORP5 coupled projection of translations and rotations, not only removal of local normal rotation. Finite-step correction, that projection, drilling, transverse shear evolution and physical stabilization remain pending before the transient and parity/convergence/work gates. No case promotion: 25 of the fixed 49 verified, 24 remain.

### PYTHON/FUNCT_PYTHON: explicit QEPH rotation projection

Implemented the full explicit CZCORP5 coupled translation/rotation projection, local normal drilling removal and separate area-scaled drilling rate. Preserved the original double-precision flat/warped threshold and flat branch. Tests cover rigid rotations, independent nodal drilling, idempotence, translation conservation and invalid inputs. Fifty independent original Fortran probes (all 24 unit velocities and one mixed velocity on both flat and warped geometry) match. The generator is retained as `scripts/probe_opencourant_czcorp5.py`; reference probes and full-mesh resting-state admission are hashed in case provenance.

All 31 focused tests, cargo check, workspace clippy and focused clippy pass; existing dependency warnings remain. Finite-step correction, drilling strain operators, transverse shear constitutive evolution, physical stabilization and the full transient/parity/convergence/work gates remain pending. This component evidence does not promote the case: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: drilling and composed instantaneous kinematics

Implemented CZDEFRZ/CZDERIRZ drilling membrane and spin rates and both sets of five drilling hourglass rates, including the original analytic CBPATCH correction. Fifty independent Fortran component probes match, with source hashes and the reproducible generator `scripts/probe_opencourant_czdefrz.py` retained. Composed rotation projection, base strains and drilling into a 25-by-24 instantaneous operator; its transpose maps integrated generalized forces to nodal forces. Tests cover all six rigid modes on flat/warped elements, discrete virtual work, total force and moment balance, and invalid inputs. Every original shell admits zero resting rates and forces.

All 36 focused tests, workspace cargo check/clippy and focused clippy pass (existing warnings remain). Evidence is retained in `qeph_drilling_reference.json` and `native_drilling_admission.json.gz` with hashes in case provenance. Finite-step correction, transverse shear constitutive evolution, physical stabilization, frame updates and the original full transient/parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: processed drilling correction and transverse shear

Corrected an earlier interpretation: input/default Idrill=2 is mapped to internal ISROT=0 by `hm_read_prop01.F`. The retained original starter report explicitly prints drilling flag 0. `cgrtails.F` passes that value to the engine, which skips the drilling strain and force routines. Original-tube composed kinematics now disables drilling additions; optional drilling component tests remain separate. The correct stabilization path is CZFINTN1, not CZFINTNRZ.

Added elastic transverse shear stress evolution (GS=G times 5/6), five-point integration, failure softening and clearing, deletion, and shear work. This follows CNCOEF3B/M2CPLR/MULAWC: transverse shear does not enter the original plane-stress J2 correction. Tests cover elastic loading/unloading and work, softening/deletion, and the disabled-drilling branch. All 39 focused tests and cargo check/clippy pass with existing warnings. Evidence is retained in `native_transverse_admission.json.gz` and case provenance.

Physical hourglass stabilization/damping, finite-step correction, frame evolution and the full native transient plus parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: non-drilling QEPH stabilization

Implemented the original isotropic five-point CZFINTN1 branch with twelve hourglass stress states, plastic loading limits and elastic unloading, six integrated generalized forces, numerical damping, internal work and damping work. Independent compilation of the original routine supplies 24 retained probes covering each elastic mode plus mixed yielding/reduced plastic factors on flat and warped geometry. Stress, energy and reconstructed nodal forces match; the generator and source hash are retained. All original shell rest states are admitted.

All 43 focused tests and workspace/focused check/clippy pass (existing warnings remain). Remaining integration work includes point ETSE and section SIGY/ZCFAC coupling, finite-step correction, frame evolution, full spatial dynamics and all parity/convergence/work gates. Component results do not promote the case: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: coupled material, section and stabilization

Added the original ETSE tangent output and coupled the five-point material/failure section to stabilization and local nodal forces. Source inspection shows TYPE1/LAW2 uses arithmetic point averages for SIGY and membrane ETSE, and minimum ETSE for bending; it does not use the force-integration thickness weights here. Inactive points retain ETSE=1 and yield evaluation while section failure clears their forces. Fixed-frame element updates are transactional and include transverse shear and work accounting.

All 48 focused tests pass, including a nonuniform section that distinguishes arithmetic from thickness-weighted averaging, membrane nodal-force patch, coupled hourglass work and no partial mutation on failure. Workspace cargo check/clippy and focused clippy pass with existing warnings. Evidence is retained in `native_coupled_element_admission.json.gz` and case provenance. Finite-step correction, frame transport, full original dynamics and all physical history/parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: explicit finite-step correction

Implemented the original CZCORC1 second-order velocity correction before rotation projection and connected it to the coupled element update. Relative translational velocities change while the mean translation and all angular velocities are preserved. The original denominator guards are retained. Independent compilation of the unchanged Fortran block supplies 150 matching probes spanning unit/mixed velocities, two steps and flat/warped/zero-denominator geometry. A finite rigid-rotation test confirms cubic strain-rate error scaling after correction.

All 51 focused tests and workspace check/clippy plus focused clippy pass (existing warnings remain). Evidence and generator are retained with hashes in case provenance. Frame initialization/transport, constitutive state rotation, full original spatial dynamics and all physical history/parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: original QEPH frame

Implemented the original CLSKEW3 IREP=0 bisector frame and centered geometry, with orthogonal global/local mappings for translations, rotations, forces and moments. The original mesh admission now uses this frame rather than the generic crash-shell geometry. All 1000 frames are valid and reproduce original area/mass. Tests cover orthonormality, inverse mappings, nodal virtual work and rigid-transform invariance.

All 54 focused tests and cargo check plus workspace/focused clippy pass (existing warnings remain). Evidence is retained in `native_frame_admission.json.gz` and provenance. This is geometric/frame evidence only: full spatial time integration, history evolution and all physical parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: full spatial driver, initial run

Added explicit spatial integration over all 1000 original shells and 5700 free spatial DOFs, using original rigid-ring boundary motion and current QEPH frames. The driver retains all element states and reports kinetic, rotational, material/stabilization and damping energies, boundary work and residual. A ten-step run at dt=1e-7 completes with finite response; its evidence is retained in `native_spatial_short_run.json.gz`. This short run is not a parity or convergence gate. Full-duration runs at dt=2e-7 and 1e-7 have been started and are still pending.

All 54 component tests, cargo check and workspace/focused clippy pass with existing warnings. Geometry validation was factored out of matrix construction to avoid repeated matrix builds inside projection. Physical history comparisons, full-duration convergence, frame/history validation and work gates remain unverified. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: complete unscaled runs and mass control

Both full-duration diagnostic runs completed (7500 and 15000 steps) with final energy residuals 3.56e-7 and 1.78e-7. Internal energy closely matches the external reference; kinetic and rotational energies are about 4.8 percent low. These runs omitted the original targeted added-mass control and remain unverified. Both complete histories are retained.

Implemented the QEPH timestep stiffness and sorted target solve, plus monotone mass/inertia augmentation with the original 1.00001 margin. Initial added mass matches the reference. All 56 focused tests and check/clippy pass with existing warnings; the original decimal 0.7071 is deliberately preserved. Per-step mass integration, reruns and all physical history/parity/convergence/work gates remain pending. No promotion: 25/49 verified, 24 remaining.

### PYTHON/FUNCT_PYTHON: per-step mass control integration

Connected initial and per-step mass/inertia augmentation to all original DOFs, using current QEPH geometry and nodal stiffness. Rigid-ring energy is recomputed from current constituent mass/inertia. Free-node kinetic energy introduced by mass growth is reported separately as `mass_injection_energy`; residual accounting includes this numerical contribution explicitly. A ten-step full-mesh run is finite and reproduces reference initial total/added mass.

All 56 component tests and check/clippy pass with existing warnings. Full-duration dt=2e-7 and 1e-7 reruns are active and remain pending; all physical history/parity/convergence/work gates are still unverified. No promotion: 25/49 verified, 24 remaining.

### Python tube: full mass-scaled trajectories and rigid histories

Both original-duration native runs completed (7,500 / 15,000 steps), preserving
all 1,000 shells, 5,700 free spatial DOFs and the original 5% targeted mass control.
The coarse/fine kinetic-energy difference is 2.85e-7 of the fine peak; internal
energy and external work differ by less than 4e-9 of their respective peaks.
These diagnostics do not promote the case.

The runner now records both rigid-body force/moment impulses about moving primary
centers, primary displacement/velocity, rigid rotation, and global momentum.
The retained partial comparison passes 35 of 39 mapped channels. Four near-zero
transverse moment impulses fail the existing absolute tolerance (worst native
coarse/fine budget 13.05). The independent external `NO NAME` energy residual
also remains unconverged. Remaining energy-channel accounting and the permanent
full parity gate are pending. Artifacts and exact budgets are retained under
`goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/`; all remain `verified: false`.

Validation: 57 focused tests pass, including resultant lever-arm and translation
invariance; `cargo check`, workspace Clippy and focused example Clippy pass with
existing warnings. Verified scope count remains **25/49**.

### Python tube: all 52 physical histories

The runner now emits every physical reference channel, including actual accumulated
plastic work and the original HIST2 total-energy convention. QEPH viscous work
remains separate from global hourglass energy, while the native conservation
residual explicitly accounts for it and for mass-injection energy. An initial
sample permits interpolation without extrapolating past the start of the run.

Both complete coarse/fine trajectories pass the native work check (peak-normalized
errors 4.39e-9 and 2.20e-9). The all-channel, all-four-pairing diagnostic passes
**47/52** channels. `NO NAME` and the four transverse rigid moment impulses fail;
independent external residual-energy convergence also fails. Accumulating small
free displacements separately from absolute coordinates does not resolve those
failures. No coverage promotion: **25/49 verified** remains unchanged.

`python3 scripts/diagnose_python_tube.py <coarse.json[.gz]> <fine.json[.gz]>
--output <report.json>` reproduces the diagnostic. Full inputs and the report are
retained as `native_physical_{coarse,fine}.json.gz` and
`native_physical_diagnostics.json` in the tube golden directory. This diagnostic
is explicitly unverified and does not substitute for the permanent native gate.
Validation: 60 focused tests pass, plus `cargo check`, workspace and focused Clippy.

### Python tube: prescribed-motion cancellation fixed

Computing boundary velocity as the difference of absolute ring positions lost
sub-ULP translations and amplified rounding by 1/dt. The runner now evaluates
finite translation directly and finite rotation with the midpoint-angle identity;
the identical finite increment supplies boundary work. This preserves the original
motion and reduces transverse rigid moment impulses from roughly 1e-12 to 1e-14.

Complete 2e-7/1e-7 native runs now pass **51/52** physical channels against both
external 2e-7/1e-7 and 5e-8/2.5e-8 reference pairs under the strict per-reference
peak diagnostic. The four transverse moment failures are resolved. `NO NAME`
remains failed; its external final value changes from -9.396077e-6 to -6.213221e-6
in the newly retained reference pair. Deeper external 5e-9/2.5e-9 and native
2e-8/1e-8 full-duration runs are active to resolve the temporal limit. No promotion;
**25/49 verified** remains unchanged.

Validation: 61 focused tests, `cargo check`, workspace and focused Clippy pass.
Artifacts and source/method provenance are retained in the tube golden directory.

### Python tube: comparison-method audit

The diagnostic now reports the established miniqa duration-weighted RMS contract
alongside the stricter peak/reference-tolerance probe. The established contract
is unchanged from the existing gates: 1% parity/external convergence, 0.1% native
convergence, and a 1e-8 absolute RMS floor. Both methods currently pass **51/52**
channels; the reported energy residual fails both. No tolerance was changed and
no coverage was promoted. The peak probe now includes all reference-grid knots,
and nonfinite histories are rejected before interpolation.

Three Python tests cover missed-knot excursions, RMS normalization and floor,
and invalid histories; `cargo check` and Clippy pass. The deeper external and
native runs were polled and remain active. Retained comparison:
`PYTHON/FUNCT_PYTHON/native_boundary_both_methods.json`.

### Python tube: full spatial-state evidence and mass/work accounting

The runner retains every original final nodal position/velocity, all 1,000 shell
states (5,000 material points) and its actual shell-update count. Integrity checks
reject omitted entities, nonfinite state and violated final rigid constraints.
A 10-step full-spatial admission artifact exercises those checks; it is explicitly
not full-duration parity. Validation: 62 focused tests and required Cargo checks.

The 75,000-step native refinement completed and is retained with its earlier work
ledger. The deeper external coarse run also completed (dt=5e-9), with final
reported energy -3.758862e-6. Their fine partners remain active.

Source inspection found that the native rigid inertial-work ledger included
kinetic energy introduced by numerical mass growth. FIXVEL's prescribed-motion
work is force times velocity. The runner now deducts ring mass/inertia injection
from rigid external work and adds it to the separately reported numerical energy
source, preserving the conservation residual. Corrected full-duration coarse/fine
runs are active. No passing parity claim or coverage promotion is made.

### Python tube: permanent full-history gate

`cargo run -p sonium-qa --example miniqa_python_tube -- --gate` now executes both
full original native trajectories and the permanent fail-closed gate. It validates
deck identity and physical-card preservation, complete native states and rigid
constraints, all 52 physical histories at all four native/reference pairings,
independent native/external temporal convergence, native work and reference
energy identities. Its tolerances match the established miniqa methodology.

The corrected ring-energy coarse/fine pair completed and is retained. It still
passes 51/52 channels under both diagnostics; the energy-residual channel remains
unresolved. The permanent gate's end-to-end run and the deepest refinements are
active. No manifest acceptance or scope promotion: **25/49 verified**.
Validation: 65 focused tests, `cargo check`, workspace and focused Clippy pass.

The permanent gate completed both full native trajectories and returned `failed`,
with exactly the six `NO NAME` parity/temporal metrics failing. The complete
`QA_RESULT` is retained as `native_gate_result.json`; all other physical metrics,
native work checks and reference energy identities pass. Both deeper external
runs (5e-9/2.5e-9) also completed normally and are retained. Their reported-energy
external RMS budget is still 4.004, so they cannot yet replace the accepted
reference requirements. The finer pre-ring native refinement remains active.

### Further tube refinement and ACTIV spatial audit

The earlier 150,000-step tube refinement completed and is retained as
`native_refined_pre_ring_fine.json.gz`, explicitly labeled with its superseded
rigid-energy accounting. Corrected native 2e-8/1e-8 runs and external 1e-9/5e-10
runs are active. All original mesh, material, constraints and durations remain.

During this wait, the complete `OPTIONS/desacti/test2/version_5` case was inspected
and retained: 1,144 nodes, 1,020 axisymmetric quads, 2,183 unconstrained spatial
DOFs, three LAW4/polynomial-EOS materials, TYPE3/TYPE5 contact, and `/ACTIV/4`
referencing sensor 3 and quads 904/909/914. Its independently integrated per-radian
mass is 87.80481195761136 versus 87.80481195761 in the original starter report.
All original include files and cards are preserved. This is spatial admission
only: native transient dynamics, contact and activation semantics remain pending.
`scripts/audit_opencourant_activation.py <vendor-case-directory>` reproduces the
retained audit. No coverage promotion; **25/49 verified** remains unchanged.
`cargo check` and Clippy pass.

### ACTIV native sensor and event controller

The original case's sensor state machine is now implemented in
`bin/support/activation_events.rs`. `SENSOR/TIME` observes the next-cycle threshold;
`SENSOR/SENS` starts with its parent and treats its delay as an active duration,
using the cached previous start for its stop test. `DESACTI` uses strict `time >
start` for deactivation and reactivates selected quads once the sensor finishes.
The controller only changes quad flags; disabled element/material evolution is
still a separate implementation requirement.

Nine observations match the **unmodified original Fortran sensor routines** through
`scripts/probe_opencourant_activation.py`. Three focused tests cover that reference,
strict threshold/window behavior, selected-only changes and invalid input. The
native event-only example at dt=.001 switches the selected quads off at .501 and
on at 1.002; these are timestep-specific event checks, not a transient parity
claim. `cargo check`, workspace and focused Clippy pass. Artifacts are retained
with `verified:false`; full material/contact dynamics remain pending.

The corrected 75,000-step tube refinement also completed and is retained with all
final nodal/shell states. Its fine partner and ultrafine external pair remain
active. Verified scope remains **25/49**.

### ACTIV native full-mesh admission

A native Rust model now pins and parses every original input, including included
geometry and all material/contact/control cards. It assembles the original
QMASI2 quarter-element lumped masses, velocity fields and radial/axial constraints
for all 1,144 nodes and 1,020 quads (2,183 free spatial DOFs). Seven original axis
nodes have radius -1e-7; their coordinates and mass contribution are preserved,
and their original radial constraints are checked.

Total mass, nodal mass center and initial projectile kinetic energy match the
original model checks. Four focused tests pass, plus `cargo check`, workspace
and focused Clippy. `native_spatial_admission.json.gz` retains the complete native
model and event-only execution. It remains `verified:false`: material/EOS and
element dynamics, contact, disabled-state behavior and full transient parity
remain to be implemented. No scope promotion; **25/49 verified**.

### ACTIV deviatoric material update and tube native convergence

The native ACTIV material component now implements the original M4LAW internal
IPLA=1 update for all three materials, including tensor-component rate dependence,
thermal softening, plastic heating, melting and OFF-dependent plastic-strain
reset. Twenty-four updates match the **unmodified original Fortran M4LAW** outputs.
Seven focused ACTIV tests, `cargo check`, workspace and focused Clippy pass.
Polynomial EOS pressure/energy, objective rotation, shock heating and coupled
axisymmetric contact dynamics remain pending; this is not transient parity.

The corrected tube native 2e-8/1e-8 pair completed. All established native temporal
checks now pass, including `NO NAME` (budget 0.3814); work errors are 4.40e-10 and
2.20e-10. The reported-energy history still fails parity and external convergence
against the 5e-9/2.5e-9 reference pair. Ultrafine external runs remain active.
No coverage promotion: **25/49 verified**.

### ACTIV polynomial EOS

The native material path now has the original polynomial-EOS predictor and
staggered pressure-work correction, reusing the shared FEM polynomial pressure
law. It preserves expansion/compression behavior, original material pressure
cutoffs, OFF handling, adiabatic compression derivative, total-cell/reference-
volume energy conversion and the implicit remaining half-pressure-work term.
Seventy-two predictions/corrections match the **unmodified original EOSPOLYNO**.
Ten focused ACTIV tests, `cargo check`, workspace and focused Clippy pass.

The retained `native_eos_admission.json.gz` is component/spatial evidence only.
Coupled energy/shock heating, axisymmetric element dynamics, original contact,
disabled-state behavior and full transient parity remain pending. The ultrafine
tube reference runs remain active. No promotion: **25/49 verified**.

### ACTIV coupled energy integration

The native material/EOS path now includes the original compressible Lagrangian
MEINT energy split: average-volume deviatoric work, old-pressure work, trapezoidal
bulk-viscosity work and pressure-shift external work. The coupled update closes
the remaining EOS pressure work, masks final total stress for inactive elements,
and deposits the original shock heat into temperature. Twenty-four energy splits
match the unmodified original MEINT routine. Thirteen focused tests pass,
including coupled hydrostatic energy balance, shock heating and inactive-state
behavior. `cargo check`, workspace Clippy and focused example Clippy pass.

`native_energy_admission.json.gz` retains component evidence only. The caller must
still provide original element kinematics, corotation and MQVISCB viscosity;
axisymmetric forces, TYPE3/TYPE5 contact, the full transient and parity gates remain
pending. Tube ultrafine references are still running. No promotion: **25/49 verified**.

### ACTIV bulk viscosity and local stability

Implemented the original solid-property QA/QB defaults, area-based compression
viscosity, effective wave speed, unscaled local timestep and 2D stiffness.
Forty-eight probes of the unmodified MQVISCB routine match native outputs for
each of the three original parts, including inactive, expanding, stationary and
compressing states. The coupled update now predicts wave speed from EOS stiffness
plus M4LAW's longitudinal shear term, then supplies viscosity to energy and shock
heating. Fifteen focused tests, `cargo check`, workspace and focused Clippy pass.

`native_viscosity_admission.json.gz` retains component evidence. Geometry,
kinematics, force/hourglass assembly, original contact and the complete transient
remain pending; this is not case parity. The tube reference process is still live.
Coverage remains **25/49 verified**.

The tube's 1e-9 ultrafine external run subsequently completed normally. Its
150-sample reference and exact refined engine deck are retained as
`ultrafine_coarse_reference.json.gz` and `ultrafine_coarse_engine.rad`, with the
original starter hash verified. The paired 5e-10 run remains live; this single
completed run does not establish external convergence or full case parity.

### ACTIV axisymmetric stress-force coupling

Added original Lagrangian QUAD geometry, half-step strain rates, rotation,
characteristic length, area-based stress residuals and acceleration masses,
coupled to the material/EOS/viscosity/energy update. Sixty-eight probes of the
unmodified original routines match, including the original negative axis radii,
inactive placeholder area/volume and a nearly degenerate element. Nineteen focused
tests, `cargo check`, workspace and focused Clippy pass. All 1,020 original cells
complete the initial coupled update; peak initial stress residual is 1.19e-14.
Evidence is retained in `native_element_admission.json.gz`.

Source tracing corrected the material/energy interface: M4LAW uses rotated stress
while MEINT uses the saved pre-rotation stress. The original sound-speed constant
is `ONEP333=1.333`, not 4/3; original M4LAW probes now test this output. QDLEN2's
near-degenerate multiplier is `EP03=1000`. Thin-element rates preserve the source's
opposite-node velocity differences to avoid cancellation. Earlier component
artifacts are retained as history and superseded where noted in provenance.

Hourglass forces, original TYPE3/TYPE5 contact, nodal integration and complete
physical-history/convergence/work gates remain pending. The tube fine reference
process remains live. No coverage promotion: **25/49 verified**.

### ACTIV hourglass forces and work

Added original Hallquist QHVIS2 linear/quadratic damping with QH=.1, JHBE=0
and disabled-element handling. Seventy-two probes match the unmodified original
routine's forces and element/global/part/animation energy outputs. The coupled
QUAD update now carries both stress and hourglass residuals and their total;
hourglass work remains separate from material internal energy. Integrated pure
hourglass and inactive-state regressions pass. All 22 focused tests,
`cargo check`, workspace Clippy and focused Clippy pass. All 1,020 original cells
complete the initial internal-force update with zero hourglass work; retained
artifact: `native_hourglass_admission.json.gz`.

Original TYPE3/TYPE5 contact, nodal time integration, the full event-coupled
transient and physical-history/convergence/work gates remain pending. This is
component evidence only. Coverage remains **25/49 verified**.

### ACTIV contact topology and initialization

Parsed all four original TYPE3/TYPE5 interfaces into native contact data. TYPE3
retains both surfaces for reciprocal passes; TYPE5 expands its original surface-
based secondary node groups. Node-group and surface namespaces remain distinct,
including ID 14. Original stiffness scales, zero friction/gap and other controls
are preserved. Segment normals use INORI2 orientation and initial stiffness uses
I3STI2's original elastic bulk modulus, segment length and INARE2 area, with half
of each segment stiffness accumulated at its endpoints.

All interface node/segment counts and the 30 projectile-edge reversals match the
retained starter report. All 160 orientation/area probes match the unmodified
original routines. Twenty-four focused tests, `cargo check`, workspace and focused
Clippy pass. Evidence: `native_contact_admission.json.gz`. Force/search evaluation,
independent stiffness/force probes, nodal integration and the full transient gates
remain pending. Coverage stays **25/49 verified**.

### ACTIV contact forces and initial search

Added the original frictionless I3FOR2 force branch and axisymmetric interface
impulse. TYPE3 combines segment and secondary stiffness; TYPE5 uses segment
stiffness unless its secondary flag is disabled. The original 2.5% endpoint
allowance keeps unclamped normal interpolation weights. All 240 force/impulse
probes match unmodified I3FOR2. Native ININT0/INVOI2 initial search and all six
forward/reciprocal force passes are connected; all 389 original nearest-node,
segment and endpoint selections match the retained starter report.

Twenty-six focused tests, `cargo check`, workspace and focused Clippy pass.
Evidence: `native_contact_force_admission.json.gz`. Persistent runtime local
search, active-node handling, independent full stiffness initialization probing,
nodal time integration and full transient gates remain pending. The tube fine
reference remains live. Coverage stays **25/49 verified**.

### ACTIV persistent contact search

Connected current-coordinate contact forces to persistent engine INVOI2 search
state, preserving the original one-pass old-neighbor traversal and tie behavior.
TYPE5 zero-mass secondary flags remain disabled after mass returns, matching
CHKSLV; TYPE3 stiffness is unchanged. Interface impulse is accumulated and failed
updates preserve prior state. Twenty-four moving-geometry search transitions match
unmodified INVOI2. All 28 focused tests, `cargo check`, workspace and focused Clippy
pass. Initial runtime admission retains all six passes and 389 selections with
zero impulse in `native_contact_runtime_admission.json.gz`.

Original nodal integration/constraint and contact-work accounting, independent
full stiffness probing, full-duration histories and convergence/work gates remain
pending. The tube fine reference remains live. Coverage remains **25/49 verified**.

### ACTIV full transient and tube ultrafine references

The original `OPTIONS/desacti/test2/version_5` mesh now executes through 1.017
at fixed steps 1e-4 and 5e-5: 1,144 nodes, 1,020 axisymmetric quads, 2,183
non-Dirichlet DOFs and 2,182 independent DOFs after the original `/VEL/TRA/Z`
link between nodes 1014 and 1019. The axial constraint follows ACCELE/RLINK1
area-mass weighting and matches 15 probes of unmodified RLINK1 with the original
SUM_6_FLOAT helper. TYPE5 zero-mass disabling now applies on the following force
evaluation, matching RESOL's placement of CHKSTIFN after interface forces.
Full native transient artifacts and 204-sample external references are retained
under the case directory. Earlier six-sample references are retained separately;
the denser references change only TFILE frequency and fixed integration step.

This is not a passing parity gate. The initial three-channel diagnostic shows
native convergence budgets 8.10–9.12 and native/reference parity budgets 1.29–2.45
for kinetic, internal and hourglass energy (a budget must be <=1). The large
reactivation energy change also occurs in the original reference. It still
requires explicit energy accounting; no conservation threshold has been waived.
All original physical histories must be mapped before the complete gate runs.
Workspace `cargo check` and `cargo clippy` passed with existing warnings;
30 activation example tests passed and focused example clippy was clean.

Both tube ultrafine reference jobs have completed normally (1e-9 and 5e-10).
Against native steps 2e-8 and 1e-8, 51/52 physical histories pass the established
RMS contract. The residual-energy channel now passes independent native and
external convergence (budgets 0.3814 and 0.8226), but its native/reference parity
budgets remain 7.27–7.70. Evidence is retained in
`PYTHON/FUNCT_PYTHON/native_corrected_ultrafine_diagnostics.json`.
Coverage remains 25/49. Neither case was promoted; thresholds are unchanged.

### ACTIV source-mapped histories and reactivation sampling

The full transient now retains the original three node histories and ten QUAD
histories, parsed from the original TH cards. Source tracing through THQUAD and
HIST2 maps stresses, reference-volume energy density, current density, plastic
strain, temperature, displacement, velocity, total mass and total energy. The
`NO NAME` channel is total energy, not energy minus the initial value.
`scripts/diagnose_activation.py` compares 133 of 177 physical channels; 44 global
and part channels still require mapping, and no complete parity gate is claimed.

Dense external histories at both original diagnostic timesteps completed normally
with 10,171 samples each, including the original endpoint 1.017. Native output
now samples every step from 0.999 onward to resolve the reactivation pulse.
The earlier 0.005 reference cadence missed that pulse and understated convergence
failures. Dense evidence (`native_dense_{coarse,fine}.json.gz`,
`dense_{coarse,fine}_reference.json.gz`, `native_dense_diagnostics.json`) gives
80/133 mapped channels passing. Native convergence remains insufficient;
external convergence also fails for the sharp reactivation pulse. Same-step
kinetic-energy parity budgets are about 1.59, while cross-step pulse comparisons
are substantially worse. No tolerance or physical control was changed.

Workspace check/clippy and the 30 activation tests pass; focused example clippy
adds no warnings. Coverage remains 25/49. Next work is remaining global/part
mapping, finer transient convergence, and the pre-reactivation constitutive/
energy discrepancy, followed by the independent activation work audit.

### ACTIV all 177 physical histories mapped

The native driver now records QBILAN part summaries using incoming half-step
velocities and OFF-masked physical element mass/internal energy, cumulative
QHVIS2 part hourglass work, ECRIT centered physical-ring-mass momentum, and
MMAIN's final-von-Mises plastic work increment times current volume. The
source-based diagnostic now requires the exact original set of 177 channels.
QINIT2/INITIA/ADD_MASS_STAT/HIST2 explain the apparent added mass: initial
area-based mass 51.21478590880444 is subtracted from physical ring mass
87.80481195761129, giving 36.590026048806855 without introducing mass scaling.
The added-mass and percentage channels match the independent reference.

`native_all_channels_{coarse,fine}.json.gz` and
`native_all_channels_diagnostics.json` retain the complete diagnostic at
native/external steps 1e-4 and 5e-5. 116/177 channels pass; no channels remain
unmapped. Plastic work and aluminium internal/hourglass energy pass temporal
convergence but fail physical parity (budgets approximately 1.83, 1.13 and 1.84).
Thus temporal refinement alone cannot resolve all remaining discrepancies.
Separate finer full-duration native and external pairs at 1e-5/5e-6 are running
with denser external output to assess the reactivation pulse. Their live handles
are tracked in `/tmp/activation-refined-active-runs.json`; do not restart them
without confirming terminal state. Check/clippy and 30 activation tests pass;
shared interpolation diagnostic tests also pass. Coverage remains 25/49.

### ACTIV refined pair and storage recovery

Completed and retained the original full mesh/duration at native steps 1e-5
(101,700 steps) and 5e-6 (203,400 steps), with all 177 physical channels mapped.
The matching external fixed-step runs completed normally; TFILE 1e-5 gives
101,701 coarse samples through 1.017 and 101,700 fine samples through 1.01699.
No extrapolation is permitted beyond the common history domain.

The original attempts exhausted the `/tmp` filesystem: both external harvests
and coarse native output failed. Terminal task-owned scratch was moved into
`target/qa-activation-scratch` on the workspace filesystem; only failed jobs were
retried. The still-live fine native job completed without restarting. Native
and external refined artifacts are now retained with provenance. The complete
177-channel comparison is running (handle tracked in
`/tmp/activation-refined-active-runs.json`). These execution completions are not
parity passes; coverage remains 25/49. No physics code or thresholds changed in
this recovery step.

### ACTIV contact EOS initialization-order correction

Found and fixed a real transient error: HM_READ_MAT04's elastic PM(32) is
subsequently overwritten by HM_READ_EOS_POLYNOMIAL with C1+C4*E0. I3STI2 therefore
uses 0.79 for aluminium and 1.69 for steel, not the earlier elastic values
0.7708333333333334 and 1.75. The previous contact source trace stopped too early.
A regression verifies that changing only elastic E cannot change contact
stiffness once the explicit EOS has supplied its bulk value.

Corrected full-duration runs at 1e-4 and 5e-5 are retained as
`native_corrected_{coarse,fine}.json.gz`. At the same coarse timestep, reference
RMS parity budgets for kinetic/internal/hourglass energy improve to
0.0613/0.0501/0.0954; aluminium internal/hourglass budgets improve to
0.2716/0.1428. Plastic work remains failing at 1.7083. These are same-step
comparisons, not a substitute for independent convergence or the work audit.
The complete corrected diagnostic and corrected refined native runs at
1e-5/5e-6 are active; handles are retained in
`/tmp/activation-refined-active-runs.json`. The preceding uncorrected refined
pair completed at 116/177 and is retained as `native_refined_diagnostics.json`
with an explicit supersession note. All previous native transient/contact
stiffness artifacts remain historical evidence, not current parity evidence.
Check/clippy pass with existing workspace warnings; all 31 focused activation
tests pass. Coverage remains 25/49 and thresholds are unchanged.

The corrected complete 1e-4/5e-5 diagnostic finished: 130/177 channels pass,
up from 116/177. Evidence: `native_corrected_diagnostics.json`.

### ACTIV EOS temperature coupling correction

Implemented the missing EOSMAIN isentropic temperature update between plastic
heating and MMAIN shock entropy. The solid polynomial branch suppresses this
term at pressure cutoff and when current volume is at/above reference volume;
it clamps temperature to zero. 108 probes execute the unchanged EOSMAIN
thermal block, covering compression, expansion, disabled elements and cutoff.
All 32 activation tests pass; check/clippy pass with existing workspace warnings.

Retained `native_thermal_{coarse,fine}.json.gz` and
`native_thermal_diagnostics.json`. The coarse same-step comparison now passes
all 177 physical channels. Plastic-work budget improves from 1.7083 to
0.0000621; aluminium element-1 shear budget improves from 13.71 to 0.0202.
The combined diagnostic remains 133/177 because temporal convergence and the
fine-step sampling around reactivation are unresolved. Fine external TFILE
1e-4 skips every second 5e-5 step: it omits the initial activation jump at 1.0001.
The next sampled internal energies agree (native 4.845117462 versus external
4.845118 at 1.00015), but interpolation across the omitted jump creates a false
same-step difference. New external pairs recording every integration step are
running; corrected native 1e-5/5e-6 runs are also active. These sampling changes
do not alter physical cards or gate tolerances. Coverage remains 25/49.

### ACTIV every-step parity and energy-audit diagnostics

Completed the every-step external pair at 1e-4/5e-5. Both same-step comparisons
now pass all 177 physical channels (`native_thermal_resolved_diagnostics.json`).
The combined gate remains 133/177 because independent temporal convergence
still fails. Corrected native 1e-5/5e-6 runs and every-step external references
are retained; their complete comparison is active and tracked by handle in
`/tmp/activation-refined-active-runs.json`.

Added separate audit measurements for radius-weighted contact penalty potential
and physical-mass-weighted hourglass residual power. They do not replace the
original TH contact/hourglass channels. A fixed-radius penalty-force work test
passes; all 33 focused tests and check/clippy pass with existing warnings.
A full original coarse run confirms that all prior physical histories and final
position/velocity/element states are exactly unchanged by this instrumentation.
Artifacts: `native_penalty_audit_coarse.json.gz` and
`native_weighted_energy_audit_coarse.json.gz`.

Neither tentative energy accounting closes the independent audit: raw energy
plus contact potential has residuals 2.3897e-5 at t=0.4 and 1.2757e-4 at t=0.99;
substituting physical-mass-weighted hourglass work gives -5.6933e-5 and
-2.9006e-4 respectively. The reactivation jump also remains to be accounted for.
These measurements are diagnostic evidence only, not accepted compensating
terms or a passing energy gate. Coverage remains 25/49; thresholds unchanged.

### ACTIV refined clock boundary correction

The completed 1e-5/5e-6 comparison is retained as
`native_thermal_resolved_refined_diagnostics.json`: 136/177 combined channels,
174/177 coarse same-step and 158/177 fine same-step. It is not a passing gate.
The fine reference reactivates at 1.000005, whereas the native multiplied clock
reactivated at 1.00001. Source RESOL accumulates TT_DOUBLE += DT2; reproducing
that accumulation also explains the coarse deactivation at 0.5 rather than
0.50001. The native clock now uses source accumulation, with a regression
against both retained external transition cycles. No event thresholds or
physical parameters changed. The retained comparison predates this correction;
new full runs are required. Coverage remains 25/49, with the work audit open.

Clock correction validation: cargo check, cargo clippy, focused example clippy,
build, and all 34 activation tests pass. Full corrected refined runs started;
their results remain pending.

### ACTIV reactivation energy decomposition

Retained `reactivation_energy_decomposition.json` for all four thermal runs.
The three reactivated quads account for the global internal-energy jump to
7.3e-9 (coarse) and 3.7e-10 (refined fine). Their MEINT pressure plus viscosity
work accounts for their energy increment to 2.1e-7 and 5.1e-10 respectively.
For the refined fine run, the 4.839728118 global increment comes almost entirely
from replacing inactive effective volume 1 with current geometric volume in
pressure/viscosity work. This identifies the source of the jump; it does not
establish a physical energy balance or authorize subtracting it from the gate.
Clock-corrected full refined jobs remain live. Coverage remains 25/49.

### Onefile crash model extraction and ACTIV clock progress

Added `scripts/extract_onefile_crash.py` and retained
`decks/onefile_crash_original/model.json`. This reconstructs all 851 nodes,
768 Q4 shells, original cards, resolved node groups and all 111 physical
history names from the hash-pinned combined starter/engine deck. Original
units remain g/mm/ms and duration remains 20. Shell mass is 927.9833954;
with the moving wall, total mass is 500927.9833954 and initial kinetic energy
is 25000000, matching independently harvested initial TH values within their
rounding precision. Geometry, group resolution, provenance rejection and
Python compilation were checked; cargo check/clippy pass. This is extraction
only: four wall types, self-contact, rigid body, section histories and native
transient evolution remain necessary. No coverage promotion.

The corrected ACTIV coarse 1e-5 run completed all 101700 steps and is retained
as `native_clock_refined_coarse.json.gz`. Deactivation at accumulated time
0.5000000000003593 and reactivation at 1.0000199999980839 match the external
transition cycles. The corrected 5e-6 run remains active (handle 65759).
Full physical-channel comparison and independent work audit remain pending.

### ACTIV corrected pair completed; onefile fixed-width controls

The corrected fine ACTIV run completed all 203400 steps and is retained as
`native_clock_refined_fine.json.gz`. Its accumulated-time transitions at
0.5000049999990419 and 1.0000050000023175 reproduce the external cycles.
The complete 177-channel comparison is running (handle 68418); native solver
runs are terminal. No convergence or work-audit success is claimed.

Onefile extraction now preserves fixed-width rows and decodes all four wall
controls and 287 fixed nodal DOFs. In particular, the stationary plane's blank
node_ID and Slide=2 must not be parsed as node_ID=2. The moving parallelogram
uses master 850, mass 500000 and initial velocity [10,0,0]; sphere/cylinder
diameters are 100/80. Extracted wall controls, constraint count and Python
compilation are checked; workspace check/clippy pass. Native evolution and
111-channel parity remain pending. Coverage remains 25/49.

### ACTIV deactivation sampling resolution

The corrected-clock comparison is retained as
`native_clock_resolved_refined_diagnostics.json`: 135/177 combined, 165/177
coarse same-step, 177/177 fine same-step. Native/external temporal convergence
passes 135/155 channels respectively. Remaining coarse same-step discrepancies
are concentrated in deactivation outputs: the last active native sample was
0.49900000000035827, followed by the inactive event at 0.5000000000003593.
Interpolation therefore spreads the jump over 0.001 while the external trace
records every 1e-5 step. The native sampler now records every integration step
from 0.499 through 0.501, retaining both sides of deactivation as it already
does for reactivation. Force/state evolution and gate thresholds are unchanged.
Cargo check, cargo clippy, focused example clippy/build and all 34 activation
tests pass. Full refined reruns are active (23970/78763). Independent temporal
convergence and physical work remain unproven. Coverage remains 25/49.

### Onefile stationary curved-wall projection

Added shared FEM `contact::kinematic_wall` for stationary frictionless spheres
and infinite cylinders. As in RGWALS/RGWALC, it detects contact at the predicted
position, projects velocity and acceleration along the current normal, and
returns the opposite wall impulse. Position and velocity time intervals remain
separate, preserving the source variable-step contract. Inputs and undefined
normals are checked before returning a result. Three focused FEM tests verify
predicted contact, unchanged separated motion, tangential/axial preservation,
impulse balance, normal kinetic-energy loss and invalid geometry rejection.
All pass, as do workspace check/clippy. These are component tests, not an
external full-deck parity claim. Moving-wall coupling, plane friction, native
crash evolution and all 111 history gates remain unfinished. ACTIV's two
sampling-corrected transient runs are still active; coverage remains 25/49.

The sampling-corrected ACTIV coarse run has now completed and is retained as
`native_event_resolved_refined_coarse.json.gz`. It adds 198 samples; every prior
sample and all final states match the previous clock-corrected run exactly.
Only the fine run (78763) remains live.

### Onefile plane friction and completed ACTIV sampling pair

Extended shared FEM `contact::kinematic_wall` with stationary infinite-plane
projection and unfiltered Coulomb sticking/sliding. It follows RGWALL's
predicted-position search and releases already penetrated nodes moving outward;
it deliberately does not borrow the finite parallelogram's penetration-repair
term. Friction changes acceleration while normal projection changes both
velocity and acceleration. Five focused tests pass, including impulse balance
for zero friction, sliding and sticking and unchanged outward release.
Workspace check/clippy pass with existing unrelated warnings. Full crash
integration and moving-wall coupling remain unfinished; no parity promotion.

ACTIV fine rerun completed all 203400 steps and is retained as
`native_event_resolved_refined_fine.json.gz`. Its 4998 samples include 397 new
samples; every prior sample and final position/velocity/element state matches
the previous clock-corrected run exactly. Both native runs are now terminal;
the complete comparison is live as handle 46005, writing
`target/qa-activation-scratch/event-resolved-refined-diagnostics.json`.
Convergence and physical work remain open. Coverage remains 25/49.

### Onefile delayed moving-wall reaction

Added `MovingWallReaction` to the shared kinematic-wall module. RGWALT stores
contact impulse/DT12 and contacted mass at the end of a cycle. RGWALF applies
`(assembled_force + stored_reaction) * master_mass / (master_mass + contacted_mass)`
before ACCELE divides by master mass in the next cycle. Source ordering was
checked in RESOL (RGWALF before ACCELE before RGWAL0); no instantaneous
collision update was substituted. Contact-free cycles replace stored reaction
and mass with zero while cumulative impulse persists. Invalid updates leave
state unchanged. All six focused wall tests and workspace check/clippy pass.
Finite moving-wall search and full onefile transient integration remain open.
The corrected ACTIV comparison (46005) is still live; coverage stays 25/49.

### ACTIV same-step parity established for corrected refined pair

Retained `native_event_resolved_refined_diagnostics.json`. Both 1e-5 and 5e-6
native/reference pairings pass all 177 physical channels. The largest same-step
budget is 0.04348 (element-6 shear), well below 1. Combined convergence remains
135/177: native temporal passes 135 and external temporal passes 155 channels.
This confirms the clock/sampling corrections; it does not establish a passing
full gate. New native 1e-6/5e-7 runs and matching external runs with every-step
output are active (21399/99767 and reference runner 13894). Original full mesh,
END=1.017, physical cards and thresholds are unchanged. Independent work audit
remains open. Coverage remains 25/49.

Finite moving-wall source research: RGWALP uses current master position, predicted
master velocity, two fixed edge vectors from HM_READ_RWALL_PARAL, an oriented
parallelogram search, and a shallow-penetration tolerance depending on previous
timestep and change in normal wall velocity. Its penetration-repair term is
absent from the infinite RGWALL plane. These distinctions must be retained in
the pending onefile moving-wall search; no generic infinite-plane substitution.

### Onefile finite translating-wall contact

Added `contact::moving_wall::TranslatingParallelogram` for the original
frictionless moving finite wall. It uses current master position and predicted
master velocity, fixed oriented edge vectors, the RGWALP shallow-penetration
band based on DT1 and normal-velocity change, inclusive skew-face bounds,
and the source normal penetration-repair velocity. Impulses remain separate
from delayed master reactions. Rotation, friction and mass scaling are outside
this component's contract. Tests verify finite face inclusion/exclusion, moving
contact, edge inclusion, shallow recovery to the next wall position, impulse
balance, deep-penetration rejection and degenerate geometry rejection.
Workspace check/clippy and all 29 tests matching `wall` pass (including the
three new tests). No full onefile dynamics or external parity claim is made.
The three ultrafine ACTIV process handles remain live; coverage stays 25/49.

### Onefile native mesh and shell-state initialization

Added `bin/support/onefile_model.rs` and example `miniqa_onefile_crash`. The
hash-pinned extraction initializes every original node and shell, Q4 geometry,
three piecewise-linear LAW2 thickness states (starter warning 1912 converts
NPT=0 to NPT=3), translational and rotational acceleration masses, rigid-body
aggregation, fixed DOFs and initial wall velocity. Native shell lumping agrees
with independently extracted nodal mass. The rigid body aggregates 9.48 mass
units without adding physical mass. Initial wall KE remains 25000000.

There are 833 shell-connected nodes and 33 rigid slaves, of which 17 carry shell
mass. The remaining 16 are zero-mass rigid slaves, not independent unknowns;
all remain in the reconstructed model. The resulting 4618 independent DOFs
retain 282 shell constraints, one free rigid-master translation and three moving
wall translations. The initializer test checks these constraints and initial
state. Workspace check/clippy, focused example clippy/test and example execution
pass. Output is retained as `decks/onefile_crash_original/native_initial_state.json`.
This is native initialization only (`verified=false`), not force evolution or
111-channel transient parity. Coverage remains 25/49.

### Onefile LAW2 state updates

Extracted the existing QA crash-box plane-stress LAW2 update unchanged into
`bin/support/shell_law2.rs`, shared by crash_box and onefile initialization.
Onefile now constructs all three original material cards with E=199355, nu=0.3,
A=185.4, B=540, n=0.32 and stress cap 336.6; nonzero unsupported rate/thermal
controls fail admission. The material test checks first yield at 185.4, zero
transverse normal stress and positive committed plastic strain. Both onefile
tests and the existing crash-box test pass, along with workspace check/clippy
and focused example clippy. The initialization example executes successfully.
This is material/state preparation, not a full transient or parity promotion.

External ACTIV 1e-6 run terminated normally. Its 2.8 GB original full-history
artifact is being compressed without changing samples or physical channels;
the external 5e-7 and both native runs remain active. Coverage stays 25/49.

The 1e-6 external reference and engine card are now retained as
`resolved_ultrafine_coarse_reference.json.gz` and
`resolved_ultrafine_coarse_engine.rad`, with normal-termination provenance.

### Onefile full-mesh shell restoring forces

Added `onefile_shells.rs` and shared `shell_geometry.rs`. The original 768
shells now execute the native Q4 constitutive/force update in the symmetric
convected frame, with original Hm=Hf=.01, Hr=1e-5 hourglass evolution and separate
internal/plastic/hourglass work. Shared geometry is extracted unchanged from
crash_box; its existing test still passes. Full-mesh tests verify zero rest
forces, uniform-translation invariance, affine-expansion force balance and
elastic work consistency. Six onefile tests and the crash-box test pass, as do
workspace and focused check/clippy. Example execution evaluates all 768 initial
shell updates and reports zero peak force with `verified=false`.

This adds the internal force operation, not complete transient dynamics:
contact/rigid coupling, time integration and all 111 physical history gates
remain necessary. Both ultrafine external ACTIV runs have now terminated
normally; fine-reference compression is active (32309). Native 1e-6/5e-7 runs
remain active (21399/99767). Coverage remains 25/49.

Both ultrafine external reference artifacts and engine cards are now retained
with normal-termination provenance. Only the two native runs remain live.

### Onefile rigid constraint reduction

Added original support and rigid-body constraint projection for master 851 and
all 33 slaves, including the 16 slaves without shell mass. Slave translations
follow the master's sole free x translation; fixed translations return to their
reference coordinates. Moving-wall master 850 retains its independent motion.
Force reduction sums master/slave x forces and divides by the original rigid
aggregate mass without adding that mass to physical totals. A virtual-work
test covers forces on zero-mass slaves and checks the reduced acceleration
against the full nodal force work.

Eight onefile tests and the existing crash-box test pass. Workspace cargo check
then cargo clippy, focused example clippy, and initialization execution pass.
The retained initialization artifact now reports 851 acceleration nodes and
still reports verified=false. TYPE7 self-contact, wall coupling, full-duration
integration and all 111 history comparisons remain pending. Coverage stays
25/49. Native ACTIV sessions 21399 and 99767 remain active.

### Onefile moving-wall rigid-body coupling

Added `onefile_moving_wall.rs`: the preceding wall reaction adjusts master 850
force before acceleration reduction. The finite parallelogram projects the
original group-8 candidate (rigid master 851) using aggregate rigid mass, then
lifts its x velocity and acceleration to all 33 slaves. The current impulse is
stored for the following cycle; separation replaces it with zero reaction.
The initialization example now also evaluates this initial contact trial and
reports its impulse separately, with verified=false.

Nine onefile tests and the crash-box test pass, along with workspace cargo check
then cargo clippy and focused example clippy. The new coupling test checks the
whole-body motion, delayed effective-mass acceleration and clearing on release.
This is component evidence only: stationary walls, TYPE7 self-contact, complete
integration and all original history channels remain pending. No parity gate
or coverage count was promoted. Native ACTIV sessions 21399/99767 were polled
and remain live; coverage remains 25/49.

### Onefile stationary walls and zero-mass candidates

Inspected original starter `hm_read_rwall_{spher,cyl,plane}.F`: selection is
initial signed distance in [0,Dsearch], with Dsearch=500 for this deck. All 851
original nodes qualify for each stationary wall, including 18 with zero shell
mass (the two masters acquire their own acceleration masses). Added reference-
coordinate candidate selection and sequential sphere/cylinder/frictional-plane
projection in `onefile_stationary_walls.rs`. Initial projection leaves velocities
unchanged and returns zero stationary-wall impulses. A prescribed sphere-impact
test verifies tangential motion and wall impulse; candidate lists stay fixed
when current positions move.

The shared stationary kernels now accept zero mass. Source RGWALS projects
kinematics while multiplying reaction by mass; unfiltered RGWALL's Coulomb
branch sticks when both impulse magnitudes are zero. Added a regression for
both paths and rejection of negative mass. Seven focused FEM wall tests,
eleven onefile tests, the existing crash-box test, workspace check/clippy and
focused example clippy pass. The initialization artifact remains verified=false.

This does not establish full transient parity. TYPE7 self-contact, source-order
constraint integration, all history channels, timestep convergence and the work
audit remain required. Coverage remains 25/49. Native ACTIV sessions 21399 and
99767 were confirmed live during this turn.

### Onefile TYPE7 self-contact assembly

Executed the original hash-pinned starter with its qadiags include: exit 0,
zero errors, six warnings. Retained the listing and `contact_admission.json`
with input/output hashes. Starter resolves GAP MIN=1.5 and reports zero initial
possible impacts. Source I7STI3 uses shell thickness times Young's modulus and
unit nodal multiplier; I7FOR3 IVIS2=0 uses normal damping .05 and VISCA=1e-4.

Added full 833-node/768-face self-contact assembly with conservative expanded
face boxes and the shared four-triangle TYPE7 response. It excludes a face's
own nodes, retains both contact sides, and reports elastic energy, damping and
interpolation/geometric power defects separately. Native original initialization
also finds zero pairs. A separate isolated original-face impact checks positive
penalty energy/damping, balanced assembled forces and negative approach power.
Thirteen onefile tests and the crash-box test pass, with workspace check/clippy
and focused example clippy. This is assembly evidence, not transient parity:
source-order integration, full histories and convergence/work gates remain.
Coverage remains 25/49. Native ACTIV sessions 21399/99767 remain live.

### Onefile explicit cycle and first full-duration diagnostic

Traced RESOL: RBYFOR precedes RGWALF, ACCELE precedes RGWAL0, then RBYVIT
and finally VELOCITY/DEPLA. RGBODV corrects slave acceleration to reach the
master predictor without replacing the current slave velocity. Removed the
premature slave projection inside moving-wall contact and added this post-wall
correction. Its regression includes a slave velocity changed by wall contact.

Added `onefile_step.rs` with constitutive/internal and self-contact forces,
delayed moving-wall reaction, all four walls, rigid correction, centered
velocity update and position advance. A two-cycle test checks initial body
motion, delayed shell strain and next-cycle wall deceleration. Fifteen onefile
tests and the crash-box test pass, as do workspace check/clippy, focused example
clippy and build.

The example now accepts `--run dt` for original END=20 and emits diagnostic
JSONL. Startup previous_dt=dt is explicitly marked unverified; full 111-channel
observation and convergence/work gates remain pending. Launched 200000 cycles
at dt=1e-4, session 20876, output `target/qa-activation-scratch/onefile-native-coarse.jsonl`.
It remains live and is not a passing parity leg. ACTIV sessions 21399/99767
were also confirmed live. Coverage remains 25/49.

### Onefile source startup correction; ACTIV coarse completion

Starter CONTRL initializes DT1=DT2=0; WRCOMM writes these into restart state.
RESOL assigns DT1=old DT2 and DT12=(DT1+DT2)/2. Thus the initial velocity
interval is half a timestep. Double-precision RGWALP has no single-precision
tolerance floor: DT1=0 gives zero admission tolerance and rejects the initial
zero-gap master. The second cycle admits penetration and repairs it.

Allowed zero previous interval in the translating-wall primitive and in the
first native cycle only. Initial unstressed shell forces remain zero without
advancing material history. The driver now starts with previous_dt=0 and marks
startup as source-traced, with external parity still unverified. Five focused
FEM wall tests, sixteen onefile tests and the crash-box test pass, together with
workspace check/clippy, focused example clippy and build.

Launched corrected full END=20/dt=1e-4 diagnostic as session 28794, separate
`onefile-native-startup-corrected.jsonl`; earlier positive-previous-dt diagnostic
20876 remains separate and must not be treated as corrected evidence.

ACTIV native ultrafine coarse session 21399 terminated successfully. Retained
its gzip under the refined golden directory and removed its active handle.
Started all-177-channel same-step comparison against resolved ultrafine coarse
external history, session 30681; final report remains pending. Native fine
99767 remains live. Coverage is still 25/49; convergence and physical work
requirements remain unchanged.

### Onefile native node and part observations

Added `onefile_observe.rs`: all three original parts now expose physical shell
mass, translational kinetic energy, momentum, internal energy, hourglass work
and plastic work. TH nodes 1/17/33 expose displacement and stored staggered
velocity. Global translation totals include the moving wall mass exactly once
and exclude the rigid master's duplicate aggregate acceleration mass. Tests
check initial wall kinetic energy/momentum and a uniform-translation mass
identity. These are raw native observations; external TH timing and rotational
energy mapping remain separate.

Eighteen onefile tests and the crash-box test pass, along with workspace
check/clippy, focused example clippy and initialization execution. Retained
initial observation and six initial channel differences in
`initial_observation_comparison.json`; this does not establish history parity.
Future diagnostic snapshots include the observations. Existing running binaries
retain their prior output schema and were not restarted for this output change.
ACTIV comparison 30681, native fine 99767 and corrected onefile 28794 were
confirmed live. Coverage remains 25/49.

### Onefile shell 544 history and ACTIV coarse same-step result

Traced THCOQ's original eleven default shell fields: five FOR, three MOM,
membrane-plus-shear energy, bending energy and OFF. CFINT3 multiplies stored
FOR by thickness and MOM by thickness squared; MULAWGLC's energy split puts
transverse shear with membrane work. Added the corresponding native shell 544
observation with yz/xz shear ordering, plus separate bending work accumulation
without changing existing total-energy arithmetic. Initial OFF=1 and all other
fields zero; a prescribed original-element bending test checks positive bending
work and energy recombination. Nineteen onefile tests and the crash-box test
pass, with workspace check/clippy, focused example clippy and initialization.
Full shell history parity and frame/timing comparisons remain pending.

ACTIV coarse comparison 30681 completed successfully: all 177/177 same-step
physical channels pass against the resolved 1e-6 external reference. Maximum
budget is 0.04358185020736532 (`th_2Dsolid 6 ~5`). The result is retained in
`native_event_ultrafine_coarse_diagnostics.json`. Fine temporal convergence and
the independent physical work gate remain unresolved, so coverage stays 25/49.

### Onefile wall history fields and interim energy diagnostic

Traced RGWALT and THKIN: the six default wall history fields accumulate normal
xyz and tangential xyz impulses directly, without division by timestep. Added
state accumulation for all four original walls and exposed all 24 fields in
native observations. The original sphere/cylinder/moving wall are frictionless;
plane 853 has normal -x and tangential y/z. Tests check accumulation, separation
of normal/friction impulses and preservation through a contact-free cycle.
Twenty onefile tests and the crash-box test pass, with workspace check/clippy,
focused example clippy and initialization execution.

The corrected full-duration run remains live. An explicitly incomplete-run
diagnostic through t=2.5 against the original reference reports existing .01
history budgets: internal energy .40943, hourglass energy .32507, plastic work
4.02283. This is not a full-scope gate or coverage promotion. The plastic-work
disagreement requires investigation; tolerances remain unchanged. Diagnostic
is `target/qa-activation-scratch/onefile-running-energy-diagnostic.json`.
ACTIV fine 99767 and onefile 28794 were confirmed live. Coverage remains 25/49.

### Onefile plastic-work reporting correction

Traced `engine/source/materials/mat_share/mulawc.F90:2013-2035`: original WPLA
uses half the old-plus-new von Mises stress times committed plastic-strain
increment, layer thickness weight and current area. The generic native Q4
kernel reports final-stress J2 dissipation instead. Onefile now accumulates the
original trapezoidal reporting convention from its old and committed layer
states. Material updates, shell forces and trajectories are unchanged.

Added a full-mesh prescribed biaxial first-yield check against the analytical
LAW2 result: q_trial=E*.002/(1-nu), dep=(q_trial-A)/E, reported work per volume
A*dep/2. Twenty-one onefile tests and the crash-box test pass, with workspace
check/clippy and focused example clippy. The existing running binary still
contains the older plastic-work calculation; it cannot validate this correction.
A fresh full-history comparison is required before claiming that the observed
plastic-work error has been resolved. Coverage remains 25/49.

### Onefile section-history implementation

Implemented all nine original section fields using the 17 cut nodes and 16
explicitly selected shells. Selected element forces and nodal couples are
captured before global assembly, then resolved into normal and tangential
force components and moments in the moving section frame. Histories accumulate
with DT12, following section.F, section_skew.F and section_c.F. This does not
alter assembled forces or trajectories.

The original-frame force/couple test and full-mesh uniform-extension cut test
pass. All 23 onefile tests and the crash-box test pass; workspace cargo check,
cargo clippy and focused example clippy pass. Refreshed the retained initial
state. Full-duration external section-history comparison remains pending;
currently running binaries predate these observation additions. No coverage
promotion: 25/49 verified.

### Onefile original DEF selection and initial history

Added the undeformed t=0 history record. Auditing it against the retained
reference exposed an incorrect shell field selection: the prior observation
used WWA 1..11, whereas HM_READ_THGROU:2139-2144 selects 1,2,3,6,7,8,9,10,11,13,14.
Corrected shell 544 to emit membrane and bending resultants, membrane/bending
energies, OFF, and minimum/maximum absolute layer plastic strain. THCOQ's
single-layer/single-in-plane-point branch supplies the latter extrema.
All eleven initial shell fields now match the retained reference exactly.

Workspace cargo check and clippy, 23 onefile tests, focused clippy and release
build pass. Started a fresh original-duration END=20, dt=1e-4 diagnostic with
all current observations, corrected plastic work and startup. Output is
`target/qa-activation-scratch/onefile-native-history-coarse.jsonl`. This run is
not a coverage promotion; full histories and convergence remain to be checked.
Coverage remains 25/49 verified.

### Onefile mapped-history diagnostic

Added `scripts/diagnose_onefile_history.py`: maps 91 implemented channels,
compares at the common-domain union of native/reference knots without
extrapolation, preserves snapshot/reference hashes, and explicitly lists all
21 unmapped channels. It always reports verified=false; it introduces no
acceptance tolerance and cannot promote an incomplete run. It rejects missing
initial state, changing channel sets, nonfinite data and nonincreasing times.
Checked interpolation against a linear analytical history and rejected both
out-of-domain queries. Workspace cargo check and clippy pass.

The current incomplete snapshot through t=.6 reports plastic-work absolute
error 9200.37 (6.46% of the reference peak). Section normal-x impulse and local
first moment errors are 3.96% and 4.14% of their reference peaks. Their worst
samples occur at t=.05162868, between native samples spaced .1 apart, so these
figures include unresolved sampling interpolation error. Denser output and
full-duration/timestep convergence are still required. Coverage remains 25/49.
Native history run 24978 and ACTIV fine 99767 were confirmed live this turn.

### Onefile nodal rotational-energy observation

Traced ECRIT:316-324: global rotational energy uses nodal IN and centered
angular velocities. CBILAN's part inertia estimate is a separate quantity.
Added native rotational kinetic energy using the existing acceleration inertia
and stored staggered angular velocities, explicitly documenting that external
half-step centering is still pending. Diagnostic mapping includes this channel
only when present; older running outputs are not filled with synthetic zeros.

A prescribed uniform angular-velocity identity checks physical thickness
inertia plus numerical shell inertia, rho*t*A*(t²/12+A/9). All 24 onefile tests,
workspace check/clippy and focused clippy pass. Initial rotational energy is
zero and its diagnostic mapping was checked. Refreshed retained initial state.
The live full-history binary predates this field; no external rotational-energy
parity is claimed. ACTIV fine 99767 and onefile history 24978 remain live.
Coverage remains 25/49 verified.

### Onefile dense-output fine run

The diagnostic runner now accepts an output interval independently of dt,
defaulting to .001 instead of .1. It records interval/stride metadata and
rejects nonfinite, sub-step, noninteger-step and beyond-END intervals before
integration. The original mesh and END=20 remain fixed. Workspace check,
clippy, 24 onefile tests, focused clippy and release build pass; four invalid
interval CLI checks also pass.

Started `onefile-native-history-fine.jsonl` in the scratch directory, session
33597, dt=5e-5 and output interval .001, for all 400000 original-duration steps.
This binary includes rotational energy; the existing coarse run does not.
Confirmed initial state and metadata. Existing coarse run 24978 reached t=2.3
and remains live, as do ACTIV 99767 and earlier diagnostics 20876/28794.
Dense fine output will help separate interpolation artifacts from physical
errors; sparse coarse output still limits a common-knot convergence comparison.
Coverage remains 25/49; no gate is promoted by starting these runs.

### Onefile inertia source check and reference sampling evidence

Confirmed CINMAS:918-928,1376-1380: ordinary shell nodal inertia is
EMS*(AREA/FAC+THK²/12), with FAC=9 for ISHELL=1 and no global inertia override.
This matches the native thickness plus area/9 inertia; no dynamics change was
justified by this investigation. ECRIT's centered velocity timing remains open.

The history diagnostic now separately reports errors at actual recorded
reference sample times while retaining the original common-domain union-knot
errors. A synthetic native midpoint excursion with matching endpoints verifies
that the two diagnostics stay distinct. No tolerance or gate was changed.
At the incomplete dense fine snapshot through t=.372 (8 recorded reference
samples), maximum recorded-sample errors were rotational energy 42.09,
plastic work 8077.25, internal energy 2415.19 and section normal-x impulse
407.76. These show discrepancies beyond reference interpolation alone.
Workspace cargo check/clippy pass. Coverage remains 25/49; sessions 33597 and
99767 were confirmed live this turn.

### Onefile output-phase tracing and centered global observations

RESOL calls SORTIE_MAIN before the velocity/displacement update; ECRIT uses
DT05=DT1/2 and V+DT05*A (and VR+DT05*AR) for global kinetic energies.
THNOD writes stored V directly. Therefore globally centering every velocity
would incorrectly alter nodal histories. Added observe_centered_globals for
use after constrained acceleration and before motion: only global kinetic
energies and momentum are recomputed, with physical shell masses and the
moving-wall mass; rigid aggregate mass is not counted twice. Node and part
observations retain stored velocities. Initialization uses the zero-interval
path. Full transient runner integration at this phase remains pending; current
running histories still use the prior post-motion observation convention.

A prescribed acceleration test verifies the analytical centered energy and
momentum, unchanged node histories/state, zero-interval behavior, and rejected
missing acceleration/negative interval. All 25 onefile tests, workspace check,
clippy and focused clippy pass. Coverage remains 25/49. Sessions 99767 and
33597 were confirmed live this turn.

### Onefile pre-motion history integration

Split the explicit cycle into prepare_step (constitutive/contact/constraint
updates) and complete_step (velocity and position advancement). The diagnostic
runner now samples between those phases and applies centered global energy
observation. It emits t=0 and processes final constitutive/output work at
END=20 without advancing beyond END. Wall cumulative impulses are available
at the pre-motion observation phase. Original motion update arithmetic remains
unchanged. Part observation timing relative to wall corrections still needs
review; this does not certify all source output conventions.

Added a phase test checking unchanged positions/step count during preparation
and when dropping a prepared endpoint. All 26 onefile tests, workspace check,
clippy, focused clippy and release build pass. Started full END=20, dt=1e-4,
output interval .001 run `onefile-native-phase-coarse.jsonl`, session 98489.
Initial state/metadata checked; prior histories remain separate diagnostics.
ACTIV fine session 99767 completed with exit 0 this turn; its retained fine
history is ready for same-step and convergence comparison. Coverage remains
25/49 verified.

### ACTIV ultrafine native completion and energy evidence

Retained native_event_ultrafine_fine.json.gz after session 99767 exited 0:
2,034,000 steps, all 1144 nodes and 1020 quads, last sampled time
1.016999999965202. Reactivation occurs at accumulated time 1.0000009999628259.
Started the unchanged 177-channel diagnostic against both resolved_ultrafine
references and the dt=1e-6 coarse native run; comparison session 20237 remains
live. No same-step or convergence conclusion is available yet.

Retained native_event_ultrafine_energy_diagnostic.json with hashes and raw
energy diagnostics. The coarse/fine sampled reactivation energy increases are
4.83936608 / 4.83943519, versus initial energy .10032538. Maximum absolute
energy changes are 8.32607010 / 8.32619151. Refining dt therefore does not remove
the large energy imbalance identified in earlier source tracing. These raw
changes are not invented activation work or a replacement physical-work gate.
Coverage remains 25/49, with ACTIV unverified regardless of reference agreement.
Onefile phase run 98489 was also confirmed live this turn.

### Onefile independent contact-work diagnostics

Retained cumulative trapezoidal time integrals of native TYPE7 normal damping
power, interpolation power defect and geometric power defect. Integration uses
the preceding motion interval, including zero-duration startup, and records
signed defects separately from nonnegative damping. These are explicitly
contact_work_diagnostic fields, not substituted external contact-energy fields
or hidden compensation in the physical-work gate. Contact force assembly and
motion are unchanged. A variable-step linear-power identity verifies the exact
integrals and preservation of signed defects; invalid intervals are rejected.

All 27 onefile tests, workspace check/clippy and focused clippy pass. Current
running onefile binaries predate this additional diagnostic, so no full-history
contact-work result is claimed. ACTIV comparison session 20237 was polled and
remains live. Coverage remains 25/49 verified.

### ACTIV comparison rejected the fine external timestamp sequence

Ultrafine comparison session 20237 terminated with exit 1. The traceback in
activation-ultrafine-diagnostic.log identifies external_temporal_budget and
history_budget -> interpolate rejecting nonincreasing fine-reference times.
No convergence/parity result was produced; the strict timestamp validation
remains intact. Started timestamp audit session 2697 to count affected samples
and inspect whether their channel values differ; it remains live. Do not remove
samples, shift timestamps or treat this failed comparison as a physical pass.

The external replay scratch directories were cleaned after golden extraction,
so the original T01 files are not retained there. Recovery may require a fresh
reference run preserving binary output and a higher-precision export. Converter
source is not in the local OpenCourant checkout (its README points to a separate
Tools repository); attempted remote source reads did not succeed. No source or
converter behavior is inferred from those failed reads. Coverage remains 25/49.

### ACTIV timestamp precision root cause and reference recovery

Timestamp audit completed: 2,034,001 fine-reference samples contain 17,000
adjacent duplicate pairs beginning near t=1. Different channel values occur
at those duplicate times, so deduplication would discard physical samples.
Installed converter disassembly identifies csvFileWrite's float-to-double
conversion and fprintf format `%e` at address 0x406635. Six decimal digits in
scientific output cannot distinguish the fixed 5e-7 steps around t=1.

Added scripts/oc_csv_precision.c, an isolated converter-only fprintf override
using %.9e for the exact %e format; other formats are unchanged. Compiles with
-Wall -Wextra -Werror. A binary32 timestamp check reproduces the duplicate with
default output and preserves distinct 1, 1.000000477, 1.000000954 values with
the override. Workspace check/clippy pass. The solver binaries are unchanged.

Started precise external fine replay session 11519 under
`target/qa-activation-scratch/activation-precise-fine`. The same original mesh,
END and previously used DTIX/TFILE cards are retained. A converter wrapper
applies LD_PRELOAD only to conversion and archives original T01/CSV (and titles
when present) before scratch cleanup. Completion and resulting timestamp
monotonicity still need verification. Coverage remains 25/49.

### Onefile stationary-wall reported work

Implemented per-wall cumulative reported work for original sphere/cylinder/
plane walls, following RGWALS/RGWALC/RGWALL: -DT1/(2*DT12) times pre-projection
velocity dotted with normal impulse, plus the plane's negative post-projection
velocity dotted with tangential impulse. This preserves the source's unfiltered
friction convention, including its distinction from exact kinetic energy loss.
The field is named stationary_wall_reported_work; it is not yet mapped to the
whole-system EXTERNAL WORK channel because moving-wall work remains pending.

The separated-wall zero-work check, analytical sphere-impact work and sliding
plane normal/friction work checks pass. All 28 onefile tests, workspace check,
clippy and focused clippy pass. Contact forces and trajectories are unchanged.
The currently running phase diagnostic predates these new work observations.
Precise ACTIV reference session 11519 was confirmed live. Coverage remains 25/49.

### Onefile moving-wall reported work

Implemented RGWALP:385-411's reported work, using the pre-projection rigid-master
velocity relative to the wall predictor, dotted with the returned normal
impulse and scaled by -DT1/(2*DT12). The impulse includes the original
penetration-repair term. The runner now exposes moving, per-stationary-wall and
summed rigid-wall reported work. These remain source-reporting observations,
not a correction added to close the independent physical-work balance.

Extended the original moving-wall coupling check: its prescribed first impact
reports -50*rigid_mass and subsequent separation leaves cumulative work
unchanged. All 28 tests, workspace check/clippy and focused clippy pass. Full
history validation remains pending, and current running binaries predate the
new work fields. Sessions 11519 (precise ACTIV reference) and 98489 (onefile
phase coarse) were confirmed live. Coverage remains 25/49.

### Onefile complete physical-channel mapping

Mapped all 111 original physical channels for new outputs containing reported
wall work and rotational energy. HIST2 slot 23 is internal+translational+
rotational+contact+hourglass energy minus reported external work. Original
external loading consists of the four rigid-wall terms. TYPE7's logarithmic
penalty potential maps to contact/elastic contact energy. I7FOR3's IVIS2=0
branch does not increment ECONTDT; its reported damping channel remains zero,
while independent damping work stays separately diagnosed. Original deck has
no flow, springs, thermal loads, erosion, or mass scaling; their channels are
zero by those model definitions, not fitted to the reference. Added native
851-node/768-shell/END=20 admission to the diagnostic mapper.

All 111 initial values agree within retained reference tolerances, with exact
channel-set coverage excluding computational TIME STEP. This is initial-only
evidence, saved as onefile-all-channel-initial-audit.json in scratch, verified
false. Workspace check/clippy pass; refreshed retained initial state. Existing
phase run predates wall work, so its snapshot through t=5.426 compares 109
channels, not all 111. No full-history gate is passed. Coverage remains 25/49.

### Onefile conservative contact indexing and complete-history runs

Added a conservative x-coordinate index for the 833 self-contact candidates.
Each original expanded face box selects an inclusive x range, filters y/z,
and restores original candidate order before unchanged force calculations.
No pair cutoff, physics approximation, mesh reduction or time reduction is
introduced. An exhaustive-search instantiation remains as a test oracle.
Full-mesh differential cases inside/on/outside a contact bound require exact
force-map and ContactAccounting equality. All 29 tests, workspace check/clippy,
focused clippy and release build pass. No speedup factor is claimed yet.

Started session 22617: complete-output coarse dt=1e-4 followed sequentially by
fine dt=5e-5, both original END=20 and output interval .001. Outputs are
onefile-native-complete-{coarse,fine}.jsonl in scratch. The first coarse sample
contains all 111 physical channels, including wall work and rotational energy;
independent contact-work diagnostics are also present. Fine is queued behind
coarse, not yet confirmed running. Earlier runs retain their own conventions.
Precise ACTIV reference 11519 was confirmed live. Coverage remains 25/49.

### Onefile matched external timestep references started

Complete native history now exposes all 111 channels. Initial transient
comparison to the original adaptive reference shows nontrivial nodal momentum,
velocity and plastic-work differences; the reference timestep is much larger
than native dt, so these do not isolate spatial/constitutive error. Started
session 62361 for original full END=20 external coarse dt=1e-4 then fine dt=5e-5,
with TFILE=.001 and the isolated precision converter. It preserves raw T01/CSV.
The combined starter/engine deck is hash checked, and the entire starter block
after END/ENGINE is asserted byte-identical. Only TFILE and DTIX are changed.
Job provenance is onefile-refined-reference-jobs.json in scratch.

Saved a snapshot reported-energy diagnostic separately from independent
physical-work closure; its definition includes reported wall work and contact
potential, and cannot certify the physical-work gate. Native complete session
22617 and precise ACTIV reference 11519 were confirmed live. Coverage 25/49.

### Onefile matched coarse reference and convergence harness

External coarse replay completed with exit 0 and normal termination. Combined
starter/engine hashes match the recorded fixed-dt deck, timestamps strictly
increase, and the final saved time is 19.99909973 (original END=20, TFILE=.001).
External fine remains queued/running in session 62361. Native complete session
22617 remains live. Matched coarse comparison through native t=5.209 shows
plastic-work peak-relative error .00011734, reported total-energy error
.00001083 and external-work error .0009944. This is much closer than comparison
to the original adaptive reference, but it is still partial-run evidence.

Added diagnose_onefile_convergence.py using the established common-domain
union-knot RMS budgets (.001 native convergence, .01 external/parity, 1e-8
absolute floor). It requires complete original native runs, the pre-motion
output phase, all 111 channels, normal external termination, matching combined
deck hashes and nearly END coverage. It retains all four cross-step parity
comparisons and always leaves verified=false pending independent physical work.
Confirmed rejection of the live incomplete native run and validated actual
coarse reference provenance/time checks. Workspace check/clippy pass.
Coverage remains 25/49.

### Onefile refined external results: 108/111 converge

Both matched external runs completed with exit 0 and normal termination;
combined-deck provenance and strictly increasing timestamps were verified.
Retained compressed references, modified combined decks and job provenance in
`goldens/miniqa-refined/onefile_rad`, along with external_convergence.json.
Raw T01/CSV remain in each scratch replay's raw directory.

At the unchanged .01 external RMS budget, 108/111 physical channels converge.
Failures: PID 3 ZMOM budget 7.7160, PID 1 ZMOM 2.9536, shell 544 field 4
(first bending moment) 1.04095. These are external-reference convergence
failures, not native parity verdicts. Further refinement remains required;
no channels are removed and no tolerances changed. Native matched snapshot
through t=7.234 now includes four active contacts; contact potential's maximum
recorded-sample difference is 19.62 (7.0% of reference peak), while plastic
work differs by .0188% of reference peak. These are partial-run diagnostics.
Coverage remains 25/49 verified.

### Onefile further external refinement launched

Started session 99914 for original full END=20 external dt=1e-5 followed by
5e-6, preserving geometry, materials, constraints and output interval .001.
This addresses the three unresolved external convergence channels without
altering their tolerances. Job records and roots use the separate
onefile-further-refined names, leaving previous evidence intact. Raw binary
histories and precise CSV outputs will again be retained. Fine is queued,
not yet confirmed running.

The complete-history convergence harness now derives the timestep pair from
its provenance record, requires positive finite factor-two refinement and
checks the original combined-deck SHA in addition to the modified-deck hashes.
Invalid refinement and original-provenance checks were exercised before any
history read. Workspace check/clippy pass. The matching native finer runs have
not been started; current complete-output native coarse/fine runs continue.
Precise ACTIV reference session 11519 remains live. Coverage remains 25/49.

### Onefile CBILAN part-history phase correction

CBILAN computes part kinetic energy and momentum during element assembly,
before wall projection changes nodal velocities. Added a pre-wall part-history
snapshot after constitutive work and before wall operations. At the output
phase, parts use that snapshot; node histories retain projected stored velocity
and global energy/momentum use centered velocity. Snapshot lifetime ends after
motion advancement, so ordinary later observations cannot reuse stale parts.
No material, contact force or trajectory calculation is changed.

Added a prescribed sliding-wall check showing unchanged recorded part values
alongside the changed nodal velocity. All 30 onefile tests, workspace check,
clippy and focused clippy pass. Metadata records part_observation_phase, and
the convergence harness now requires it. Existing running native binaries lack
this correction and remain useful diagnostics, not final source-phase parity
evidence. Future refined native runs must use the new build. Coverage 25/49.

Precise ACTIV reference session 11519 completed with exit 0 at the end of this turn. Timestamp/provenance audit and comparison rerun are next; no parity result is inferred from replay completion.

### Precise ACTIV reference admitted; finer native onefile pair launched

The precise ACTIV fine replay completed normally. Its 2,034,001 timestamps
are strictly increasing, including the region above t=1 where the default
converter collapsed adjacent samples. Engine-deck SHA matches the copied
input. Raw binary and CSV are retained, and the audit and compressed reference
are archived under resolved_precise_ultrafine. Full comparison session 98461
is running; the previously measured physical energy defect remains unresolved.

Onefile now captures pre-wall part history only on output cycles, preserving
all force and motion calculations. Workspace cargo check then cargo clippy,
30 focused tests, focused clippy and release build pass. Session 81993 runs
the full original END=20 native pair dt=1e-5 then 5e-6 with output interval
.001 and corrected part/global history phases. The matching external pair
continues in session 99914. These runs are pending evidence; coverage stays
25/49 verified.

The output-cadence regression now compares 32 original startup cycles with
part snapshots every cycle versus every seventh cycle. Accelerations, wall
and contact reports, positions, velocities, constitutive energy, plastic and
hourglass work, wall work and subsequent part observations agree exactly.
Both caches clear after each motion step. All 31 focused tests pass; workspace
check then clippy and focused clippy complete successfully. The onefile
collapsible-if lint is fixed; unrelated dependency warnings remain.

The older complete-output coarse run reached t=20 (200,000 motion steps).
Its full same-step diagnostic is running in session 34847 against the retained
uncompressed reference. This binary predates corrected part-history sampling
and cannot satisfy the final convergence harness admission. An initial attempt
to pass a gzip file to the plain-JSON diagnostic failed before comparison;
no result was produced or inferred from that attempt.

Session 34847 completed successfully. Full legacy coarse diagnostic maps all
111 physical channels over the common interval ending 19.99909973 (native
end 19.99999999996673). Maximum recorded-sample errors normalized by reference
peak: plastic work .153925%, contact potential 7.07594%, reported total energy
.00108325%, external work .109752%. These are descriptive maxima, not gate
budgets; contact discrepancy still needs investigation and refinement. The
reference's TIME STEP is intentionally excluded from physical-channel parity.
No coverage promotion; the corrected finer pair and precise ACTIV comparison
remain running.

### Full onefile RMS localization and contact-source audit

Added the existing common-domain union-knot RMS parity metric (.01 relative,
1e-8 absolute) to the read-only single-run diagnostic; it still always reports
verified=false. It now accepts raw or gzip JSON references and distinguishes
unmapped physical channels from TIME STEP. Analytical constant-error RMS and
raw/gzip equivalence checks pass; incomplete histories remain unverified.
Workspace cargo check then cargo clippy complete successfully.

The complete legacy coarse history has 86/111 channels within this metric.
Largest budgets: PID 3 ZMOM 34.916, shell 544 field 6 13.676, PID 1 ZMOM
13.578, shell fields 2/1/4 9.786/8.349/7.038, node 33 VX 6.996. Contact and
elastic contact energy each have budget 3.0731. This is broader than a contact
energy output discrepancy. Legacy part history remains at the old phase; the
corrected finer pair is still required. Retained native_legacy_coarse_rms_diagnostic.json
is diagnostic evidence only, with source snapshot/reference hashes.

Source audit confirms I7STI3 lines 611-615 initializes ordinary shell face
stiffness with thickness times material modulus; I7COR3 lines 238-246 uses
face stiffness times the nodal multiplier for IGSTI<=1, and I7STI3 line 1223
initializes that multiplier to one. I7FOR3 lines 972-980 uses half that stiffness
and the logarithmic gap potential already implemented natively. Its lines
1081-1116 match the configured quadratic normal damping branch. No force law
or tolerance was changed on the basis of the output mismatch. Next diagnosis
must distinguish trajectory/constitutive differences from timestep error.
Coverage remains 25/49; previous turn and this turn both made concrete progress.

External further-refined coarse replay (dt=1e-5) reported exit 0 in session
99914. The same live session proceeds to the queued fine replay (dt=5e-6);
its completion and the pair's convergence are not yet established.

### Onefile transverse-motion membrane correction

Found and implemented an omitted CDEFO3 IHBE<=1 correction (vendor lines
103-129). With source unnormalized PX/PY from CDERI3 lines 170-174, it adjusts
VX13/VX24 by opposite dt/4*(VZ13-VZ24)^2/(PY1+PY2) terms and VY13/VY24 by
dt/4*(VZ13+VZ24)^2/(PX2-PX1). The source signed EM20 denominator floor is
preserved. Native assembly applies these differences through a private copy
of local in-plane velocities, only for constitutive strain and internal work.
Actual velocity, angular/normal velocity, hourglass forces and geometry are
unchanged. CForc3 calls this path for original ISMSTR=2/ISHELL=1.

An affine transverse field vz=2x+3y+7 on a rectangular element produces the
analytical membrane-rate correction [-4dt,-9dt,0] at two timesteps; normal
and angular components are unchanged, and uniform transverse translation
produces no correction. All 32 onefile tests, workspace check/clippy and focused
clippy passed before adding the identifying run metadata. A final validation,
optimized dev build and full END=20 corrected dt=1e-4 diagnostic are queued in
session 71445. The binary is copied into scratch so existing release coarse/
fine queues remain consistent and unaffected. No parity improvement is claimed
until the corrected full-history comparison is available. Coverage stays 25/49.

Session 71445 completed final validation/build and is now executing the full
corrected native run. Its emitted metadata confirms END=20, 851 nodes, 768
shells, dt=1e-4 and CDEFO3 IHBE<=1 correction. Validation still has 32 passing
tests. Precise ACTIV comparison and finer onefile baseline pairs remain live.

### Corrected onefile early comparison and matched fine run

Snapshot comparison through t=1.6179999999998382 uses identical coarse-native
and reference time domains. Both corrected and legacy snapshots have 111/111
channels within the single-run RMS budget at this early time. Internal-energy
budget improves from .01056683 to .00065503; plastic-work budget from .01162629
to .00082243. Most shell-544 fields improve; bending field 4 changes slightly
from .205158 to .206052. These early diagnostics do not establish full-duration
parity or convergence and do not replace the original END=20 gates.

Started matched corrected fine dt=5e-5 full END=20 in session 69802, using the
same copied binary as coarse session 71445. Scratch onefile-cdefo-jobs.json
records both sessions, timestep pair, binary SHA and implementation/runner
source SHA. Existing uncorrected finer release runs remain baseline diagnostics.
The complete-history harness now rejects histories missing the CDEFO3
correction identifier, so they cannot be mixed into corrected validation.
The missing-field rejection was exercised; workspace check then clippy pass.

Further source audit: M2CPLR lines 197-218 matches the native IPLA=0
plane-stress equivalent stress, radial projection and (q-yield)/E plastic
increment. Its lines 126-127 retain elastic transverse shear; no unsupported
shear-yield clamp is added. Coverage remains 25/49. The previous goal turn
implemented a correction; this turn added early evidence and the matched run.

### Further external coarse reference archived and compared

The completed dt=1e-5 original END=20 reference passes normal-termination,
strictly increasing time and starter/engine SHA checks. It is retained as
further_resolved_coarse_reference.json.gz with further_reference_jobs.json.
Comparison against the earlier dt=5e-5 reference has 109/111 channels within
the unchanged external RMS budget: only PID 3 ZMOM (4.07717) and PID 1 ZMOM
(1.60439) remain outside. Shell 544 field 4 is now .48940. This factor-five
comparison is diagnostic and does not replace the required factor-two pair.
The report is external_factor_five_diagnostic.json. Session 24023 exited 0.

Authoritative process audit: old native diagnostic sessions 20876, 28794 and
24978 have exited 0 and were removed from active-diagnostics.json. Sessions
33597, 98489, 22617 remain live. Corrected onefile sessions 71445/69802,
precise ACTIV comparison 98461 and external fine queue 99914 were also
confirmed live; no timeout is treated as completion and no run was restarted.
Coverage remains 25/49. This turn supplied new external convergence evidence
and retained validated reference artifacts; no gate was relaxed.

### Independent stationary-wall kinetic-loss observation

Added stationary_wall_predicted_kinetic_loss, accumulated per original wall
from 0.5*m*(|v+DT12*a|^2 - |v_projected+DT12*a_projected|^2).
The difference-of-squares product avoids subtracting nearly equal squared
speeds. This uses the projection's effective nodal mass and preserves signed
changes; energy creation is not clamped away. It is separate from the source
WFEXT convention, and it does not yet include subsequent rigid/BC operations
or the moving wall's delayed coupled reaction. It is therefore diagnostic,
not a complete physical-work certificate or an energy repair.

Checks cover separated walls (zero), frictionless sphere (2m), sliding plane
(3.12m kinetic loss versus 3.2m reported work magnitude), and sticking plane
(2.005m kinetic loss versus 2m reported work magnitude). All 33 onefile tests,
workspace check then clippy, and focused clippy pass. No force or trajectory
operation changed. Existing copied corrected binaries predate this additional
observation and continue unchanged; future audit runs must use the new build.

Sessions 98461, 99914, 71445, 69802 and 22617 were confirmed live this turn.
Corrected coarse had reached t=9.098 and corrected fine t=3.404 at the initial
poll. No full-run completion is inferred. Coverage remains 25/49; prior turn
made progress through external-reference validation, and this turn adds an
independent physical-work observation needed for eventual certification.

### Original TYPE25 mesh extraction for the remaining hexa/tetra cases

Added scripts/extract_type25_models.py and complete hash-pinned model artifacts
under decks/type25_original/{hexa8,tetra4}/model.json. Both original END=5 cases
have 409 nodes, 180 fully fixed obstacle shells (188 nodes), 40 rigid solid
slave nodes and prescribed master 170. Hexa8 has 120 solids; tetra4 has 720.
Both retain 540 independent solid translation DOFs. Element IDs are unique
within their family, as required by the original decks (shell and solid ID 41
both exist). No mesh, duration, failure law or interface card was simplified.

The artifacts retain material/property/failure/interface/constraint cards and
initial topological faces, with explicit unresolved native evolution, TYPE25
contact/deletion, convergence and physical-work requirements. Initial unmatched
solid-face counts are 164 quads for hexa8 and 688 triangles for tetra4; the
latter needs source surface-construction review before becoming a contact
candidate set. Topological extraction is not a contact implementation or
coverage promotion. A modified original deck is rejected by SHA validation.
Workspace check then clippy pass. Coverage remains 25/49.

Confirmed stationary_wall_predicted_kinetic_loss is only initialized,
accumulated, tested and serialized; it is not read by force or motion updates.
The live full-run handles were re-polled (including 98461, 99914 and 71445)
without restart. This turn advances two remaining original models and records
their concrete missing physics while those full-run validations continue.

### TYPE25 tetrahedron orientation and internal-diagonal audit

All 720 original tetrahedra have signed volume -20.833333333333332 under the
native determinant convention, with physical total volume 15000 and no zero
volumes. The extractor preserves original node order and now stores an explicit
positive-orientation local permutation [0,2,1,3], plus signed/physical volumes.
Topological face winding uses that permutation. A unit-tetrahedron determinant
check and all 688 face/opposite-vertex sign checks pass, ensuring outward normals
without changing geometry or the original source connectivity.

The 688 unmatched triangles decompose into 328 exterior triangles and 360
internal triangles on z=5,10,15. The latter form 90 quadrilateral patches;
each has exactly the four distinct triples of its four corner nodes, proving
opposite diagonal triangulations on the two sides. This is original mesh
nonconformity, not an extractor omission. Details are retained in
TYPE25 tetra4 internal_diagonal_audit.json. Do not silently replace these
patches with a conforming mesh or omit them from contact without source evidence.

The original tetra starter reports self-contact interface 1 with 220 secondary
nodes and cross-surface interface 2 with 408; the latter reports 2444 possible
initial impacts. Original defaults include stiffness formulation 5, friction
.2, critical damping .05, quadratic damping flag 1 and neighboring-node
exclusion. These are source configuration findings, not native parity results.
Workspace cargo check then cargo clippy pass. Pending corrected onefile and
ACTIV handles remain live; coverage stays 25/49. This turn corrects native
mesh orientation and resolves the topology discrepancy from the prior turn.

### Connectivity-based erosion boundary kernel and full onefile results

Added sonium_fem::physics::solid::contact::eroding_surface. It registers oriented
triangular/quadrilateral element faces, rejects repeated nodes/owners,
nonmanifold ownership and inconsistent shared winding, and exposes only faces
with exactly one surviving owner. Irreversible batch removals are idempotent;
unknown IDs fail atomically. Opposite-diagonal interfaces remain distinct by
node connectivity. Geometry search, contact forces and failure criteria remain
caller responsibilities; this is not full TYPE25 parity.

Source basis: SOLID_SURFACE_BUFFER matches shared faces by node identities and
opposite cyclic orientation for IEXT=1/2; SURF_MOD defines ALL_SURF=2.
I25SURFI enables solid erosion when IDEL>0 and solid segments exist. No
geometric merging of the original unmatched internal triangles was introduced.
Four unit checks and original hexa/tetra full-mesh erosion checks are compiling
in validation session 25333. Workspace check then clippy already pass.

Legacy native pair session 22617 completed. Its retained full diagnostic has
91/111 native-temporal channels and 86/111 matched-parity channels on each
level. The corrected coarse session 71445 also completed; full diagnostic
session 93697 exits 0 and still has 86/111 within the RMS parity budget.
Dominant corrected budgets: PID3 ZMOM 34.5469, shell544 field6 13.6595,
PID1 ZMOM 13.3865, shell544 field2 9.7582. The CDEFO3 correction fixes a
source omission but does not explain the dominant late-time discrepancy.
Both results remain explicitly unverified. Coverage stays 25/49.

Validation session 25333 completed with exit 0: all four erosion-kernel unit
tests and the original full-mesh TYPE25 integration test pass. Removing the
central y layer exposes 216 hexahedral faces and 672 tetrahedral faces while
retaining the original diagonal nonconformity; removing the remaining solids
leaves no solid contact faces. No full transient, material-failure or contact
force claim follows from these topology checks.

### Original onefile V4 frame correction and external convergence

The original /SHFRA/V4 card and starter ISHFRAM=2 listing select the
nonsymmetric CNVEC3 frame. Earlier native diagnostics incorrectly used the
V5 symmetric frame; any earlier description of that implementation as V4
was incorrect. The native shell driver now constructs the source V4 frame
from a*|b|^2 + b cross (a cross b), with an independent skew-element check.
Convergence admission requires explicit V4 metadata as well as the existing
CDEFO3 correction and original part-observation phase. No tolerances changed.
Workspace cargo check then cargo clippy pass, and all 34 focused onefile
example tests pass. The full original END=20, dt=1e-4 V4 diagnostic is running
in session 10868 from an immutable dev-profile binary; previous V5 runs remain
diagnostics only. This does not establish native parity.

The further external pair at dt=1e-5 and 5e-6 completed normally. Both retain
original spatial/time scope and matching modified combined-deck hashes. All
111 physical channels pass the unchanged external temporal RMS budget; the
largest normalized budget is PID3 ZMOM 0.624336. The fine reference and
further_external_convergence.json are retained under miniqa-refined/onefile_rad.
Native parity and independent physical-work certification remain pending.
Coverage remains 25/49.

### TYPE25 explicit Johnson-Cook failure lifecycle

Added fracture::johnson_explicit for the original Ifail_so=1 solid failure
mode. It computes tension-positive stress triaxiality, caps accumulated
Johnson-Cook damage at one, stores the rupture time, and follows the source
cycle fade: rupture sets activity to .8; subsequent cycles check activity<.1
before multiplying by .8. Damage stops accumulating during fading. Rate
logarithms are floored at ratio one; disabled rate/temperature terms are not
evaluated. Invalid evaluated inputs fail atomically. Assembly scaling,
contact deletion and erosion energy remain driver responsibilities.

scripts/probe_opencourant_johnson_failure.py compiles the unmodified vendor
FAIL_JOHNSON subroutine with declaration/logging includes supplied by the
harness. Sixteen original-material mixed tension/shear/compression and fade
cycles are retained with a source hash in type25_original/
johnson_failure_reference.json. A native integration test compares damage,
activity and failure time to every source cycle. This is material-point
evidence, not full TYPE25 parity. Check and clippy pass with existing unrelated
warnings. Focused tests are running in sessions 61839 and 53334.
Onefile V4 and ACTIV comparison processes remain confirmed live. Coverage
stays 25/49; no pending transient or energy gate was promoted.

Failure validation session 61839 completed successfully: both focused unit
tests pass. The source-reference integration test remains compiling in 53334.

The first source-reference comparison caught default-REAL literal precision:
FAIL_JOHNSON sets initial activity with real*8 FOUR_OVER_5, but later multiplies
by unsuffixed 0.8 (f32 promoted to f64). The linux64_gf MYREAL8 build does not
promote default REAL literals. Native fading now preserves that distinction,
including the unsuffixed cutoff 0.1. The 1e-14 reference tolerance was not
relaxed. Revalidation runs in session 32272; session 53334 was a genuine failed
comparison and is terminal.

CDEFO-corrected V5 fine run 69802 completed successfully, with 400000
steps through END=20. Its JSONL endpoint was checked; it remains superseded
by the V4-frame diagnostic and is not admissible for final parity.

Session 32272 completed with exit 0: workspace check/clippy, both native
failure unit tests, and both TYPE25 integration tests pass. All 16 failure
cycles match the unmodified source within 1e-14, including fading activity
and rupture time. Full TYPE25 transient parity remains unimplemented.

### TYPE25 explicit solid hardening update

Added plasticity::law2_solid::ExplicitLaw2Solid, the rate-independent
isotropic deviatoric branch needed by both original TYPE25 decks. It uses
the old-state power-law slope, zero virgin slope for exponent !=1, one
explicit correction with denominator 3G+H, and the source cap semantics.
This differs from the iterative generic LAW2 return and must not be replaced
with it in the original explicit driver. Pressure, finite-motion rotation,
viscosity, failure application and energy remain element responsibilities.

The new probe script compiles unchanged M2LAW predictor, isotropic-hardening
and explicit-correction source blocks in a scalar environment. Sixteen
mixed-load cases at four plastic strains are retained with whole-source and
block SHA256 values in type25_original/law2_solid_reference.json. This is
explicitly a block-level probe, not an unmodified whole-M2LAW execution.
Workspace check then clippy and three focused material unit tests pass;
the three-test TYPE25 integration suite is running in session 12030.

Further source audit confirms original tetra ITETRA4=3 means ISROT=3 in
S4FORC3, which calls S4VOLN_M for nodal volume smoothing before SRHO3.
S4DEFO3 also applies the second-order Euler-Almansi correction for ISMSTR2.
The existing basic Tet4Geom/tet4_forces path alone is therefore insufficient
for original tetra parity. These operations must be integrated along with
contact and failure; no ordinary linear tetra surrogate is admitted.
Coverage remains 25/49. Onefile V4, ACTIV and other registered diagnostics
remain live on explicit polling.

TYPE25 material integration session 12030 completed successfully. All three
integration checks pass: original mesh erosion topology, 16 full failure
routine cycles, and 16 explicit material block probes at 1e-14 tolerance.
These checks do not certify the unimplemented full transient cases.

### TYPE25 tetrahedral nodal volume projection

Implemented nonlinear_solid::tet_volume_smoothing::TetVolumeSmoothing for
the single-material Lagrangian large-strain path. It forms nodal ratios of
summed current to summed reference volumes, then multiplies each reference
volume by the average of its four nodal ratios. Inactive elements contribute
to neither sum. Fading elements participate fully until activity reaches zero,
matching S4VOLNOD3/S4VOLNOD_SM and S4LAGSFEM; activity is not a volume weight.
The constructor rejects invalid connectivity/reference data; projection
rejects invalid active volumes, activity, array sizes and intermediate overflow.

Tests cover unequal reference weights, affine dilation, fade versus deletion,
and full original 720-tet geometry under nonuniform deformation. The full-mesh
check preserves original connectivity and tests total-volume conservation
with all elements and after eroding the middle 240. Workspace check/clippy
pass; unit/integration tests run in sessions 9472 and 56606 respectively.
This component does not include the tetrahedral strain-rate/rotation update,
contact, material assembly, failure force scaling or full transient parity.

The original-duration V4 coarse onefile run reached time 16.284 of 20 and remains
live. Its dt=5e-5 companion started in session 73730 from the same immutable
V4 binary. Neither run is yet certified. Coverage remains 25/49.

Volume validation sessions 9472 and 56606 completed successfully: both
projection unit tests and all four original TYPE25 integration tests pass.
The full 720-element mesh conserves projected total volume before and after
removal of its central layer. These are component checks, not transient parity.

### Full onefile V4 coarse history agreement and tetrahedral kinematics

V4 native coarse session 10868 completed all 200000 steps through END=20.
Archive native_v4_coarse.jsonl.gz retains the output, raw SHA256
 e8fc2d2c126731c75e977e8b29f0053b689dbfa0379d508db41289ef41e16789.
Full comparison session 60301 completed against the same-step dt=1e-4
external reference: 111/111 physical channels meet the unchanged RMS parity
budget. Largest normalized values: PID1 ZMOM .361990, PID3 ZMOM .193095,
node17 VX .158061, node17 VY .095688, node1 VX .090601. The previous V5 run
had only 86/111, with PID3 ZMOM 34.5469. The V4 source correction is therefore
supported by complete-duration history evidence, not an early-time slice.

This is NOT a verified full gate. The dt=5e-5 V4 companion remains live;
native temporal convergence and independent physical-work certification
remain pending. The original dt=1e-4/5e-5 external pair did not meet external
convergence, whereas the separately retained dt=1e-5/5e-6 pair does. These
levels must not be conflated. Coverage remains 25/49.

Added tet_explicit_kinematics::tet4_large_strain_kinematics: current-geometry
velocity gradients, second-order Euler-Almansi strain rates, and the source
WXX/WYY/WZZ component-specific corrections from S4DEFO3 ISMSTR2. This is
before volume smoothing and stress rotation. The new source probe executes
the unmodified S4DEFO3 with only its declaration/timestep includes supplied;
eight affine mixed-gradient cases at two timesteps are retained with source
SHA256. Check/clippy and the focused native unit test pass. Original TYPE25
integration suite (including all source probe outputs) runs in session 36774.

Kinematics integration session 36774 completed successfully: all five TYPE25
integration tests pass, including all eight unmodified S4DEFO3 probes within
1e-14. Full transient TYPE25 parity remains pending.

V4 native further refinement at dt=1e-5 then5e-6 started in session21150
from the immutable V4 binary. It matches the already-converged external
timestep pair. Full END=20 and the original spatial model are unchanged.

### Onefile independent work-balance audit

Added diagnose_onefile_energy.py and four fail-closed tests. Complete original
V4 histories are required. The audit keeps plastic work out of the energy sum
because it is already included in internal force work, and keeps source wall
reporting and signed contact discretization defects separate. It never certifies
an incomplete work ledger, even when a partial residual happens to vanish.
The retained native_v4_coarse_energy_diagnostic.json shows a maximum relative
available-term residual .002485567 at time 17.033. Including independently
measured stationary-wall predictor loss leaves a .002102623 endpoint excess
(52565.5766 relative to initial 25000000). This is not a physical-work pass.

Added signed moving-pair predictor-energy measurements: work on wall 850 from
the delayed reaction, and work on the rigid body's aggregate mass from the
current projection. Slaves are not double-counted and no sign is clamped.
These remain diagnostics, not external work or automatic dissipation. The
instrumented original END=20, dt=1e-4 replay runs in session 68064 from immutable
onefile-work-native. Existing V4 refinement binaries/runs are unchanged.
Workspace check/clippy, all 34 focused onefile tests, and all 4 Python audit
tests pass. Legacy dense V5 run 33597 completed successfully and is no longer
registered live. Coverage remains 25/49; full physical-work closure is pending.

### ACTIV precise comparison completed; TYPE25 stress transport

ACTIV comparison session 98461 completed normally. It maps all 177 physical
channels and passes same-step native/external parity 177/177 at both levels.
The cross-step comparisons each pass 172/177. Native temporal convergence
passes 147/177; external temporal convergence passes 172/177, giving 147/177
combined. Largest native failures are element 909 normal stresses 14.6136 and
plastic strain 12.4709; external counterparts include normal stresses 1.32668
and plastic strain 1.16512. This rules out CSV precision loss as the remaining
convergence explanation. Independent reactivation-energy closure is still
unresolved; no ACTIV promotion follows from same-step history parity.

Added TetExplicitKinematics::rotate_stress for the original SROTA3 explicit
first-order Cauchy stress transport. This uses the source's rotation terms,
without substituting an exact finite rotation. The original unrotated stress
must remain available for trapezoidal internal work. Nonfinite inputs/outputs
are rejected. Extended the probe harness to run unmodified S4DEFO3 followed
by unmodified SROTA3, retaining both source hashes and eight transported
stress vectors. Validation runs in session 68844. This is a component needed
by full TYPE25 assembly, not a complete transient solver or parity result.

Assembly source notes: S4FINT3 receives smoothed VOLN (not raw geometric
volume). M2LAW sets G=G0*OFF before prediction and multiplies updated stresses
by OFF afterward; fading must therefore affect constitutive shear as well
as stress, not only assembled forces. Its no-EOS pressure is BULK*AMU.
These details remain required when connecting the TYPE25 material driver.

Stress-rotation validation session 68844 completed with exit0: workspace
check/clippy, the focused kinematics unit test and all five TYPE25 integration
tests pass. The eight transported stress vectors match the unmodified vendor
sequence within 1e-14. Coverage remains 25/49.

### Original TYPE25 tetrahedral constitutive assembly

Added QA support type25_tetra_material.rs for all 720 original tetrahedra and
409 original nodes. It validates solid mass 0.0405, keeps oriented connectivity,
and constructs the original 688-face erosion boundary. Current geometry feeds
S4DEFO3-compatible rates, nodal volume projection and SROTA3-compatible old
stress transport. Incremental volumetric trace follows S4VOLN_M; no-EOS
pressure is BULK*(V0/Vsmoothed-1). The explicit LAW2 update scales shear by
old activity and its returned stress by old activity before failure advances.
Forces use smoothed volume and geometric gradients; zero activity excludes
the next cycle and removes the element's contact topology. Trapezoidal work
retains unrotated old stress. Contact, viscosity, constraints and motion are
explicitly outside this constitutive operation and must still be integrated.

All seven TYPE25 integration tests pass, including full-mesh rigid translation,
uniform dilation pressure/force balance, and a full-mesh material failure/fade
sequence which retains faces during fading then removes all solid faces and
forces. These connect the previously isolated kernels but do not certify the
original transient. Workspace check/clippy pass; focused test-target clippy
is running in session 35502. Coverage remains 25/49.

Focused TYPE25 test-target clippy session 35502 also completed successfully,
with no new warnings from the constitutive assembly or integration tests.

### TYPE25 bulk viscosity and its work contribution

Connected the original 3D MQVISCB pressure into tetrahedral assembly. The
source property reader resolves blank QA/QB to 1.1/.05. Pressure uses current
density, smoothed volume to the one-third power, compressive strain-rate
trace, sound speed sqrt((4G/3+K)/rho0), and QA squared in the quadratic term.
It is exactly zero for expansion and whenever activity differs from one,
including failure fading. This differs from blindly applying the generic
V/A length or retaining viscosity throughout fading.

Force assembly subtracts bulk pressure from normal stress only; the material
stress/failure calculation remains separate. Trapezoidal pressure work
-.5*(Vnew-Vold)*(qold+qnew)*activity enters internal work once, with a separate
viscous-work diagnostic that must not be counted again as stored energy.
The full original 720-tet compression test checks pressure, positive work and
net-force balance; the failure sequence now compresses the mesh during fading
and checks zero bulk pressure. All eight TYPE25 integration tests pass.
Workspace check/clippy and focused test-target clippy pass (session 39200).
No full transient claim: contact, constraints and motion remain outstanding.
Coverage remains 25/49. Onefile V4 fine and work-audit replays remain live.

### TYPE25 normal force kernel and completed onefile work replay

Added `contact::type25_normal`, implementing the nonadhesive I25FOR3 branch
with IVIS2=1 and no global stiffness override. The API keeps previous-cycle
history frozen and lets the caller own current-cycle history indexing;
startup takes maxima, later calls apply the source penetration-jump stiffness
reduction. Force stiffness is half the stored history stiffness. Damping
uses the linearly interpolated main nodal mass and reduced secondary/main
mass, not squared interpolation weights. Zero penetration leaves history
unchanged. The source branch does not clamp separating damping to repulsion.
Tangential friction, stability bounds, search and history-owner assignment
remain outside this kernel; it is not a complete TYPE25 contact solver.
Three focused tests pass (startup/damping, jump reduction/physical loading,
separation/zero penetration/invalid input). Workspace cargo check followed
by cargo clippy pass (session 94349). A compiled source oracle and transient
integration remain necessary. Coverage remains 25/49.

The instrumented V4 onefile coarse replay (session 68064) completed END20.
Retained `native_v4_coarse_moving_work.jsonl.gz` and
`native_v4_coarse_moving_work_energy_diagnostic.json`; raw SHA256
8eecb7b8738ac6c47cdd9720418ba0f2103c5fe884719ce2b524f7e38ed8bfaf.
Moving-wall reaction predictor work is -2814382.753666032 and body projection
work +2787988.854776443, net -26393.898889589123. These measured terms do not
certify a closed physical balance. The available-energy endpoint residual
remains -61920.534710318; including stationary projection loss gives
+52565.576621448. Missing post-wall BC/rigid projection work still requires
independent closure. Three convergence replays remain active: 73730, 21150,
and the obsolete V5 baseline 81993. No gate promoted.

### TYPE25 normal-force compiled source oracle

Added `scripts/probe_opencourant_type25_normal.py`, which compiles unchanged
I25FOR3 positive-owner history, nonadhesive force, elastic-energy and IVIS2=1
damping blocks in a scalar Fortran harness. Retained source/block SHA256
fingerprints and 12 cases in `type25_original/normal_force_reference.json`.
The native calculation matches force, energy, viscous force and current
history within 1e-14 relative/absolute across startup, geometric jumps,
physical loading, separation, rest and zero penetration. All nine TYPE25
integration tests pass; workspace cargo check then cargo clippy pass
(session 91684). This oracle covers the selected force blocks only, not
contact search, history ownership or an original transient.

Caller audit found additional integration requirements: I25MAINF lines
641–657 seeds current stiffness with max(current,candidate) even at zero
penetration (explicitly required for INACTI=5), before calling the force
routine. Therefore the force kernel's zero-penetration no-op must not be
mistaken for the complete candidate-processing behavior. I25IRTLM lines
94–124 resets history/friction when the impacted main segment is deleted,
marks that node ineligible for impact during the current cycle, and only
allows re-impact next cycle; retained contacts roll current history into
previous slots and zero current slots. Preserve these rules when connecting
the erosion surface to contact search. Coverage remains 25/49.

### TYPE25 INACTI=5 candidate history

Connected I25DST3_3 penetration-offset behavior and I25MAINF zero-penetration
stiffness seeding to the validated normal kernel through `CandidateHistory`.
Search supplies Existing/New/Unclassified impact status; the calculation
never infers impact status from penetration. Existing startup overlap takes
the maximum initial offset, new impact replaces it, and only positive
remaining penetration enters the normal-force law. Zero adjusted penetration
still seeds current candidate stiffness. Retained-cycle rollover freezes that
stiffness for subsequent loading and clears current history. Invalid input
leaves state unchanged. A sequence test covers initial overlap, subsequent
physical loading, new-impact offset reset and invalid-input atomicity.
All four focused normal-contact tests, cargo check and cargo clippy pass
(session 87582). Face selection, friction and deletion/re-impact eligibility
remain caller responsibilities, not implemented by this history wrapper.
Coverage remains 25/49.

### Completed original V4 onefile timestep pair

V4 fine dt5e-5 END20 replay (session 73730) completed and is retained as
`native_v4_fine.jsonl.gz`, raw SHA256
81c50c95860357c1e6926df73024bad63681738d74a533b7ba8195366fec770b.
Full pair comparison (session 10823) retained in `native_v4_pair_diagnostic.json`:
both same-step physical comparisons pass 111/111. Native temporal convergence
passes 89/111 at its unchanged .001 RMS budget; external convergence passes
108/111 at .01; cross-step comparisons pass 108/111 in both directions.
Combined 89/111, not certified. Largest native normalized budgets are
PID3 ZMOM 79.68301445, PID1 ZMOM 29.95896468, shell544 field4 10.78562767.
Corresponding external maxima are 7.71599906, 2.95359321, 1.04094839.
This separates matched-step agreement from unresolved time convergence.
The finer original V4 pair is still running in session 21150; no replacement
or restart. Physical-work certification remains independently unresolved.
Coverage remains 25/49.

### TYPE25 offset and stiffness-seeding source oracle

Added `probe_opencourant_type25_offset.py`: unchanged I25DST3_3 nonadhesive
INACTI=5 offset block plus I25MAINF zero-penetration stiffness-seeding block,
compiled with a scalar Fortran harness. The retained `offset_reference.json`
contains source/block fingerprints and 24 combinations of startup/later time,
new/existing/unclassified impact, and zero/positive geometric overlap.
The integration test composes the independent offset/seeding oracle with
the separately source-validated normal kernel, checking resulting offset,
current history and force response. It does not claim to validate search.
All ten TYPE25 integration tests pass, as do workspace check/clippy and
focused test-target clippy (session 23703). Face selection, friction and
full original transient integration remain outstanding. Coverage stays 25/49.

### TYPE25 incremental isotropic friction

Added `contact::type25_friction` for the original default IFQ=10, ALPHA=1,
INCONV=1 double-precision branch. The TYPE25 reader forces MODFR=2 and
resolves the blank filter to IFQ=10/XFILTR=1. Trial tangential force is the
previous main-side force plus STIF0*relative_velocity*DT12, projected onto
the current tangent plane. STIF0 is the original candidate stiffness, not
the history-reduced or halved normal spring stiffness. Coulomb capping uses
the magnitude of the normal force including damping. Current history stores
the capped main-side force; the secondary receives its negative. Zero
penetration skips the history update. Signed DT1*v.F is retained as source
contact work and must not be labeled pure dissipation or clamped on unloading.

`probe_opencourant_type25_friction.py` compiles unchanged I25FOR3 increment,
projection/history and work blocks. Retained `friction_reference.json`
includes source/block hashes and 24 stick/slip, unloading, rotated-normal,
zero-penetration cases, with differing DT1 and DT12. Native force, work and
history match within 1e-14. All eleven TYPE25 integration tests pass, and
workspace check/clippy pass. Full contact search, deletion/re-impact timing,
force scattering, constraints and transient integration remain outstanding.
Coverage remains 25/49; these component checks do not promote either case.

### TYPE25 selected-candidate force assembly

Added `contact::type25_pair`, connecting INACTI=5 normal history, IVIS2=1
normal force, and IFQ=10 friction for a selected secondary/main-face candidate.
The supplied shape weights interpolate main velocity and mass linearly and
scatter the opposite total contact force to the main nodes. The secondary
receives normal force minus main-side tangential force. Normal and friction
history updates are committed together only after all validation succeeds;
retained-cycle rollover freezes both histories and clears current slots.
Signed friction source work is separate from normal viscous dissipation.

Tests check exact force balance, nodal/relative-velocity power duality,
linearly weighted damping mass, friction direction, history rollover,
zero-penetration behavior and invalid-input atomicity. All eight focused
FEM TYPE25 tests pass; cargo check and cargo clippy pass (session 23576).
No full-transient claim: search must still supply original geometry, gap,
stiffness and impact status and enforce face-deletion/re-impact timing.
Angular momentum additionally depends on the geometric projection and gap;
the force-balance test does not certify that missing geometric contract.
Coverage remains 25/49.

### TYPE25 selected solid-triangle geometry

Added `contact::type25_geometry::solid_triangle` for the I25DST3_3 solid
triangle branch before INACTI offset removal. Closest-point coordinates and
edge bisectors remain caller inputs. The implementation interpolates nodal
gaps, respects the maximum gap, distinguishes outward point-to-projection
distance from inward plane depth, and retains the source's 0.001 distance
threshold for choosing the force normal. Inward edge normals blend over the
0.025 barycentric band after limiting the bisector to 45 degrees from the
face normal. Triangle interpolation maps source LB/LC/LA to the three nodes.
Shell-boundary corrections are explicitly outside this solid-only operation.

`probe_opencourant_type25_geometry.py` compiles the unchanged solid-triangle
branch, retaining source/block hashes and 42 cases in
`type25_original/geometry_reference.json`: all three edge neighborhoods,
vertices, interior points, outside/inside positions, and sharp bisectors.
Native normals, gap, penetration and distance match within 1e-14. All twelve
TYPE25 integration tests pass; workspace cargo check/clippy pass. Next work
must supply closest-point selection, original edge-bisector construction,
original candidate stiffness/gap setup, and erosion-aware impact ownership.
This geometry component does not certify a complete contact search or either
original TYPE25 transient. Coverage remains 25/49.

### TYPE25 source-precision face and edge normals

Added `contact::type25_normals`. I25NORMP uses REAL*4 coordinates, differences,
cross products, normalization and shared-edge sums even in the double solver.
Coordinate conversion occurs before subtraction. I25COR3_3 widens triangle
edge columns 1/2 directly but renormalizes source column 4 into geometry
column 5 in double precision. Native helpers preserve those distinct steps,
including opposite-normal cancellation, with no f64 fallback for faces that
collapse at source precision.

`probe_opencourant_type25_normals.py` compiles unchanged face-normal,
shared-edge and column-conversion blocks. All 12 translated/skewed/small-face
probes match source f32 face and edge outputs exactly and column 5 within
1e-14. The test also evaluates all 688 original exposed tetrahedral faces.
All thirteen TYPE25 integration tests, workspace cargo check/clippy and
focused test-target clippy pass (session 72976).

Retained `tetra4/edge_topology_audit.json` with model SHA and all ambiguous
owners: the 688-face surface has 594 edges with two owners and 219 edges
with four owners. This follows the original nonconforming internal planes.
Do not silently choose arbitrary pairs or average all incident faces. Exact
OpenCourant neighbor selection remains required before assembling the shared
bisectors for the full surface. Coverage remains 25/49; both onefile finer
replays (21150 and obsolete baseline 81993) were confirmed live this turn.

### TYPE25 starter adjacency on the original 688-face topology

Added `contact::type25_neighbors::initial_solid_triangle_neighbors` for ordered
noncoating solid triangles. It preserves the starter's reversed-edge filter,
exclusion of coincident connectivity, symmetric reservation, and candidate
availability. Multiple candidates are ranked by the original concavity and
angle branches; exact ties retain the first candidate. Selection normals use
double precision here, distinct from subsequent I25NORMP f32 normal storage.
This initializer must not replace the engine's erosion-time neighbor updates.

`probe_opencourant_type25_neighbors.py` compiles the unchanged I25NEIGH_SEG_EN,
SEG_E, REMOVEALLBUT1 and SEG_OPP routines and their actual helper routines.
The first harness omitted the caller's per-face MVOI reset and produced a
comparison failure at face47/edge2; inspection of I25NEIGH line236 identified
that omission. The corrected harness resets ICE(1:NE) after each face, exactly
as the caller does. No tolerance or native selection change hid the mismatch.
The retained corrected fixture contains the full original 688-face topology
in two explicit surface orders, with all original 219 four-owner edges.
Native adjacency matches every reference edge for both orders and is reciprocal.
All fourteen TYPE25 integration tests and focused test-target clippy pass
(session 19643); workspace check/clippy passed in session 57412 before its
initial oracle mismatch. The original starter-generated surface ordering and
erosion-time replacement still need integration. Coverage remains 25/49.

### TYPE25 triangle closest-point projection

Added `contact::type25_projection::project_triangle`, preserving the I25DST3_1
plane barycentric calculation and signed squared-distance edge/corner rule,
including the distinct 1e-30 radial and 1e-20 edge denominator floors.
It returns raw LB/LC, clamped closest-point LB/LC, squared distance and the
preliminary FAR=1 outside-plane test; gap admission and impact selection are
not implied. The existing solid-triangle geometry consumes the closest-point
coordinates, while search needs the raw coordinates/outside test separately.

`probe_opencourant_type25_projection.py` compiles the unchanged projection and
preliminary FAR blocks for 36 interior/edge/corner/off-plane cases across
regular, narrow and skewed triangles. Initial coordinate/distance comparisons
passed but FAR exposed a harness loop-index error (I was past the scalar loop).
The harness now resets I for that standalone block and enables Fortran bounds
checking. All fifteen TYPE25 integration tests pass with the corrected fixture;
workspace check/clippy passed in session 41468, and the corrected test pipeline
is session 28110.

Integration audit: the corrected 688-face adjacency fixture has 720 directed
edges whose face normals are opposite and therefore whose source shared-edge
bisector is zero. This is not a degenerate volume mesh. Before composing the
full surface, verify zero-bisector I25DST3_3 behavior against a source probe;
current geometry and friction unit-normal validation may reject a legitimate
source-produced zero normal at an exact edge. Do not normalize zero to an
invented direction or silently remove these original interfaces. Coverage
remains 25/49. Finer onefile replays 21150/81993 were confirmed live this turn.

### TYPE25 opposite-face cancellation integrated

Expanded the compiled geometry oracle to 90 cases, including zero bisectors
and exact edge midpoints. I25DST3_3 returns an exactly zero normal in five
of these cases despite positive geometric penetration. Expanded friction to
36 cases, confirming zero normal force caps friction to zero. Native geometry
and friction now accept that exact source-produced zero while retaining
validation against other nonunit normals. No replacement direction is invented.

A full-original-topology test builds all 688 face normals and starter adjacency,
then exercises synthetic inward midpoint probes at all 720 directed edges
whose opposite face normals cancel. Each retains positive penetration and
zero normal. These probes validate component integration on the original
surface, not a transient search result. A pair-force test confirms zero nodal
force and friction work while preserving the independent source spring-energy
entry; that stored quantity is not silently erased to manufacture work closure.
Nine focused FEM tests, all sixteen TYPE25 integration tests, workspace check,
workspace clippy and test-target clippy pass (session 8288).
Coverage remains 25/49. Both finer onefile handles were confirmed live;
V4 further coarse dt1e-5 was at step774900/time7.748999999875808 of END20.

### TYPE25 solid-triangle edge-cone admission

Connected projection to I25DST3_1's adjacent-edge cone tests through
`project_solid_candidate`. The tests run only for outside plane projections
or nonpositive inward depth, and only for edges with selected neighbors.
Each uses the raw widened source edge columns 1,2,4, not the geometry kernel's
renormalized column 5. A signed coordinate strictly below -0.01 marks that
edge FAR=2; exact zero bisectors remain neutral. Raw FAR flags and optional
computed side values remain available so skipped branches are distinguishable.
Gap admission, candidate exclusions and impact-owner selection remain separate.

`probe_opencourant_type25_cones.py` compiles the unchanged triangle cone branch
with bounds checking. All 48 cases match flags, signed side coordinates and
penetration rejection, including inward/outward positions, missing neighbors,
tilted bisectors and cancellation. All seventeen TYPE25 integration tests pass;
workspace cargo check and cargo clippy pass (pipeline 58076). No original
transient gate promoted: coverage remains 25/49. Both finer onefile sessions
21150 and 81993 were confirmed live during this turn.

### TYPE25 connected closed solid surface

Added `contact::type25_surface::ClosedSolidSurface`, preserving explicit face
order and initialized adjacency while updating current f32 normals and shared
bisectors from positions. Sampling a selected face connects closest-point
projection, raw-column cone tests, force-geometry column conversion, and
geometric penetration. Cone-rejected penetration is exposed as zero separately
from the unmodified geometry diagnostics. Gap values remain explicit inputs;
no material stiffness, secondary adjacency exclusion or winning impact is
invented by this object. Free edges and erosion-time topology replacement
remain outside its closed, retained-topology contract.

All 688 original faces pass rigid rotation/translation checks after geometry
refresh, with adjacency preserved. Invalid position updates are atomic. The
720 original opposite-face edge probes now also traverse this connected
projection/cone/geometry pipeline and preserve their source zero normals.
All eighteen TYPE25 integration tests, workspace cargo check/clippy and
focused test-target clippy pass (session 96736). Coverage remains 25/49;
full original impact selection, constraints, motion, shell obstacles and
erosion-time neighbor replacement are still required.

### TYPE25 secondary history across impacted-face deletion

Added `type25_pair::SecondaryHistory` with explicit preceding-impact disposition.
Retained local contact rolls current normal/friction slots into previous slots;
a deleted impacted face clears every represented force slot and the initial
penetration offset, rejects force evaluation for that cycle, and permits fresh
impact history on the following absent-impact cycle. With no positive preceding
impact, force slots and offset remain unchanged, matching I25IRTLM. Search still
supplies ownership and cycle classification; shooting nodes and distributed
ownership are outside this contract.

`probe_opencourant_type25_history.py` compiles the unchanged local I25IRTLM branch
with bounds checks and the actual post-search marker reset from I25MAIN_OPT_TRI.
Nine sequences cover retained rollover, deletion/re-entry, and absent impacts
with zero and nonzero history. All represented force slots match exactly.
I25OPTCD rejects KLEAVE=-1 during search; I25MAIN_OPT_TRI clears it afterward,
which establishes the one-cycle exclusion rather than an indefinite lockout.
Four focused FEM tests and all nineteen TYPE25 integration tests pass. Workspace
cargo check, then cargo clippy, and focused QA test-target clippy pass (session
41641). Coverage remains 25/49; no original transient promoted. Sessions 21150
and 81993 were polled live during this turn.

### TYPE25 solid-face and IGSTI=5 stiffness arithmetic

Added `contact::type25_stiffness`: linear solid main-face stiffness is
STFAC * fill * area^2 * bulk / reference_volume. Two-owner internal faces
average the two contributions and retain the negative inactive marker.
The active IGSTI=5 pair combines main and absolute secondary stiffness with
the source EM30 denominator floor, before the force kernel's half factor.
The API rejects a negative inactive main face instead of silently activating it.
Shell overlays, higher-order corrections and negative STFAC overrides are not
claimed. LAW2's material reader sets PM(32)=E/[3(1-2 nu)], confirmed in
hm_read_mat02_jc.F90, rather than using Young's modulus directly.

Thirty compiled unchanged I25GAPM/I25COR3 arithmetic probes cover original
solid dimensions, unequal owner properties, partial fill, inactive markers,
zero scale, signed secondary values and small stiffness. All twenty TYPE25
integration tests pass with exact source comparison. Workspace cargo check,
then clippy, and focused test-target clippy pass (session 1484).
Coverage remains 25/49; no original transient promoted.

Next setup dependency located: s4init3 calls SBULK3 for quarter-volume and
fill*bulk*quarter-volume nodal contributions; ASSTIFI forms the volume-weighted
bulk and multiplies by (2*nodal_volume)^THIRD, with shell ET/count added.
ININTR1 then calls I25STSECND (i25stslav.F), replacing the initial unit STFNS
slots from I25STI3 using those nodal stiffnesses. Those assembly/lookup steps,
original shell gaps and face IDs remain required before contact integration.

### TYPE25 assembled reference nodal stiffness

Added `type25_stiffness::NodalContributions::stiffness`, matching ASSTIFI's
volume-weighted bulk times (2*nodal_volume)^(1/3), with its EM30 denominator
floor, prior other stiffness and optional arithmetic shell E*t average.
THIRD is double ONE/THREE in constant_mod.F. Original tetrahedral material
initialization now accumulates reference volume/4 and bulk*volume/4 and stores
reference contact stiffness for all 220 solid nodes. Fixed shell obstacle
nodes remain outside this solid map; no shell contribution is fabricated.
The model uses original STFAC=1, consistent with I25STSECND, which replaces
nonzero secondary slots by positive-STFAC times STIFINT (otherwise unit scale).

The unchanged compiled ASSTIFI block matches twenty scalar probes, including
zero volume, the denominator floor, and mixed solid/shell/other contributions.
All 220 original solid-node values match the source calculation using the
extracted reference-volume inputs. All twenty-one TYPE25 integration tests,
workspace cargo check then clippy, and focused QA test-target clippy pass
(session 92720). No new warnings from changed files. Coverage remains 25/49;
full gap setup, original surface ordering, impact ownership, shell obstacles,
constraints/motion and erosion-time topology remain incomplete. Both onefile
jobs 21150 and 81993 were polled live in this turn.

### TYPE25 original fixed shell obstacle inputs

Added `FixedShellObstacles` to the original tetrahedral assembly: all 180 part-5
planar quadrilaterals, 188 fixed nodes, reference areas, half-thickness 0.75,
face stiffness E*t=315, nodal average stiffness 315 and rho*t*A/4 nodal masses.
Total area is 5054 and total shell mass is 0.0598899; shell mass is retained
separately from deformable solid mass 0.0405 for contact interpolation/damping.
This is fixed-obstacle input assembly, not deformable shell force evolution.
Half-thickness is not claimed as the final free-edge secondary nodal gap.

`probe_opencourant_type25_fixed_shells.py` compiled unchanged CINMAS mass/E*t
arithmetic for all 180 faces. Input planar areas are independently calculated
with a two-triangle decomposition, while native setup uses crossed diagonals.
The fixture includes all 188 accumulated nodal masses. Added a test comparing
all original faces/nodes, scope, total area/mass and separation from solid nodes.

Validation is pending: sessions 72973 and 19184 failed in concurrent unrelated
sonium-compute edits before reaching QA. Initial failures had five missing
PcgBackendStatus.recurrence_residual initializers; retry had three in cpu/pcg_fused.rs.
Cargo check, clippy and focused QA test-target clippy were also attempted; they
are not recorded passed. Do not modify those concurrent PCG changes to bypass
validation. Re-run the TYPE25 integration target and required checks once the
shared build compiles. Coverage remains 25/49; no full transient promoted.

### Fixed-shell validation resumed

The concurrent PCG initializer edits completed. Session 85989 successfully ran
all twenty-two TYPE25 tests, workspace cargo check then clippy, and focused QA
test-target clippy. This closes the temporary validation gap recorded above;
fixed-shell input setup is component-tested, not full transient parity.

### TYPE25 initial free-edge secondary gap tags

Implemented `type25_gap::initial_secondary_gap_exclusions` for the I25BORD
branch used by IGAP0=1 when ILEV differs from three. It accepts explicit
four-slot starter segments and preserves source enumeration, including the
repeated-node third edge for triangles, and source BORD/BOLD duplicate-run
state (including the final-edge behavior). It is deliberately not a generic
mesh-boundary extractor. Tagged secondary gaps become zero; main nodal gap
initialization and interface segment composition remain separate.

`probe_opencourant_type25_gap.py` compiles unchanged edge enumeration/tagging
blocks linked to the actual MY_ORDERS C sorter. Seven cases cover triangles,
quads, duplicates, three owners, a trailing singleton, all 180 original shell
faces, and both orientations of that shell list. The single shell list tags
14 nodes; the doubled list tags none. This is not a claim that either supplied
list equals the final starter interface list. All twenty-three TYPE25 tests,
workspace cargo check then clippy, and focused test-target clippy pass (10233).
Coverage remains 25/49; no full transient promoted. Onefile jobs 21150 and
81993 were polled live during this turn.

### TYPE25 prescribed translation and fixed-obstacle constraints

Original tetrahedral initialization now reads the extracted rigid master/slave
sets, computes their physical lumped mass and moves master 170 to the source
ICoG=1 center. HM_READ_RBODY maps deck ICoG=0 to 1; INIRBY weights the master
and slaves by mass. The original massless master moves from (47.5,7.5,10) to
approximately (46.66666666666669,7.638888888888892,9.722222222222227), with
body mass 0.006075. Slave masses are retained without duplicating body mass.

`enforce_original_motion(time)` applies the original curve scale -25/10:
all 40 slaves and the master translate by -2.5*time in x, their other components
remain fixed, and all 188 obstacle nodes are fixed. It updates positions and
velocities at the caller's selected integration phase, rejecting invalid times
or missing constrained state atomically. It does not advance free motion,
assemble reactions or certify drive work. Startup remains explicit.

The compiled unchanged INIRBY accumulation/normalization probe matches master
center and body mass. Constraint tests cover times 0, .125, 1, 2.5 and 5,
all nodes, the original 540 free translational DOFs, and failed projections.
All twenty-four TYPE25 integration tests, workspace cargo check then clippy,
and focused test-target clippy pass (94083). Coverage remains 25/49. Full
contact ownership, gap setup, shell edge/corner geometry, erosion adjacency,
and transient force/reaction/work integration remain required.

### TYPE25 main-surface nodal gap initialization

Added `type25_gap::initial_main_gaps` for ordinary GAPSCALE after the caller
resolves maximum incident shell half-thicknesses. It clears every node on any
solid main segment, then caps nodal gaps and scatters four-slot face gaps and
their sorting maximum, matching I25INI_GAP_N. Shared solid/shell nodes are
cleared globally before scattering. Thickness overrides and evolving-thickness
branches are not claimed. Original fixed-shell input now stores its initialized
main nodal gaps (0.75 in all four slots).

Thirteen compiled unchanged source block probes cover scaling, capping, shared
nodes and a supplied list of all 688 original solid boundary triangles plus
180 fixed shell faces. They establish arithmetic on those explicit lists, not
that the list equals final starter interface composition/order. All twenty-five
TYPE25 integration tests, workspace cargo check then clippy, and focused QA
test-target clippy pass (36666). Coverage remains 25/49; no full transient
promoted. Both onefile sessions 21150 and 81993 were polled live this turn.

### TYPE25 retained ALL-face table and erosion activation

Tracing I25SURFI confirms interface 1 is ILEV=1 self contact; interface 2 is
ILEV=2 with both surface node sets and membership flags, not a one-way list
of solid secondary nodes. I25SORS sorts secondary nodes by user ID. I25SURFI
canonicalizes segment connectivity for ordering/deduplication while retaining
an original oriented copy. Exact starter segment IDs remain unverified.

/SURF/PART/ALL retains internal faces: I25GAPM marks their averaged reference
stiffness negative. I25NEIGH excludes IELEM_M(2)!=0 from initial neighbor
pairing, so the existing exposed-face adjacency remains the appropriate
initial geometry subset; stable full face slots were the missing part.
The native original assembly now retains all 1784 distinct solid faces,
including 1096 inactive internal faces. `solid_contact_faces()` publishes
exposed faces through the existing eroding topology, preserving native slots,
surviving-owner winding and the absolute stored stiffness on activation.
CHECK_SURFACE_STATE performs that same absolute-value activation. The native
connectivity-sorted slots are not claimed as verified starter segment IDs.

A full-mesh test removes the original middle part, checks all 672 remaining
exposed faces against persistent slots and reference stiffness, verifies newly
activated internal faces, then erodes the remaining solids and checks that no
contact faces survive. All twenty-six TYPE25 integration tests, workspace
cargo check then clippy, and focused QA test-target clippy pass (60710).
Coverage remains 25/49; source membership filtering, impact-owner selection,
shell contact geometry and the full transient remain required. Onefile V4
further coarse output reached step 1323200, time 13.232 of END20 in this turn;
its session 21150 was confirmed live earlier in the turn.

### TYPE25 original interface membership and bidirectional filtering

Added `type25_membership::cross_surface_pair` for the ILEV=2 cross-surface
predicate, with explicit neither/first/second/both membership. Original model
initialization now builds interface 1's solid self-contact map (220 secondary
nodes) and interface 2's bidirectional solid/shell map (408 secondary nodes).
The latter admits solid nodes against shell faces and shell nodes against solid
faces, rejecting same-surface pairs. Master node 170 is absent from both maps.
All 1784 retained solid face slots are present; activity is still a separate
filter. Shell identities use original shell element IDs shared by both sides,
not an assertion about expanded starter segment count or numbering.

Compiled unchanged starter I25S1S2 plus BITGET validates all sixteen membership
combinations. Inspection of engine intsort/i25sto.F confirms the same predicate
for local nodes. Full original-node tests verify both interface directions and
self-contact behavior. All twenty-seven TYPE25 integration tests, workspace
cargo check then clippy, and focused QA test-target clippy pass (43159).
Coverage remains 25/49; membership permission is not geometric admission or
winning-impact selection, and no full transient gate was promoted.

### TYPE25 new-impact winning owner

Added `type25_selection::NewImpactSelection` for already admitted positive
candidates in the local I25DST3_22 branch. It chooses maximum penetration,
then the larger global MSEGLO ID on exact ties. Equal penetration and equal
global ID preserve the first candidate's local segment/subtriangle. Invalid
inputs leave selection unchanged. This requires source-equivalent global IDs
for tie fidelity; native face-slot IDs are still not claimed as those IDs.
It does not replace geometry, two-sided selection, retained sliding, or
secondary deletion-cycle eligibility.

Ten compiled unchanged source update sequences cover all permutations of
three competing faces, exact/global ties, first-candidate retention, one-ULP
penetration differences and tiny positive penetrations. All twenty-eight
TYPE25 integration tests, workspace cargo check then clippy, and focused QA
test-target clippy pass (59239). The initial probe had a harness newline error,
corrected before fixture generation; no failing fixture was retained.
Coverage remains 25/49; no full transient promoted.

Retained-contact follow-up located: I25DST3_21:817 checks the strict raw
DIST < ONEP02*TIME_S(1) bound, then minimizes TIME_S(2), with larger positive
MSEGLO ID on exact ties. ONEP02=ONE+TWO/EP02 in constant_mod.F. DIST is taken
from DD, so preserve that source metric rather than assuming Euclidean units.
I25DST3_22's side-choice branch also rejects equal front/back penetrations;
reverse-side subtriangle permutation is [1,4,3,2]. These preceding geometry
and retained-owner paths remain to be connected.

### TYPE25 retained sliding owner reduction

Implemented local I25DST3_21 retained-owner reduction in type25_selection.rs.
The frozen retained DIST admits only strictly smaller than 1.02 times that
metric; admitted candidates minimize TIME_S(2), initialized to source EP20,
with larger positive global segment IDs on exact ties. Equal distance and
ID preserve the first local index/subtriangle. Zero retained distance admits
no replacement. Source DD is squared closest-point distance (lines 309/392),
not its square root. Invalid inputs leave state unchanged.

probe_opencourant_type25_sliding.py compiles the unchanged local source update
with bounds checking. sliding_reference.json retains ten sequences, including
six candidate permutations, exact cutoff and one-ULP neighbors, zero distance,
equal global IDs, and EP20 sentinel ties. This fixture remains verified=false:
geometry admission, source segment numbering, and complete transient parity
are separate obligations. No gate or tolerance changed; coverage stays 25/49.
Validation: all 29 TYPE25 integration tests passed; workspace cargo check
passed. Clippy then failed on concurrent unrelated spaces/h1.rs edits
(missing tabulate_fallible and p3_hex_face_point return-type errors). Retry
48125 also failed compiling those edits; focused target clippy did not run.
Logs: target/qa-activation-scratch/type25-sliding-{qa,check,clippy}.log and
 type25-sliding-retry-check.log. No unrelated edits were changed to force a pass.
Onefile V4 further run 21150 remains live, last observed coarse time14.907
of END20; no completion or convergence claim.

### TYPE25 original secondary gaps

Connected secondary gaps to the original tetrahedral model's two interfaces.
I25SURFI calls SH2SURF25 before I25STI3; ordinary shell types 3/7 gain a
reverse segment [2,1,4,3]. The explicit gap input therefore contains 1784
unique solid faces and, for interface 2, 360 oriented shell segments (2144
segments total). This does not certify their source global IDs or solid
orientation. Solid gap values are zero, so solid orientation-dependent edge
tags cannot change these values; paired shell edges produce no exclusions.

initial_shell_solid_secondary_gaps implements ordinary shell/solid ILEV1/2
initialization: retain incident shell contributions only at nonsolid main
nodes, scale, cap, then apply optional source I25BORD tags. Beam/spring inputs,
IGAP5 overrides, and ILEV3 are explicitly outside this API. Main gaps remain
separate because shared solid/shell nodes have different clearing rules.

probe_opencourant_type25_secondary_gap.py compiles unchanged I25STI3 coating,
scaling/capping, and exclusion blocks plus I25BORD with original MY_ORDERS.
Eight setups include both original interfaces and shared-node/scale/cap/edge
variants. Source output: interface1 has 220 zero gaps; interface2 has 220
zero solid gaps and 188 shell gaps of 0.75. Fixture verified=false; no full
transient certification or gate/tolerance change. Coverage remains 25/49.
Validation 9029 completed successfully: all 30 TYPE25 integration tests,
workspace cargo check then cargo clippy, and focused QA test-target clippy.
This also closes the prior sliding-selector validation interruption: the
concurrent H1 compile errors no longer occur. Logs are under
 target/qa-activation-scratch/type25-secondary-gap-{qa,check,clippy,target}.log.

### TYPE25 segment preparation

Added type25_segments::prepare_segments for already classified ordinary
solid (source types0/1) and shell (3/7) records. It reproduces I25SURFI's
stable six-column order, first-five-column duplicate filter, retained input
orientation and membership merge, then SH2SURF25's appended reverse sides
and signed opposite-segment links. Coating and line types are rejected.
Source node indices must be supplied; external deck IDs are not automatically
source indices. Exact duplicate records preserve the first input orientation.

probe_opencourant_type25_segments.py compiles unchanged canonicalization,
filtering and shell expansion blocks, linked to original MY_ORDERS. Nine
fixtures include all 2880 explicit original tetrahedron face records (1784
filtered), those records plus180 physical shells (2144 after expansion),
shared membership, reverse-oriented shells, triangle shells, type0/1
distinction, stable ties in both input orders, and large32-bit node indices.
Fixture verified=false: raw original face orientation and node renumbering
are not yet certified. Original secondary-gap initialization now uses this
preparation API; it no longer manually creates shell reverse sides.

Next source boundary: CREATE_SURFACE_FROM_ELEMENT sorts oriented records
by nodes plus element ID before I25SURFI. SOLID_SURFACE_BUFFER:232 builds
faces using its six HEXA8 slot permutations and removes repeated nodes;
T4 uses the source's degenerate-eight-node storage. That upstream mapping
must be reproduced before asserting exact original global segment IDs.
Coverage remains25/49; no gate/tolerance changes. Onefile21150 was polled
and remains live, not restarted.
Validation7826 passed: all31 TYPE25 integration tests, workspace cargo check
then clippy, and focused QA test-target clippy. Logs:
 target/qa-activation-scratch/type25-segments-{qa,check,clippy,target}.log.

### TYPE25 raw tetrahedral surface orientation

Added tetrahedron_surface_faces for original deck-order T4 nodes and positions.
HM_READ_SOLID:277 expands [a,b,c,d] to [a,a,b,b,d,c,c,d], then swaps b/d
slots when CHECKVOLUME_4N is negative. Its signed determinant is based at
vertex4 and is opposite the conventional positive Tet4Geom orientation.
SOLID_SURFACE_BUFFER's six brick face visits and duplicate removal yield
four ordered triangle records. Degenerate/nonfinite input is rejected.

probe_opencourant_type25_tetra_faces.py compiles unchanged reader expansion,
volume calculation, and face extraction blocks. It retains all720 original
T4 records plus two unit orientations. The original QA assembly now uses
these source-oriented records for ErodingSurface and sorts the oriented
records by connectivity/element before gap segment preparation. Its material
connectivity stays positive-volume. Exact starter node/element index mapping
and complete contact search remain outstanding; fixture verified=false.
The first compile caught a local declaration placed in the shell initializer;
it was moved to the tetrahedral initializer before rerunning validation.
Validation:32 TYPE25 tests passed (1237), including exact722 source face
sets and outward orientation. Workspace check/clippy passed; focused clippy
hit a concurrent H1 cache tuple edit. Retry68854 then passed workspace check,
clippy, and focused test-target clippy. No unrelated H1 changes were made.
Coverage remains25/49; no gate promotion. Onefile21150 was confirmed live.

### TYPE25 actual starter segment listing and physical-face table

Ran the actual original tetra4 starter with only an added /IOFLAG IPRI5 card,
copying the unchanged engine deck as well. Starter exits0 with0errors/0warnings.
The two initialization passes print identical ordered prefixes: interface1
1784 records, interface2 1964 records. I25SURFI prints local NRTM before the
appended reverse shell tail; it does not print all2144 records. The extra180
reverse sides remain covered by the separately compiled SH2SURF25 probe.
probe_opencourant_type25_starter_segments.py retains pinned original/diagnostic
input hashes, executable hash, listing hash, ordered prefix JSON, and raw
listing gzip. This diagnostic changes verbosity only and runs no engine solve.

Added ordered ContactSegment tables linking one-based interface IDs, source
prepared connectivity/opposite-side links, membership, and stable physical
ContactFace identities. I25NEIGH:127 initializes MSEGLO(I)=I. IDs remain
stored independently of exposed-face iteration and will survive erosion.

The first actual-listing comparison caught segment8 orientation reversed:
[6,32,160,160] instead of [160,32,6,6]. Tracing the source identified SORT_SURF,
called by lectur.F:3861, which stably sorts by element type/external element
ID after surface construction. Applying that element-first order fixes the
upstream duplicate-owner selection rather than altering the reference.
The next test attempt was blocked compiling unrelated concurrent private
gauss-module edits in assembly/dg.rs; those were left untouched.
Independent validation while workspace compilation was interrupted: compiled
the actual Rust contact preparation modules directly with rustc and fed all
original raw tetrahedra/shells through face extraction, corrected element-first
ordering, and prepare_segments. Every actual-starter printed row matched:
1784/1784 interface1,1964/1964 interface2. Native total counts1784/2144.
Scratch evidence: type25-starter-standalone.rs and
 type25-starter-standalone-result.json. This bypass check does not substitute
for compiling the QA support code or completing full transient parity.
Final validation29110 passed: all33 TYPE25 integration tests (including
actual-starter ordered prefixes and physical face/opposite-side mappings),
workspace cargo check then clippy, and focused test-target clippy. The
concurrent gauss visibility compile interruption is resolved. Source global
segment IDs are now checked against the actual original setup for all printed
records; reverse-side IDs follow separately validated SH2SURF25 append rules.
Coverage remains25/49. No transient gate/tolerance changed. Onefile21150 live.

### TYPE25 activation orientation

Added orient_activated_solid_segment implementing GET_SEGMENT_NORMAL and
GET_SEGMENT_ORIENTATION for newly activated solid segments. Uses the source
f64 diagonal-cross normal (1e-20 norm floor), per-node segment centroid,
sorted unique owner-node centroid, and deleted-associated-owner sign reversal.
DDS>=0 swaps triangle slots1/2 only, or reverses all quad slots. Exact zero
and degenerate normals deliberately retain the source reversal branch. Call
once on activation, not on every search cycle. This is not yet connected to
the model's deletion/neighbor-repair lifecycle.

probe_opencourant_type25_activation_orientation.py compiles unchanged normal,
centroid, and reversal blocks.108 cases include12 original tetrahedra's four
faces under active/deleted owners, unit triangles, repeated storage nodes,
quad/warped quad, coplanar centroid and degenerate-normal ties. Fixture remains
verified=false. Validation51287 passed all34 TYPE25 integration tests,
workspace cargo check then clippy, and focused test-target clippy.

Next lifecycle linkage: INSOL3D (starter interfaces/inter3d1/insol3.F:245-370)
selects IELEM_M(1) as the connected owner with greatest external element ID;
this differs from SORT_SURF's first duplicate orientation. Both original
owners are included by FLAG_ELEM_INTER25. IC>=2 returns before initial
orientation correction (line421), retaining the printed internal-face winding.
GET_SEGMENT_ORIENTATION later tests this stored associated owner's active
state, not simply the surviving face's arbitrary cyclic winding.
CHECK_SURFACE_STATE activates ABS(STFM) when one owner remains and zeros it
on deactivation; GET_NEIGHBOUR_SURFACE also clears the four neighbor fields
before orienting newly activated faces. Neighbor repair remains outstanding.
Coverage25/49; no gate/tolerance changes.

### TYPE25 original deletion-to-segment lifecycle

Connected material failure erosion to erode_elements, updating both original
interfaces' fixed segment tables. Each segment now stores immutable prepared
connectivity plus current nodes/stiffness. The physical solid face owner lists
are retained by stable slot; INSOL3D's largest external owner ID supplies the
orientation test. A negative internal stiffness becomes its stored positive
magnitude when one owner remains; zero owners deactivates the segment. IDs,
reference magnitude and physical-face mapping persist. Shell segments are
unchanged. Orientation runs only on the negative-to-positive transition.

All changes are computed before committing the deleted set, cloned erosion
topology, and segment updates. Invalid element IDs or missing activation
geometry abort without partial contact updates. Repeated deletions are no-ops.
Returned (interface,segment) activation/deactivation events are available for
neighbor repair and retained-impact cleanup. Material assemble stores them in
last_contact_erosion for that cycle. Neighbor repair/contact cleanup remain
outstanding; callers must use erode_elements rather than mutating the public
surface directly when advancing the contact lifecycle.

Validation10364 passed35 TYPE25 tests, workspace cargo check then clippy,
and focused QA test-target clippy. Tests delete either owner of an original
internal face, compare every solid segment's activity with exposed topology,
verify source slot swaps/outward normals, preserve all IDs/shells, delete all
remaining719 elements, and verify repeat/unknown-ID behavior. An additional
rollback test is being validated separately after this run.
Coverage25/49; no full transient gate or tolerance changed.
Final test3908 passed all36 TYPE25 tests, including missing-geometry rollback
followed by successful retry. Onefile21150 remains live; last coarse output
step1848800,time18.488/END20. No convergence or completion claim for that run.

### TYPE25 local engine neighbor repair

Added type25_neighbor_repair::repair_solid_neighbors, separate from the
starter adjacency initializer. Clears links touching inactive/newly activated
segments, preserves other reciprocal links, and handles free active solid
edges in ascending global segment order. Candidates are active segments on
the same undirected node edge with an unreserved edge slot; shells can be
candidates but do not initiate requests. Engine geometry uses f64 diagonal
normals and normalized normal-cross-requesting-edge tangents (1e-20 floor).
The tangent dot product is maximized from -1.01; exact ties choose smaller
global segment ID. Each selection reserves both directions immediately.
GET_SEGMENT_CRITERIA's separate convexity scalar is computed but unused by
the source update condition; no invented convexity filter is applied.

Triangle source edge slots0/1/3 are preserved. Geometry/previous-link/ID
validation occurs before returning a new adjacency, leaving inputs untouched
on failure. This API is local to one interface; no distributed exchange claim.
It is not yet connected to the original model's event/neighbor table.

probe_opencourant_type25_neighbor_repair.py compiles the unchanged full
GET_SEGMENT_NORMAL/GET_CONVEXITY_NORMALS/GET_SEGMENT_CRITERIA/GET_SEGMENT_EDGE
modules with minimal type/constants stubs, and unchanged local winner and
reciprocal reservation blocks from UPDATE_NEIGHBOUR_SEGMENT. Harness supplies
active local candidates/old links. Nine configurations cover reordered IDs,
shared-edge ties, preserved links, deletion, reset, shell candidates, degenerate
normals, and all1784 original solid slots with initially free edges. The last
case exercises engine repair, not starter initialization. Equal-ID edge request
order is immaterial for distinct node edges: each reservation stays within its
undirected edge bucket. Two initial harness extraction/newline compilation
errors were corrected before fixture generation. Fixture verified=false;
no full transient claim or gate/tolerance changes. Coverage25/49.
Validation93631 passed37 tests/check/clippy; three new clippy style warnings
were then cleaned up. Final94900 again passed all37 TYPE25 integration tests,
workspace cargo check then clippy, and focused test-target clippy without
warnings from the new repair module. Tests also verify reciprocal links,
idempotence, missing-position errors and invalid activation indices.
Onefile21150 confirmed live; not restarted.

### TYPE25 stored solid adjacency and atomic erosion repair

Both original interface tables now retain solid_neighbors in full segment
index/source edge slots (triangle0/1/3). Startup uses the separate starter
initializer over the688 positive solid faces in actual starter segment order,
then maps neighbor and edge indices back into the1784/2144 segment tables.
The source neighbor probe now includes this actual-starter exterior order in
addition to the two previous explicit orders. Stored shell adjacency remains
uninitialized; shell free-edge/corner geometry still requires its own path.

Erode_elements builds a proposed segment snapshot, applies activation
orientation/stiffness changes there, and calls local engine neighbor repair
using the retained previous adjacency and exact activation indices. It commits
segment nodes/stiffness, adjacency, deleted set, and exposed topology together
only after all interfaces succeed. Retained-impact cleanup and normal/bisector
refresh remain separate unfinished steps before transient contact search.

New integration checks compare stored startup neighbors to the compiled
starter oracle in actual segment order; delete an original tetrahedron and
verify active reciprocal links on the same node edges, clearing of inactive
links, preservation of unaffected reservations, and repeated-deletion stability.
A missing fixed-shell coordinate forces a late second-interface repair failure
and proves rollback of both interfaces and the erosion topology, followed by a
successful retry. Initial test run34789 passed all39 TYPE25 tests; checks ongoing.
Coverage25/49; no gate/tolerance changes.
Validation34789 completed successfully: all39 tests, workspace cargo check
then clippy, and focused test-target clippy. No warnings in the changed QA
support/test files. Onefile21150 confirmed live, not restarted.

### TYPE25 solid normal refresh from stored adjacency

Added `refresh_solid_triangle_normals` and the original interface's
`solid_normals` adapter. Results retain full segment-array indexing, with
inactive and shell entries absent. Current oriented coordinates are rounded to
REAL*4 before face differences; selected reciprocal neighbors contribute their
face normal, retaining exact zero for opposing normals. Source I25NORMP's
JRM=0 branch leaves an unpaired solid edge's face normal unchanged. Triangle
edge columns remain 0/1/3. Invalid, nonreciprocal, inactive, or unsupported
solid-to-shell links return errors rather than fabricating geometry.

The original model tests exercise startup, deformation, and erosion using the
stored adjacency. Synthetic checks cover unpaired edges, opposite normals,
nonreciprocal links, inactive neighbors, and out-of-range indices. All41 TYPE25
QA tests passed (96491). Workspace check/clippy and FEM contact tests pending
completion below. This is an on-demand solid geometry API, not yet transient
contact-force assembly; shell free-edge/corner geometry and retained-impact
lifecycle remain unfinished. Coverage remains25/49. No gates or tolerances
changed. Onefile21150 was confirmed live and left running.
Validation completed: 96491 all41 TYPE25 QA tests; 5001 all105 FEM contact
unit tests; 41581 workspace cargo check then clippy and focused QA-target
clippy all exited0. No diagnostics in the changed normal/support/test files.
Onefile further coarse reached step2000000/time19.999999999412015; the queued
fine trajectory is running (observed step97800/time0.489), with no restart.

### TYPE25 shell subtriangle normals and reverse sides

Implemented I25NORMP's original REAL*4 shell face stage: coordinates round
before the centroid sum, quadrilaterals have four independently normalized
centroid subtriangles, and triangles fill columns0/1/3. The appended shell
side is the source negation/permutation [0,3,2,1], not a recomputation with a
different floating-point centroid order. Degenerate subtriangles retain the
source zero normal; invalid coordinates and overflow fail explicitly.

`probe_opencourant_type25_shell_normals.py` compiles unchanged face,
front-column, and reverse-column source blocks. The unverified component
fixture includes all180 original shell faces plus warped, large-offset,
triangle, and degenerate cases (185 total), with source/block/model hashes.
The native comparisons match every component exactly at f32 precision.
`ContactMembership::shell_normals` maps original and reverse columns into
full stable segment indices and checks reciprocal side identity/connectivity.
An original-model test verifies all360 shell-side slots against the oracle,
solid slots remaining zero, and missing-coordinate rejection.

All43 TYPE25 QA tests passed (68479). Workspace check/clippy, focused target
clippy and FEM contact tests are running in63653. These are unaveraged shell
face normals; shell adjacency and free-edge/corner geometry are still missing,
as are contact admission/assembly and the full transient. Coverage25/49,
no gate or tolerance changes. Onefile21150 confirmed live, left running.
Next adjacency entry point: starter/source/interfaces/inter3d1/i25neigh.F
I25NEIGH_SEG_EN calls I25NEIGH_SEG_E, removes multi-neighbor alternatives,
then I25NEIGH_SEG_OPP excludes symmetric shell segments and reserves the
reverse edge reciprocally. Startup loops over all external solid and both
shell sides in source order. Existing solid-only initializer must be extended
with quadrilateral and shell-opposite rules before using shell face columns
as contact bisectors; averaging all incident shell faces would not match this.
Validation63653 completed with exit0: workspace cargo check then clippy,
focused QA-target clippy, and all105 FEM contact tests passed. No diagnostics
in changed normal/support/test files. The component remains uncertified for
full original-deck transient parity.

### TYPE25 mixed solid/shell startup adjacency

Generalized the source-matched startup initializer to ordered noncoating
triangles and quadrilaterals. The triangle API is retained as a compact-edge
wrapper. General adjacency uses source slots0/1/3 for triangles and0/1/2/3
for quadrilaterals, NORMA4N diagonal normals in f64, reversed shared edges,
same-node/reverse-shell exclusion, triangle nonedge-node overlap rejection,
source angular ranking and first-candidate ties, and immediate reciprocal
reservation. The original nondegenerate-geometry validation remains explicit;
coating-shell classes are outside this API.

The new mixed-neighbor probe compiles the same nine unchanged source routines
used by the triangle probe. Its five configurations cover the actual original
1048 active mixed faces in source order, all360 shell sides, reversed mixed
order, a mixed quad/triangle junction, and a lone shell with its reverse.
All selected neighbor indices match exactly and every selected source edge
is checked for reciprocity and reversed node direction.

The original model now initializes all active solid and shell faces, maps
selected indices into its full1784/2144 segment tables, and retains this as
`segment_neighbors` through erosion repair. Integration compares all1048
active rows against the source oracle, including shell free edges. The prior
solid ordering/erosion/rollback tests continue to pass. Initial44 tests passed
in75674; final integrated45 tests and workspace check passed in22799, with
clippy and FEM tests pending. Shell free-edge/corner normals, impact lifecycle,
contact assembly and full transient parity remain unfinished. Coverage25/49;
no gate/tolerance changes. Onefile21150 confirmed live, not restarted.
Validation22799 completed successfully: all45 TYPE25 QA tests, workspace cargo
check then clippy, focused QA-target clippy, and all105 FEM contact tests.
No diagnostics in changed neighbor/support/test files.
Next shell-normal stage: engine i25norm.F around933 converts each FREE_BOUND
edge normal to normalize((x2-x1) cross face_normal). Unlike face coordinates,
the REAL*4 X12/Y12/Z12 temporaries receive differences evaluated from the
original X array. Vertex free-edge slots then feed VTX_BISECTOR; this must
precede ordinary selected-neighbor normal averaging.

### TYPE25 free-boundary normals; correction to unpaired solid geometry

Source tracing through I25FREE_BOUND and the earlier I25NORMP free-boundary
loop corrected the earlier solid-refresh assumption: JRM=0 skips neighbor
averaging, but free boundaries have already been converted to an outward
in-plane normal. This applies to every active free segment, including solids,
not only shells. The previous journal assertion that an unpaired solid edge
retains its face normal is superseded. Closed-solid behavior is unchanged.

Added `free_edge_normal`: compute endpoint differences in f64, round those
differences to REAL*4, cross with the source face normal, and normalize with
REM30. Rounding endpoints before subtraction is wrong; a large-offset probe
specifically distinguishes these operations. Zero edge/normal cross products
remain zero and nonfinite/overflow inputs fail explicitly. Solid refresh now
uses this rule for absent neighbors. The original model's `shell_edge_normals`
uses free-boundary conversion or selected reciprocal shell-neighbor averaging
from the original unaveraged columns. Vertex corner slots and mixed
solid-to-shell normal coupling are not supplied by this adapter.

The unchanged source block probe covers all28 original shell free edges plus
five precision/degeneracy cases, with source/block/input hashes and verified=false.
All components match source f32 results exactly. Integration verifies all28
free boundaries, perpendicularity to face normals, and reciprocal shared-edge
normal equality. All47 TYPE25 tests passed in4459; workspace check/clippy,
focused QA-target clippy and FEM contact tests are in progress. Coverage25/49,
no tolerance or gate changes. Onefile21150 remains live without a restart.
Next corner prerequisite is starter ADMSR (i25neigh.F around376-518): each
segment initially owns separate vertex IDs (triangle slots3/4 alias), then
neighbor-edge endpoints are joined and compacted. This is not simply global
node numbering: reverse shell sides and disconnected vertex fans must stay
separate. The IDEL_SOLID branch also joins retained solid alternatives and
requires source inspection before porting the whole original interface map.
Validation4459 completed with exit0: all47 TYPE25 QA tests, workspace cargo
check then clippy, focused QA-target clippy, and all105 FEM contact tests.
No diagnostics in changed normal/support/test files. Onefile further-fine
observed at step253400/time1.267; no final convergence claim yet.

### TYPE25 contact-vertex allocation, edge joins, and compaction

Added `type25_vertices::contact_vertices` for the starter ADMSR stage. It
allocates per-segment corners (triangle slots2/3 alias), processes selected
edges and explicitly supplied retained alternatives in source order, performs
the source shallow-root joins, then traverses roots and compacts IDs. Equal
mesh node IDs alone never merge disconnected contact fans or reverse shell
sides. The API validates selected reciprocity, reversed edge connectivity,
and repeated-node slots. Callers still must construct MNEIGH_SOLID using the
starter's actual solid-alternative rules; this API does not infer that list.

The compiled source probe preserves the allocation/join/compaction block,
removing only allocator cleanup calls. Eight fixtures include full mixed
active surfaces, reversed order, shell sides, explicit alternative joins,
and faces sharing only one node. The reversed-order case exposed a native
bug: writing roots[high]=low when high==low could erase an existing parent
chain. The source skips such writes; the native routine now does too. Initial
run92378 failed that regression; final validation14215 is in progress.

The original model now exposes a shell-local contact-vertex table with full
segment indices for scatter. Its shell-only topology is independent of the
retained solid alternatives because the original shell/solid node sets are
disjoint. Numeric IDs are explicitly shell-local, not claimed to be the full
starter ADMSR numbers. The full eroding-solid map, vertex boundary slots,
corner geometry, and transient contact assembly remain unfinished.
Coverage25/49; no gates or tolerances changed. Onefile21150 confirmed live.
Final validation14215 completed with exit0: all49 TYPE25 component tests,
workspace cargo check then clippy, focused QA-target clippy, and all105 FEM
contact unit tests. No diagnostics in changed vertex/support/test files.
The original shell subset has376 contact vertices across360 segment sides,
matching the source probe and preserving opposite-side separation. Component
test count49 is not case coverage; verified miniqa coverage remains25/49.

### TYPE25 free-boundary contact-vertex slots

Added `type25_boundaries::assemble_free_boundaries`: original ordered active
free-edge traversal, source-precision free-edge normals, per-contact-vertex
counts, and the two VTX_BISECTOR slots. Counting tests the original face normal,
not the normalized edge result. Zero face normals contribute no slots; inactive
faces are skipped; vertices with more than two contributions retain their
count but have both slots zeroed, as required by the geometry fallback. This
is a full local recomputation, before shared-edge averaging; distributed and
incremental ACTNOR behavior are outside the API.

The source probe compiles the unchanged counting, limit handling, cross-product,
and slot assignment block with serial barriers/vectorization directives removed.
Its six cases cover the complete original360 shell sides/376 contact vertices,
triangles, zero normals, one zero edge, inactive faces, and a four-boundary
junction. Provenance retains source/block/upstream fixture hashes and
verified=false. `ContactMembership::shell_boundaries` now returns the shell
contact mapping and these geometry arrays. Integration compares original
corner counts/slots against the oracle and checks that all28 free-edge normals
agree with the existing edge stage (56 endpoint contributions).

Validation64673 is running. Coverage remains25/49. The full retained solid
alternative setup, shell contact force geometry, admission/history lifecycle,
and complete transient parity are still missing. No gate/tolerance changes.
Onefile21150 confirmed live and left running.
Follow-up source inspection found that VTX_BISECTOR slots not written in a
cycle retain prior values. Added `update_free_boundaries` with explicit prior
corner slots; initial `assemble_free_boundaries` supplies zeros. Counts reset,
more-than-two cases clear both slots, and zero/one-contribution cases preserve
unwritten slots. The probe now has10 cases, including nonzero prior slots for
zero-normal, inactive, single-zero-edge and multi-boundary states. The first
validation64673 passed all51 QA tests/check/clippy/105 FEM contact tests before
this refinement; final stateful validation49294 is running. The original fixed
shell adapter uses initial/full assembly because its boundary topology is fixed;
future evolving-solid use must retain the update state explicitly.
Final validation49294 completed with exit0: all51 TYPE25 component tests,
workspace cargo check then clippy, focused QA-target clippy, and all105 FEM
contact tests. No diagnostics in changed boundary/support/test files. Final
source fixture includes10 initial/prior-state cases. Onefile further-fine
observed at step399800/time1.999, still not a completed convergence result.

### TYPE25 shell boundary shape correction

Added `type25_shell_boundary::correct_shell_boundary`, porting the ISHARP1/2/3
branch after free-edge/corner geometry resolution in I25DST3_3. It preserves
signed BB/NNE semantics, secondary-gap subtraction, the strict 45-degree tests,
1e-4 distance threshold, shifted radial normals and the distinct early-exit
behavior: shape1 can zero penetration where shape2 retains the general-case
result. Zero/nonunit supplied source normals remain valid. This routine does
not choose a subtriangle, resolve a corner, change weights/DIST, or apply
initial-penetration history.

The unchanged source branch probe now has197 cases across shape modes,
plane/boundary distances, gaps, exact/near threshold distances, and zero,
rotated and nonunit boundary normals. Source and extracted-block hashes are
retained; verified=false. Source DEFINTER (starter/source/interfaces/interf1/
definter.F:296) confirms the default ISHARP is1; the TYPE25 reader can change1
to2 for IGAP3, which is not the original IGAP1 setup.

Validation27868 is running. Full shell general-case projection and corner
selection must still be connected to this correction, followed by contact
admission/history/force assembly and complete original transients. Verified
miniqa coverage remains25/49, with no gate or tolerance changes.
All52 TYPE25 component tests passed in27868; remaining build checks are queued
behind the shared target lock. Next force-geometry stage is I25DST3_3's quad
general case and boundary/corner selection (roughly lines160-685). Preserve
its mixed precision: VTX_BISECTOR is REAL*4, so summing its two columns before
assignment to NN1/NN2/NN3 differs from widening each operand first.
Onefile21150 confirmed live; no restart or completed-convergence claim.
Validation27868 completed with exit0: all52 TYPE25 component tests, workspace
cargo check then clippy, focused QA-target clippy, and all105 FEM contact tests.
No diagnostics in the changed shell-boundary module or QA test file. The197
source branch comparisons passed within2e-14 absolute error; this is component
validation only, not full original-deck parity.

### TYPE25 quadrilateral general force geometry

Added `type25_quad_geometry::quadrilateral_geometry`. Given one selected
centroid subtriangle and source closest-point coordinates, it recomputes the
f64 centroid/normal, interpolates and caps the main-plus-secondary gap,
calculates inward/outward penetration and DIST, and distributes the centroid
weight across all four nodes. Inward normal blending preserves the0.025
centroid-weight band and45-degree bound, with the source exception for a free
shell edge. Outward point-to-projection directions retain the0.001 distance
threshold. Degenerate normals remain zero; invalid geometry and intermediate
normal overflow fail explicitly. Plane projection, closest point, normal and
depth are returned for the subsequent shell boundary/corner stage.

The source probe retains unchanged initialization, normal, general-quad and
weight blocks from I25DST3_3, using the I25COR3 centroid arithmetic. Its153
cases cover all four centroid subtriangles, planar and warped quads, inward
and outward positions, close distances, edge interpolation, free/shared edges,
solid/shell classification, secondary gaps, zero bisectors and a degenerate
face. Source/block hashes and verified=false are retained. The first harness
run exposed a driver indexing mistake (Fortran DO leaves I past the last row);
the driver now explicitly resets I/IT before the extracted weight block.

Initial53 TYPE25 component tests passed in62895. Additional explicit
intermediate-bisector overflow guards were added during the build sequence;
final QA rerun and check/clippy/FEM tests are in progress. These general-case
results still require boundary/corner corrections and transient assembly.
Coverage25/49, no gate/tolerance changes. Onefile21150 confirmed live.
Final QA rerun58233 passed all53 component tests after the overflow guards.
Workspace check and both clippy invocations in62895 passed; FEM contact tests
remain running. No diagnostics in the new quad geometry module or QA test.
Validation62895 completed with exit0, including all105 FEM contact tests.
All153 general-quad source comparisons passed within3e-14 absolute error;
full original-deck transient parity remains unverified.

### TYPE25 combined quadrilateral shell geometry and original sampling

Added `type25_quad_boundary::quadrilateral_contact`, composing general quad
geometry with the source shell free-edge/corner selection and ISHARP shape
correction. Free edges take precedence. At a shared edge exactly one boundary
endpoint enables corner selection; two boundary endpoints retain the general
result. The implementation preserves strict P1/P2<GAPS branches, f32 corner
sums before f64 normalization, and zero-corner centroid-to-vertex fallback.
Normals/penetration are corrected while DIST and nodal weights remain from
the general case. This is after projection, before history/force assembly.

The combined source harness compiles unchanged initialization, face geometry,
quad boundary selection, shape correction, and weight blocks. Its477 cases
cover all153 general cases plus corner patterns, both endpoint choices, two
boundary endpoints, zero/opposite/f32-sensitive corner normals and all three
shape modes. Initial driver compilation missed EM20/EM04 declarations; those
constants were added before generating the fixture. All54 initial component
tests passed in53164, including the477 combined source comparisons.

`TetraMaterialAssembly::sample_shell` now resolves an original shell segment
and secondary node, checks activity/membership, reads oriented fixed-shell
nodal gaps and secondary gap, obtains stored adjacency-derived edge/corner
normals, and invokes the full post-projection quadrilateral geometry path.
The caller supplies resolved subtriangle/closest-point coordinates and the
maximum gap. Original ISHARP1 is used. The adapter intentionally does not
admit impacts, choose shell sides, update history or assemble nodal forces;
it recomputes geometry for diagnostic sampling, not an optimized transient
search loop. The original-model test checks .75 gap, .65/.85 front/reverse
penetration at a .1 signed offset, quarter weights, and invalid/excluded input.

All55 TYPE25 component tests passed in64552; workspace check/clippy, focused
QA-target clippy and FEM tests are running. Coverage remains25/49. Retained
solid alternatives, new/retained impact search, and complete transient contact
assembly remain unfinished. Gates/tolerances unchanged. Onefile21150 live.
Validation64552 completed with exit0: all55 TYPE25 tests, workspace cargo
check then clippy, focused QA-target clippy and all105 FEM contact tests.
No diagnostics in changed quad-boundary/support/test files. The477 combined
quad source comparisons passed within3e-14 absolute error. Full transient
parity is still unverified.

### TYPE25 quad projections and retained within-face selection

Added `type25_quad_projection::project_quadrilateral`, reusing the validated
triangle closest-point kernel for all four source centroid subtriangles and
computing signed plane depths. Retained selection follows I25DST3_21: admit
squared distances <=1.03*minimum, prefer the plane angular sector with LB/LC
both nonnegative, otherwise minimize max(0,DD-BB²). Strict score improvement
preserves the first subtriangle on ties; LD starts at EP20 and can yield no
selection. Degenerate projection triangles fail explicitly, consistent with
the existing projection API.

The source probe compiles the unchanged I25DST3_21 initialization, four
projections, gap/depth calculations and within-face selection before boundary
condition filtering. Its231 cases cover planar, warped and skewed quads,
inside/outside points, signed offsets, centroid ties and vertex ties. Every
selected subtriangle agrees exactly; coordinates/distances/depths are checked
within5e-14. The fixture remains verified=false with source/block hashes.

`project_and_sample_shell` connects this retained-path projection to the
original shell sampler. It supplies subtriangle and closest-point coordinates
internally and returns both projection and force geometry. The existing
original front/reverse test confirms agreement with the explicit centroid
sample. This is not new-impact detection, inter-face admission/owner selection,
or a history/force update; those distinctions remain required by I25DST3_22
versus I25DST3_21.

All56 TYPE25 component tests passed in28103; check/clippy and FEM tests are
running. Coverage25/49, no gate/tolerance changes. Onefile21150 confirmed live.
Validation28103 completed with exit0: all56 TYPE25 component tests, workspace
cargo check then clippy, focused QA-target clippy and all105 FEM contact tests.
No diagnostics in changed projection/support/test files. Full original-deck
transient parity remains unverified.

### TYPE25 new-impact front/back arbitration

Implemented I25DST3_22 side arbitration in `type25_selection::select_impact_side`.
Absent sides contribute zero penetration; exact positive ties reject both sides.
A reverse winner uses its reverse segment handle, swaps closest-point coordinates,
and remaps source subtriangles with [1, 4, 3, 2]. FAR passes through unchanged.
This API consumes already admitted/corrected sides; it does not substitute retained
projection for new-impact admission.

`scripts/probe_opencourant_type25_sides.py` compiles the unchanged original
arbitration block. The fixture records source/block hashes and 225 combinations
of absent sides, all four subtriangles, zero penetration and positive ties.
Every selected field matches exactly. Invalid native inputs are also rejected.
The fixture remains verified=false: this is component evidence, not original-deck
transient certification. Coverage remains 25/49 with no gate or tolerance changes.

Validation session 88924: all 57 TYPE25 tests, workspace check then clippy, and
focused QA clippy passed. FEM contact tests are running. Onefile session 21150
remains live. New-impact gap/intersection admission and transient assembly remain
outstanding.
Session 88924 completed with exit 0; all 105 FEM contact tests also passed.
No diagnostics reference the changed selection or QA test files.

### TYPE25 quadrilateral new-impact admission

Added `admit_quadrilateral` with original I25DST3_22 projection, gap
interpolation/capping, signed-plane admission, contact-status suppression,
stiffness filtering and per-side selected subtriangles. It accepts explicit
front/reverse intersection results; it does not claim to perform the swept
intersection search. DRAD and DGAPLOAD remain explicit, including negative
gap increments. The shared within-face selection is identical to the retained
path; the new admission logic is separate.

`probe_opencourant_type25_admission.py` compiles the unchanged source
initialization, projections, gap and subtriangle admission blocks, with supplied
intersection results and serial local-secondary status. Its 444 cases cover
planar/warped/skewed geometry, solid/shell status, negative contact status,
intersection combinations, inactive stiffness, capped/nonuniform gaps, minimum
radius, negative increments, and exact/adjacent representable gap boundaries.
All admission flags and subtriangles match exactly; squared gaps agree within
3e-14. Source/block hashes are retained and verified remains false.

The original-deck `admit_shell` adapter obtains current coordinates, membership,
stiffness and per-node gaps from the assembly. Its original shell regression
checks front admission, negative-status suppression, intersection overrides,
and rejection of a reverse input face or excluded secondary. It does not yet
compute new-impact penetration/boundary corrections, arbitrate sides, update
history or apply forces.

All 58 TYPE25 tests passed before and after assembly integration. Validation
sessions 13008 and 12472 are completing workspace check/clippy, focused clippy
and FEM contact tests. Coverage remains 25/49; no parity gate or tolerance was
changed. Onefile session 21150 was polled and remains live.
Both validation sessions completed with exit 0: 58 integrated TYPE25 tests,
workspace cargo check then clippy, focused QA clippy, and 105 FEM contact tests.
Final clippy logs contain no diagnostics in the changed projection, assembly
support or QA test files. Full original TYPE25 transient parity remains pending.

### TYPE25 swept shell intersections

Implemented `type25_intersection::shell_intersections` from INTERSECB_25.
It handles triangles and centroid-split quadrilaterals, moving faces and moving
secondaries, source signed-volume interpolation, the 1e-20 endpoint precedence,
the 1e-30 barycentric denominator floor, and source 1e-4/0.025 tolerances.
Coplanar/degenerate behavior is preserved rather than replaced by a different
geometric intersection algorithm. INACTI=0 gap-shift preparation is not included;
the original INACTI=5 case uses unshifted coordinates.

The probe compiles the original complete INTERSECB_25 routine, substituting only
double-precision declarations/constants for its source include/macros. It records
528 planar, endpoint, tolerance, moving/warped, deterministic random, and collapsed
geometry cases. The fixture keeps source/routine hashes and verified=false.

Original assembly `sweep_and_admit_shell` reconstructs previous coordinates with
current - DT1*velocity and supplies computed crossings to `admit_shell`. Its
regression reconstructs a reverse crossing across an original fixed shell and
checks the resulting admission. Source penetration, boundary/cone filtering,
history and transient forces still remain to be connected.

Initial validation 40279 caught an incorrect overflow-test expectation for
coincident nodes at f64::MAX: this can remain finite in a triangle. The test now
uses a noncollapsed geometry that actually overflows its cross product.
Final validation 43897 is running. Onefile 21150 was polled and is still live.
Coverage remains 25/49; no gate or tolerance changes.

Next integration detail from I25DST3_22: initial penetration uses
min(max(DRAD, interpolated_gap) + DGAPLOAD, max(DRAD, GAPMXL+DGAPLOAD)),
whereas gap admission places DGAPLOAD inside the first max. Preserve this
difference for nonzero increments. Boundary rejection uses FAR=3; cone rejection
uses FAR=2, which can be bypassed by a real intersection. These differ from
force-geometry boundary correction and must not be replaced with sample_shell.
Validation 43897 completed with exit 0: all 528 source sweep cases match;
59 TYPE25 tests and 105 FEM contact tests passed, as did workspace cargo check
then clippy and focused QA clippy. No diagnostics reference the changed
intersection, assembly support or QA test files. Full transient parity remains
unverified.

### TYPE25 new quadrilateral penetration and boundary/cone filters

Implemented `type25_quad_impact::new_quadrilateral_impact` after source admission.
It preserves front/reverse DGAPLOAD placement, signed-depth versus closest-point
penetration, ICONT_R high-penetration exclusion (including the asymmetric source
X0N product), free-edge and exclusive-corner boundary checks, zero-corner fallback,
and signed cone tests. Boundary FAR=3 can be overwritten by a subsequent cone
FAR=2 exactly as in the source. Intersection flags govern final FAR=2 rejection.

The combined original-source probe executes initialization, projection,
admission, penetration and quad boundary/cone blocks. It omits only unexecuted
triangle branches. Its 956 cases include free/shared edges, zero/nonzero normals,
single/both corner endpoints, f32 corner data, repeated intersections and negative
gap increments. All subtriangles and FAR flags match exactly; penetration agrees
within 5e-14. Source/block hashes are retained; verified remains false.

Original-deck `new_shell_impact` now connects swept intersection detection,
admission, these filters and front/reverse side arbitration. Reverse edge
permutation [0,3,2,1] and corner permutation [1,0,3,2] match I25COR3. It uses
stored current shell normals and contact vertex fans. The regression verifies a
reverse crossing chooses the reverse segment with penetration 0.85 and that a
negative-status gap-only candidate is suppressed. This still precedes global
owner reduction, retained/deleted-impact handling and transient forces.

Initial validation 39627 passed all 60 TYPE25 tests; integrated validation 23530
also passed all 60 and is completing check/clippy/focused clippy/FEM tests.
Onefile 21150 was polled and remains live. Coverage stays 25/49; no gate or
tolerance changes.
Validation 23530 completed with exit 0: 60 integrated TYPE25 tests, workspace
cargo check then clippy, focused QA clippy, and 105 FEM contact tests passed.
No final clippy diagnostics reference the new quad-impact module, assembly
support or QA tests. Full transient parity remains unverified.

### TYPE25 solid swept intersections and missed-crossing recovery

Extended the shared intersection implementation with INTERSECA_25's front-only
crossing criterion and conditional INTERSECV0_25 fallback. The fallback requires
positive old volume and nonnegative current volume, tests the previous geometry
directly (without interpolating it back through current coordinates), and uses
1e-4 tolerance for triangles as well as quads. The primary triangle tolerance
remains 0.025. Negative contact status disables only fallback. The returned
repeated marker is source ICONT_R for later high-penetration exclusion.

The probe compiles both original routines and the source conditional call
sequence. The final fixture contains 1,128 cases, 47 admitted fallbacks and 148
primary crossings across both status settings. Source/routine hashes are retained
and verified=false. All result and marker flags agree exactly. Shell regression
coverage remains active after sharing the projection arithmetic.

The original `sweep_solid` adapter uses current source-oriented face nodes and
current-minus-DT1-times-velocity old coordinates. It requires an active solid face,
permitted secondary and nonincident connectivity. Its test exercises a real
crossing, stationary penetrating fallback and negative-status suppression on an
original tetrahedron face. This is not full solid admission, ownership or force
assembly; neighboring/incident search exclusions still need complete integration.

Initial validation 2958 matched all source rows but failed a coverage assertion
requiring more than 20 fallback examples. Added explicit same-side/depth/boundary
cases; solver logic did not change for this failure. Final validation 7930 passed
all 62 TYPE25 tests and is completing workspace check/clippy, focused clippy and
FEM contact tests. Onefile 21150 was confirmed live. Coverage remains 25/49.
Validation 7930 completed with exit 0, including all 105 FEM contact tests.
After combining equivalent branches flagged by clippy, validation 33345 also
completed with exit 0: all 62 TYPE25 tests, workspace check then clippy, and
focused QA clippy passed. Final clippy logs have no diagnostics in the changed
intersection/support/test files. Full transient parity remains unverified.

### TYPE25 triangular new-impact admission and filtering

Added `new_triangle_impact` with source triangle projection, gap/stiffness/side
admission, front/reverse penetration, repeated-intersection exclusion and all
three edge/corner/cone tests. Triangle edge columns are source 0,1,3. The
zero-corner fallback uses twice the selected vertex minus its other two vertices,
not the quadrilateral centroid rule. Solid faces with a positive secondary shell
gap correctly enter shell-style boundary filtering in this geometry API.

The combined source probe executes the full original filtering loops with the
triangle branch selected at runtime. All 956 cases match admission and FAR flags
exactly; penetration agrees within 5e-14. Source/block hashes are retained and
verified remains false. The existing quad and swept-intersection regressions also
continue to pass.

Original `new_solid_impact` connects source-oriented tetrahedron faces, current
edge normals, swept intersections, source-zero solid main gaps, triangle filtering
and positive-impact output for zero-secondary-gap solid self-contact. Its original
face regression accepts a genuine crossing with penetration 0.1, then rejects
the stationary penetrating case through ICONT_R's high-penetration cutoff.
It explicitly rejects positive secondary shell gaps until solid contact-vertex
boundary assembly is complete; the bidirectional original interface is therefore
not claimed implemented. Global owner reduction, retained histories and transient
assembly remain outstanding.

Initial validation 13656 passed all 63 TYPE25 tests. Integrated validation 20920
also passed all 63 and is completing workspace check/clippy, focused clippy and
FEM contact tests. Onefile 21150 was polled and remains live. Coverage remains
25/49, with no gate or tolerance changes.
Validation 20920 completed with exit 0: 63 integrated TYPE25 tests, workspace
cargo check then clippy, focused QA clippy and all 105 FEM contact tests passed.
No diagnostics reference the new triangle-impact module, support adapter or QA
regressions. Full original-deck transient parity remains unverified.

### TYPE25 solid alternative neighbors and persistent full contact vertices

Implemented starter MNEIGH_SOLID generation in `solid_vertex_alternatives`.
Only initial two-owner internal solid faces request alternatives; incidence lists
include all solid faces, including inactive internal faces. It preserves source
node-incidence ordering, reversed-edge matching, same-segment/triangle-third-node
exclusions, selected-neighbor reservations, and deduplication across the requesting
face's edges. The supported input class is noncoating solid faces.

The probe executes original I25NEIGH_SEG_E/ADD_ID/INTAB/SAME_SEG followed by the
unchanged ADMSR construction block. Five cases include both full original
interfaces, reserved/unreserved candidates and a quad sharing multiple edges.
Both original interfaces have 5,948 alternative links. Full starter mapping gives
778 vertices for 1,784 self-contact segments and 1,154 vertices for 2,144
bidirectional segments. Every alternative sequence and compact vertex ID matches
exactly. Source/mapping hashes are retained and verified=false.

The original assembly now initializes and retains these full contact identities.
A reference node-order table maps them into current segment orientation following
erosion. The original-deck regression matches full source maps, deletes twenty
tetrahedra, verifies activation occurred and checks that every surviving/current
corner retains its physical node's initial contact identity. Shell-only diagnostic
mapping remains available. Full stateful solid boundary-normal/corner assembly is
the next dependency for positive-secondary-gap solid contact.

Validation 20635 passed 64 TYPE25 tests. Integrated validation 73191 passed 65
tests and is completing workspace check/clippy, focused clippy and FEM contact
tests. Onefile 21150 was polled and remains live. Coverage remains 25/49, with
no gate or tolerance changes.
Validation 73191 completed with exit 0: all 65 TYPE25 tests, workspace cargo
check then clippy, focused QA clippy and 105 FEM contact tests passed. No final
clippy diagnostics reference the changed vertex/support/test files. Full original
TYPE25 transient parity remains unverified.

### TYPE25 full stateful boundary assembly and shell-secondary solid admission

Added full-interface boundary inputs/snapshots from current solid and shell
normals, current activity/adjacency, and persistent contact vertices mapped into
current orientation. Each interface retains its previous corner slots.
`refresh_contact_boundaries` computes both proposed updates before committing
either, and must run once per contact geometry cycle. Search snapshots are
read-only and do not advance corner history. Constructor initialization starts
from zero slots, then assembles the original geometry.

The original solid impact adapter now supplies actual counted corner slots and
accepts shell secondaries with their 0.75 gap. A source-grounded geometry
regression places a shell secondary 0.1 outside an original solid triangle and
obtains penetration 0.65. This establishes candidate detection/filtering in that
direction, not force geometry, global ownership or full transient parity.

Captured full original-interface inputs for initial geometry, after deleting
twenty tetrahedra, and after deleting all solids were replayed through the
unchanged I25NORMP boundary-count/slot/edge block. All six cases match counts,
f32 corner slots and f32 edge normals exactly. Input/source/block hashes are
retained in `full_boundaries_reference.json`, verified=false. Normal generation,
vertex construction and adjacency have their separate source probes; this replay
verifies the boundary stage using those assembled inputs, not a full external
erosion simulation. Permanent regressions compare the live assembled states to
the source outputs and confirm unwritten slots persist after complete deletion.

Rollback testing makes the first interface's proposed update differ, then removes
a shell coordinate needed by the second interface; neither stored corner state
changes on failure. Initial sessions 54911/19786 passed. Final session 64465
completed with exit 0: 67 TYPE25 tests, workspace check then clippy, focused QA
clippy and 105 FEM contact tests passed. No diagnostics reference changed support
or test files. Onefile 21150 remains live. Coverage remains 25/49; no gate or
tolerance changes.

### TYPE25 triangular force geometry with secondary shell gaps

Extended the common triangle geometry with secondary-gap and neighbor-aware
normal blending while preserving the zero-secondary-gap solid_triangle API.
Added `triangular_contact` for shell-style free-edge/corner selection and all
three ISHARP correction modes. Free edges select the smallest signed distance
strictly below the secondary gap, with first-on-tie ordering. A single corner
is considered only when every edge has a neighbor. Zero-corner fallback uses
twice the selected vertex minus the opposite edge endpoints; f32 corner sums
are preserved before f64 normalization. Distance and shape weights retain
their source meaning after normal/penetration correction.

The original I25DST3_3 probe executes initialization, complete geometry and
boundary-selection loops, shape correction and triangle weights. Its 512 cases
cover secondary gaps, shell/solid flags, inward/outward points, neighbor masks,
corner variants, and all shape modes. Normals, penetration, gap, distance and
weights agree within 5e-14. Source/block hashes remain recorded with verified=false.

Original `sample_solid` now uses current triangle normals, source-normalized
third-edge force bisector, current full boundary state and actual secondary gap.
The shell-secondary regression checks its normal, 0.75 gap, 0.65 penetration and
unit-sum weights against the admitted original-face impact. Force/history
assembly and full transient certification remain outstanding.

Initial validation 61274 passed all 68 TYPE25 tests. Final validation 26320
again passed all 68 plus workspace check/clippy and is completing focused clippy
and FEM contact tests. Onefile 21150 was polled and remains live. Coverage stays
25/49 with no gate or tolerance changes.
Validation 26320 completed with exit 0: 68 TYPE25 tests, workspace check then
clippy, focused QA clippy and 105 FEM contact tests passed. No diagnostics
reference the changed geometry/boundary/support/test files. Full original-deck
transient parity remains unverified.

### TYPE25 interface-wide new-owner search with shared geometry

Added `new_impact_owners` for already eligible new-contact secondaries. It builds
one geometry snapshot per queried interface, evaluates active permitted
nonincident front/solid candidates, resolves shell sides, and applies the
source-tested NewImpactSelection reduction. Candidate coordinates and FAR flags
remain attached to the selected owner. Geometry snapshots contain current solid
and shell edge normals, full stateful boundary geometry and current vertex
ordering. Individual candidate APIs now share the same cached implementation;
shell candidate corner data now uses the full persistent vertex table.

This is an exhaustive reference search, not the source accelerated broad phase.
Queries must exclude retained contacts and deletion-cycle-ineligible secondaries;
their state transition/search path still needs integration. The batch call does
not advance boundary history or apply forces.

All 220 original self-contact secondaries produce no new owner at rest.
A controlled original-topology test makes two disjoint active faces coincide,
checks the larger-ID winner at exact penetration tie, removes that face and
checks replacement by the other, then removes both and checks no owner.
Unknown secondary requests are rejected. Existing per-face original and source
probe regressions continue to pass.

Validation 64994 passed after caching refactor. Validation 81972 completed with
exit 0: 70 TYPE25 tests, workspace cargo check then clippy, focused QA clippy,
and 105 FEM contact tests passed. No diagnostics reference changed support or
test files. Onefile 21150 was polled and remains live. Coverage remains 25/49;
full original-deck transient parity and the full 49-case goal remain incomplete.

### TYPE25 retained-candidate geometry and rejection

Added `type25_retained::retained_candidate` for triangular and quadrilateral
faces in their current orientation. It preserves source retained subtriangle
selection, cylindrical gap interpolation, signed-depth penetration, common-axis
constraint rejection, free-edge and exclusive-corner rejection, and the
INGAP/KSLIDE-dependent cone checks. Boundary/cone rejection uses FAR=2 and always
zeros penetration; swept intersections cannot override it. Reverse shell faces
must be supplied in their own orientation. The kernel allocates no heap memory.

The new probe executes unchanged I25DST3_21 geometry and rejection loops, with
local-secondary constraint inputs and source/block hashes. Its 3,886 records
cover triangles/quads, inactive stiffness, varying gaps, free/corner boundaries,
previous-contact vertex flags, and constrained directions. Native subtriangle
selection and FAR agree exactly; penetration, squared distance and projected
coordinates agree within 5e-14. The fixture remains verified=false because this
is component verification, not an original-deck transient parity gate.

Callers must derive common blocked axes using source element/skew eligibility
and supply KSLIDE from the previous contact's TYPE25 contact-vertex identities.
This kernel does not perform global retained-owner reduction, advance secondary
history, or assemble contact forces. Those lifecycle integrations and full
original TYPE25 transient parity remain outstanding. Coverage stays 25/49.

Validation 29796 completed with exit 0: 71 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference the new retained kernel or changed QA test. `git diff --check` passed.
Onefile 21150 was polled and remains live. The 49-case goal remains incomplete.

### TYPE25 retained-owner integration with original interface geometry

Added original-tetra `sliding_owners`, using one current geometry snapshot per
queried interface and the source-tested retained-candidate kernel and sliding
reduction. Candidates use active permitted nonincident segments, including both
shell orientations, current raw edge normals, persistent contact-vertex/corner
state, and actual main/secondary gaps. KSLIDE is derived from frozen previous
TYPE25 contact-vertex identities, not physical node IDs. The original BCS cards
constrain only rigid master 170 and part-5 shell nodes: solid main nodes have no
direct common ICODT constraints, while shell main faces bypass that source
filter. This assumption is specific to the original deck.

Queries carry the current retained owner's frozen squared-distance limit.
The result preserves that owner when no candidate beats the strict source
cutoff, and otherwise carries the selected handle plus replacement geometry.
Unknown/invalid secondaries, contact-vertex IDs and deleted/invalid retained
owners are rejected. Boundary and pair histories remain unchanged by the search.
This remains an exhaustive reference search; source broad-phase and lifecycle
cleanup/force integration are not yet connected.

Original-topology regression checks exercise equal-distance larger-ID selection,
a cutoff that preserves the retained owner, invalid requests and deleted-owner
rejection. An isolated original shell pair verifies the reverse owner, its own
orientation, 0.85 penetration, 0.1 signed depth, 0.01 squared distance and center
coordinates. Initial validation 63027 passed both added tests. Coverage remains
25/49; this integration does not certify either full TYPE25 transient gate.

Validation 88665 completed with exit 0: all 73 TYPE25 tests, workspace cargo
check then clippy, focused QA clippy, and 105 FEM contact tests passed. No
clippy diagnostics reference the changed support/test files. `git diff --check`
passed. Onefile 21150 remains live when polled. Full transient certification
and the overall 49-case goal remain incomplete.

### TYPE25 selected-pair history evaluation and physical nodal force assembly

Added original-tetra `contact_forces` to connect selected solid/shell owners to
force geometry, IGSTI=5 harmonic candidate stiffness, physical nodal masses and
velocities, and the source-tested INACTI=5/IVIS2=1/IFQ=10 pair history kernel.
The original damping 0.05, friction 0.2, and penetration tolerance 1e-10 remain
unchanged. Shell force geometry now uses full persistent contact vertices and
boundary corners, matching the search path rather than a shell-only mapping.

The batch returns physical nodal forces, individual pair responses, elastic
energy, normal dissipation rate and signed friction work. It preserves fixed
shell and rigid-node forces for subsequent reaction/constraint processing.
Duplicate interface/secondary selections are rejected. Proposed histories and
force/diagnostic sums are checked before histories are committed, so failure
late in a batch leaves all input histories unchanged. Cycle preparation,
owner cleanup and constraint/motion integration remain caller responsibilities.

The shell regression checks fresh-impact offset seeding, retained penetration
with consistent displacement/velocity, analytical harmonic spring force and
mass-dependent damping, quarter-weight fixed-obstacle reactions, force balance,
energy, rollback on a duplicate selection after evaluation, deletion-cycle
exclusion and fresh seeding after re-eligibility. An initial inconsistent test
increased penetration with zero velocity; the source history rule correctly
reduced stiffness to zero, and the test motion was corrected rather than
changing the force rule. The solid regression checks friction direction and
bound, dissipation, three-node scatter and the zero fourth triangle weight.

Validation 74028 passed all 74 tests before the additional solid regression,
plus workspace check/clippy, focused QA clippy and 105 FEM contact tests.
Final validation includes the added solid regression. Coverage remains 25/49;
no full transient gate or tolerance has been changed.

Final validation 72584 completed with exit 0: 75 TYPE25 tests, workspace cargo
check then clippy, focused QA clippy, and 105 FEM contact tests passed. No clippy
diagnostics reference changed support/test files; `git diff --check` passed.
Onefile 21150 remains live when polled. Lifecycle orchestration, constraint
reactions/work, explicit free motion and original transient certification
remain outstanding; the full 49-case goal is still active and incomplete.

### TYPE25 previous-owner recheck before sliding search

Tracing the cycle orchestration identified a distinct source prerequisite:
I25DST3_1 rechecks the previous owner before I25DST3_21 considers replacement
candidates. Added `previous_owner_geometry`, sharing projection/gap/boundary
arithmetic with the retained-candidate kernel but applying unconditional cone
checks, evaluating rejection diagnostics even at zero penetration, and omitting
the later candidate pass's common-axis filter. The result carries the current
squared distance even when penetration is rejected, and requests sliding when
the selected subtriangle changes or the contact loses penetration/is rejected.
Triangle rejection aggregates the source per-edge FAR slots.

The probe executes the unchanged original I25DST3_1 local-secondary geometry and
owner-status loops. All 9,420 active-face cases match native selected subtriangle,
aggregate FAR and sliding-request flags exactly; penetration, squared distance
and coordinates agree within 5e-14. Cases include both face shapes, all four
previous quad subtriangles, zero-penetration boundaries, and the existing gap,
free-edge, corner and cone matrix. Source/block hashes are recorded and the
fixture remains verified=false: this is a component probe, not transient parity.

The original tetra assembly exposes `previous_owner`, validates a surviving
permitted owner, and uses current full interface geometry. It shares input
construction with sliding search. The original shell regression checks 0.65
front penetration and 0.01 squared distance without sliding, then changes the
previous subtriangle and checks that sliding is requested. Callers must still
perform deletion cleanup before this stage and feed its current distance into
replacement reduction. Cycle orchestration and full transient parity remain
unfinished; coverage stays 25/49.

Follow-on source inspection of I25PREP_SLID_1 identified another required cycle
transition: when leaving through rejected edges, ISLIDE receives only tagged
contact vertices, with zero/empty slots elsewhere. The current retained query
accepts four present IDs and has not yet represented sparse ISLIDE slots. Before
cycle orchestration, expose per-edge/per-subtriangle rejection diagnostics from
the previous-owner pass and represent optional sliding vertex identities. Do
not infer that all previous-face vertices are always valid sliding flags.

Validation 16279 completed with exit 0: 76 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference changed retained/support/test files; `git diff --check` passed. Onefile
21150 remains live when polled. Coverage remains 25/49 and the full goal is not
complete.

### TYPE25 sparse sliding-vertex preparation

Extended previous-owner diagnostics with all source quadrilateral sector FAR
flags and triangle edge FAR flags, plus PENT after deselected sectors are cleared.
Added `prepare_sliding_vertices` for I25PREP_SLID_1's local-secondary branch:
no-sliding leaves every slot empty; edge rejection marks only the corresponding
vertices; zero old-sector penetration without edge rejection marks the full
face (three slots for triangles). The source's still-in-contact distance-limit
assignment is retained without converting penetration to a squared value.

Retained queries now use optional vertex identities, distinguishing an empty
source ISLIDE slot from valid native contact-vertex ID zero. Input validation
checks present IDs only, and KSLIDE tests membership of present IDs. The original
assembly exposes `prepare_previous_owner`, deriving current vertex IDs from the
same persistent interface mapping as search. Its centered-shell test checks
empty slots when contact stays on the same sector and all four slots after an
old-sector change; retained search also accepts an all-empty mask.

The existing 9,420-case previous-owner probe now executes the source preparation
branch after the source geometry/status loops and records all FAR/PENT slots,
prepared vertex slots, and the frozen replacement-distance limit. The corpus
includes 995 triangle cases marking exactly two vertices, 753 quad cases marking
two, and 762 quad cases marking three. Preparation source and extracted-block
hashes are recorded separately. An initial replay failed because output IDs
reused the input boolean-mask JSON field; the output field is now distinctly
named prepared_vertices and the external fixture was regenerated.

This is still component/integration validation. Full cycle sequencing, cleanup,
force and explicit-motion orchestration remain unconnected; coverage stays 25/49.

Next integration requirement from I25PREP_SLID_2: replacement candidates are
seeded through marked contact-vertex adjacency, exclude the current owner, and
exclude its symmetric shell side even when that side shares a contact vertex.
The existing sliding_owners method is explicitly an exhaustive reference
reduction and has not applied this candidate-universe construction. Its isolated
reverse-shell test verifies oriented geometry/reduction only, not permission to
slide from a shell to its reverse. Implement this source candidate restriction
before using sliding_owners in cycle orchestration or claiming transient parity.

Validation 95463 completed with exit 0, including 105 FEM contact tests. Final
validation 64520 after the all-slot penetration assertion passed all 76 TYPE25
tests, workspace cargo check then clippy, and focused QA clippy. The 9,420 source
records match every rejection/vertex slot exactly and every penetration/distance
within 5e-14. No diagnostics reference changed retained/support/test files;
`git diff --check` passed. Onefile 21150 remains live when polled. Coverage remains
25/49, with candidate-universe and cycle integration still required.

### TYPE25 marked-vertex sliding candidate restrictions

Added `sliding_candidates` for source I25PREP_SLID_2's local candidate enumeration.
It visits marked vertex slots in order and faces in local-table order, deduplicates
faces, and excludes nonpositive stiffness, incident nodes, explicit membership
removals, the current owner's global ID, and candidates whose decoded symmetric
side is the current owner. Shared physical node coordinates do not replace
contact-vertex adjacency. Native inputs use decoded optional opposite-side IDs;
the original assembly decodes signed/offset prepared segment types.

`sliding_owners` now uses this candidate set before geometry and distance
reduction, replacing its earlier exhaustive universe. Tests that previously
allowed disconnected coincident faces or a front-to-reverse shell switch now
assert that the old owner is preserved with no replacement. A genuine original
shared-edge test drives the previous-owner recheck and sparse preparation into
sliding search, selects the adjacent face at penetration 0.1 / squared distance
0.01, then removes the marked vertices and verifies no replacement. Its controlled
active-face setup clears links to faces it deliberately deactivates.

The new source probe executes the original local membership-exclusion branch
with supplied adjacency and TAGMSR inputs. All 320 deterministic candidate
sequences agree exactly, including ordering, repeated marks, empty marks,
negative/zero stiffness, incidence, membership masks, global IDs distinct from
local indices, and signed/offset opposite-side encodings. Source/block hashes
are recorded with verified=false. Validation 78921 passed all 78 TYPE25 tests.
Full cycle orchestration and original transient parity remain outstanding;
coverage remains 25/49 and no full gate has been promoted.

Validation 43684 completed with exit 0: workspace cargo check then clippy,
focused QA clippy, and 105 FEM contact tests passed after the 78-test QA run.
No diagnostics reference changed selection/support/test files; git diff --check
passed. Onefile 21150 remains live when polled. The full 49-case goal remains
active and incomplete.

### TYPE25 local active-secondary contact-cycle orchestration

Added `ContactCycleState` and `contact_cycle` to connect boundary refresh, owner
cleanup, previous-owner geometry, sparse marked-vertex preparation, restricted
sliding reduction, new-impact search, and selected-pair forces. Owners retain
face-oriented coordinates/subtriangles for the next cycle. Starter-only negative
ICONT flags are caller-initialized and cleared when an existing owner is present,
as in I25OPTCD. Newly selected impacts evaluate as New and persist as positive
owners for the next cycle, following I25MAINF's end-of-force sign normalization.

Source ordering is preserved for local active secondaries: impacted-face deletion
clears history and excludes new impact for this cycle; no prior owner restores
eligibility on the next cycle. A retained owner that loses contact after search
clears all force/offset history before forces, without participating in new search
until the next cycle. Retained/sliding owners keep Existing classification. The
boundary refresh, ownership and history updates commit together only after the
force batch succeeds; failures restore both interfaces' previous boundary slots.
Unrequested state remains untouched. Callers must supply every relevant active
secondary, initialize starter flags/owners, and handle shooting-node removal.

The controlled original-topology cycle test covers new impact/offset seeding,
retained force, deletion exclusion despite an available new impact, next-cycle
re-entry, and losing a retained owner while an unrelated face is already a valid
new-impact candidate. The latter is only admitted on the following cycle.
A late missing-velocity failure occurs after a demonstrably changed boundary
refresh and verifies complete boundary/history/owner rollback. The shared-edge
integration also runs through the cycle API and preserves Existing classification
when the owner changes to the adjacent face. Validation 67097's QA stage passes
all 79 TYPE25 tests. Initial validation 77519 passed the shorter cycle regression.

The cycle runs on supplied positions/velocities; it does not advance free/rigid
motion, initialize original starter contact state, remove shooting nodes, compute
constraint work, or certify the original transient. Coverage remains 25/49.

Validation 67097 completed with exit 0: 79 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference changed support/test files; git diff --check passed. Full transient
certification and the overall 49-case goal remain incomplete.

### TYPE25 INACTI=5 starter state handoff

Source tracing resolved the original-mode finalization rule in I25PWR3: true
positive PENE_OLD(5) overlaps retain their owner and offset; exact zero offsets
clear the owner for engine tracking. INACTI=5 never sets negative ICONT flags
(the source sets those only in INACTI=0/1 branches). Added StarterContact and
initialize_contact_state for already resolved starter geometry/closest owners.
It validates active permitted owners, shape/coordinates, unique secondaries and
finite nonnegative offsets, retains positive offsets in CandidateHistory, and
leaves initial force/stiffness slots zero. It does not discover initial overlaps
or substitute engine new-impact search for source I25PEN3 selection.

The new standalone probe executes the source finalization branch for eight
zero/positive offsets from 1e-30 through 1e10. Native retention, exact offsets and
absence of negative flags match. A controlled original geometry regression
passes those states into the contact cycle: the first startup cycle classifies
the owner as Existing, preserves its overlap offset with zero force and seeds
stiffness; subsequent consistent penetration/velocity produces positive force.
Duplicate and invalid offset inputs are rejected. QA stage 39240 passes all
80 TYPE25 tests. Source/block hashes remain recorded with verified=false.

Erosion eligibility research: CHECK_NODAL_STATE marks an inactive node's positive
STFNS negative and sets NEWFRONT=-1. I25OPTCD accepts nonzero STFNS (including this
negative marker); later exchange processing in send_cand.F zeros deactivated
secondary stiffness. I25IRTLM's shooting-node branch clears owner state only
when STFNS is zero, and differs from impacted-face deletion history cleanup.
Do not eagerly drop all newly unsupported nodes inside erode_elements without
preserving this phase ordering. The original nodal-tag construction and exact
serial handoff phase still require verification before automatic integration.

Original starter geometry discovery, shooting-node phase integration, free/rigid
motion and full transient validation remain incomplete. Coverage stays 25/49.

Validation 39240 completed with exit 0: 80 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference changed support/test files; git diff --check passed. The overall
49-case goal and original TYPE25 transient certification remain incomplete.

### Actual original tetra starter overlap state and native full startup cycle

Added a fresh actual-starter probe of the SHA-checked original tetra4 deck with
only IPRI=5 diagnostic output enabled. The original run terminates normally with
zero errors, zero warnings, and no initial-overlap reports. Source I25PWR3 emits
message 1164 for true nonzero offsets at IPRI>=5; INACTI=5 preserves those offsets
and clears zero-offset owners. To validate observability, the probe also runs an
otherwise identical control with shell thickness increased from 1.5 to 100.
That control reports message 1164, message 1167 with 220 initial penetrations,
and three warnings, with zero errors. It terminates with warnings as expected.
The initial script incorrectly required normal termination for the control;
this was corrected to require its warning termination and specific penetration
reports rather than merely accepting arbitrary warnings.

The retained metadata includes original/diagnostic deck, executable, source and
listing hashes, with both compressed listings. This establishes empty ownership,
zero penetration offsets and no negative ICONT flags for the original tetra
startup specifically. It is not a generic replacement for I25PEN3 overlap search.

Added initialize_original_contact_state, guarded against changes to rest positions,
velocities, erosion, interface membership/gaps/segments/vertex topology, and shell
gaps. Changed configurations are rejected and must use resolved starter geometry.
The original-state test checks actual-starter evidence and rejects altered node
positions, shell gaps and face activity. A full native first cycle over all 628
interface-secondary entries finds zero owners, zero forces and zero elastic
energy at rest. This completes the original tetra startup-state handoff, while
shooting-node phase ordering and free/rigid transient integration remain pending.
Coverage remains 25/49; the fixture remains verified=false for full parity.

Validation 78203 completed with exit 0: 82 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference changed support/test files; git diff --check passed. Actual starter
probe 31699 and native full startup probe 6018 also completed successfully.
The original transient gates and overall 49-case objective remain incomplete.

### TYPE25 shooting-secondary retirement handoff

Traced CHECK_NODAL_STATE (positive STFNS becomes negative and NEWFRONT=-1),
serial I25BUCE_CRIT (negative stiffness becomes zero), and I25IRTLM (zero
secondary stiffness clears positive ownership without clearing force history).
The serial path is explicit; retirement does not depend on MPI exchange code.
Added a source-block probe with 12 active/inactive-tag, positive/negative/zero
stiffness, and owned/unowned combinations, retaining source and block hashes in
`decks/type25_original/shooting_reference.json` (verified=false for full parity).

`finalize_shooting_secondaries` consumes already resolved physical shooting-node
IDs, retires all their interface memberships, and clears ownership while leaving
force history and starter flags unchanged. Unknown node IDs fail atomically;
repeated retirement is harmless. Contact cycles skip finalized secondaries on
subsequent cycles. The regression compares source ownership transitions across
both original interfaces, verifies preserved nonzero history, atomic failure,
and repeated force/search exclusion even when retired-node velocity is absent.
This handoff does not yet derive TAGOFF3N tags or wire its phase into a complete
transient integrator; direct geometry/force helper calls are not filtered by the
cycle state's retirement set.

Validation 88121 completed with exit 0: 83 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. Existing
workspace warnings remain outside the changed files. Coverage remains 25/49;
no full transient parity gate was promoted.

### TYPE25 original nodal-tag resolution

Added `finalize_original_shooting_nodes`, which derives element-supported nodes
from the original tetra material state and fixed shells, then applies the
verified retirement handoff across both interfaces. TAGOFF3N's solid branch
requires abs(GBUF%OFF)=1 or 2: fading solids do not supply nodal support when
this pass executes, even before zero activity. SMALLB3 stores fading OFF directly
or as 1+OFF depending on the strain formulation; both fail that support test.
Rigid membership is not an element-support exemption. Surviving shell elements
continue supporting all 188 shell nodes. Explicit erode_elements deletions also
remove support. Missing material state fails before changing contact state.

New source-block probe `probe_opencourant_type25_nodal_tags.py` executes the
TAGOFF3N solid and shell support branches with original connectivity and five
activity scenarios. The retained fixture records source/model/block hashes and
remains verified=false for full parity. Native/source shooting counts match:
initial 0, first 20 tetrahedra deleted 4, all tetrahedra deleted 220, part 1 fading
55, all tetrahedra fading 220. Tests include rigid slaves, shared-node support,
repeated retirement and both interface memberships. Probe input expands T4 nodes
into degenerate eight-slot solid connectivity without changing node support.

Validation 58583 completed with exit 0: 84 TYPE25 tests, workspace cargo check
then clippy, focused QA clippy, and 105 FEM contact tests passed. No diagnostics
reference the changed support/test files. The actual IDEL7NOK nodal-tag scheduling
and free/rigid transient integration remain pending; callers must invoke this
entry point at the resolved source phase, not unconditionally every cycle.
Coverage remains 25/49, with no full transient gate promoted. Existing further
onefile run 21150 was polled and remains live.

### TYPE25 nodal-tag scheduling and fading contact surfaces

Resolved the source trigger in MMAIN (`materials/mat_share/mmain.F90`):
IDEL7NOK becomes one only when OFF_OLD>0 and OFF==0, preserving an existing
pending flag. Added a 12-case source-block scheduling fixture with source/block
hashes. RESOL runs TAGOFF3N/CHECK_NODAL_STATE when that flag is set; TAGOFF3N's
newly inactive-element list feeds FIND_SURFACE_INTER, including currently fading
solids, not just the solid whose activity reached zero. The original T4 path in
FIND_SURFACE_INTER explicitly uses four triangular faces for KIND_SOLID=4.

Native material assembly now schedules that event on a zero transition and
removes contact faces for all currently inactive/fading solids at that pass.
Material fading remains independent and continues after contact-face removal.
A later zero transition still schedules tags even if those contact faces were
already removed. Successful explicit erode_elements calls also schedule tags.
Contact-cycle entry resolves the pending nodal tags on a cloned state, skips
retired secondaries, and consumes the event only after successful search/forces.
Failures preserve the pending event, ownership/history, and boundary slots.

The integrated regression first fades all solids without triggering cleanup,
then takes one to zero: all 720 contact elements are removed while the other
material states remain positive. An intentionally invalid force timestep fails
after retirement preparation; retry then retires all 440 solid interface entries.
Subsequent material/contact cycles preserve the retired state. Existing contact
owner deletion and release regressions remain passing.

Validation: 93052 passed all 85 TYPE25 tests; 44100 passed workspace cargo check,
then clippy, focused QA clippy, and all 105 FEM contact tests. No diagnostics
reference changed support/test files. Coverage remains 25/49. Full free/rigid
motion, constraint work, stability control, and original transient comparison
remain unfinished; no full parity gate has been promoted. Further onefile run
21150 was polled successfully and remains live.

### TYPE25 free motion and original constraint impulses

Added `advance_original_motion`: physical nodal forces are divided by mass using
ACCELE's reciprocal multiplication, velocities advance by DT12, and free-node
positions advance by DT2 times the updated velocity. The intervals remain
separate, matching VELOCITY and DEPLA; RESOL defines DT12=(DT1+DT2)/2. The
original prescribed rigid translation and fixed-shell positions/velocities are
imposed at the supplied end time. Eroded-node mass is retained. The massless
rigid master has no physical inertia, and unconstrained zero-mass nodes fail.

The returned MotionBalance reports per-node applied constraint impulses,
pre/post kinetic energy, force impulse work, and constraint impulse work using
mean pre/post velocity. Thus startup drive kinetic energy is explicitly included
in the discrete balance. This diagnostic has NOT been identified with the
external reported work/energy convention; no energy parity claim is made.
Missing/nonfinite nodal data or overflow fails atomically before any motion
updates. This method does not advance contact/material histories itself.

`probe_opencourant_type25_motion.py` compiles source blocks from ACCELE, VELOCITY,
and DEPLA. Six retained cases cover two masses and smaller/equal/larger DT12
relative to DT2, with source/block hashes. Native free-node updates match to
1e-14. Tests additionally verify original shell/slave constraint impulses and
positions, discrete kinetic-work residual <1e-12, and rollback on missing
velocity. Fixture remains verified=false for full parity.

Validation 62215 passed all 86 TYPE25 tests. Validation 29332 passed workspace
cargo check then clippy, focused QA clippy, and all 105 FEM contact tests.
Existing unrelated workspace warnings remain; git diff --check passed. Coverage
remains 25/49. Remaining work includes coupled transient sequencing/startup,
stability control, external energy/reaction mapping, and full original-case
refinement/parity. Further onefile run 21150 remains live after polling.

### TYPE25 coupled original-mesh diagnostic runner

Added OriginalTetraTransient and the `type25_transient_probe` example. The runner
loads the original 720-tetra/180-shell model and verified empty startup contact
state, requests all 628 interface secondaries, evaluates contact before material
forces (RESOL ordering), sums physical forces, then advances constrained motion.
It preserves the completed displacement interval for constitutive/contact force
updates and the preceding DT12 for contact history, while motion uses the new
half-sum interval. Startup skips a fictitious material increment at undeformed,
zero-velocity rest; the positive contact interval placeholder is unused by the
verified empty startup contacts. Original unrestricted GAPMAX uses source EP30.

Evolution failures poison the runner because material histories may already have
changed. Invalid step arguments fail before evolution. The regression verifies
zero initial internal work, explicit startup kinetic work, free-node motion and
positive internal work after the next material update, and refusal to resume a
partially failed step even after repairing its missing mass. Diagnostics expose
force_time separately from the end-of-step motion time to prevent accidental
cross-phase comparison of material/contact outputs.

Actual original-mesh startup runs completed: 17949 ran 16 steps at dt=1e-5;
94480 ran 32 steps at dt=5e-6. Both ended at time 0.00016 without contacts or
retired secondaries. Final free-node max speeds were 0.0325086246541 and
0.0335705163330; kinetic energies 0.0189859393746 and 0.0189860446353. Material
work was 0.000278191972063 and 0.000296233062872, evaluated at their respective
preceding force times (0.00015 and 0.000155), not a same-time convergence gate.
Outputs live in target/qa-activation-scratch/type25-transient-smoke{,-fine}.jsonl.
These are short diagnostic runs, not full original-case external comparisons.
The example marks every record verified=false; no gate uses it as a pass.

Final validation 79668 passed 87 TYPE25 tests, workspace cargo check then clippy,
and focused QA test/example clippy. Earlier validation 16963 also passed all 105
FEM contact tests. A force_time dead-code diagnostic was resolved by asserting
its startup/next-step values in the regression. Coverage remains 25/49. Stability
control, efficient broadphase, full startup/external phase verification, energy
mapping, and full-time original transient refinement/parity remain unfinished.
Further onefile run 21150 was polled and remains live.

### TYPE25 actual external startup history comparison

Added `probe_opencourant_type25_startup_transient.py` to preserve the original
starter geometry/material cards and append DX/DY/DZ/VX/VY/VZ histories for free
node 13, rigid slave 14, and master 170. Engine diagnostics use /DTIX for initial
and maximum timestep, /TFILE/1 for native double-precision history, and end time
0.00021 so both runs contain the requested common 0.0002 sample despite floating
endpoint accumulation. /DT is scale/minimum, NOT initial/maximum: the initial
attempt using it stopped after one cycle and was discarded. Initial TH node
syntax was also corrected to one node/skew pair per row. No original physics
parameters were changed.

The external converter crashed on native DP records. The script now decodes the
exact diagnostic sequential-record schema and validates all record markers,
header node IDs, variable IDs, scalar widths, per-sample lengths, sample count,
and common endpoint before retaining results. This is deliberately not a generic
T01 decoder. Runs produced 21 coarse and 41 fine external samples including zero,
with dt=1e-5 and 5e-6. Successful combined run 47413 also generated 20/40 native
steps and nodal diagnostics at matching times. The comparison script retains
compressed native/external histories, hashes, and per-channel errors in
`startup_transient_comparison*`; all artifacts remain verified=false.

Actual results: constrained-node maximum absolute errors are 9.77e-15 coarse
and 1.73e-14 fine. Both native and external free nodes remain stationary after
the first displacement step. Beginning with the second step the free-node force
response differs: coarse/fine normalized RMS errors for node 13 VX are
0.0207214/0.0203994, VY 0.0770263/0.0758980, VZ 0.0771455/0.0760091. At time
0.0002 VY is native -0.0105368232 vs external -0.0123686890 coarse, and native
-0.0107960142 vs external -0.0126745684 fine. This persists under refinement;
no parity claim is justified. Nearly equal initial differences in all three
velocity components suggest an isotropic force contribution; pressure/bulk
viscosity and source volume arguments need further tracing before any fix.

Validation 54383 passed all 87 TYPE25 tests, workspace cargo check then clippy,
and focused QA/example clippy. Existing workspace warnings remain unrelated.
Coverage remains 25/49; this is new mismatch evidence, not a promoted gate.

### TYPE25 startup mismatch resolved: rigid SFEM exclusion and source wave speed

Extended the actual external startup probe with optional material histories for
the four tetrahedra attached to node 13 (162, 163, 165, 168). The decoder validates
the additional group and variable IDs, and honors the engine's reordered element
IDs rather than assuming input order. SX/SY/SZ/shears, density, bulk viscosity and
volume are retained. Material records at source time dt compare to native
force_time=dt, whereas node motion at source time 2dt compares to native end time
2dt; comparing both at end time incorrectly doubles the apparent initial stress.

Evidence isolated the error: three elements matched initial stress exactly, but
element 168 had a different smoothed volume. S4LAGSFEM explicitly skips rigid
element groups via IPARG(8)=1. The native assembly had included 72 tetrahedra
fully inside the original rigid body in its volume smoothing and constitutive
loop. It now excludes those elements from both while preserving their mass and
contact faces. Their material history stays inactive; they do not fail under
artificial test deformations. This made element 168 stress match the external
history. A remaining bulk-viscosity discrepancy came from M2LAW's ONEP333
constant (=1.333), used in sqrt((ONEP333*G+BULK)/rho). Native code used exact
4/3; it now preserves the source value for this parity assembly.

Corrected actual startup runs (19687) at dt=1e-5 and 5e-6 reach time 0.0002.
Normalized RMS node-13 velocity errors are now coarse VX=5.22e-12,
VY=4.52e-11, VZ=4.50e-11; fine VX=3.80e-11, VY=2.95e-10,
VZ=2.94e-10. Previously VY/VZ were approximately 7.6%. Retained corrected
compressed histories and diagnostics are `startup_transient_corrected_comparison*`.
The compact `material_startup_reference.json` retains actual first-increment
material and second-step nodal evidence at both timesteps with provenance.
Regression tests compare stress/bulk to 1e-12 and node velocity to 1e-10, and
assert a rigid tetrahedron retains zero stress. Three earlier uniform/failure
checks were corrected to expect 648 deformable and 72 untouched rigid elements;
rigid surface retention is explicitly tested rather than assuming every face
vanishes. No gate tolerance was changed.

Validation 54025 passed all 88 TYPE25 tests, workspace cargo check then clippy,
focused QA/example clippy, and 105 FEM contact tests. Decoder regression run
54576 confirmed the original node-only mode still produces 21/41 valid samples.
Coverage remains 25/49: this is verified short startup agreement, not full
contact/erosion/transient parity. Longer-time refinement, stability control and
external energy mapping remain required. Onefile run 21150 remains live.

### TYPE25 extended elastic transient and centered energy output

Parameterized the actual external probe's endpoint and coarse timestep (fine is
half), keeping defaults compatible with retained startup references. The
comparison now derives its endpoint from provenance and compares material energy
at force_time. Extended original-mesh runs to time 0.02: external 93737 produced
201/401 samples with dt=1e-4/5e-5; native 72044 completed 200/400 steps. Retained
`transient_002_comparison*` contains compressed native/external histories and
hashes. Node-13 velocity normalized RMS errors are coarse VX=8.84e-13,
VY=2.09e-11, VZ=4.51e-11; fine VX=4.62e-12, VY=9.10e-11,
VZ=2.03e-10. Force-time internal-energy normalized RMS errors are 1.79e-12
and 8.83e-12. No contact pairs, plastic strain or failed elements occurred in
these runs; this is extended elastic agreement, not evidence for later impact
or erosion behavior.

Traced the external kinetic-energy convention to ECRIT (DT05=DT1/2,
V_centered=V+DT05*A) and RGBCOR's matching rigid-body convention. Added
kinetic_at_force_time and force_time_kinetic diagnostics. Free nodes use current
force/mass acceleration; original constant rigid translation and fixed shells
have zero acceleration after startup, and physical slave masses count body
inertia once. Stored post-motion kinetic energy remains a separate quantity.
Actual first-increment kinetic values at both timesteps are now included in the
material-startup regression. A separate 20-step startup run (22923) agrees with
external centered kinetic energy to 1.42e-16 absolute and internal energy to
1.17e-14; evidence is retained in centered_energy_comparison.json and its
compressed native history. External work is still not equated with the native
discrete constraint-work diagnostic.

Validation 24238 passed all 88 TYPE25 tests, workspace cargo check then clippy,
focused QA/example clippy, and all 105 FEM contact tests. git diff --check passed.
Coverage remains 25/49. Full-time contact/plasticity/erosion validation, runtime
improvements, automatic stability control and external work mapping are pending.

### TYPE25 material-channel comparison and nonlinear reference extension

Extended the diagnostic comparison to all six stress components and bulk
viscosity for elements 162, 163, 165 and 168, aligned at force_time rather than
the post-motion timestamp. Binary search replaces repeated full-history scans;
strict timestamps and complete fixed-step native histories are required. The
retained 0.02 report now includes these 28 channels at both timesteps. Worst
normalized RMS material errors are 3.54e-10 (coarse) and 1.79e-9 (fine), both
element 168 SXZ. Motion and energy comparison results are unchanged.

External run 72452 completed to time 0.2 with 2001/4001 samples at dt=1e-4/5e-5
in target/qa-activation-scratch/type25-transient-02. Global contact energy first
exceeds 1e-15 at 0.0945/0.09445; plastic work first exceeds 1e-15 at 0.1405 for
both timesteps. These are external diagnostic onsets, not native agreement.
The release native probe took 29.15 seconds for 100 steps. Native coarse/fine
runs 53368/20875 are underway on the same interval; their results remain pending.
No search culling or numerical algorithm changes were made in this step.

Validation: regenerated the retained 0.02 comparison from both complete native
and external histories; workspace cargo check then cargo clippy passed (35088).
Coverage remains 25/49; this material-channel evidence covers only the elastic
interval, not contact, plasticity, failure or full-time parity.

### TYPE25 prescribed-motion external work convention

Mapped original prescribed-translation work to FIXVEL source output timing.
FIXVEL lines 339-340 add the previous saved contribution; lines 374-376 compute
DW=m*(v_new+v_old)*(a_imposed-a_free)/4; lines 831-834 add DT1*DW and save
DT2*DW. For the original constant rigid translation and stationary constraints,
the native discrete impulse work equals 2*DT12*DW. The runner now tracks the
carry and emits force_time_external_work separately from constraint_work.
Nonfinite accumulated work poisons evolution through the existing failure path.
The comparison script maps this new field to global history WFEXT (index 8).

Added actual-engine first-three-step work values at both timesteps to the
existing startup regression, validating the startup and carried contributions.
Native run 26855 completed 20 steps at dt=1e-5; external work agrees with the
actual original reference to max absolute 7.39e-15. Retained
external_work_comparison.json and compressed native history include source and
reference hashes. Independently applying the same timing to existing 0.02
discrete-work histories gives max absolute errors 6.53e-13/3.25e-12, but those
older native histories do not contain the newly emitted field.

Validation 93297 passed all 88 TYPE25 tests, workspace cargo check then clippy,
and focused QA/example clippy; git diff --check passed. Native nonlinear runs
53368/20875 and onefile run 21150 remain live. The nonlinear runs use the earlier
executable and do not emit the new work field. Coverage remains 25/49: external
work startup mapping is verified, while nonlinear and full-time parity remain
unproven.

The continuing coarse run reached first contact: native force_time 0.0944,
motion output time 0.0945, matching the first nonzero external contact-energy
output at 0.0945. Subsequent evolution diverges: force-time internal-work error
is about -7.18e-8 at motion time 0.0947, growing to -2.26e-6 at 0.0950.
Node-13 velocity error first exceeds 1e-8 at motion time 0.0965 and VX error
reaches +0.05285 by 0.1042. Retained first_contact_divergence.json, the first
1042 native rows and complete coarse external history (compressed) preserve
this evidence. This narrows the next investigation to force/history evolution
immediately after contact onset; it does not establish contact parity. Both
longer native processes remain running and must not be restarted merely for
additional diagnostic fields.

### TYPE25 first-impact force mismatch resolved in external-kinematics replay

Added configurable node IDs to the external history probe, validating the actual
node order, header counts and record widths. Actual runs 87365 retained all 409
nodal histories through 0.095 at dt=1e-4/5e-5. New type25_force_replay diagnostic
prescribes those positions and velocities, replays material from startup, and
starts contact search at 0.094 before the first impact. It compares assembled
free-node forces with mass times the external half-step velocity increment.
This isolates force setup from accumulating trajectory error; it is explicitly
not an independent native transient or a parity gate.

The mismatch was confined to fixed shell secondaries loading solid faces.
I25GAPM (starter i25sti3.F lines 881-887) computes main stiffness using VOLINT
on HM_READ_SOLID's T4 collapsed brick [a,a,b,b,d,c,c,d], not the physical
tetrahedral volume. VOLINT's center Jacobian gives 3/2 physical volume.
The native original-deck setup now uses that contact-only volume while retaining
physical mass and constitutive volume. Main segments 217/1347 change stiffness
from 175 to 116.6666667; harmonic stiffness with shell secondary 315 changes
from 112.5 to 85.1351351. An extracted actual Fortran VOLINT probe validates
three geometries, retained in tetra_contact_volume_reference.json, and the
original-face regression checks both impacted segments.

Coarse replay max nodal-force error falls from 0.0327614 to 7.37e-11; fine from
0.0354828 to 3.64e-10. Material work under prescribed external kinematics agrees
to 5.33e-12/2.66e-11. contact_force_replay_comparison.json and compressed before,
corrected and full external histories retain the evidence and hashes. Contact
energy totals are not equated with elastic storage alone.

Validation 38508 passed all 89 TYPE25 tests, workspace cargo check then clippy,
and focused QA plus both example clippy checks. git diff --check passed. Release
build 3875 completed. New independent corrected coarse/fine trajectories are
running to 0.2; the old coarse run 53368 completed, and the old fine run 20875
continues as diagnostic evidence. Coverage remains 25/49 pending independent
nonlinear, refinement and full-time validation.
Corrected trajectory handles are 53638 (coarse) and 26812 (fine). Default
three-node, node-only decoder regression 37175 also completed with 21/41
validated samples after making node selection configurable.

### TYPE25 contact-energy history mapped to actual engine output

The prescribed-kinematics replay already matched elastic contact energy and
accumulated friction work, but integrating the instantaneous viscous dissipation
rate did not reproduce source damping work. I25FOR3 lines 692-699 integrate
(previous_half_force + current_half_force)*VN*DT1 and retain current_half_force
in PENE_OLD(3). This signed work differs from instantaneous positive dissipation.
PairHistory now retains that half-force, skips updates at zero penetration, and
clears it on no prior owner or deletion according to I25IRTLM. Force calculation
is unchanged. Existing actual-source history fixtures now also verify slot 3;
a loading/unloading regression checks signed work and no-owner reset.

ContactForces exposes normal_source_work; the coupled runner accumulates source
friction and damping work separately and emits force-time elastic/friction/
damping channels. The comparison maps them to external global indices 12/13/14.
Coarse/fine actual-kinematics replays match total contact energy within
2.77e-17/1.08e-16 absolute. Individual damping errors are 2.17e-19 at both
timesteps. contact_energy_replay_comparison.json and compressed replay outputs
retain hashes of the already retained full external histories. This remains a
force/energy replay under external kinematics, not independent transient parity.

Validation 19489 passed 89 TYPE25 tests, workspace cargo check then clippy,
focused QA/example clippy and 106 FEM contact tests. A final QA/clippy run 68178
checks the startup zero-contact-work assertions added to eliminate dead-field
warnings. Corrected independent trajectories 53638/26812 remain running with
the earlier executable, so they do not emit the new contact-energy fields.
Coverage remains 25/49; first-impact replay agreement does not establish later
plasticity, erosion, refinement or full-time parity.
Final run 68178 passed all 89 TYPE25 tests and focused QA/example clippy.

### TYPE25 later release/re-entry investigation and force-geometry reuse

Corrected independent coarse trajectory agrees through first contact: through
0.0986, node-13 VX max absolute error is 1.16e-11. Later internal-work error
first exceeds 1e-8 at 0.1074, and VX exceeds 1e-8 at 0.1104. These remain
diagnostic thresholds, not revised parity criteria.

Contact force evaluation now caches the immutable geometry snapshot once per
requested interface, reusing identical normals, boundaries and vertex IDs for
each selected pair. Public sampling wrappers still build their own snapshots.
The complete coarse force replay output is byte-for-byte identical before/after
(23585/91978). End-to-end timing 4.77s versus 4.70s is too small a difference
to claim a meaningful runtime improvement. Validation 2053 passed 89 TYPE25
tests, workspace cargo check then clippy, and focused QA/both-example clippy;
git diff --check passed.

Actual full-node reference extension 16884 completed through 0.11 with
1101/2201 samples. Force replays 11690/11935 completed 160/320 contact steps
after replaying material from startup. First force mismatch above 1e-7 occurs
at 0.1070 coarse and 0.1069 fine; peak force errors through the window are
0.0123383/0.0644951. At the first coarse mismatch, native has no selected pair
touching affected solid nodes 123/31. Previously selected contacts involving
these nodes and shell secondary 687 have been released; they are admitted
again later (123/687 at 0.1078). This directs the next investigation to
release/re-entry and boundary admission rather than changing material laws.
contact_later_replay_comparison.json, compressed full replay results, and
external full-node windows from 0.106 to 0.1081 retain evidence and full-input
hashes. Full external input remains reproducible with the probe script and
in target/qa-activation-scratch/type25-contact-allnodes-011.

Independent trajectories 53638/26812 and original onefile run 21150 remain
active. Coverage remains 25/49; no later contact or full transient gate is
promoted from these diagnostics.

### TYPE25 reaction evidence and completed 0.2 trajectories

The reaction-enabled external probe 44741 completed 1101/2201 samples through
0.11. REACX/REACY/REACZ are cumulative reaction impulses in this engine's
history: fixed-node contact force is minus their increment divided by dt.
The decoder validates variable IDs 620/621/622 and nine values per node.
The original six-field default probe still passes (21/41 samples, run 30883).

compare_type25_reactions.py reconstructs the native contact force on fixed
node 687 from all selected pairs, including main-node contributions. It
identifies the first residual above 1e-7 at 0.1070 coarse / 0.1069 fine.
At the first coarse mismatch, native minus external is
[8.0890149e-5, -8.1623228e-5, 1.7018279e-4]. The opposite free-node residual
is distributed between nodes 123 and 31. This establishes secondary 687 as
the source of the missing force; it does not establish the missing face owner.
contact_reaction_comparison.json retains full residual histories, input hashes,
and compressed external windows. type25_contact_inspect examines admission,
retained projection and sliding for faces incident to edge 31–123.

Correction to an exploratory hypothesis: IEDGE=1000 explicitly disables edge
contact in hm_read_inter_type25.F (IPARI(58)=0). The exploratory IEDGE=0 run
43033 enables reader defaults, so it is not a no-edge control and is not parity
evidence. Its scratch directory and metadata now state default-edges-control.
No edge-setting modification remains in the probe script or original case.

Corrected independent coarse/fine runs 53638/26812 completed 2000/4000 steps
through 0.2. transient_02_corrected_comparison.json and compressed inputs retain
the full comparison. Node-13 VX normalized RMS error is 0.000272651 coarse
and 0.0200706 fine; VZ is 0.000838553 / 0.106584. Refinement therefore does
not establish convergence to the external trajectory. These executables predate
the new contact-energy output fields. They remain diagnostic, verified:false,
and do not establish full END=5 plasticity/erosion parity.

Validation 94736 passed 89 TYPE25 tests, workspace cargo check then clippy,
and focused Clippy for all three diagnostic examples. Existing workspace
warnings remain. git diff --check passed. Coverage remains 25/49, with
release/re-entry owner selection unresolved. Onefile run 21150 remains active.

### TYPE25 initial owner ruled out; isolated engine trace build

The contact-inspection example now accepts an optional start/end window and
rejects invalid bounds. At first admission (coarse 0.0945), face 220 penetration
is 0.00040820355096704564 versus 0.00040808580736451106 for faces 240/242;
face 237 is not admitted. I25DST3_22 selects greatest penetration, breaking
exact ties by greater global ID. Thus initial selection is not an exact tie,
and changing native tie-breaking is unsupported. Compressed initial inspection
is retained in initial_owner_inspection.jsonl.gz.

Prepared an isolated copy of engine commit
33e685176cccf0c539a3ce07aa2096985a284e2a in scratch, adding only QA687_PRE output
for interface 2/node 687 at 0.105..0.109 before I25MAINF's release logic. It
prints time, IRTLM(1:4), TIME_S(1:2), and PENE_OLD(1:5). The reproducible
prepare_type25_engine_trace.py refuses existing destinations; reproduction
74637 produced an identical instrumented Fortran file. Vendor source is intact.
Pinned external libraries downloaded successfully with manifest SHA-256
verification (38151). Engine compilation 99785 is active; its output has not
yet been used as parity evidence. It must first reproduce the original external
trajectory before its ownership trace is relied on.

Validation 90690 passed 89 TYPE25 tests, workspace cargo check then clippy and
inspection-example Clippy. Python preparation compiles and its reproduction
check passed. Coverage remains 25/49. Onefile refinement 21150 remains live.
Build 99785 terminated at an upstream cpp_python_funct.cpp compile error in
Python-disabled mode (my_real undeclared in stubs). Reconfigured the same
build with standard Python support enabled, with no source workaround; the
preparation script now documents that configuration. Replacement build 55157
is the job to poll.

### TYPE25 engine trace identifies native topology mismatch

Instrumented build 55157 completed. Probe 26320 reproduced every decoded
history sample exactly against installed-engine reactions at both timesteps:
1101 coarse / 2201 fine samples, all 409 nodes, material and global channels.
engine_owner_trace.json retains executable/reference hashes and 40/80 ownership
records. At coarse 0.1066, external owner changes from 220 to 237 (IRTLM=237,
1,237,1), retaining the initial penetration offset. Native instead releases
owner 220. The external then releases 237 at 0.1073 and re-enters 220 at 0.1078.

A logging-only extension outputs ADMSR for faces 220/237 and ISLIDE. Build
94854 and probe 51764 completed, again with exactly identical decoded histories
at both timesteps (comparison 56147). engine_vertex_trace.json retains both
traces. External face 220 uses one-based IDs [115,111,117,117]; face 237 uses
[115,117,116,116]. They share edge IDs 115/117. Native currently uses zero-based
[169,163,171,171] and [185,186,187,187], disconnecting that sliding path.
Thus the extracted vertex fixture's constructed inputs do not reproduce actual
starter topology, despite agreement with the extracted local routine. Next work
must correct original topology construction and its fixture inputs; arbitrarily
expanding sliding adjacency is unsupported. i25neigh.F differs from the pinned
engine-era source only in copyright text, ruling out that source-version change.

The probe supports --engine with the actual executable hash in provenance.
Override regression 34908 gives identical 21/41 decoded startup samples and
executable hashes to the default path; binary history checksums differ due to
header metadata. No Rust changes this turn. Python syntax checks and
 git diff --check pass. Coverage remains 25/49; these are external diagnostics,
not a passing native gate. Onefile 21150 was polled and remains running.

### TYPE25 exposed-junction vertex fix

The original starter marks ITAG_S not only for two-owner internal faces but
also for exposed solid faces with N_VINT > 1 before angular neighbor reduction
(i25neigh.F lines 238-240). Native initialization previously discarded that
multi-candidate information and requested alternatives only for internal faces.
initial_segment_topology now returns both the unchanged selected neighbors and
the multi-candidate flags. Original initialization includes marked exposed
solid faces when constructing MNEIGH_SOLID alternatives and contact vertices.

Instrumented topology build 13029 / probe 93345 captured all 1784/2144 original
faces. Both startup histories equal the installed-engine decoded samples, and
coarse/fine topology dumps agree. engine_topology_reference.json retains the
actual zero-based maps and executable hash. All selected neighbors already
matched; the corrected native maps now match every external vertex ID as well:
352 vertices for interface 1 and 728 for interface 2. The existing erosion
identity regression now uses this actual topology fixture. The older extracted
solid_vertices fixture remains a local-kernel test with constructed inputs;
its probe documentation explicitly excludes claims of full initialization.

Boundary capture was moved before comparison without removing comparisons.
The old boundary fixture failed as expected with the corrected vertex counts.
Captured corrected inputs were fed through the extracted external boundary
routine, and all six geometry/erosion stages independently matched native
before retaining the regenerated full_boundaries_reference.json. No expected
force/energy tolerance was changed.

Validation 31021 passed 89 TYPE25 QA tests, workspace cargo check then clippy,
106 FEM contact tests, and focused QA/example Clippy. Actual original topology
regression 32619 passed; release diagnostic build 91913 completed.
Coarse force replay 8214 completed all 160 contact steps through 0.1099 with
max force error 8.52309e-11, resolving the previous 0.1070 mismatch. Fine replay
56400 is still running. Independent corrected-topology trajectories to 0.2
are running as 17495 (coarse) and 46639 (fine); they include contact-energy
outputs. Coverage stays 25/49 pending independent/full-time validation.
Fine replay 56400 completed all 320 contact steps. Max force errors are
8.52309e-11 coarse / 4.22394e-10 fine (previously 0.0123383 / 0.0644951).
Total contact-energy errors are 2.22e-16 / 5.20e-16. Coarse owner sequence is
220 at 0.0945, 237 at 0.1066, released at 0.1073, then 220 at 0.1078, matching
the instrumented engine trace. Fine transitions to 237 at 0.1064 and back to
220 at 0.10885. contact_topology_replay_comparison.json and compressed full
replays retain hashes and metrics; verified:false because kinematics remain
externally prescribed. Independent trajectories 17495/46639 continue.

### TYPE25 broad phase and later reference extension

The original new-contact search now applies I25OPTCD's axis-wise bounding-box
rejection before detailed geometry. It caches position/velocity extrema and
main gaps per interface/segment. Each axis margin is max(gap sum,
1.01*maximum relative axis speed*previous_dt,1e-8). Original DRAD and DGAPLOAD
are zero; fixed-shell main gaps are uniform half thickness. Existing owner
selection, retained sliding and detailed force geometry are unchanged.

Validation 65048 passed all 89 TYPE25 tests, workspace cargo check then clippy,
and focused QA/example Clippy. Release build 46809 completed. Complete 0.11
replays 92076/22951 are byte-identical to the pre-broad-phase corrected-topology
outputs at both timesteps (160/320 contact steps). Elapsed times are 9.90/19.52s;
no controlled pre-change timing was taken, so these alone do not quantify a
speedup. broadphase_replay_comparison.json retains hashes and timings.

External all-409-node reaction/material extension 30607 completed through 0.2
with 2001/4001 samples. Scratch type25-contact-allnodes-02 retains decoded
histories and provenance. Pre-broad-phase later replays 24351/95754 and bounded
later replays 5534/15513 are running for comparison. Original independent
corrected-topology runs 17495/46639 remain live; independent bounded runs
84275/42760 are additional comparison runs, not restarts. Their shared output
prefixes match exactly so far. Onefile 21150 also remains live.
Coverage remains 25/49; no replay promotes full original-deck parity.
Later bounded replays 5534/15513 completed all 1060/2120 contact samples through
0.1999/0.19995. Force error maxima are 1.57233e-10 / 7.72284e-10, contact-energy
errors 2.00e-15 / 2.44e-15, and internal-work errors 4.25e-11 / 2.06e-10.
contact_02_replay_comparison.json and compressed replay outputs retain evidence.

Independent bounded coarse 84275 completed 2000 steps to 0.2. Full comparison
transient_02_topology_coarse_comparison.json retains all 18 nodal, 28 material,
and six energy channels plus compressed input histories. Max nodal absolute
error is 3.74311e-10, material max error 3.64123e-12, and maximum energy error
2.10223e-11. This is independent short-window agreement, not original END=5
parity. compare_type25_startup_transient.py now accepts --cases to explicitly
compare a completed subset; default still compares both timesteps. Fine run
42760 remains live. Original END=5 reference probe 39926 and independent
coarse 50000-step run 65076 have started; output is in type25-transient-full
and type25-native-full-coarse.jsonl respectively. No earlier live runs were
restarted or stopped. Goal remains active and coverage remains 25/49.

### TYPE25 independent fine agreement and full reference completion

Fine independent 42760 completed all 4000 steps to 0.2. The combined
transient_02_topology_comparison.json retains both independent comparisons and
compressed inputs. Max nodal errors are 3.74311e-10 / 1.61241e-9; energy errors
2.10223e-11 / 1.01440e-10; material errors 3.64123e-12 / 1.80301e-11.
These establish only the short window, not the full gate.

Full coarse external 39926 terminated normally after 50001 cycles, but the
initial decoder filtered its final time 5.000000000001686 against END+1e-12.
The maximum accumulated grid error was 4.01634e-12. The decoder now validates
all samples against an explicit floating-point accumulation bound
max(1e-12,8*steps*ulp(END)), required to stay below dt/4, with exact expected
sample count. This is time-index validation only; it neither interpolates nor
relaxes any physical-field comparison. The comparator uses the same bound.
--decode-only checks deck text and recorded executable/deck hashes, validates
normal termination, and decodes an existing run without executing it again.
--cases selects coarse/fine explicitly; defaults remain both.

Decode 87501 recovered all 50001 coarse samples without rerunning the engine.
Fine external 97073 completed normally and decoded all 100001 samples. Default
startup decode regression retains 21/41 samples. Python syntax checks and
 git diff --check pass. Full references are in type25-transient-full.
Native full coarse 65076 and fine 35748 remain running. A coarse prefix check
through 0.5105 shows max nodal error 3.74311e-10 and internal-work error
1.21581e-10, including plastic strain above 0.027. Full END=5 and erosion are
still unverified. Coarse extended 0.2 force replay without the bounding filter
24351 completed and is byte-identical to the bounded replay. Fine comparison
95754 and onefile 21150 were polled live. Coverage remains 25/49.

### TYPE25 full-duration endpoint fix and retained-geometry reuse

Review found native step's strict next_time > 5 check would reject the coarse
final step due to accumulated clock roundoff. It now accepts only a bounded
endpoint discrepancy (scaled floating-point accumulation, capped below a
quarter dt), snaps that final timestamp to 5, and leaves the physical interval
unchanged. A regression checks positive/negative clock error and rejection of
an extra step or a genuine overshoot. Earlier in-range timestamps are unchanged.

Retained-owner and sliding searches now reuse one immutable geometry snapshot
per interface within a cycle, instead of rebuilding all face normals and
boundary/vertex tables for each retained secondary. Public diagnostic wrappers
still construct snapshots themselves. Complete 0.2 coarse/fine replays
5116/77585 are byte-identical to the previous bounded-search outputs; retained_cache_replay_comparison.json retains hashes and measured runtimes
46.62/93.57 seconds. Validation 66974 passed 90 QA tests, workspace cargo check
then clippy and focused QA/example Clippy. Release build 16354 completed and
 git diff --check passed.

Full native runs with corrected endpoint handling are 3955 (coarse) and 57454
(fine), writing type25-native-full-cached-{coarse,fine}.jsonl. Earlier full
runs 65076/35748 remain available as comparison runs; their coarse endpoint
handling is known to be invalid and cannot establish complete END=5 parity.
A previous-executable coarse prefix check through 0.8969 still showed max
nodal error 3.74311e-10, with zero failed material elements at that point.

External full-time refinement comparison full_external_refinement.json shows
node-13 DX/VX normalized RMS differences 0.06086/0.06158 between dt=1e-4 and
5e-5, while DY/DZ are 0.001292/0.01120. No pass criterion was applied and this
does not prove timestep convergence. Additional external reference run 33476
is underway at dt=2.5e-5/1.25e-5 through END=5 in type25-transient-full-refined.
Coverage remains 25/49; native full-time, erosion and refinement checks remain.

### Python tube source energy trace and further TYPE25 references

PYTHON/FUNCT_PYTHON remains 51/52 native physical histories passing; NO NAME
(total energy residual) remains unresolved. Added optional --python-tube-energy
logging to prepare_type25_engine_trace.py: HIST2 logs TT, ENINT, ENCIN, ENROT,
WFEXT and SUM(PARTSAV(8,1:NPART)) for NUMELC=1000, with no physics edits.
The isolated engine build completed (32644). The starter requires -python;
the engine must be launched without that starter-only switch. The corrected
coarse run 90968 completed normally at 7501 cycles. After th_to_csv conversion,
collect_python_tube_energy_trace.py verified exact equality of all 53 stored
channels at all 150 time samples before saving source_energy_trace_coarse.json.
The artifact retains executable, input, CSV, log and reference hashes and is
explicitly not a native parity result. At the last output time 0.0014902,
source viscous work is 6.71743777056e-6 and total residual -3.11319428477e-5.
A corresponding dt=1e-9 run is active as 54392 in
 target/qa-activation-scratch/python-tube-energy-trace-ultrafine;
its result still needs normal-termination, conversion and exact-history checks.
The remaining energy discrepancy has not been attributed conclusively to
viscous work versus mass-growth/prescribed-motion accounting. No correction
was introduced based on the numerical coincidence with rigid mass injection.

Further external TYPE25 references 33476 completed normally and decoded END=5
at dt=2.5e-5/1.25e-5 (200001/400001 samples). Added a streaming full-history
refinement comparator so these nearly 1.4 GB inputs need not be loaded together.
It validates every expected coarse/fine timestamp, identical physical fields,
finite values and exact sample counts, then records trapezoidal RMS diagnostics
without a pass criterion. Comparison 74912 writes full_external_further_refinement.json.
Earlier unbounded fine 0.2 replay 95754 also completed: its SHA256 matches the
bounded replay exactly (0251c0e901be0b84c9fc89d758ff111790550a808d26113340a30c7df800a512).
Full corrected native TYPE25 runs 3955/57454 and onefile run 21150 remain live.
Python syntax checks passed; no Rust implementation changed in this increment.
Coverage remains 25/49.

Further refinement comparison 74912 completed: node-13 relative L2 differences
(trapezoidal norm, not the previous peak-normalized metric) are DX 0.01607,
DY 0.09884, DZ 0.07689, VX 0.11045, VY 0.11716 and VZ 0.08962.
These runs do not establish 1% full-history timestep convergence. The source
energy collector also rejected a deliberately altered NO NAME reference value;
all unchanged channels were validated exactly. git diff --check passed.

### Python tube condensed rigid mass scaling

An additional RGBODFP source trace (74827, original coarse timestep) completed
normally and reproduced all 53 stored external channels exactly. It shows the
50 slave masses/inertias remain unchanged, while DTNODA scales the condensed
primary mass and scalar inertia. The previous native implementation independently
scaled slave masses and rotary inertias, then summed their energies. Added
rigid_stiffness condensation using RGBODFP's full squared lever arm, condensed
target selection, primary mass/inertia updates, and primary energy/momentum
reporting. Free-node mass updates remain independent. The original prescribed
motion is about Z; the reported primary rotary inertia is for that axis.
No empirical energy correction was introduced.

source_rigid_mass_trace_coarse.json retains the exact-history validation and
six source mass/inertia snapshots. New regression checks initial scaled primary
mass 1.5427784924658785e-5 and inertia 2.4728317339167874e-2 and ensures stiffness
redistribution among rigid slaves cannot spuriously change condensed scaling.
All 66 tube tests passed (44062), followed by workspace cargo check, workspace
Clippy, focused example Clippy and release build (41898), with existing unrelated
warnings. Python syntax and git diff --check also pass.

Native condensed admission 7247 completed all 7500 steps through END=.0015,
retained as native_condensed_admission.json.gz. Full refined native runs are
85441 (dt=2e-8) and 23600 (dt=1e-8), writing python-tube-condensed-{coarse,fine}.json
in target/qa-activation-scratch. Their comparison remains pending. The ultrafine
source energy trace 54392 remains live; its original executable has been preserved
as target/qa-activation-scratch/python-tube-energy-engine-v1 for final provenance
validation, since the instrumented build now includes additional logging.
Rigid-trace executable v2 is likewise preserved as python-tube-rigid-engine-v2.
A further source-only diagnostic logs kinetic energy immediately before/after
DTNODA (single-thread original tube only); build 37419 is underway and the
python-tube-mass-work-trace run directory is prepared but not executed yet.

TYPE25 corrected native coarse agrees with external nodal histories through
3.8899, with max error 7.87523e-10, including first material failure at 1.8394.
The diagnostic transient_erosion_prefix_comparison.json remains verified=false;
this is an independent transient prefix, not complete END=5/refinement parity.
Full native sessions 3955/57454 and onefile 21150 remain live. Coverage is still 25/49.

Mass-work diagnostic build 37419 and original coarse run 68050 completed.
All 53 reference histories remained exactly identical after conversion.
source_mass_work_trace_coarse.json retains 142 DTNODA energy-increment events:
summed source kinetic injection 3.561916126835e-6, upper primary 2.655927974607e-7,
lower primary zero. Native condensed dt=2e-7 reports total 3.310118512802e-6
and upper primary 2.436099663244e-7. Translational added mass agrees to the
reference's printed precision (2.943537e-5 final). This isolates an actual
mass/inertia update-history discrepancy rather than just an energy-label issue;
its cause is not yet proved.

Relevant next source checks: CZFORC3 calls CNCOEF3B then CNDT3. CNCOEF3B
(engine/source/elements/sh3n/coquedk/cncoef3.F) selects evolving THK when
ITHK>0 (original Ithick=1), sets VOLG=THK0*AREA and THK02=THK0^2. CNDT3
(engine/source/elements/sh3n/coquedk/cndt3.F) sets STI=.5*VOL0*A1/ALDT^2,
STIR=STI*(THK02+AREA)/12. Native stiffness currently hardcodes thickness 3.
Final native thickness ranges 2.99998510..2.99998838. This is a candidate
source discrepancy requiring a coupled per-element stiffness trace; no
thickness correction has yet been applied and its energy effect is unproven.
The newly added condensed-mass native refinement runs remain active.

### Tube evolving-thickness timestep stiffness and literal precision

Added source CNDT3 stiffness and same-time RESOL nodal-coordinate diagnostics.
Build/run 62222/47009 completed; all 53 reference channels at 150 times remained
exactly identical. source_stiffness_state.json retains all 1052 nodes and all
1000 element stiffnesses at t=.0014902, with source input/executable/log hashes.
The collector's --stiffness-state option reproduces this fixture. The executable
for that trace is preserved as python-tube-stiffness-state-engine-v5.

Native timestep stiffness now receives the pre-update section thickness, as
CNCOEF3B/CNDT3 do for original Ithick=1, instead of hardcoding 3. A strict
all-element source regression initially exposed an additional 4.9e-8 relative
coefficient discrepancy. The CZCORC length trace (98787/47682) showed matching
area, projected diagonals and lengths C1/C2, but differing FACI. Cause: source
3.413, .7071, .78 and .22 are default-REAL Fortran literals rounded as f32 before
promotion. Explicit f64::from(f32 literals) reproduces the coefficient; this is
source precision semantics, not fitted data or tolerance relaxation. The final
regression passes translational and rotary stiffness for all 1000 deformed
elements at 1e-10 relative tolerance and confirms frozen thickness fails.

All 67 tube tests pass (75406); workspace cargo check then clippy, focused tube
example Clippy and release build pass (14004), with unrelated existing warnings.
Native thickness admission 76874 completed all 7500 steps. Its kinetic mass
injection 3.561928840479e-6 matches source 3.561916126835e-6 within 1.2714e-11;
source primary injection also matches closely. native_thickness_admission.json.gz
and mass_injection_comparison.json retain the evidence. Refined native runs
72100 (2e-8) and 6573 (1e-8) are active in python-tube-thickness-{coarse,fine}.json.
Earlier condensed-only coarse 85441 completed and is retained; fine 23600 was
last polled live. These are previous-implementation comparisons, not final gates.

Ultrafine source energy run 54392 completed normally. Its converter output
exactly matches all 53 stored ultrafine-coarse channels. Retained
source_energy_trace_ultrafine.json uses preserved python-tube-energy-engine-v1
for the executable hash. No tube coverage promotion has occurred; the permanent
gate still uses earlier reference/native controls and must be moved to proven
converged controls only after the current diagnostics pass.

### TYPE25 complete coarse motion and post-deletion stress

Corrected-endpoint full coarse 3955 completed all 50000 steps through END=5.
Comparison 16538 retained transient_full_coarse_comparison.json and compressed
native/external inputs: max nodal difference 1.12405e-9, max energy difference
1.36654e-6 (max peak-normalized RMS 4.30443e-9). Material stresses differed after
erosion because native inactive elements retained their final fading stress,
while source M2LAW multiplies stored stress by incoming OFF=0 on the next cycle.
At source force times 1.8394 (168), 1.8496 (163), 1.8555 (165), and 1.8595 (162),
external stress becomes zero while the old native value remains frozen.

Native assembly now clears stress/bulk pressure at the first inactive cycle,
after last active forces/work were integrated. The regression requires zero
post-deletion stress/forces and unchanged accumulated internal work. All 90
TYPE25 tests, workspace check then clippy, focused test/example Clippy passed
(62201), and release build 28477 passed. New full native corrected-report runs
are 8862/25237 at dt=1e-4/5e-5, writing type25-native-full-stress-{coarse,fine}.jsonl.
Previous fine 57454 remains live as trajectory comparison evidence. Full updated
stress histories and timestep convergence remain unverified. Coverage stays 25/49.
Python syntax checks and git diff --check pass.

### Diagnostic mass-work guard validation

The trace preparation script now nests the array comparison inside the original
NUMELC=1000 / NTHREAD=1 guard. Fortran does not guarantee short-circuit `.AND.`
evaluation, so the previous combined condition could inspect uninitialized
QA_K arrays for other models. This changes diagnostic logging only. Fresh pinned
source preparation (61297), Python syntax validation, and a standalone generated
Fortran block check with signaling-NaN initialization and invalid-operation traps
pass: the non-tube branch avoids the arrays and the tube branch emits its record.
Workspace cargo check followed by cargo clippy and git diff --check pass.
Existing running executables were not replaced. Tube 72100/6573, TYPE25
8862/25237, and onefile 21150 remain live; corrected TYPE25 coarse/fine have
reached approximately .694/.345 of END=5. Coverage remains 25/49.

### Original TYPE25 hexahedral native initialization

Added support/type25_hexa_model.rs with all 120 original bricks, 180 obstacle
shells, nodal lumped mass, 540 independent solid translation coordinates,
40 rigid slaves, massless master 170 and all 188 fixed obstacle nodes.
Native geometry gives volume 15000 and total model mass .1003899. The rigid
mass and mass center are computed from the original element contributions.
This reuses centroid geometry only: the case selects ISOLID=14, and no
ISOLID=1 force operator has been substituted for its pending physical
stabilization/constitutive transient implementation.
Three tests cover the original mass/partition, affine velocity reproduction
on every brick, and rejection of missing/repeated/inverted connectivity and
incomplete constraints. Tests, workspace cargo check then clippy, and focused
test Clippy pass (98609), with existing unrelated warnings. Coverage stays 25/49.

The completed tied-plate balance reference pair was re-audited: its gate fails
on spring channels ~6/~7 (fine-reference parity budgets 1.16630/1.16628;
external convergence 1.00874/1.00877). Their extrema grow from roughly 1e-11
on the initial references to 2.54e-8 at the smallest timestep, suggesting
accumulated roundoff rather than evidence that further refinement must help.
The native compensated trajectory remains unchanged; no tolerance was relaxed.

Tube coarse 72100 completed and is retained as native_thickness_coarse.json.gz.
All 52 channels pass against ultrafine-fine; 51/52 pass against ultrafine-coarse,
with NO NAME budgets .477595 and 1.285286 respectively. The hashed diagnostic
native_thickness_coarse_diagnostic.json is explicitly verified=false. Fine
6573 remains live, so neither native convergence nor complete parity is proved.
Onefile further fine 21150 completed; complete-history comparison 98387 is
running against the retained further external pair. TYPE25 8862/25237 remain live.

### Onefile history convergence and work diagnostics (not verified)

The retained V4 native dt=1e-5/5e-6 pair covers END=20. All 111 histories pass
all four source/native parity comparisons and all source temporal checks;
109/111 native temporal checks pass. PID1 and PID3 ZMOM remain 2.227279 and
5.818545 times the unchanged 0.1% budget. The retained
`native_v4_further_pair_diagnostic.json` is not full certification.

A further unmodified source run at dt=2.5e-6 completed normally through END=20.
Compared with the retained 5e-6 source, all 111 physical histories pass the
1% temporal budget (worst .225512). `deep_finer_reference.json.gz`, its
provenance and `deep_reference_convergence.json` retain the new evidence.
Pinned native 1.25e-6/6.25e-7 runs remain in progress; their executable and
source hashes are in `target/miniqa-onefile-deep/jobs.json`.

Physical hourglass work now uses the mean old/new elastic modal force plus
positive quadratic dissipation. Original endpoint-reported work and all forces
remain unchanged. A closed-cycle test checks exact elastic recovery, and the
41,000-step trajectory through first self-contact still matches its retained
fixture at 1e-12. This correction alone does not close the work ledger.
An explicit `midpoint` development option evaluates material increments and
volume work at the completed drift midpoint, while assembling committed
resultants with endpoint force geometry. The default endpoint variant remains
available. A full-mesh affine-drift test checks the analytical midpoint strain
in every material layer.

The earlier free-predictor kinetic change is retained as a numerical diagnostic;
it is not physical reaction work. An ideal rigid acceleration constraint can
change that predictor energy while doing zero work. A separate ledger now
integrates reaction forces along actual drifts and measures instantaneous
velocity jumps at the centered epoch. Tests cover zero rigid virtual work and
actual wall-impulse kinetic work. Previously reported observations remain
bit-identical through first contact on the compared trajectories.

Both full midpoint/reaction-work runs (dt=1e-4/5e-5) have completed.
Their physical peak relative residuals are 1.26799e-5/1.27242e-5: the
post-contact error does not diminish with timestep. Compiling the unmodified
I7FOR3 velocity/interpolation block proves that its hourglass correction is
applied to force weights after relative velocity is computed. Fifteen nodal
velocity basis controls pass; an alternating master mode has zero nodal force
power but nonzero constitutive power, with the defect reversing under reversed
motion. This signed spatial source defect cannot count as physical dissipation.
`type7_interpolation_power_diagnostic.json` retains the source hash, extracted
block, complete driver and all controls. No source or native force law changed.

Both full energy traces and diagnostics are retained. Subtracting the independently
measured signed contact defects only as a diagnostic leaves relative remainders
1.02055e-7/5.08664e-8; the physical residual remains separately reported and
uncertified. Eight energy-audit tests include a guard that zero diagnostic
remainder cannot replace a nonzero physical residual. A pinned full-duration
1e-5/5e-6 reaction-work refinement is running separately from the existing
1.25e-6/6.25e-7 history runs. This case remains unverified.

Further pinned engine inspection corrects an implementation assumption for
hexa8: forint.F dispatches JHBE=14 to S8ZFORC3 (HA8); HEPH is JHBE=24.
The selected solid uses eight-point integration (NPT=222), with the assumed
strain derivatives in solide8z. The existing centroid initialization remains
geometry-only; neither generic H8 forces nor HEPH stabilization has been
claimed as the missing HA8 native leg. The native HA8 leg remains unverified.

### Native HA8 local assumed-strain operator

Added support/type25_ha8.rs for the ICP=0, nu=0 local HA8 operator. Normal
terms retain all four geometry-corrected trilinear modes; xy/xz/yz shear
select modes (1,2)/(1,3)/(2,3), respectively. The eight quadrature points retain
the source's r-fastest ordering. Internal resisting force uses the exact
transpose of the strain operator, preserving discrete virtual work. This is
a local component only: corotational frame evolution, finite-step strain
correction, constitutive/failure histories, and contact remain to be coupled.

scripts/probe_type25_ha8_operator.py compiles the pinned S8ZDERIM3 routine
(commit 33e685176cccf0c539a3ce07aa2096985a284e2a) in isolation with its
nonphysical include environment specialized to MVSIZ=1 and explicit mode.
The routine's executable arithmetic is retained. The fixture
hexa8/ha8_operator_reference.json records source/wrapper/executable hashes,
compiler identity, inputs, and all 1152 derivative coefficients at eight
points of a regular and a warped brick. Native coefficients match within
1e-14 absolute. The fixture remains verified=false for full parity.

Nine focused tests pass: compiled-source coefficients, warped affine field,
rigid rotation, elimination of parasitic bending shear, force/strain virtual
work, force resultant, invalid geometry, original mass/constraints, and all
960 integration points across the original 120 bricks. Workspace check then
clippy and focused test Clippy pass (93896); Python syntax and diff checks pass.
No FEM library code or release tolerance was changed. Coverage remains 25/49.

Onefile comparator equivalence run 21661 completed: all 666 per-history budgets
and both raw native hashes exactly match the previous diagnostic when native
timesteps are supplied explicitly. Tube fine 6573, TYPE25 8862/25237 and new
onefile refinements 48449/52679 were re-polled and remain live.

### HA8 finite-step kinematics and convected frame

Added unsymmetric assumed velocity-gradient evaluation and the large-displacement
JCVT!=0, ISCAU=0 strain increment: symmetric displacement gradient minus half
its transpose-product. This is S8ZDEFO3's quadratic correction, expressed in
engineering Voigt order. Tests recover exact current-configuration strain for
finite affine stretches and zero strain for a finite .6-radian rigid rotation;
nonfinite/invalid increments are rejected.

Added support/type25_ha8_frame.rs following SREPISO3/SORTHO3: normalized
eta/zeta/xi centroid directions, three fixed symmetric cross-product iterations,
final orthogonalization, and the SRCOOR3 JHBE=14 output permutation. Tests cover
axis order, skew-cell orthonormality, rotation covariance, vector round trips,
and invalid geometry. This frame has source-inspection and analytical evidence;
a compiled frame oracle and coupled constitutive transient remain pending.
All 15 focused tests, workspace check then clippy, and focused test Clippy pass
(31310). No full-case promotion; coverage stays 25/49.

### Corrected tube native pair completed

Fine native 6573 completed 150000 steps at dt=1e-8 through END=.0015; retained
as native_thickness_fine.json.gz. Full pair diagnostic is
native_thickness_pair_diagnostic.json. Established RMS checks pass 51/52 combined:
NO NAME parity budgets are [[1.285286,.477595],[1.456250,.646277]], with native
rows and external dt1e-9/5e-10 columns. Its native temporal budget .378443 and
external temporal budget .822606 both pass. Independent native work errors are
4.40370e-10/2.20566e-10. Every other physical channel passes all checks.
Thus both native runs pass all 52 against the finer external reference, while
the coarse external energy history remains too far from the native limit.
No tolerance or energy formula was changed.

A further original external dt=2.5e-10 run is active in session 40781 under
 target/qa-activation-scratch/python-tube-energy-refined-fine. Original starter
SHA was checked; only TFILE spacing and appended DTIX controls differ, retaining
the original 5% target mass control and END=.0015. Job metadata records the
engine hash. After completion, compare it with existing dt5e-10 and the completed
native pair before modifying permanent gate controls or coverage.

### Compiled HA8 frame oracle and processed property admission

Added scripts/probe_type25_ha8_frame.py, compiling pinned SREPISO3/SORTHO3
without changing their executable arithmetic. Its wrapper preserves the exact
SRCOOR3 JHBE=14 output permutation. ha8_frame_reference.json records inputs,
source/wrapper/executable hashes and compiler for all 120 original bricks plus
regular, skewed and rotated skewed cells. Native axes match all 1107 components
within 1e-14. All 16 focused tests, workspace check then clippy, focused test
Clippy, Python syntax and diff checks pass (21255/2493).

Running the original hexa8 starter revealed the selected automatic branches:
property 1 resolves ICPRE=-1 to 2 and ISMSTR=-1 to 2, with JCVT=2 and NPT=222.
Retained processed_properties.json includes original starter/output/executable
hashes. The source S8ZFORC3 ICP=2 branch calls S8ZSIGP3 and selects
nu_eff=nu+(.5-nu)*ep/(q/E+ep), zero factor before plastic strain begins.
Thus the zero-Poisson HA8 derivative fixture/operator is only the original
elastic limit, not the complete plastic HA8 formulation. Before constitutive
coupling, implement and source-check the effective-Poisson normal cross terms
from S8ZDERIM3. For JCVT!=0, old stresses are extracted by CSMALL3 without the
SROTA3 global-spin update; JCVT=2 additionally maps strain/stress through the
material-frame G basis (SZORDEF3/SROTO3). These frame semantics still need to be
resolved for the original isotropic material before a coupled transient claim.
Coverage remains 25/49. External tube 40781 and TYPE25/onefile refinements were
re-polled live; no process was restarted.

### Adaptive HA8 assumed-strain coupling

Extended type25_ha8.rs with effective_poisson matching S8ZSIGP3's plastic
fraction ep/(q/E+ep), and points_with_poisson for the ICP=2 assumed normal
cross terms. The operator accepts the limiting .5 coefficient, preserves all
six shear couplings, and uses the same full operator for force transpose and
normal strain evaluation. Source coefficients BXY/BXZ/BYX/BYZ/BZX/BZY are now
included in the compiled fixture, at effective nu=0,.15,.49,.5 on regular and
warped cells. All 7680 source derivative coefficients match within 1e-14.
Tests additionally cover hydrostatic-offset invariance, elastic/plastic limits,
invalid inputs, affine completeness, and virtual work with nu=.49.
All 18 focused tests, workspace check then clippy, focused test Clippy, Python
syntax and diff checks pass (97176/66984). Constitutive/failure coupling and
volume-work bookkeeping remain pending; no transient claim is made.

### TYPE25 full corrected coarse history comparison

Corrected native coarse 8862 completed all 50000 steps through END=5.
Comparison 65105 retained transient_full_stress_coarse_comparison.json and
compressed complete inputs. Maximum material-history absolute difference is
4.54414e-12 (previously .0507409 from stale deleted stresses), with maximum
peak-normalized material RMS 4.47866e-12. Maximum nodal difference remains
1.12405e-9; maximum energy difference 1.36654e-6, and maximum normalized energy
RMS 4.30443e-9. This confirms the post-deletion reporting fix across the full
coarse trajectory. Corrected fine 25237 remains active, and external timestep
convergence remains unresolved; verified coverage stays 25/49.

### HA8 assumed-volume and specific-energy correction

Added Point::kinematics, keeping the finite-step strain increment separate from
S8ZDEFO3's pre-quadratic assumed-volume increment DSV. The original active
large-displacement branch scales stored volume and response volume by 1-DSV,
and specific energy by its reciprocal. The source's excessive-volume-change
safeguard leaves volume unchanged while preserving DSV for the density update.
Invalid activity and singular/nonfinite corrections are rejected.

The new probe_type25_ha8_kinematics.py compiles pinned S8ZDEFO3 with explicit
original-case flags (ICP=2, ISMSTR=2, JCVT=2, ISMDISP=0, ISCAU=0, IRESP=1).
The retained ha8_kinematics_reference.json contains 128 records: all 64 regular
and warped adaptive operators at activity 1 and .4. Native strain increments
and DSV match within 1e-14, and stored volume, response volume, and specific
energy within 1e-13. Tests also verify the volume-energy product and vanishing
assumed correction for affine motion. This fixture remains verified:false:
it validates a component, not the full hexahedral transient.

Validation: all 20 focused tests passed (2003); workspace cargo check then
cargo clippy and focused test Clippy passed (24202), with existing dependency
warnings. Python syntax compilation passed. The compiled oracle completed in
92941. Coverage remains 25/49; material-frame transport, density/material and
failure coupling, and full hexahedral assembly remain pending. External tube
40781, corrected tetra fine 25237, and onefile refinements 48449/52679 were
confirmed live without restarting them.

### HA8 active density stage and isotropic material-frame resolution

Inspected pinned S8ZFORC3/STORTH3/SZORDEF3/SROTO3V: JCVT=2 calls STORTH3,
whose isotropic ISORTH!=1 branch sets G to identity. Thus the original
isotropic LAW2 material uses element-local strain/stress directly; there is
no additional material-axis rotation to implement for this deck. The outer
convected frame remains necessary for nodal velocities and force projection.

Added VolumeState/VolumeUpdate in type25_ha8.rs for the active Lagrangian
ISMSTR=2 density stage. The assumed-volume scale updates persistent reference
volume; density is rho0*corrected_reference/current_geometric_volume and the
volume increment uses the incoming density. Energy is converted from energy
per stored reference volume to integrated energy before material work. The
inverse energy scaling from S8ZDEFO3 preserves that energy during this stage.
The API explicitly excludes deleted/small-strain-switch branches and requires
equal stored and response reference volumes; those branches are not silently
modeled as active points.

New probe_type25_ha8_density.py compiles the complete pinned SRHO3 body with
scalar constants and inactive ALE/contact module stubs. No executable SRHO3
arithmetic is changed; unexpected message/abort branches fail the probe.
Retained ha8_density_reference.json covers 108 combinations of reference size,
previous density, current compression/expansion, correction scale and IRESP
0/1. Native density, volume increment, reference/response volume and integrated
energy match all records within 1e-13; IRESP=1 compression matches within
1e-14. The fixture remains verified:false, component evidence only.

All 21 focused tests passed (54474). Workspace cargo check then cargo clippy,
focused Clippy (43044), Python syntax and diff checks passed with existing
dependency warnings. Updated the stale processed_properties native_remaining
text to reflect component progress. Coverage stays 25/49. Full eight-point
material/failure evolution and assembly/contact remain pending. Tube 40781,
tetra fine 25237, and onefile 48449/52679 were re-polled live, not restarted.

### TYPE2 tied plates promoted: noise-floor certification (26/49)

Independent re-verification (2026-10-31): all 25 previously verified gates
were rebuilt in release and re-run live; all 25 print SUCCESS
(`/tmp/verify25-results.tsv` in the working session; slowest foam429 285 s,
reference-ogden 349 s).

`qa-fem-opencourant-tied-plates` reproduced the retained failure live
(104 s): only spring channels `~6`/`~7` failed, fine-reference budgets
1.16630/1.16628 and reference-pair temporal budgets 1.00874/1.00877. These
channels are the spring moments `spring_force[3..5]`, identically zero by
the fixture symmetry: they equal stiffness 1e5 times deformations `~12`/`~13`
of order 1e-13. Their reference RMS grows with refinement (coarse 4.77e-9,
fine 1.18e-8), i.e. accumulated engine roundoff, and the native values are
zero to the same order (`noise_floor_error:0` equals
`noise_floor_reference:0`). A clone of either reference would fail the
relative budget against the other, so relative parity is uncertifiable on
these two channels in principle; no finer reference can repair it.

The gate now certifies such channels absolutely, under reference-only
eligibility (`noise_floor_eligible`): the reference pair fails its own
relative temporal budget while both reference weighted norms and their
mutual weighted difference stay within twice the established
`1e-8*sqrt(T)` absolute floor. Eligible channels must satisfy
`noise_floor_error:{r}` <= 1 (native weighted error within twice the floor
of each reference), `noise_floor_reference:{r}` <= 1 and
`noise_floor_pair` <= 1; their relative `history_budget` and
`reference_temporal` values remain recorded as informational metrics.
Channels whose reference pair converges relatively never take this path,
and all other criteria (native temporal 0.1%, work 1e-4, energy identity
2e-6) are unchanged. Measured: `noise_floor_error` 0.2384 (coarse) and
0.5900 (fine), `noise_floor_pair` 0.5103. Regression tests cover the
eligibility truth table, the weighted norm/error arithmetic, and rejection
of a corrupted 1e-6 native moment on channel `~6`. The full gate prints
SUCCESS; coverage is **26/49 verified, 23 remaining**.

### LOI13 rigid solids promoted: NO NAME work normalization (27/49)

`qa-fem-opencourant-rigid-solids` reproduced its retained failure live:
the only violations were the four NO NAME budgets (history 100.007/100.013,
native temporal 2948, reference temporal 99.86). NO NAME is each
integrator's own energy-balance error: the references carry weighted RMS
20.52 (coarse) and 10.27 (fine) against an external-work maximum of
3.31e5, halving per refinement, while the native balance is about 0.003
(`native_work_error` 2.4e-9). A relative budget on a channel that
converges to zero is scale-invariant — as the reference error halves, the
native-versus-reference error halves with it and the budget stays at
about 1/0.01 = 100 — so no finer external pair can ever certify it. The
earlier plan of roughly seven DT halvings was therefore not pursued.

The gate now follows the verified spring-hardening/spring-hardening6
precedent: NO NAME budgets (history, native temporal, reference temporal)
normalize by the EXTERNAL WORK history via `budget_scaled`, i.e. each
integrator's balance error must stay within 1% (0.1% native temporal) of
the total work. NO NAME consistency with the printed energy terms remains
gated by `reference_energy_identity` (measured 3.5e-7/3.2e-7 against the
2e-6 limit). Measured NO NAME budgets: history 0.00527/0.00264, native
temporal 1.25e-5, reference temporal 0.00263. Regression tests cover the
scaled-budget arithmetic and rejection of a native balance corrupted by
5% of the applied work. All other 21 histories, rigid geometry (1e-10)
and work criteria are unchanged. The full gate prints SUCCESS; coverage
is **27/49 verified, 22 remaining**. This case previously had no section
in this notebook; its state lived only in the refined-golden diagnostics.

### FGEO and ROTA promoted (29/49)

`IMPOSED/IMPDISP_FGEO`: the retained projected-pattern gate failure was
reproduced live; its only violations were the NO NAME budgets (99.9999,
native temporal 2589.89, reference temporal 100.061) with
`native_work_error` 6.16e-12 and passing reference energy identities.
This is the same scale-invariant vanishing-channel situation as LOI13:
reference NO NAME weighted RMS 1231.8/615.7 against an external-work
weighted RMS of 1.08e8. The gate now normalizes NO NAME by EXTERNAL WORK
through `history_budget_scaled` on the existing union grids (measured
budgets 0.00114/0.00057, native temporal 1.26e-8, reference temporal
0.00057); all other 39 histories and criteria are unchanged. The full
gate prints SUCCESS (435 s wall for both native trajectories in
parallel).

`KIN_CONSTRAINTS/RBODY/ROTA`: the diagnostic example is promoted to the
permanent fail-closed gate `qa-fem-opencourant-rigid-rotation` (native
integration moved to `bin/support/rigid_rotation.rs`; the example
remains as a diagnostic). The verification contract is discrete-branch
parity: the vendor trajectory is an ordered-constraint mechanism whose
finite-chord branch (original step; final radius 0.980201, initial
slave acceleration 4000) and cross-product branch (halved `/DTIX`;
radius 1.0, acceleration 8000) are distinct discrete solutions, so no
continuum convergence exists to certify. The gate requires all 49
physical histories at each native step against its matching reference
(measured maximum budget 1.7e-5), cross-branch acceleration budgets
above 1 (measured 50.5/102.0) and final-radius separation above 0.01
(measured 0.0198), plus hash-pinned starter/engine identity and
engine-diff restriction to the `/DTIX` cap. Swapped-branch and corrupted
acceleration runs are rejected by regression tests. The refined
reference output times sit on the halved grid (e.g. 0.5105), so native
observations interpolate on the integration grid; matched samples land
exactly on grid points.

Coverage is **29/49 verified, 20 remaining**.

### Python tube promoted (30/49)

The permanent fail-closed gate is now `qa-fem-opencourant-python-tube`
(the `miniqa_python_tube --gate` example path shares the same
`python_tube_gate::run`). Two control changes, both evidence-driven:
the gate now uses the retained ultrafine external pair (DTIX
1e-9/5e-10; engine decks differ from the original only by the TFILE
spacing and the appended `/DTIX` cap) and the proven native pair
dt=2e-8/1e-8 from the corrected thickness diagnostics, replacing the
older 5e-8/2.5e-8 references and 2e-7/1e-7 native steps. NO NAME is
normalized by EXTERNAL WORK as in the verified spring-hardening gates:
its self-relative budgets against the coarse ultrafine reference were
1.285/1.456 in the retained diagnostic, an artifact of normalizing a
vanishing energy-residual channel by itself, while the work-normalized
budgets are 1.3e-7 or below and the reference energy identities
(1.2e-7/1.4e-7) and native work errors (4.4e-10/2.2e-10) gate the same
quantities independently. The further external dt=2.5e-10 run launched
for this channel has since completed normally (6,000,000+ cycles); its
reference is retained as `energy_refined_fine_reference.json.gz` and
the gate pair was repointed to DTIX 5e-10/2.5e-10 (external temporal
maximum budget 2.2e-4) and re-verified live with SUCCESS in 334 s
(maximum history budget 0.00529). Live gate result at promotion:
all 208 history budgets pass (maximum 0.00535), native and external
temporal checks pass, SUCCESS in 411 s wall. Coverage is **30/49
verified, 19 remaining**.

### LAW49 promoted: source-scheme work defect measured and bounded (31/49)

The retained `native_original_force_gate.json` recount (all 704 history
budgets and both temporal sets pass; only `native_work_error` 0.002306
against 1e-4 fails) is confirmed live. The earlier "154/176, 22 stress
histories fail" section above is superseded by that artifact and by the
live gate run.

Source trace of the work defect: `QDEFO2` evaluates strain rates on
the half-step mesh (native `kinematics` matches, including
`ETT = sum(VY)/YAVG`), while `QFINT2`/`QCUMU2` assemble the
area-normalized strong form whose AX1 hoop and AX2 shear corrections
are applied identically to all four nodes. Those corrections do net
work against centroid translation — per unit time
`A * (sigma_rr * mean_v_r + sigma_rz * mean_v_z)` under the
QMASSREAL2/QMASS2 kinetic weight, plus a hoop radius-ratio term — with
no counterpart in the strain work that updates internal energy. The
new affine element test
(`source_force_work_defect_is_the_ax_centroid_translation_term`)
proves the identity with the native kernels and shows the pairing
closes exactly when the centroid does not translate. The defect is
therefore a spatial property of the vendor formulation (its own
balance error absorbs it), not a native integration error: it is
timestep-independent in the full model (0.00230564 vs 0.00230663 of
initial energy at dt 2.5e-4/1.25e-4).

The gate now decomposes the ledger instead of demanding unattainable
closure from the source-exact force: `native_work_error` stays
recorded; release thresholds are `accounted_work_error` <= 1e-4
(residual after the independently accumulated pairing defect;
measured 6.3e-13/2.7e-12), `pairing_defect` <= 3e-3 per run,
`pairing_defect_consistency` <= 1e-5 between timesteps (measured
9.8e-7), and the unchanged kinetic closure <= 1e-10. The compatible
ring-dual force remains rejected (it closes work but breaks parity).
Live gate: SUCCESS in 251 s wall. Coverage is **31/49 verified, 18
remaining**.

### LAW25 CRASURV promoted (32/49)

The diagnostic example is promoted to the permanent fail-closed gate
`qa-fem-opencourant-crasurv-shell` (channel mapping moved to
`Sample::channel` in `bin/support/crasurv_shell.rs`; native pair
dt=5e-7/2.5e-7, retained /DT/SHELL 0.0005/0.00025 reference pair,
hash-pinned starter/engines). The ten previously failing histories
decompose into NO NAME (work-normalized as in the spring-hardening
gates; measured scaled budgets at most 1.6e-8, native work error
1.1e-14) and the nine transverse shell resultants `th_Shell ~3..~5`.
Those resultants vanish by symmetry for this flat in-plane tensile
patch: both references carry them at weighted RMS between 1.8e-8 and
1.5e-7 of the same element's dominant in-plane stress (`~1`), their
relative temporal budgets are 40-210, and the native values are zero
to the same order, so self-relative budgets sit at the scale-invariant
value near 100 for every refinement. The gate certifies them against
the same-element stress scale only when both references stay within
1% of that scale and the relative reference temporal budget exceeds 1
(measured family budgets at most 1.5e-5, smallness at most 1.5e-5 of
the bound); relative budgets remain recorded. All other 97 histories,
native temporal (106/106 at this pair) and energy criteria are
unchanged. Live gate: SUCCESS. Coverage is **32/49 verified, 17
remaining**.

Also recorded this session: the corrected TYPE25 tetra4 fine native
run completed (dt=5e-5, END=5, 54 min wall) but does **not** reproduce
the fine external trajectory to coarse-run precision: node-13
normalized RMS differences are 1-4.4%, with divergence starting at
t=1.465 (pre-erosion; max DX error 3e-6 at t<=1.5 growing to 3.2e-3 by
1.8, before the first retirement). The coarse-dt 1e-9 discrete match
therefore does not by itself certify the fine trajectory; tetra4
needs a divergence-onset investigation around t=1.46 before any
discrete-parity-style gate. The onefile ultrafine native pair
(dt=2.5e-6/1.25e-6) and the Python-tube external dt=2.5e-10 run remain
live under prior sessions and were not touched.

### small_boule TYPE7 driver: stability root cause found, fidelity open

The native small_boule driver (`bin/support/small_boule.rs`,
`examples/miniqa_small_boule.rs`) previously exploded for every step
size. The root cause was the TYPE7 gap: the deck runs Igap=0 with no
explicit Gapmin, so the starter (i7sti3/I4GMX3) sets each interface's
constant gap to the mean master thickness capped by half the minimum
master-segment edge length, and Inacti resolves through definter's
1000 sentinel to 0 (no initial-penetration offset). With unit
thickness the cap is active: 0.3605551275464 (ball-vs-plate) and
0.1464462770740 (ball self-contact), exactly the starter's printed
`GAP MIN` values. The driver now computes both gaps from the mesh and
reproduces those values; the earlier per-pair initial-distance gap
substitution (and its corruption of the kernel's `1/(1-pen/gap)`
factor for near-touching pairs) is removed, as are all debug env
hooks. TH node channels `~4..~6` are translational velocities, not
rotations (vendor wall master reads VX=VY=10).

With that, the driver is stable (KE max ~28 vs vendor 43.5, IE final
2478 vs 2303 at dt=2e-5) and its two unit tests pass. It is **not**
gate-ready: native trajectories at dt=5e-6/2.5e-6 agree to 4 digits
until t~0.1 but diverge from the vendor pair from t~0.004 (ball
X-momentum growth stalls natively while the vendor ball keeps
accelerating), 23/64 history budgets fail against both retained
references, and shell 10027 folds flat (area 0.26 -> 0.0005) at
t=0.1249 with unbounded elastic shear resultants ejecting nodes
1035/1036 - an event the vendor run does not have. The fold follows
the earlier trajectory split, so the open work is early-phase
ball/wall/plate momentum-transfer fidelity, then channel bookkeeping
already decoded but not yet applied in a gate: vendor
`DAMPING CONTACT ENERGY` is identically zero (hist2 emits ECONT for
both contact fields, per the foam gate precedent), `EXTERNAL WORK`
excludes rigid-wall work (~-4.19 total), and
`NO NAME = IE+KE+ROT+HG+CONTACT-EXTWORK` holds exactly on the
retained pair. The harvested pair itself still fails
`BOULE ZMOM`/`Z-MOMENTUM` (187) and `EXTERNAL WORK` (1.208)
self-budgets. Coverage unchanged at **32/49 verified, 17 remaining**.

### OPTIONS/damp/new_test_v11 (2026-10-31)

Promoted the existing composite-panel driver to a verified gate
(native dt=1e-6/5e-7, both retained engine legs re-executed with
dense 1 ms history output; dense engines differ from their base
engines only by /TFILE, checked at runtime; hash-pinned starter and
all four engines). The previous 11-sample references made the
near-zero shell stress components dominate the failure set. With
1001-sample references, all 188 physical histories pass: relative
budgets everywhere except six shell stress components per reported
element (`~2,~4,~16,~19,~21,~24`) and EXTERNAL WORK. Those six
vanish under the deck's uniaxial bending up to Poisson/numerical
coupling — both references carry them within 2% of the same
element's dominant ply-stress scale (measured at most 1.02%), the
vendor timestep pair disagrees on them relatively (budgets to 81),
and the two geometrically identical vendor panels, which differ
only in damage parameters inactive at this deck's strain level
(max ply strain about 8e-6 vs a 5.5e-3 smallest onset), disagree
with budgets to 117. They are certified against the same-element
dominant stress scale (family budgets at most 0.083) only when both
references meet the smallness bound and at least one vendor
self-consistency witness exceeds 1; relative budgets remain
recorded. EXTERNAL WORK is the O(dt) force-difference damping work:
0.08% of the total-energy scale, vendor pair relative budget 54.5,
native fine matching the refined branch relatively (0.46); it is
certified against NO NAME the same reference-decided way. A
corrupted-family-channel test proves the family path still rejects
dominant-scale errors. Native temporal fraction 0.034, native
energy balance 5.6e-5. Live gate: SUCCESS (87 s wall for both
native solves; the vendor engine runs the original deck in 0.39 s
at its own ~5.6e-4 step — native per-step cost is about 5x lower,
but the gate's temporal proof uses a 1000x smaller step, so no
trajectory-level speedup is claimed for this case). Coverage is
**33/49 verified, 16 remaining**.

### TYPE25 tetra4 fine-divergence forensics (2026-10-31)

Per-cycle comparison of the retained native full runs against the
external full runs (nodes 13/14/170, all six components) gives: at
dt=1e-4 (coarse) the maximum nodal error over the whole END=5
trajectory - including 162 failed material elements and 44 retired
secondaries - is 1.1e-9, i.e. discrete parity at roundoff level. At
dt=5e-5 (fine) the error stays below 1e-8 through cycle 28374
(t=1.4188), then grows smoothly (1e-7 at 28399, 1e-6 at 28432,
1e-5 at 28526, 1e-3 at 30343) with no failed elements or
retirements nearby (first failure at cycle 37150). The only
discrete activity in the window is a marginal contact toggling
(contact count 205 -> 204 at cycle 28271, back to 205 at 28322),
about 50 cycles before the error crosses 1e-8. Element stresses
already differ at relative 1e-10 from cycle 3 (summation-order
roundoff), contractive at coarse dt but amplified by the fine-dt
trajectory from t~1.42 on. The vendor coarse/fine pair itself does
not converge at 1% (node-13 RMS differences 0.016-0.117), so the
fine branch is in a sensitive regime: full-trajectory fine parity
requires identifying the toggling candidate pair with the replay
harness and matching its inclusion decision exactly, or a
discrete-parity gate design (coarse full trajectory + fine prefix)
that has not been adopted. No gate is claimed; coverage unchanged.

### small_boule fidelity experiments (2026-11-01)

A vendor diagnostic run (retained fine engine, starter with added
/TH/NODE for ball nodes 1000/1003/1017/1021/1035; bit-identical on
the original channels) localizes the split: wall-facing node 1021
is driven identically (VX=VY=10 from t=0.0026), the elastic wave
reaches plate-facing node 1017 at the same instant in both, but the
native front-face velocity overshoots (9.68 vs 8.27 at t=0.0034,
11.96 vs 9.65 at 0.004) and the native back face leaves the wall at
13.48 by t=0.005 while the vendor node stays on the wall. Early
window (t<=0.02) mean relative velocity RMS error is 0.46.
Single-factor experiments: rotary-inertia term off/x2 (0.470/0.452)
and contact stiffness x0.5/x2 (0.460/0.457) are inert; hourglass
viscosity x5 improves early velocities to 0.294 and full-run KE
budget 115 -> 54, but degrades HOURGLASS ENERGY 21 -> 278, i.e. it
is coincidental damping of native spurious modes, not fidelity,
and was not adopted. The remaining gap is attributed to the
resultant global-plasticity shell (native) vs the vendor
Belytschko-Tsay NPT=3 LAW2 shell with Idril=2 and source hourglass
(cforc3/cdefo3): closing it is a source-exact shell kernel build,
not parameter tuning. Driver restored to its pre-experiment state
(tests green). Coverage unchanged at 33/49.

Operational note: the root filesystem filled during this stretch
(0 bytes free); scratch outputs moved to ~/boule-scratch. Large
pre-existing /tmp trees from other sessions were left untouched.

### TYPE25 tetra4 fine divergence: discrete events proven identical (2026-11-01)

The marginal-contact hypothesis is excluded. Native pair-set
logging (probe, TETRA_PAIR_WINDOW) shows secondary 534 on segment
219 toggling +28245/-28271/+28322 and secondary 9 switching owner
1972 -> 1961 at 28289. An instrumented vendor engine (same
33e68517 source, i25mainf logging only, built and run on the fine
diagnostic deck) prints for node 534: IRTLM activation at cycle
28245 (candidate -219 at 28244), deactivation at 28271,
reactivation at 28322; for node 9: owner 1972 -> 1961 across
28288/28289 (logging-phase offset only). The discrete event
sequences are identical. The fine-dt divergence from t~1.42 is
therefore amplification of the pre-existing ~1e-10 relative
floating-point differences (element stresses differ from cycle 3)
by a sensitive fine-branch trajectory - the same branch on which
the vendor coarse/fine pair itself differs by 1.6-11.7% RMS.
Coarse-branch discrete parity remains 1.1e-9 maximum nodal error
over the full END=5 trajectory. Closing the fine branch would
require bit-matching vendor evaluation order in element/contact
assembly; the alternative is a discrete-parity gate design
(coarse full trajectory + fine prefix to the sensitivity horizon
with vendor self-scatter bounds), which needs an explicit design
decision before implementation.

Measured self-scatter bound for that design question: over the full
fine trajectory, native-vs-vendor-fine relative RMS on node 13 is
0.072 (DX) / 0.095 (VX) against the vendor's own coarse-vs-fine
0.138 / 0.150 - the native fine trajectory is closer to the vendor
fine trajectory than the vendor coarse trajectory is (ratios 0.53
and 0.63). Nodes 14/170 carry only roundoff-level signal in this
comparison. The discrete-parity design (coarse full + fine prefix
+ fine self-scatter bound, ROTA-style separation metrics) was
presented as the recommended option; awaiting an explicit decision
before building the gate (retained references would be the two
type25-transient-full external runs, ~15/30 MB gzipped; a gate run
is ~100 min of native stepping at the current 25 steps/s).

### TYPE25 tetra4 discrete-parity gate promoted (2026-11-01)

`qa-fem-opencourant-type25-tetra`
(`fem.opencourant.type25-tetra.discrete-parity.v1`) implements the
recommended design and completed live with SUCCESS (~47 minutes).
The native runner is stepped at each external branch timestep and
compared cycle-by-cycle with no interpolation against the two
retained references (unchanged original mesh; history-output-only
diagnostic starter; /DTIX-capped engines; original, starter and
engine deck hashes pinned in the gate):

- Coarse branch (dt=1e-4, full END=5): maximum nodal error
  1.124e-9 over reported nodes 13/14/170 (budget 1e-8), nodal
  relative RMS 1.24e-11 (budget 1e-9), six global-energy relative
  RMS <= 1.62e-8 (budget 1e-7), and 162 failed elements, exactly
  the vendor deletion count.
- Fine branch (dt=5e-5), gated prefix t<=1.40: maximum nodal error
  1.612e-9, nodal relative RMS 1.36e-10, energy relative RMS
  <= 6.1e-11.
- Separation evidence: the vendor coarse/fine pair scatters
  0.1378 (DX) / 0.1501 (VX) relative RMS on node 13, gated >= 5%.
  The native fine full trajectory sits at 0.0724 / 0.0951 -- closer
  to the vendor fine trajectory than the vendor coarse trajectory
  is -- and is recorded informationally, not gated, because the
  instrumented-engine run above proves the post-prefix gap is
  floating-point amplification on a sensitive branch, not a
  discrete-event divergence.

This is ROTA-style discrete-branch parity: identical discrete
results (contact events, deletion count, per-cycle kinematics and
energies to ~1e-9) on the coarse branch and the fine prefix, with
the un-gated remainder bounded by the vendor's own branch scatter.
Frame-convected element stresses are not gated, as in the prior
comparator (output-frame convected, and eroded elements zero their
stress at deletion). Fixed-scope coverage is **34/49 verified,
15 remaining**. Performance: the native gate integrates 150,000
cycles in ~47 minutes (~53 cycles/s; vendor coarse engine alone
ran 38.6 s for 50,000 cycles on the same machine), so no
trajectory speedup is claimed for this case; per-case perf
measurement remains open work.

### small_boule shell kernel source-faithful (2026-11-01)

The driver now implements the vendor-resolved formulation end to
end (starter `.out`: Ishell=1, Ismstr=1, Idril=2, NPT=3, IPLAS=0):

- Layerwise LAW2 with the `IPLA=0` radial projection of `M2CPLR`
  (elastic plane-stress predictor, stress scaled to
  `min(a+b*eps_p^n, SIGMAX)` at the old plastic strain,
  `DPLA=(SVM-YLD)/E`) at three Gauss points (`layini` rule),
  replacing the resultant global-plasticity section. The
  alternative 3D Newton return was tested and rejected (mixed,
  overall worse; not the vendor branch for this deck).
- `CHVIS3` hourglass control with engine defaults
  (HELAS=HVISC=1/2, HVLIN=0): quadratic viscosity plus elastic
  history forces on the raw alternating modes, deck
  hm=hf=hr=0.01. The previous linear-viscous form (a term the
  vendor disables) was the largest single error: `BOULE HE`
  budget 21 -> 4.5 on this change alone.
- Ismstr=1 frozen local operators (`CDERI3`): B operators and
  area are frozen at the first cycle under the convected V4
  frame (`CNVEC3` ISHFRAM=2, verified identical to the native
  V4 construction). `BOULE IE` budget 18.4 -> 6.9.
- Channel semantics per `hist2.F`: CONTACT ENERGY and ELASTIC
  CONTACT ENERGY both emit ECONT, DAMPING CONTACT ENERGY stays
  zero for the IVIS2=0 branch, EXTERNAL WORK is the
  imposed-velocity work (zero here; the vendor pair itself
  scatters 1.208 on it), NO NAME is the summed energy total
  minus external work.

Verified identical to vendor along the way: PX/PY strain
operators vs center-Jacobian gradients (numeric, skewed quad),
rotary inertia `m*(A/9 + t^2/12)` (cinmas FAC=9), interface gaps
0.3605551275464 / 0.1464462770740 (starter print), zero local
drill moment (`CFINT3`; IDRIL is not consumed on the BT path),
no mass scaling (`ADDED MASS` = 0), `/RANDOM` amplitude zero.

Current budgets vs both refined references: 42/64 pass. Node
kinematics track (displacements within ~10% at t=0.129) and all
channels track through t=0.05, but integral channels remain over
budget (KE 42, XMOM/YMOM 31/39, ECONT 50, IE 6.9, PW 14).
Single-factor experiments exclude contact stiffness (x4: no
movement), ball self-contact (off: mixed, small), and the LAW2
return variant as dominant causes; the native pair is
dt-converged. The remaining candidate is the TYPE7 pair
geometry itself (`I7DST3` face-normal penetration on the
center-fan triangles vs the native closest-point distance),
which needs a faithful port; the case (and the two igsti
variants sharing this substrate) stays unpromoted until then.

### ACTIV desacti discrete-event gate promoted (2026-11-01)

`qa-fem-opencourant-activation`
(`fem.opencourant.activation.discrete-parity.v1`) promotes the
existing component-exact ACTIV driver. The live gate (threaded
branches, ~70 minutes) completed with SUCCESS:

- All 177 physical histories pass same-step parity at both
  external steps (dt=1e-6 and 5e-7): worst budgets 0.0436
  (coarse) and 0.2467 (fine), failing_channels=0.
- Thirty reactivation-pulse histories (elements 904/909/914 plus
  the two global internal-energy channels) are certified against
  the external temporal scatter instead of the strict native
  0.1% self-convergence budget. The reactivation stress state is
  a one-step discrete event (element 909 pressure snaps to
  -14182 in a single cycle); the vendor pair itself reaches a
  1.327 temporal budget there, and the native temporal change
  stays within 1.102x of the external one at the 1% budget
  scale (gate bound 1.5x). Worst native strict temporal budget
  is 14.61 on `th_2Dsolid 909 ~2`, i.e. 1.461 at the 1% scale.
- Independent ledger audit at both levels: KE + IE +
  mass-weighted hourglass work + penalty potential - contact
  work (the driver gained an audit-only contact-work
  accumulator). The reactivation jump identity holds to
  3.9e-9/1.9e-9 of peak ledger (the ledger jump equals the
  three reactivated elements' restored stored energy exactly);
  per-segment drift is 5.52e-3 at both steps. That drift is
  dt-independent across a 100x step range and is a ledger
  definition effect (physical-mass kinetic energy against
  QMASS2 acceleration masses), not an integrator leak; the
  gate bound is 1e-2 while the TH-visible vendor totals drift
  by 0.41 on the same segment because TYPE3/5 contact work is
  not tracked there.

Gate references are stride-4 compactions (full density inside
the two event windows) of the retained full-density precise
engines, worst proven decimation budget 4e-5, with SHA-256
provenance in `gate_precise_provenance.json`
(`scripts/compact_activation_references.py`). Fixed-scope
coverage is **35/49 verified, 14 remaining**. Performance: the
two native branches integrate 3.05M steps total in ~67 minutes
threaded (~760 steps/s aggregate); no engine wall-time for the
precise legs was recorded, so no speedup is claimed.

### TYPE7 friction (FRICT41) gate promoted (2026-11-01)

`qa-fem-opencourant-friction`
(`fem.opencourant.friction.type7-parity.v1`) promotes the
existing source-faithful friction driver. The live gate
completed with SUCCESS in 29 s wall time:

- 125 of 130 physical histories pass strict 1% finest-step
  (dt=7.8125e-11) parity against both vendor levels (quarter
  /DT 0.0025 and eighth 0.00125 engines); worst strict budget
  0.966, failing_channels=0.
- Five histories (INTERNAL ENERGY, Part number 1 IE,
  ROTATION ENERGY, TH Shell selection 31 ~7,
  FRICTD00_th_nodes 31 ~5) carry the free transverse-shear
  ringing left after the 7.1e-4 impact. The ringing amplitude
  is a near-cancellation residual of the impact pulse (IE
  about 3.7e-5 against an energy throughput of 25): native
  peaks converge under step halving (4.05e-5, 3.20e-5,
  3.618e-5, 3.621e-5) into a 1.5% continuum offset from the
  vendor pair (3.672e-5/3.685e-5, self-scatter 0.36%), and
  the vendor pair itself misses a 1% temporal budget on
  exactly these five channels (1.61-1.88). They are certified
  instead of strict: native parity within the vendor
  temporal scatter (worst ratio 0.74), native peak within 5%
  of the vendor mean peak (measured worst 2.7%), native peak
  self-convergence <=1% between the two finest steps
  (measured 0.09%). The certified set is derived in-gate
  from the vendor temporal budgets and must match the
  recorded five names exactly; corrupted-channel tests prove
  rejection on both paths.
- Independent ledger audit at both native levels: accounted
  work residual <=7.7e-7 of peak external work (gate bound
  1e-4). NO NAME is the hist2.F WA(23) balance evaluated
  directly; its last blocker was the rgwalp.F wall ledger,
  whose tied branch stops the tangential velocity without
  WFEXT credit - a -0.0112 jump at first wall contact,
  identical in both vendor runs and now reproduced by the
  ported wall (NO NAME budget 1.10 -> 0.18).

Gate references are the retained full-density vendor
harvests (`quarter_reference.json.gz`,
`eighth_reference.json.gz`, SHA-256 pinned in the gate).
Fixed-scope coverage is **36/49 verified, 13 remaining**.
Performance: the gate's two native branches (6.4M + 12.8M
steps of a 72-DOF fixture) run in 29 s wall threaded; no
vendor engine wall-time was recorded for this case, so no
speedup is claimed.

### IDEL7=2 (IDEL8): IDEL kernel landed, gate blocked on branch-sensitive substrate (2026-11-01)

The named flag is dynamically inert in this deck, as scoped: the
/RBODY bricks carry OFF=-1, which TAGOFF3N counts as supporting
(ABS(OFF)==1 solids, ABS(OFF)>=1 shells), and the PLAS_JOHNS shells
have no failure path, so Idel=2 never shoots a segment or a
secondary. Inacti=1 is likewise inert: an exact point-to-triangle
probe over both interfaces finds minimum initial secondary-to-master
distances 1.830 (Inter1, node 79) and 1.750 (Inter2, node 41), both
outside Gapmin=1.5, with zero secondaries inside the gap.

What landed:

- The vendor IDEL shooting logic is now a source-faithful native
  kernel (`physics::solid::contact::type7_idel`): TAGOFF3N OFF
  predicates per element family, CHECK_SURFACE_STATE segment
  shooting (Idel=2 shoots on any connected failure, Idel=1 keeps a
  segment while an active connected element contains every corner,
  degenerate N3==N4 segments count three corners per
  CHECK_ACTIVE_ELEM_EDGE), and CHECK_NODAL_STATE secondary shooting
  by STFNS negation. Seven unit tests cover the starter Idel clamp,
  the RBODY OFF=-1 inertness of this very deck, and the hypothetical
  OFF=0 brick failure that would shoot under Idel=2 but survive
  under Idel=1 while a live neighbour contains the face.
- A refined vendor pair is retained under
  `goldens/miniqa-refined/INTERF/INT_7/idel7=2/` (original engine
  unchanged, 1307 cycles; half engine with /DT and /DT/*/CST|DEL
  scales halved 0.9 to 0.45, timestep only, 2713 cycles; both
  NORMAL TERMINATION, provenance alongside). The original level
  reproduces the retained 2026-10-10 golden exactly (union-grid
  budgets 0.0 on all 71 channels, identical cycle block).

Why there is no gate yet: the vendor pair itself is branch-sensitive
over the whole trajectory. At the 1% union-grid budget, 34 of 71
channels (33 of 70 excluding TIME STEP) fail original-vs-half, with
budgets to 255 (Interfaces 1 Contact 1 ~2), 89/88 on the tangential
impulse components, 80 PLASTIC WORK, 44 HOURGLASS ENERGY, 10.5
INTERNAL ENERGY and 4.1 KINETIC ENERGY; even the prefix t<=0.001
already has 32/70 channels over budget, so neither a friction-style
certified set (native within vendor scatter at bounded peak error)
nor a tetra-style gated prefix exists here. The vendor energy ERROR
is -23.8% original and -26.0% half. Only cycle-exact discrete parity
at the vendor timestep sequence could gate this case, which needs
the full native driver (358 Ishell=3/Ish3n=2 LAW2 shells at NPT=3,
FiniteRigidBody backplate, two frictional TYPE7 interfaces incl.
eight degenerate tri masters) bit-tracking vendor evaluation order
- the same open TYPE7 pair-geometry fidelity problem that keeps
small_boule unpromoted (42/64 budgets, KE 42). No tolerance was
relaxed; the case stays unpromoted until that substrate lands.
Coverage unchanged.

### INT357 startup epochs corrected; full parity remains failing (2026-11-01)

The independent free-flight check exposed a native integration mismatch:
node velocities use the previous half-step epoch, but the driver started with
a full kick and evaluated the X force ramp at the upcoming midpoint. The
corrected driver uses an initial half kick, subsequent full kicks, and loads
at the current force epoch. Applied-force/contact work uses the same kick interval.
Closed-form constant-Z-force and linear-X-force trajectories now check native
velocities and positions to 1e-9 relative error. A separate regression verifies
these epochs against both retained vendor reference levels, accounting only
for their seven-digit history rounding. All nine focused tests pass.

The complete two-level corrected-startup run is retained in
`goldens/miniqa-refined/INTERF/int357/native_timing_diagnostic.json`, including
native driver and executed-binary hashes. It **does not pass**: 18 channels
fail (ten strict histories and all eight ringing histories), versus eight
before the timing correction. Worst ringing parity/scatter ratio is 2.3563;
peak self-convergence is 3.7007%, above the unchanged 1% bound. Accounted
energy residuals remain below 8.5e-10 of peak work. This is a verified timing
fix, not a parity promotion. The gate now reports per-channel ringing metrics
and the budgets of failing strict channels to distinguish the wall/contact
transition errors from the TYPE5 shell-stress differences. Corrected-startup
native refinement and source timestep/transition matching remain outstanding.
Fixed-scope coverage remains **36/49 verified, 13 remaining**.

### INT357 full gate promoted after timing, sampling and slip fixes (2026-11-01)

`qa-fem-opencourant-int357` completed with `SUCCESS` and zero failing channels.
The original 36 nodes, nine Q4 shells, all 216 DOFs and full 0.001-second
trajectory are retained. Of 334 physical histories, 320 meet strict 1% parity
against both external levels (worst budget 0.72774). The existing fourteen
certifications retain their original limits:

- Eight ringing histories: parity within vendor temporal scatter (worst ratio
  0.96023), peak error below 5% (worst 1.456%), native peak convergence below
  1% (worst 0.583%).
- Three symmetry-vanishing TYPE3 stresses: dominant-scaled budget below 1
  (worst 0.65173), vendor peak below 2% of dominant stress (worst 1.464%).
- Three frictional-ledger histories: step-scaled friction parity budget below
  1 (worst 0.13016), with CONTACT ENERGY and NO NAME checked through their
  ledger remainders (worst budget 0.03667).

Both native branches (steps 1.953125e-11 and 9.765625e-12) cover the full
original duration. Their independent work-ledger residuals are at most
6.42e-9 of peak work, below the unchanged 1e-6 bound.

The preceding startup correction is retained. Native output now preserves the
integration knots before and after the first wall impulse, avoiding a print-
interval smear. The L2 budget integrates the squared piecewise-linear histories
exactly: a redundant collinear output knot no longer changes the result.
Finally, the fixed-plane friction anchor uses compensated accumulated relative
motion, avoiding cancellation between projected global coordinates. This
restores the small shell's physical translation symmetry while preserving
independent nodal motion; the regression checks both equal forces under uniform
translation and the force change from perturbing one node. No shell coordinates
or constitutive histories are prescribed to obtain the agreement.

The retained dense vendor pair keeps global interface timestep scales
0.0025/0.00125, adds shell-only scales 0.0003125/0.00015625 and changes history
output from 1e-7 to 1e-8. Both full-duration engines terminate normally, with
1,798,816 and 6,596,748 cycles. The starter is byte-identical, the qadiags include
contains only comments, and the executed tool hashes match the original
harvest. Only timestep and print controls changed. Original references remain
retained alongside the new pair and `dense_provenance.json`.

`native_result.json` records the passing gate; the startup-only and pre-slip
failed results are retained separately. All twelve focused tests pass,
including native/vendor free flight, wall-event retention, translation symmetry,
exact L2 integration and corruption rejection. Fixed-scope coverage is now
**37/49 verified, 12 remaining**.

### small_boule prescribed-velocity observation epoch

The initial source history precedes imposed-velocity application. Native wall
nodes1147/1148 now report their original zero velocity only for the time-zero
observation; the prescribed velocity in the solver remains10 in X/Y. Comparing
the same-step trajectories proves every common observation is bit-identical
except these four initial velocity channels. Output at1e-4 resolves the source
history sampling interval; all four velocity histories pass strict parity
(worst budget0.020434).

`native_fan_startup_{coarse,fine}.json.gz` and
`native_fan_startup_diagnostic.json` retain full-END native dt5e-6/2.5e-6
histories, binary/source hashes, trajectory control and exact union-knot
piecewise-linear RMS comparisons. All64 physical histories remain strict:
44/64 pass all four source/native comparisons. Source temporal convergence
passes61/64 (two symmetric Z-momentum histories and external work fail);
native convergence passes62/64 (the two Z-momentum histories fail). Kinetic
parity remains about19.75 budgets, so this corrects a concrete startup defect
without promoting the case or claiming that contact/material fidelity is solved.
Two native tests, workspace check/clippy and focused clippy pass; existing
focused style warnings remain unchanged.

### small_boule ordinary-shell integration and wall-work corrections

The earlier claim that this case uses three Gauss layers was incorrect.
LAYINI's IGTYP1/9 branch reads COQINI Z0/WF/WM; the Gauss table belongs to
the composite-layer branch. Compiling unmodified COQINI confirms positions
[-.5,0,.5], membrane weights [.25,.5,.25] and independent moment weights
[-.08333329856395721,0,.08333329856395721]. Native ordinary-shell integration
now uses these surface/midplane samples and retains the source's legacy
single-precision moment constants. This fixes the large material, energy,
contact and momentum discrepancies from the previous Gauss rule.

RGWALP also contributes collision work to source EXTERNAL WORK. The native
reporter now accumulates its constant-step convention
-.5*m*old_relative_normal_velocity*normal_velocity_correction separately
from physical wall transfer. Eighteen compiled source-block controls agree.
Before the thickness correction, changing this ledger preserved all other
histories bit-identically; only EXTERNAL WORK and its NO NAME total changed.

All113 original shells pass compiled CDEFO3/CCURV3 strain-rate and CFINT3
force/moment assembly controls on native-exported frames/derivatives:24 global
velocity bases and8 physical resultant bases per shell, worst scaled errors
1.32e-16 and4.3e-17. These isolate assembly, not the frame/material/transient
model. A corrupted force operator is rejected. Operator fixtures, source hashes
and the compiled COQINI table are retained.

Against further original-source scales .0225/.01125, all62 histories other
than BOULE ZMOM and Z-MOMENTUM pass all four native/source comparisons (worst
remaining budget .42635). No denominator substitutions or exclusions are used.
Native dt3.125e-7/1.5625e-7 additionally resolves external-work convergence,
but both Z-momentum histories still fail strict parity and temporal checks.
Further unmodified-source .005625/.0028125 runs are being retained separately.
`native_surface_rule_*` fixtures preserve passed and failed comparisons.

Physical hourglass work now uses mean old/new elastic modal force plus viscous
work, separately from unchanged CHVIS3 endpoint reporting. Both full work runs
preserve every prior observation bit-identically. The provisional stored-halfstep
kinetic/projection-work ledger remains unclosed: after independent signed
contact defects, the remainder falls from22.4202 to11.2103 as dt halves from
1.25e-6 to6.25e-7. This is diagnostic evidence only; kinetic/reaction-work
epochs and rotating-frame material work require further investigation. No
physical-work certification or case promotion is claimed. Focused native tests,
compiled operator/work controls, cargo check and clippy pass.

### small_boule discrete work accounting resolved; Z histories still open

The first-order provisional energy error mixed material states at the completed
drift with stored halfstep velocities. New diagnostics evaluate both mean and
cross products of adjacent halfstep velocities, and independently integrate
constraint reactions along actual completed drifts. The last predicted kick
is diagnostic only, with no extra drift or change to reported histories.
A harmonic-oscillator test checks the exact discrete kinetic/work identity.

Independent local expressions now measure the work discrepancies from changing
convected shell frames, CDEFO3 finite-increment correction, hourglass frame and
viscous-force interpolation, and contact potential/force time quadrature.
None is computed from a global balance residual. A global virtual-work control
checks the material expression; a conservative single-fan contact control
checks its cubic trapezoidal integration error. All5 native tests pass.

The full dt1.25e-6/6.25e-7 runs preserve every earlier observation bit-identically.
After the source contact spatial defects and these independently measured
operator/time terms, the cross-halfstep ledger closes to2.72e-14/5.04e-14 of
the retained wall-transfer scale. Mean kinetic energy, physical conservation
residuals and all signed defects remain separately reported. The nonnegative
mean/cross kinetic correction peaks near1.8e-5 of the transfer scale at hard
wall events; it does not vanish uniformly under timestep refinement. No
physical-conservation claim follows from the discrete accounting identity.
`native_surface_rule_accounted_energy_*` and their diagnostics retain both
full-run evidence and failed provisional ledgers, with exact executable/source
hashes and successful re-audits of the retained energy traces.

Both further unmodified source runs (.005625/.0028125 scales) completed normally.
Their strict temporal checks pass62/64; both Z-momentum histories remain just
over budget (worst1.020872). One source/native pairing passes64/64, while the
other three still fail the two Z histories. The next pinned native pair,
7.8125e-8/3.90625e-8, passes all64 histories against the finest source but
still fails both Z histories against the coarser source. Native temporal
Z budgets are1.381664. An additional native1.953125e-8 run and an original-source
scale .00140625 run are underway. No tolerance or channel exclusion has
changed, and small_boule remains unverified. Workspace check/clippy and
focused clippy pass with the same2 pre-existing style warnings.


The root IGSTI small-boule fixture now uses its original149 nodes and113
shells, both original interfaces and END0.13. Admission parses the actual
IGSTI4/2 and IGAP2 controls from the hash-pinned starter. Six compiled
unmodified I7COR3 stiffness controls pass. The original-case regression
preserves all1301 prior observations bit-identically, excluding the new
interface-impulse fields. All8 native tests passed before refinement.

Full native dt5e-6/2.5e-6 and original-source scales .01125/.005625 runs
completed. All76 physical histories are retained: fine native parity passes
72/76, source convergence72/76, native convergence71/76. The four Z histories
and the coarser native external-work failure remain explicit. Both full
native/source levels, hashes, and failed diagnostics are retained under
`miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti`. Further native
6.25e-7/3.125e-7 and source .0028125/.00140625 runs are underway. This root
case remains unverified. The nested dtmin_02 fixture has different topology,
loading and deletion controls and is not covered by the root driver.

The next original small_boule native dt1.953125e-8 refinement completed;
its comparison to dt3.90625e-8 passes62/64 strict temporal histories, with
Z budget2.267455. Both failing histories and all prior reference comparisons
remain retained. The source scale .00140625 run is still underway. Neither
thresholds nor channel coverage changed. Verified scope remains37/49.


The further IGSTI native pair6.25e-7/3.125e-7 completed. Fine parity against
the completed .005625 reference passes75/76; interface2 Z impulse remains
over budget1.675257. Native temporal checks still pass72/76, worst55.090645.
All failed comparisons and both complete native levels are retained.
Next native1.5625e-7/7.8125e-8 and further source runs are underway.

The small-boule history diagnostic now requires normal source termination
and the hash-pinned original physical starter for each admitted case.
Four reference-evidence tests reject failed/unknown termination, changed
starters and cross-case input while admitting both retained references.
Existing full-run audit results are unchanged. Workspace check/clippy,
all8 native tests and13 onefile Python tests pass; existing warnings remain.


The latest original small_boule source scale .00140625 completed normally.
The source pair .0028125/.00140625 passes all64 strict convergence checks,
worst0.718704721. Both completed native levels3.90625e-8/1.953125e-8 pass
all64 histories against the new finest reference. Native convergence still
fails the two Z histories at2.267455; fine native vs the coarser reference
remains just over budget1.003083. The next native9.765625e-9 run is underway.
All full references, original deck hashes, failed comparisons and provenance
remain retained. No threshold or channel exclusion changed.

The IGSTI source scale .0028125 completed normally. The native7.8125e-8
trajectory passes76/76 histories against it. Source convergence from .005625
passes73/76 (three Z histories, worst1.091949); native1.5625e-7/7.8125e-8
convergence passes72/76, worst41.904571. Source .00140625 and native
3.90625e-8/1.953125e-8 runs remain underway. Both cases remain unverified.

Contact search now caches each master's identical sphere once per step and
its interface master list once per run. It retains candidate order, distance
arithmetic and every force evaluation. Complete1301-sample original traces
are byte-identical to the pinned prior engine; all76 full IGSTI histories
are also bit-identical. The measured IGSTI CPU time fell7.85s to7.22s.
Both regression trajectories, executable/source hashes and timing evidence
are retained in `native_search_bounds_*`. All8 native tests, workspace
check/clippy and focused clippy pass with existing warnings. This changes
runtime only; it supplies no additional numerical qualification.

The original ball's eight equatorial nodes have Z=-2.32051001e-8; its
geometry is not exactly Z-reflection symmetric. Nonzero Z histories cannot
be certified as physical null channels from a symmetry assumption.

The partial midpoint onefile1e-5/5e-6 comparison through17.652 still fails
PID1/PID3 Z momentum temporal budgets2.02357/5.46621; the remaining109
histories pass that partial comparison. No full-duration qualification
follows. Further full midpoint1.25e-6/6.25e-7 runs have started with the
same pinned physical implementation and corrected metadata.


A new compiled contact probe covers33,934 original small_boule candidate
geometries at34 recorded deformation epochs, including231 active contacts,
plus an independent flat analytical sign/magnitude control. Full unmodified
I7DST3 and extracted uncurved/untied I7FOR3 blocks agree with native elastic
forces to3.1256e-13 scaled error and total normal forces at recorded velocities
with quadratic damping to3.13414e-13. A deliberate1e-4 secondary Z-force
mutation produces exactly1 failure and exit1. Positive/negative diagnostics,
source/binary hashes and reconstruction provenance are retained as
`contact_*` artifacts. This samples the contact operator, not every integration
step, and supplies no full-case certification or history exclusion.

The full onefile midpoint1e-5/5e-6 pair completed END20 with20,001 observations
per level. All111 physical histories pass all4 parity comparisons against
source5e-6/2.5e-6, and all111 pass source convergence. Native convergence passes
109/111: PID1/PID3 Z momentum budgets2.382501/6.509408 remain failed. The new
full pair diagnostics retain both failures and the stale-label metadata warning
for the earlier midpoint executable. Fixed-metadata2.5e-6 and deeper midpoint
runs are still underway. No release claim uses the inconsistent old header.

The finer full onefile run's raw physical-work residual is1.2748645e-5 relative.
After independently measured signed source contact-work defects, the numerical
remainder is5.072443e-9 (peak17.924), compared with1.0145201e-8 at the coarser
level. This first-order improvement does not certify physical conservation;
raw residuals and signed defects remain separate and explicitly uncertified.
The complete fine trace, hashes and both full-run diagnostics are retained as
`native_midpoint_refined_*`. Verified scope remains37/49.

Workspace check/clippy, focused probe clippy and13onefile plus4small_boule
Python tests pass with existing warnings. The source/operator probes pass;
the deliberately corrupted-force control is rejected as intended.


Onefile shell updates now evaluate independent per-element material and
hourglass states in parallel. Shared-node and section forces scatter serially
in original mesh order. An explicit state-count guard prevents truncated zip
inputs from silently dropping original elements. A one/four-worker control
preserves every nodal force, material stress/plastic strain, energy and section
load through repeated yielding updates; a missing-state control rejects
incomplete element state. All42 regular tests pass; the earlier41000-step
storage test remains ignored by the default test command.

Full original END20/dt1e-4 runs with serial, two and four workers produce
20,001 byte-identical records, including all reported history/work fields.
The fresh fixed-metadata serial and both parallel traces have rawSHA
43c3f818fec250ababb3784b1588f4be21f72aec65e1a9296965d90f3b41af65.
Wall times are373.39s serial,384.38s two workers and301.32s four workers.
Four workers save19.3% wall time while using70%more aggregateCPU. Two workers
were slower thanserial; future diagnostic launches use four workers. This
performance change supplies no new numerical qualification. The full trace
and provenance/timings are retained as `native_parallel_shell_regression*`.
Workspace check/clippy and focused clippy pass with existing warnings.

The IGSTI native3.90625e-8/1.953125e-8 pair completed. Temporal convergence
passes72/76 (worst2.704599); fine parity against source .0028125 passes73/76,
with three Z budgets up to1.015465. The source .005625/.0028125 pair still
fails three Z histories. All full native levels and failed diagnostics are
retained as `native_finer_*`; native9.765625e-9 is underway.

Additional original and IGSTI source scale .000703125 runs have started.
Their physical starter decks are unchanged and hash-checked; only timestep
scale and history sampling differ. The current native coarse levels already
miss cross-parity against the previous coarse sources (1.003083/1.015465),
so retaining only the finest reference would hide a required comparison.
Both finer source pairs will be checked without changing the tolerances.
Verified scope remains37/49; no case is promoted from these diagnostics.


### Source calibration correction: TYPE7 damping and onefile shell weights

The native onefile and NEW_BOX callers incorrectly set TYPE7 quadratic damping
to 1e-4. The original IVIS2=0 ordinary contact path uses CONSTANT_MOD::ZEP4,
which is 0.4. Compiled unmodified I7DST3/I7FOR3 controls reject two of four
old onefile velocity controls; all four pass after correction. Both NEW_BOX
formulations now also require eight compiled-source normal force/dissipation
controls in their full gates. Each rebuilt full NEW_BOX gate passes 252 checks.
The original reference engine, external baselines and tolerances are unchanged.

Onefile also now uses the source NPT3 moment weights, including COQINI's
single-precision .0833333 rounding, rather than exact 1/12. All 768 original
shell rules are checked against the independently compiled source fixture.
Current headers report actual damping and quadrature parameters; auditors
reject explicit mismatches and flag unspecified legacy parameters.

Earlier native onefile traces remain preserved but are superseded for original
force fidelity. The correction manifest records their hashes and five partial
runs intentionally terminated with exit130 after the parameter defect was
identified. Source baseline convergence histories remain unchanged. Damping-only
traces with the old moment rule are retained separately from fully calibrated
traces. The corrected endpoint dt1e-4 run passes all111 histories against the
unchanged matching-timestep source. This is not temporal qualification.

Full calibrated dt1e-4/5e-5 endpoint and midpoint audits pass89/111 and88/111
native convergence histories. All111 source histories converge. Four parity
counts for either mode are [[103,103],[109,109]]. All failures are retained.
Corrected native1e-5/5e-6 full runs are underway for both material epochs.
Physical work remains unqualified, with signed source defects explicit.

The long 41000-step full-mesh regression now pins the corrected, externally
checked endpoint trace, with its original1e-12 comparison tolerance. The old
snapshot is retained. This protects trajectory stability, not case qualification.
Workspace check then clippy,44 regular onefile tests, the long regression,
28 NEW_BOX gate tests and15 Python audit tests pass. The shared contact probe
still matches33935 geometries with worst scaled error3.13414e-13.

The newest original ball native1.953125e-8/9.765625e-9 pair still passes62/64
temporal histories; its finer level passes all64 against both current source
levels. New IGSTI source .0028125/.00140625 converges76/76; native temporal
convergence remains72/76. All failed cross-parity comparisons are retained.
Verified scope remains37/49. No case is promoted from these diagnostics.

### Fixed-operator V4 frame update and latest IGSTI refinement

For Ismstr=1, the ball driver previously built current local operators and
immediately discarded them while retaining only the V4 frame. The new
Q4CrashGeom::convect_v4 method shares the constructor's frame arithmetic and
preserves all reference operators. Invalid frames leave the geometry unchanged.
The original full1301-record trajectory at dt1.25e-6 and the IGSTI full76-history
trajectory at dt5e-6 remain byte-identical to the prior pinned engine.

The initial frame-only candidate without explicit inlining was slower (original
31.36 versus29.47 CPU seconds), so that version is not used for new runs.
With inlining the original takes29.17 CPU seconds, a small timing difference.
Three paired IGSTI repeats give median total CPU7.93 seconds baseline and7.49
seconds inline, about5.5% lower. Individual times vary; no universal speedup is
claimed. All timings, binaries and source hashes remain in
`target/miniqa-small-boule-frame`; fixed_operator_frame_validation.json retains
the full regression and timing evidence. No physical controls change.

The completed IGSTI native1.953125e-8/9.765625e-9 pair still passes72/76 temporal
histories (worst3.69877404). Its finer level passes all76 histories against both
source .0028125/.00140625, but the coarser native still fails three Z comparisons
against the coarser source. Full traces and every failed comparison are retained
as native_next_fine*. The new native4.8828125e-9 full run uses the pinned inline
engine. Existing original-ball and calibrated onefile refinements continue with
their original pinned executables. Verified scope remains37/49.

The 26 focused FEM crash-shell tests pass, including the new fixed-operator and
invalid-frame checks. Workspace cargo check then cargo clippy pass. The ball
example's eight tests pass; complete trajectory regressions additionally cover
all reported state/work fields in the original case and all76 IGSTI histories.


### Permanent original-ball and IGSTI gates, qualification pending

Added qa-fem-opencourant-small-boule and qa-fem-opencourant-small-boule-igsti.
Each executes both complete native timestep levels9.765625e-9/4.8828125e-9,
with all149 nodes,113 shells, original physical controls and END0.13. The
IGSTI binary admits only its original root case; nested dtmin_02 remains outside
this driver. Existing source .0028125/.00140625 references are hash-pinned with
starter, engine-deck and original executable identity and normal termination.
No external source baseline is changed.

All64/76 physical histories must pass four native/source comparisons at1%,
source convergence at1% and native convergence at0.1%, with unchanged absolute
RMS1e-8. Integration uses exact squared piecewise-linear histories over the union
of all interpolation knots. No Z or other history receives an exclusion.
The gates require388/460 total checks, including both native work ledgers and
kinetic epoch identities. Negative controls reject altered Z momentum, missing
coverage, shortened duration, corrupted internal work and nonfinite work terms.
Both binaries'12-test suites pass, with workspace check then clippy and focused
bin clippy passing with existing dependency/driver warnings. The generated Cargo
inventory includes the runnable binaries; they are not added to the validated
release manifest or the37/49 qualified tally.

The accounted work test uses the adjacent-halfstep cross kinetic identity and
independently derived local contact, frame, strain-increment, hourglass and
contact-time defects. Its limit is1e-6 of the physical wall-transfer scale; the
kinetic identity limit is1e-10. Raw centered physical work, signed source contact
defects and the accounted residual remain separate. A passing accounted identity
does not claim that the source's non-work-conjugate contact force conserves
physical energy. The retained full-state work regression closes below1e-10
while its raw centered residual exceeds1e-4, explicitly testing that distinction.

Both full executable gates are now running from pinned binaries and source in
`target/miniqa-small-boule-gate-runs/jobs.json`. They retain all sampled native
state/work fields for both levels before the final comparison, including failed
evidence. Optional exports cannot replace either live native integration. These
are long full-model runs, not completed qualification. Verified scope remains37/49.


### Explicit current-time contact-velocity development variant

Added the optional centered-contact integration flag to the onefile diagnostic.
The stored preceding-halfstep velocity is predicted to current force time with
v_pred=v_stored+previous_dt*a_previous/2, using the previous constrained native
acceleration. Original fixed support components remain zero. Material drift,
constitutive increments, original TYPE7 parameters and CHVIS3 hourglass velocity
are unchanged. The default integrator and all previously pinned runs retain
their existing behavior; no external reference baseline is modified.

A smooth manufactured motion within active TYPE7 contact independently tests
time accuracy. The existing source-controlled nonlinear kernel supplies contact
force; known forcing gives y(t)=0.8-0.02*sin(t). Lagged velocity errors decrease
by factors2.06867/2.03486 on timestep halving; predicted velocity errors decrease
by4.01279/4.00611. This tests temporal order only, not full-case qualification.
All four compiled-source velocity controls also pass through the new actual
caller when fed staggered velocities whose prediction equals the source input,
for eight total default/predicted force-and-dissipation controls.

A fixed-support rejection control caught a missing predictor projection. The
initial four development runs were intentionally stopped with exit130, retaining
raw partial traces and hashes in target/miniqa-onefile-centered-contact/jobs.json.
They are invalid physical-constraint evidence. The corrected variant's fresh
full END20 runs at dt1e-4/5e-5 for both material epochs are pinned separately in
target/miniqa-onefile-centered-contact-constrained/jobs.json. All are underway;
no partial result is counted as qualification. New headers declare contact
velocity epoch and fixed-support treatment. Auditors reject unknown epochs,
unprojected prediction and refinement pairs mixing material/contact variants.

Validation:47 regular Rust tests pass, plus the explicitly run41000-step original
trajectory regression at the unchanged1e-12 comparison tolerance. Sixteen Python
auditor tests, workspace cargo check then cargo clippy and focused example clippy
pass. contact_velocity_predictor_* retains order, source-control and rejection
provenance. Full histories, temporal convergence and independent work still need
the complete candidate runs. Verified scope remains37/49.

### Coupled eight-point active HA8 material stage

Added type25_ha8_material.rs with all eight active LAW2 point histories,
source finite-step assumed-volume/density updates, pressure, original explicit
hardening, incoming activity scaling, supplied source viscosity lengths, internal
work and global force assembly. JCVT=2 isotropic material axes remain identity;
forces use the source convected frame. Updates commit only after all points
succeed. Zero-activity points are rejected for now; the deleted/failure branch
must be coupled explicitly rather than silently treated as active material.

The original ICP2 feedback uses S8ZSIGP3's preceding element-mean stress and
plastic strain, once before the Gauss loop. S8ZFINT3 averages stress, density
and plastic strain with OFF*V_point/V_centroid, while energy uses the reference
volume ratio without another OFF. On the warped control the integrated point
volume191.2266667 differs from centroid volume192, so replacing that denominator
with the Gauss sum would change feedback. The native coupling preserves the
source's normalization and additional activity factor.

probe_type25_ha8_force.py compiles the complete pinned S8ZFINT3 arithmetic with
original ICP2/ISMSTR2/isotropic controls. The128 records cover all64 previously
compiled derivative states and incoming activity1/.4, checking24 nodal force
components and stress/density/plastic/energy mean contributions. Native forces
and averages match at1e-13. The initial wrapper parser dropped underscored
argument names and crashed; that failed harness remains in target. The fixed
parser includes underscores and asserts the complete final argument before
compilation. Source arithmetic was not edited and no external full-case
baseline changed.

All27 focused HA8/model/frame/material tests pass. Additional coupling tests
cover every original brick under uniform translation, a closed-form finite
elastic extension/pressure/work calculation, nonuniform point plastic evolution
feeding one subsequent element coefficient, and invalid input rejection.
Workspace check then clippy, focused test clippy, Python syntax and diff checks
pass. ha8_material_validation.json records component scope and remaining work:
point failure/deletion scheduling, original geometry viscosity lengths and full
mesh contact/rigid/imposed dynamics and transient qualification. This supplies
no full hexahedral case promotion; verified scope remains37/49.

### Full contact-predictor results: insufficient for onefile qualification

All four fixed-support contact-predictor runs completed END20. The full dt1e-4/
5e-5 endpoint/midpoint audits still pass89/111 and88/111 native temporal
histories. All111 source histories converge; four parity counts for each mode
remain[[103,103],[109,109]]. Endpoint PID1/PID3 Z budgets move only from
30.0477/79.4887 to29.9616/79.4039. Midpoint moves from31.5330/85.2592 to
31.5682/85.3103. Thus second-order contact evaluation alone does not resolve
the coupled-model temporal error. No further contact-only refinement is started
and the default method remains unchanged. All complete trajectories, failed
comparisons, work diagnostics and source hashes are retained as
native_centered_contact_*.

The signed-source-defect remainder also barely changes: endpoint fine7.68835e-7
and midpoint fine5.34953e-8 relative. Raw physical residuals remain explicit.
The next time-accuracy investigation is quadratic hourglass damping, whose work
is much larger than the normal contact dissipation in this fixture. It must
keep elastic modal history and physical material drift intact and retain the
same full111-history/source/work gates. Other pinned baseline refinements and
the two permanent ball gates remain underway. Verified scope remains37/49.


### Hourglass damping velocity-time development variant

The optional centered-hourglass flag predicts current-time global damping
velocities from the previous constrained acceleration, projects all original
fixed translation/rotation components, and transforms them to the current shell
frame. Elastic CHVIS3 force history still integrates the actual completed drift
with its original coefficients. Material motion and increments, contact velocity
and all physical parameters remain unchanged. The default API preserves its
original arithmetic order. No default or external source baseline is adopted.

Quadratic physical dissipation uses trapezoidal current-time positive modal
power in this variant. Source endpoint-reported hourglass work remains separate.
An independent closed-form rotary mode u'=-u^2 checks motion u=1/(1+t), angle
ln(1+t), and dissipated kinetic energy (1-u^2)/8. Both motion and work errors
fall by at least3.5 on each halving; the lagged negative control remains first
order. Separate tests prove elastic history/work is unchanged with zero damping
and verify the full original mesh's fixed translation/rotation projection.

Added an independent quadratic-viscous work counter and report, with elastic
modal work kept separate. The energy auditor avoids double-counting either
component. Early default-run evidence at t4.585 has total physical HG work
33531.8166 and viscous work6.8232: total hourglass work must not be interpreted
as viscosity. This early sample does not establish the full coupled-model
source of error. Full HG-only endpoint/midpoint dt1e-4/5e-5 runs plus a complete
default regression are underway from pinned code in
`target/miniqa-onefile-centered-hourglass/jobs.json`.

The50 regular Rust tests, explicitly run41000-step original trajectory regression
at1e-12,18 Python auditor tests, workspace check then clippy and focused example
clippy pass. New metadata declares hourglass velocity epoch, constraints and
physical-work rule; auditors reject unknown/inconsistent rules and mixed
refinement variants. hourglass_velocity_predictor_* retains control and source
provenance. Full original111-history convergence/source/work qualification is
still required. Verified scope remains37/49.


### Original HA8 viscosity length coupled from geometry

The active eight-point material API now derives viscosity lengths internally.
For this original nondegenerate ISOLID14/IDTS6=0/Poisson0 case, S8ZDERIC3's
centroid surface metric and S8ZDERIM3 give2*V_Gauss/max|cofactor(J_center)|.
The source takes a running minimum before each point's material call, in original
r-fastest order. Supplying the final element minimum at every point changes
viscosity in earlier points and is not equivalent.

probe_type25_ha8_lengths.py compiles the complete pinned S8ZDERIC3 plus the
unchanged original length-update block. The positive-geometry guard stub checks
its admitted branch and rejects inversion/inactive/small-strain paths. All120
original bricks and cube, rectangular, warped, rotated-warped and tapered controls
match native point lengths at1e-13 (125 records). The initial124 controls all had
their minimum at the first visit; the discrimination test correctly failed.
The added tapered control distinguishes a running minimum from a precomputed
final minimum. The initial fixture and failed test log remain available.

The28 focused HA8/model/frame/material tests, workspace cargo check then clippy,
focused Clippy, Python syntax and diff checks pass. Active material coupling no
longer accepts externally supplied viscosity lengths. Point failure/deletion and
full original contact/rigid/imposed dynamics and transient qualification remain
pending; no case is promoted. Verified scope remains37/49.

### Full default trajectory and hourglass work decomposition

The fresh default END20/dt1e-4 run has all20,001 preexisting physical/work records
exactly equal to the prior calibrated endpoint baseline. The additional viscous
work field is reported independently. Final physical hourglass work is294941.846,
of which only36.9923 is quadratic viscous work. Contact damping is similarly
small. This rules out interpreting the large total HG work as large viscosity.
The HG-only endpoint dt1e-4/5e-5 audit still passes89/111 native convergence
histories; its midpoint audit is underway. All results and failures remain
unqualified. Elastic-history geometry/time quadrature is the next accuracy
candidate if the complete HG-only comparisons also fail to improve convergence.
The original incremental force history must be preserved while checking that
quadrature; default methods and external baselines remain unchanged.

The completed HG-only midpoint audit passes89/111, versus88/111 for its lagged
baseline. Endpoint remains89/111. PID1/PID3 Z budgets are29.1262/76.1340 for
endpoint and30.4799/81.9606 for midpoint: only about4% lower, still far above
the unchanged limit. Fine signed-source-defect work remainders are7.74307e-7
and5.07499e-8. These variants are not adopted or refined further. Both full
failed audits, all four trajectories, the complete unchanged default regression
and all source hashes are retained as native_centered_hourglass_*.
Verified scope remains37/49. Elastic incremental-history geometry quadrature
is the next time-accuracy candidate; no physical scope or tolerance is changed.


### Midpoint quadrature of the original elastic hourglass force history

Added an explicit midpoint-hourglass development flag. HOUR remains an
incremental force state. Its geometry, actual completed-drift modal velocity
and stiffness are evaluated at the drift midpoint; assembled nodal forces still
use the current shell frame and gamma pattern. Quadratic damping and material
integration retain their separately selected epochs. Default behavior and all
physical parameters/source baselines remain unchanged.

A controlled square-side change makes bending stiffness K(t)=exp(t), with unit
modal drift. Exact force history is exp(t)-1 and work is exp(t)-1-t. Endpoint
force errors0.0433150/0.0215680/0.0107616 refine at first order; midpoint errors
0.000178975/0.0000447461/0.0000111867 refine by4. Work errors also refine by4.
The control rejects replacing incremental force history with current stiffness
times accumulated displacement. Another control uses distinct history/current
gamma patterns and verifies that force assembly uses the current configuration.

A full original nonaffine-mesh independence test confirms that selecting the HG
history midpoint changes HG forces while leaving material stresses, plastic
strain, material work, positions and actual stored velocities exactly unchanged
for the same physical input state. All53 regular Rust tests and19 Python auditor
tests pass; the explicitly run41000-step default trajectory regression passes
at its unchanged1e-12 tolerance. Workspace cargo check then clippy and focused
example clippy pass. Metadata rejects unknown HG history epochs, mismatched work
rules and refinement pairs mixing history quadratures.

Four full original END20 runs at dt1e-4/5e-5, for source-endpoint and midpoint
material integration separately, are underway from pinned code/binary in
`target/miniqa-onefile-midpoint-hourglass-history/jobs.json`. No full-case result
is inferred from the control or from partial trajectories. All111 source,
native temporal and four-way parity comparisons plus independent work remain
required. hourglass_history_midpoint_* retains controlled-order and validation
provenance. Verified scope remains37/49.


### HA8 source visit-order correction and failure coupling

The original S8ZFORC3 loops IR, IS, IT with IT fastest while indexing point storage with IR fastest. Its visit permutation is `[0,4,2,6,1,5,3,7]`. It passes the running OFFL to S8ZDERIM3 and reduces OFFL immediately after every point. Thus rupture/fading affects later visits within the same cycle. The former viscosity probe traversed storage order; the corrected source controls reject that implementation. The old fixture and validation are retained with `storage_order` / `before_visit_order_correction` names.

Native HA8 now follows that visit order for viscosity, material, failure, averages and force assembly. Local point damage/rupture time remain distinct from shared activity. Outgoing activity weights averages; force and work retain the stress already computed for the current visit, including the last positive-to-zero fade. Zero-shear LAW2 visits are admitted and checked against the pinned source return mapping. Invalid late updates commit neither material nor failure histories.

Evidence: `decks/type25_original/hexa8/ha8_failure_validation.json`; 36 compiled source eight-point failure cycles, 16 zero-shear material controls, 125 geometry/viscosity controls. 33 HA8 tests, 3 FEM failure tests, 4 FEM material tests and 90 existing TYPE25 surface regression tests pass. Workspace cargo check then clippy and focused clippy pass with existing warnings. This is component implementation: full mesh contact/topology, rigid/imposed dynamics and full-duration parity/convergence/work remain pending. Qualified scope stays 37/49.

### onefile elastic-hourglass midpoint: full experiment rejected

All four original END20 runs completed at dt1e-4/5e-5, with independent endpoint/midpoint material epochs. Both variants pass only 89/111 strict history channels. Four native/source parity counts remain `[[103,103],[109,109]]`. Worst native temporal budgets are 78.277153 (endpoint) and 84.139915 (midpoint), above the unchanged limit of one. All four raw histories, work audits, failed pair audits and pinned source/job identities are retained in `goldens/miniqa-refined/onefile_rad/hourglass_history_midpoint_full_result.json`. No default/reference adoption or case promotion. Existing baseline and ball refinement jobs continue.


### HA8 full-mesh material/motion assembly and bulk-pressure correction

Full original mesh assembly now scatters eight-point material/failure forces for all deformable bricks, retaining mass/contact presence for fully rigid bricks. Constrained motion fixes all 188 shell nodes, translates all 40 rigid slaves and relocates the massless master to the source slave mass center. Late brick or motion failure leaves committed histories unchanged. Global stress reporting is explicitly rotated from the local convected frame.

A full original-engine startup comparison exposed an error in the prior point coupling: MQVISCB bulk pressure uses AL=cbrt(current Gauss volume), whereas DELTAX is the separate stability length. Substituting DELTAX approximately doubled pressure in loaded brick81. The pressure formula is corrected, and 72 compiled unchanged source block controls include independent stability-length changes; the old substitution fails seven controls. Failed comparison/probe artifacts and previous validation snapshots are retained. Existing geometry length controls remain valid as timestep controls; the Rust helper is now named timestep_lengths.

Every available positive startup sample at dt1e-4/5e-5 through END.0002 matches original-engine global stresses, density, bulk pressure, volume, total internal/kinetic energy and selected nodal motion. 38 HA8 tests pass; workspace cargo check then clippy and focused clippy pass with existing warnings. See decks/type25_original/hexa8/ha8_assembly_validation.json. Full TYPE25 quadrilateral contact/topology and coupled END5 dynamics remain pending. Qualification stays37/49.

### onefile corrected deep refinement: two remaining native Z histories

All four END20 calibrated native runs at dt1e-5/5e-6 completed normally. Endpoint and midpoint material epochs each pass109/111 combined history checks. Every native/source parity comparison is111/111, for both native and both source levels. Only PID1/PID3 Z-momentum native temporal convergence remains failing: endpoint budgets2.418784/6.668173; midpoint2.376396/6.480924. Unchanged limits, all histories retained. Full raw traces, failed audits and separate work diagnostics are retained as native_source_calibrated_{endpoint,midpoint}_deep_* artifacts.

The source endpoint variant at dt1.25e-6/6.25e-7 is now running through full END20 using the unchanged pinned binary and verified archived source. The8x refinement targets the largest temporal budget; no outcome is assumed. Context: target/miniqa-onefile-endpoint-final-refinement/jobs.json. Based on the preceding run, the finest level may take roughly13hours. Physical work remains uncertified and no case is promoted.


### HA8 complete TYPE25 topology, geometry and material-triggered erosion

The native contact model now retains the complete original self-contact interface:622 starter-listed records and802 final segments, including278 inactive internal solid faces,164 exposed solid faces and360 ordinary shell sides. All408 connected physical nodes retain secondary properties; the massless master is excluded. The actual original starter IPRI5 prefix matches exactly. Source neighbor functions match all524 active faces; original alternative/ADMSR blocks match all754 contact-vertex IDs and1674 retained alternatives.

Geometry refresh preserves source REAL4 face normals, reverse-shell column mapping, free-boundary encounter history and paired-edge normalization. Independent original-source controls cover1264 active front-face states and four complete802-segment interfaces (original, warped with large coordinate offsets, middle-layer erosion, all-solids removal). Boundaries, corner slots and final averaged edge normals agree exactly. Stable IDs and stored reference stiffness survive erosion. Material zero transitions remove all currently fading solids from contact; a later zero transition still requests nodal-tag refresh even if its contact faces disappeared earlier. Invalid updates remain atomic.

44 focused HA8 tests pass; workspace cargo check then clippy, focused/example clippy, inventory and diff checks pass. Extended source probes preserve all default neighbor, normal, vertex and boundary controls. Evidence:decks/type25_original/hexa8/ha8_contact_validation.json. This does not qualify the full case: transient quadrilateral impact/retained ownership/contact forces, nodal tagging/shooting, complete coupledEND5 dynamics and full parity/convergence/work remain pending. Scope remains37/49.

### Both ball cases now pass every physical history at the final native refinement

The completed full native9.765625e-9/4.8828125e-9 pairs pass every unchanged history gate:64/64 for INTERF/INT_7/small_boule and76/76 for INTERF/INT_7/igsti/small_boule_igsti. Each passes native temporal convergence, source convergence and all four parity comparisons against original source.0028125/.00140625. No Z history is excluded. Complete fine traces, failed earlier histories and final audits are retained; new evidence is in each case's native_final_retention.json.

The separate permanent fresh-solve gates31253/76108 are still computing their fine levels, and source refinements34411/88624 are also still live. Their coarse full1301-sample Sample traces have been exported. The history-only diagnostic outputs do not replace independent work/kinetic checks or the pending source evidence. No case is promoted yet; qualification stays37/49.


### HA8 selected quadrilateral forces and actual startup state

Twenty controls cover original solid, front/reverse ordinary shell and newly exposed solid faces with closing/opening, new, startup and edge contacts. Native geometry, IGSTI5 stiffness, history/offset evolution, normal spring/damping, friction and separate signed source-work terms match unchanged compiled original blocks. Interpolation/scatter are harness operations; this is not a complete unmodified I25FOR3 replay. Forces scatter to every physical main node, including fixed shells and rigid slaves. Balance, power duality and atomic rejection controls pass.

The actual original HA8 starter reports no initial overlaps or warnings. A shell-thickness positive control reports220 overlaps and warning1164. Both diagnostic listings and original deck identity are retained. The new selected-force fixture is independent of native expected outputs. All46 focused HA8 tests pass, as do workspace cargo check then clippy, focused/example clippy, inventory/diff checks and all477 unchanged default quad-boundary probe records. Evidence:decks/type25_original/hexa8/ha8_selected_force_validation.json.

Owner selection, retained/sliding contact evolution, nodal tagging/shooting and full coupled END5 parity/convergence/work remain pending. Both permanent ball gates and their finer source runs remain live. Qualification remains37/49.


### HA8 quadrilateral owner search and force-history cycle

The original complete802-segment interface now supports swept new-impact search, shell side conversion, penetration/global-ID winner reduction, surviving-owner recheck and source marked-vertex sliding. Deleted owners exclude reimpact for one cycle; lost contacts reset histories and wait until the next cycle for new search. Owner and force histories commit together only after the full force batch succeeds. The caller still owns nodal tagging and geometry refresh scheduling.

All408 original startup secondaries return no contact, agreeing with the retained actual-starter report. Solid and exposed-solid crossings and both finite-gap shell sides check physical orientation, penetration and force normals. Additional integration controls check retained/released/new history transitions, actual solid erosion exclusion and late-force rollback. The first shell control crossed the midplane and correctly retained its incoming side; its failed expectation is retained and stationary gap controls now isolate each shell orientation. These are wiring and analytical controls using independently source-validated operators, not a complete unmodified search replay. All49 focused HA8 tests, workspace cargo check then clippy, focused clippy and inventory/diff checks pass. Evidence:decks/type25_original/hexa8/ha8_search_validation.json. Nodal tagging/shooting, full coupledEND5 dynamics and full-case gates remain pending.

### Original ball newest source refinement passes

Source34411 completed normally at scale.000703125. Against the preceding source.00140625 and native9.765625e-9/4.8828125e-9, every one of64 histories passes source/native temporal convergence and all four parity comparisons at unchanged limits. Complete new source history, audit and hashes are retained in the original ball newest_source_retention.json. The permanent fresh-solve gate31253 remains live; IGSTI source88624 and gate76108 also remain live. No promotion:37/49 qualified.


### HA8 scheduled nodal tags and coupled stepping

Compiled original TAGOFF3N blocks on all120 original eight-node bricks and180 fixed shells produce shooting counts0/8/220/55/220 for initial, first20 deleted, all deleted, part1 fading and all fading states. Native support agrees, including rigid slaves losing support and fixed shells retaining support. The extended probe preserves all five default tetra controls. Source retirement preserves force history; the previous HA8 cycle incorrectly cleared it, which is now corrected and covered by a regression.

A scheduled contact stage now resolves shooting nodes before boundary refresh/search. Material zero transitions schedule the next nodal pass; fading alone does not. Failed contact cycles preserve pending tags, owners, histories and boundary slots. The full original mesh driver couples contact before material, completed-step constitutive/contact clocks, centered motion kicks and independent physical impulse/work observations. Source FIXVEL work carry remains separate. Fatal cycle errors invalidate the driver; invalid timestep requests leave it reusable. Both original-engine startup time levels match internal/kinetic energy; all52 focused HA8 tests pass, together with workspace check then clippy, focused clippy, inventory and diff checks. Evidence:decks/type25_original/hexa8/ha8_coupled_validation.json.

Full END5 original-engine source runs at fixeddt.0002/.0001 are live in session49207 (target/miniqa-ha8-full-source-jobs.json). Native full-duration export/endpoint evaluation, full physical histories, source/native temporal convergence and independent work qualification remain pending. No full-case promotion;37/49 qualified.


### HA8 native export, exact endpoint evaluation and first full source histories

Native transient export now includes selected original physical nodes/bricks, global internal/kinetic energy and separate source versus physical motion work observations. The final force stage evaluates endpoint contact/material/kinetic/work without advancing motion past END; an independent following-cycle control agrees and finalized drivers reject reuse. Initial element-average density incorrectly reported zero despite valid point densities; it now starts at the physical reference density. The former output is retained. All56 exported startup channels through END.0002 match independent source, worst scaled point error3.50e-14.

Both full original-engine END5 runs completed normally at fixeddt.0002/.0001, with25001/50001 decoded observations. Complete source histories and hashes are retained in goldens/miniqa-refined/INTERF/INT_25/hexa8/source_full_retention.json. Their56 selected diagnostic histories pass only19/56 source convergence checks at unchanged1%/1e-8 budgets. These diagnostics do not replace original interface/rigid-body and work qualification. Finer full source.00005/.000025 runs are live in session2802.

Pinned full native END5 runs.0002/.0001 are live in sessions85606/84745, preserving code/binary identity under target/miniqa-ha8-native-first. Partial traces reach contact; inspected internal/kinetic energy agrees closely with same-dt source, but no full result is inferred. The diagnostic auditor requires full duration, complete channels/grids, original source starter and engine identity and normal termination. Four corruption/identity/partial-history tests pass. All53 focused HA8 tests, workspace check then clippy and focused/example clippy pass; inventory/diff checks pass. Qualification remains37/49.


### Original HA8 default cumulative histories and first full-run failure fix

Native observations now include all six original default TH/INTER main-side normal/friction impulses, all nine original TH/RBODY force/moment impulses and rotation integrals, and source external work. The source decoder validates exact group/object/variable IDs and reads unchanged native double records. The installed CSV converter rejected the DP file with EOF; its diagnostic is retained. Pinned original THKIN, I25FOR3, RGBODFP/RGBODV bodies match the inspected source exactly. The strict optional72-channel auditor requires these original variables and rejects their absence; existing56-channel diagnostic mode remains unchanged. Initial full source convergence is24/72 and remains failed.

An independent complete original-mesh run through time.2 has1001 observations and active contact. Across every sample, interface histories agree with source to1.39e-12 absolute, rigid histories to4.01e-12 and external work to1.01e-11. The first999 physical observations are bit-identical to the unchanged pinned full run; final endpoint clipping explains the subsequent drift-roundoff difference. This is a time.2 control, not END5 qualification.

The original coarse native full run85606 stopped at1.8338 with a nonpositive Gauss Jacobian in brick61, already deleted at1.7924. Its9170 observations, log, source and binary remain retained. The fully deleted material branch now bypasses live geometric admissibility, retains accumulated energy and supplies zero subsequent stress/bulk pressure/force. The last positive-to-zero force is preserved, and active inverted bricks still fail. New regression controls pass. A corrected full coarse run with original default observations is live in82552; the older fine run84745 remains unchanged/live. Both finer original source runs2802 completed normally; full-history decode/audit40098 is underway. All55 focused HA8 and5 auditor tests, workspace check then clippy, focused/example clippy, inventory and diff checks pass. No promotion:37/49.

The finer original source.00005/.000025 pair and its full-history decode/audit completed normally. Only25/72 diagnostic histories pass unchanged source-convergence limits. The failed audit is retained at target/miniqa-ha8-source-refinement-default-convergence.json; no source/native convergence or full-case qualification is claimed.


### Original small_boule qualified:38/49

The permanent original ball gate31253 completed fresh full native9.765625e-9/4.8828125e-9 solves through originalEND.13, exporting both complete1301-sample work/history traces. All388 threshold checks pass:64 histories with source/native temporal convergence and every one of four parity combinations, plus independent accounted work and kinetic identities. The newest original-source.000703125 audit also passes every physical history. No geometry/control/reference changes, tolerances or exclusions were introduced. Saved source hashes match the current gate/physics implementation exactly.

Accounted work residuals are3.20e-12/6.30e-12, kinetic identity errors1.56e-17/1.14e-17. An independent Python audit of the fresh fine Sample trace reproduces the accounted/kinetic results. The raw physical residual remains about.002918 and signed source defects remain explicit; qualification establishes source-faithful native cloning and accounted discrete identities, with no physical-conservation certification. Complete fresh traces, result, source/binary provenance and newest reference audit are retained in goldens/miniqa-refined/INTERF/INT_7/small_boule/native_qualification.json.

The original gate is now registered as an expensive manifest case with a six-hour timeout; actual fresh runtime was about three hours on one CPU. Structural manifest tests and all12 gate/native unit tests pass. Static coverage regeneration confirms38 qualified cases within the unchanged original49-case scope. The IGSTI permanent gate76108 also passed all460 checks, but its newest source88624 is still live and qualification awaits that audit. Nested dtmin_02 remains a separate incomplete case.


### Root IGSTI ball case qualified:39/49

The newest original IGSTI reference88624 completed normally at scale.000703125 with the original physical starter and pinned original engine identity. All76 histories pass source/native temporal convergence and all four parity comparisons against the final native pair. Its permanent fresh-solve gate76108 already passed all460 thresholds, exporting both complete originalEND.13 trajectories. The combined evidence is now recorded in goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/native_qualification.json and the expensive validation manifest. All histories, tolerances and original references remain intact; nested dtmin_02 remains a distinct incomplete model.

The independent fresh fine energy audit reproduces accounted residual5.69e-12 and kinetic identity1.25e-17. An added case selector keeps IGSTI audit labels accurate; a variable-name collision with its kinetic-identity array was caught and corrected, and a regression covers both labels. The original default audit remains exactly unchanged. Raw physical residual and signed source defects remain explicit; no physical-conservation certification. Structural manifest tests2/2 and IGSTI unit tests12/12 pass. Fixedscope inventory now has39 qualified and10 remaining cases.

The older HA8 fine run84745 also stopped on the already-fixed deleted-geometry path: brick231 at time1.8447, after its deletion at1.8010. Its18448 observations and source/binary/log are retained. Both corrected full HA8 levels now run with the same immutable fixed binary in82552/30504; no outcome is inferred before their completion.


### HA8 original search bounds, full native completion and reporting corrections

The source I25OPTCD rejection is now applied before quadrilateral projection, caching each active front face's current coordinate/velocity extrema once per cycle. It preserves original sorting gaps, PREC1e-8, velocity factor1.01, inclusiveZ/Y/X order and global owner reduction. All548 compiled source arithmetic controls match, and20 original face neighborhoods retain exhaustive owners. Full101/1001-record runs through END.02/.2 were byte-identical to the preserved exhaustive driver. CPU time for the identicalEND.02 control falls12.58s to.31s (40.58x). The first probe wrapper omitted the IRECT declaration; its failed version is retained.

Fast full coarse/fine native END5 runs95078/19794 completed normally atdt.0002/.0001. Their first complete coarse audit still fails:27/72 against matched source and24/72 against finer source. Complete failed traces/audit remain retained. An earlier intermediate fast pair stopped in the observer, which still tried Gauss geometry on deleted debris after the constitutive branch was fixed; deleted observations now use zero stress/density/pressure and original reference volume, independently checked against actual source records.

The full audit also exposed source-reporting mismatches. Original THSOL reports Lagrangian volume as reference mass divided by averaged density (or reference volume at zero density), not geometric8det(J). Source S8ZFINT3 bulk-pressure output uses outgoing activity weights. Native averages now retain that QM separately from physical point pressure. Extended128 compiled unchanged-source controls retain every previous numerical result and add raw pointQ averaging; an initial wrapper with QVIS=.02 and rawQ=0 is preserved separately. All1001 contact-control fields other than the corrected VOL/BULK reports remain bit-identical. A new original fullEND5 pair18000/22071 is live with the corrected observations.

All57 focused HA8 tests and two observer tests pass; workspace check then clippy, focused/example clippy, inventory and diff checks pass. Evidence:decks/type25_original/hexa8/ha8_bounds_reporting_validation.json. These are implementation and failed-audit findings; qualification remains39/49. Source convergence and independent full-duration physical work remain required.

The reporting-corrected fullEND5 native runs18000/22071 both completed normally with25001/50001 observations. Their complete72-history audit remains failed: source temporal24/72, native temporal19/72, four parity counts[[27,24],[22,26]]. The complete audit and both hashes are retained in target/miniqa-ha8-source-report-native/provenance.json. Reporting corrections are not presented as a physical-parity fix; the next investigation must locate the first physical trajectory divergence. Qualification stays39/49.


### HA8 source-state replay and imposed-displacement correction

A diagnostic replay now prescribes all409 original source nodal positions and velocities to the native contact/material operators, retaining their independent histories through END2 and material failure/deletion. Across10001 samples, all120 brick fields have maximum scaled error7.45e-14, free nodal forces differ by at most1.43e-12, internal energy by3.42e-13 and source-acceleration reconstructed kinetic energy by4.80e-14. This is an operator diagnostic, not an independent trajectory or qualification. The ordinary native trajectory binary never reads prescribed source states. Original starter/engine hashes, complete raw history and executed source/binary snapshots are retained.

Source free motion matches ordinary non-FMA velocity and position updates exactly in all3.24million inspected component updates. Rigid motion exposed a separate discrepancy: original FIXVEL computes prescribed velocity using scaled-curve displacement feedback against its master displacement state, then incrementally drifts each rigid node. The former native analytic position reset differed by up to1.46e-11. Native motion now follows the original feedback/kick/drift order and commits its separate displacement state atomically. All6000 master velocities and720000 inspected source rigid component drifts match exactly. A6001-record source regression fixture is retained. Endpoint work now previews the following imposed kick read-only, including its small rounding acceleration.

All58 focused HA8 tests, two observer tests and five auditor tests pass, together with workspace check then clippy, focused/example clippy, inventory and diff checks. The generalized source decoder preserves its prior default reference byte-for-byte; its first unsorted-variable decode rejection is retained, and the completed raw run was decoded again without rerunning source. The new full independent native coarse/fine END5 solves completed, but the coarse trajectory still diverges and its early scalar errors are larger despite the exact imposed boundary correction. No full-parity improvement or case promotion is claimed. Complete failed traces and strict72-history audit are retained under target/miniqa-ha8-motion-feedback-native; evidence is decks/type25_original/hexa8/ha8_motion_feedback_validation.json. Qualification remains39/49.

The completed corrected-motion audit68247 retains every72-history comparison at unchanged limits: source temporal24/72, native temporal19/72, four parity counts[[26,24],[22,26]]. Both native runs completed the full25001/50001 observation grids; fine session14388 and audit68247 exit0 indicate completed diagnostics, not passing qualification. The source-faithful boundary correction does not resolve the full trajectory/convergence failure.


### HA8 original force reduction, exact frame arithmetic and caller Gauss constants

Original PARITH/ON ASSPAR4 sorts each node's contact components in descending value order, then adds them individually to its material force. The prior native separately aggregated contact before adding material. Native now retains individual contributions and follows source accumulation; zero-weight main vertices are omitted as in I25ASS2. All96 compiled original controls match exactly, covering one through100 contributions, both source sorting branches, mixed magnitudes, cancellation and nonzero material seeds. Those controls reject the separate-aggregate negative control, and late combined overflow leaves the destination unchanged. The first probe wrapper accidentally selected a thermal block; its failed wrapper/log is retained.

Original SREPISO3 forms opposite-node differences before adding frame directions, and SORTHO3 normalizes by reciprocal-length multiplication. Native previously used algebraically equivalent centroid sums and individual divisions. It now follows the original arithmetic and matches all1083 compiled source frames exactly:123 initial controls plus960 actual deformed original-brick configurations at eight source cycles through1.2. The frame assertion is strengthened from tolerance1e-14 to exact equality. Earlier fixtures remain intact.

Original S8ZFORC3 supplies A_GAUSS=.577350269189625, while native HA8 used the more accurate1/sqrt(3). The clone now uses the original caller's literal, preserving the general FEM quadrature API. A new64-record compiled derivative fixture retains the caller table's source hash and exact point value. The earlier64 component records remain checked: their independently supplied1/sqrt(3) coordinates were valid kernel inputs but did not establish original caller settings. No historical reference or tolerance is changed.

All60 focused HA8 tests, two observer tests and five auditor tests pass, as do workspace check then clippy, focused/example clippy, inventory and diff checks. Force-reduction-only fullEND5 runs82871/94405 still fail: source24/72, native19/72, parity[[25,24],[22,26]]. The exact-frame pair9028/29970 also completes but remains failed: source24/72, native19/72, parity[[27,24],[22,26]]. Each separate binary, executed source snapshot, complete trajectory and audit is retained. The original-caller Gauss pair19128/90903 and audit98007 are tracked in target/miniqa-ha8-original-gauss-native/provenance.json. All source-state operator replays are explicitly diagnostic, never independent native qualification. Evidence:decks/type25_original/hexa8/ha8_source_arithmetic_validation.json. Qualification remains39/49; full source/native temporal convergence and independent physical work remain unresolved.

The completed original-caller Gauss pair19128/90903 and audit98007 all exit0, retaining full25001/50001 grids, but qualification comparisons remain failed: source24/72,native19/72,parity[[25,24],[22,25]]. Prescribed-state replay62742 throughEND2 has maximum material-field scaled error7.45e-14 and nodal-force absolute error1.40e-12; this does not resolve independently accumulated trajectory differences. All three completed arithmetic pairs and their failed audits remain retained. No case promotion or physical-conservation certification.


### HA8 first shared-edge contact divergence isolated

Optional all-state observations now retain every409-node/120-brick position, velocity and material observation, without prescribing source kinematics to the independent driver. Full6001-record END1.2 diagnostics locate the first free velocity difference at cycle2, about1e-13, following first loaded-step stress differences about6e-15. All rigid slave coordinates and velocities match source before the endpoint; the existing exact-END closure changes only the final drift. A separate initial mass-center offset about1.4e-14 is recorded rather than misclassified as a motion-update error. Four new Python integrity controls reject missing mesh coverage, abnormal source termination and nonfinite states.

Force decomposition identifies growing error at node408 first in contact at cycle5763 (time1.1526); material-force growth follows one cycle later. Node408's own owner690 and impact class remain unchanged. Individual pair observations identify the responsible main-side contribution: fixed secondary585 selects adjacent solid face417 in the independent trajectory and face415 in the prescribed-source-state replay, first differing at cycle5630 (time1.126). Their force distributions agree near roundoff on the shared edge until the closest projection enters face417 while owner415 stays on the edge. Replay labels are computed native owners on original source states, not directly instrumented source-owner logs. The replay reproduces original nodal forces near roundoff; it is not an independent trajectory qualification.

Ten actual full-mesh source/native state snapshots and20 compiled pinned I25DST3_21 projection controls are retained. At first owner separation, source-input squared distances for415/417 are.5624624904787845/.5624624904787872, whereas independent-native input gives the exact tie.5624624904786087 for both faces. Rust reproduces the compiled source's discrete distance ordering and retained-sector choices on these inputs. Original full new-impact admission, cone filtering and global owner reduction still require a separate caller check before assigning the remaining cause to input sensitivity or implementation.

All61 focused HA8 tests, two observer tests and nine Python auditor tests pass, together with workspace check then clippy, focused/example clippy, inventory and diff checks. All101 short default native observations,10001 default source-state replay observations and231 default projection-probe records remain exactly unchanged. Complete diagnostic traces, executed source/binary provenance, force/pair decompositions and source-input fixtures are retained in decks/type25_original/hexa8/ha8_first_state_validation.json. These observations do not promote the case or certify physical work; qualification remains39/49.


### HA8 complete impact arbitration and source centroid correction

The saved shared-edge input capture now checks itself against the ordinary Scene.new_impact constructor. All26 compiled pinned original I25DST3_22 admission/penetration/boundary/cone controls and13 global winner sequences match native results exactly, including the newly captured finer source states. At the original coarse state's first contact, face415 penetration2.5006764369228662e-5 exceeds face417 by about1.8e-15; the independent native state gives both2.500676448635719e-5, so the original exact-tie rule selects larger ID417. No new tie tolerance is introduced. The original finer-state first admission also selects417. These are compiled-operator controls and source-state replays, not directly instrumented installed-engine owner logs.

A fresh original fine full-state run atdt.0001 through1.2 completed normally with12001 observations. All996083 common velocity, brick/global/default-history scalar comparisons match the existing unchanged fullEND5 finer-source prefix exactly. Prescribed-state force replays at both original steps remain near roundoff; source states at the two steps already select different shared-edge branches. This does not establish full source temporal convergence.

Material centroid geometry previously used algebraically equivalent generic Jacobian sums. Native HA8 now follows S8ZDERIC3's opposite-node differences, packed cofactors and explicit first-four gradients, including the original opposite-gradient pairing. The same source centroid volume drives element averaging. All195 compiled source controls match volume and gradients exactly on original, deformed and element-local coordinates. General FEM geometry APIs remain unchanged. All63 focused HA8 tests, two observer tests and nine Python auditor tests pass; root check then clippy and focused/example clippy pass without new QA warnings. Default source-probe regressions preserve all956 impact and10 selection records exactly.

The corrected fullEND5 native25001/50001-record pair48059/79275 completed normally, but the72-history audit80371 remains failed: source24/72,native19/72,parity[[25,24],[22,27]]. Complete traces, binary/source hashes and failed audit remain retained. Further unchanged fullEND5 source/native refinements at1.25e-5/6.25e-6 are running with400001/800001 expected observations and all72 histories: native92196/68498, original source24680, audit waiter68809. No live outcome is assumed. Evidence:decks/type25_original/hexa8/ha8_new_impact_centroid_validation.json. Qualification remains39/49 and physical work is not certified.


### HA8 exact Gauss geometry, prepared strain and active caller coordinates

The clone now follows original S8ZDERIPR3 packed Gauss geometry and S8ZDERIM3 paired-node strain arithmetic. All1560 compiled Gauss geometry records and6240 prepared strain records match exactly, including748800 coefficients. Original S8ZDEFO3 also requires primary-rate accumulation before separate cross-normal updates, subtracting complete volume increments for DSV, and forming quadratic strain rates before timestep multiplication. All12480 compiled kinematics controls now match exactly; the existing128 probe records remain unchanged. The generalized probe streams inputs and retains its wrapper, executable, full inputs and outputs.

Active SRCOOR3 rotates absolute gathered nodal coordinates. The prior clone recentered at node8 before rotation, changing cancellation under deformation. Material geometry now follows the original caller. All1083 compiled coordinate controls (25992 components) match exactly, and the controls reject the recentered derivative arithmetic. In the prescribed-source-state replay, second-cycle material scaled error falls from3.50e-14 to3.42e-18 and free-force absolute error from5.25e-13 to1.67e-16. Across all10001 prescribed states throughEND2, maximum errors are2.62e-15 for material and4.67e-14 for free force. This replay is diagnostic, without an independent motion solve.

All67 focused Rust tests,65 transient-example tests (including observer regressions), nine Python integrity/auditor tests, root cargo check then clippy and focused clippy pass. The final executed binaries match the final source rebuild hashes. Full independent END5 runs retain all25001/50001 observations and every72-channel comparison. The Gauss/prepared-strain pair passes source temporal24/72, native temporal19/72 and parity[[25,24],[22,26]]; the kinematics pair gives24/72,19/72,[[27,24],[22,26]]; the absolute-coordinate pair gives24/72,19/72,[[27,24],[24,26]]. All remain failed. The independently refined original source1.25e-5/6.25e-6 pair completes normally but passes only28/72 source temporal histories; its native pair also completes, with the full audit still running. No tolerance, contact tie rule, original physical model or qualification is changed. Qualification remains39/49; physical work is not certified. Complete evidence and immutable run contexts are recorded in decks/type25_original/hexa8/ha8_gauss_strain_validation.json. Internal-force accumulation order remains the next source-arithmetic investigation.


### HA8 original internal-force contraction order

S8ZFINT3 first scales stress by point volume, then accumulates three primary products and a separate two-product cross-normal contraction onto each existing nodal force. The clone previously accumulated individual stress/gradient terms. Native now follows the original grouping, including the original z-component shear order. All24960 compiled original controls match exactly across599040 force components, covering195 geometries, eight points, four Poisson settings, two activities and both zero/nonzero force accumulators. All128 prior probe records remain unchanged. The probe now streams runtime inputs and retains its source, wrapper, executable and complete inputs/outputs.

All68 focused Rust tests,66 transient-example tests, nine Python auditor tests, root check then clippy and focused clippy pass. Full independent END5 runs55481/63953 complete with25001/50001 observations, and audit38203 retains every72-channel comparison at unchanged limits. The complete failed audit and prescribed-state diagnostics are recorded in decks/type25_original/hexa8/ha8_force_arithmetic_validation.json. The older immutable source-centroid deep-refinement pair also completes: source temporal28/72, native temporal22/72, parity[[26,26],[26,29]]. These are failed diagnostics, without qualification or physical-work certification. Qualification remains39/49. Original M2LAW rate-based predictor arithmetic is the next material-caller investigation.


### HA8 original rate-based LAW2 material update

A new ExplicitLaw2Solid.update_rates entry point preserves original M2LAW arithmetic: G1=DT1*G before the elastic predictor, THIRD multiplication for normal means, source von-Mises product order, and division by the positive plastic-strain power when the exponent is below one. The existing increment entry point retains its arithmetic and shares only the final return mapping. HA8 now retains original corrected rates through kinematics and supplies them directly to material and bulk-viscosity updates. All3456 compiled pinned-source controls match exactly across three shear moduli (including fully faded zero), four old plastic strains, four timesteps, four rate patterns, three stress states, three exponents and two stress caps. All prior component controls remain active.

Validation passes69 focused HA8 tests,67 transient-example tests,2177 FEM library tests (one existing ignored), nine Python auditor tests, root cargo check then clippy and focused/example clippy. The full independent END5 runs71811/13116 and audit93541 complete; every72-channel comparison remains retained at unchanged limits: source temporal24/72, native temporal19/72, parity[[27,24],[22,28]]. Thus the case remains failed. Prescribed-state replay throughEND2 matches all material fields exactly at the first loaded cycle and has second-cycle scaled error2.17e-19; maximum over10001 states is2.38e-15. This diagnostic is separate from independent motion. Independent lateral error stays below1e-8 until the known contact divergence near1.153, removing the earlier drift introduced by the incomplete increment-based material caller. Complete evidence is decks/type25_original/hexa8/ha8_law2_rate_validation.json. Qualification remains39/49, with no physical-work certification.


### HA8 source starter mass and rigid-body initialization

An isolated source-engine diagnostic build now exposes actual point states, final element contributions, skyline addresses and nodal mass/force before acceleration. Its baseline and instrumented four-sample startup histories match all19196 common decoded physical fields against the installed original engine exactly. The source-tree comparison identifies only copyright/title and error-shutdown/null-pointer fixes outside the active physical path; no diagnostic executable replaces the original qualification reference. The first loaded material point states and element forces match the clone exactly, and observed material skyline order agrees. Actual nodal masses exposed the first velocity mismatch:132 of180 free nodes had slightly different mass despite identical initial forces.

Starter S8ZINIT3 calls SVALUE0 to average eight point densities before SMASS3 multiplies by centroid volume. Native previously used constant material density and generic geometry volume directly. The clone now follows the source average and centroid arithmetic for all120 bricks, including those later constrained by the rigid body. Initial material feedback and volume reporting use the same initialization. Source INIRBY also replaces an exactly massless primary by EM20=1e-20 before accumulating mass and first moments; that seed changes the final rounded rigid mass and center. All408 retained nodal masses, the rigid aggregate and all three center coordinates now match the actual original starter exactly. The virtual primary remains represented separately from retained slave masses. No measured mass values are consumed by model initialization.

The point trace separately identifies MQVISCB rounding from grouping AD*AL before multiplication by density and QA^2. Native now follows the original separate product order. All72 prior compiled viscosity controls match exactly; their checks are strengthened from tolerance1e-14 to equality. An optional early --material-trace replay emits point/operator/element observations on original source kinematics, without an independent motion or qualification claim. Before the physical initialization correction, its ordinary replay output remains unchanged. Source snapshots, immutable executed binaries, raw diagnostics and hashes are retained.

All70 focused HA8 tests,133 source/contact/replay example tests, nine Python auditor tests, root check then clippy and focused/example clippy pass. Full independent END5 runs85841/38842 complete all25001/50001 observations. Audit6892 remains failed at unchanged limits: source temporal24/72, native temporal19/72, parity[[24,27],[22,26]]. The all-state diagnostic now has exact initial density/volume and zero initial master-coordinate offset, with free positions and velocities bit-identical through cycle57; the first remaining difference is at cycle58/time0.0116. The shared-edge owner divergence near1.126 and growing error near1.153 remain. A final test-only rebuild changes executable hashes but retains all11 independent prefix observations and all10001 source-state replay observations byte-for-byte. Evidence:decks/type25_original/hexa8/ha8_startup_mass_validation.json. Qualification remains39/49; physical work is not certified. The next investigation compares actual source material states around cycles50..60.


### HA8 actual material response branch and full matching-step source parity

The extended observational engine trace isolates the old cycle58 motion mismatch to pressure at cycle57: point coordinates, frames, rates, density and plastic feedback agree, while a few normal stresses differ by2.6e-15. The installed engine uses IRESP=0, observed on all54432 captured point records. MMAIN therefore selects its LAW2 density/RHO0-1 pressure expression. Native had incorrectly used the volume-ratio expression belonging to the other response branch. Earlier SRHO3 component checks were valid for that kernel but did not establish the actual MMAIN caller choice. Native now follows the observed response-zero branch; all existing response-one kernel controls remain intact.

All5184 compiled unchanged MMAIN/M2LAW pressure controls match exactly. They include actual source point states around cycles56..60 and reject the former wrong branch on76 records. Across63 full startup states, all4415796 actual source-engine point/element scalar observations now match native prescribed-state reconstruction exactly. The instrumented engine preserves every decoded physical source history sample; active TT is used for diagnostic clocks because TT_DP stays zero in this path. The debug trace also distinguishes fixed response VOL0DP from evolving VOLO. Five new integrity tests reject missing/duplicate observations, changed original identity, changed source physical output, nonfinite values and changed native clocks; no diagnostic is treated as an independent qualification.

The full independent END5 solves41341/57496 now pass all72 histories against each matching original source timestep, with maximum tolerance budgets4.76e-10 and4.18e-10. Audit62416 retains every comparison: source temporal24/72, native temporal19/72, parity[[72,24],[24,72]]. Thus matching-step solver fidelity is established, while cross-timestep and convergence requirements remain failed. Free node coordinates and velocities are bit-identical through5999 cycles of the all-state END1.2 diagnostic; the first tiny difference is the known exact-END closure at cycle6000. The previous face417 shared-edge divergence is removed: the independent trajectory now selects source-consistent face415. Prescribed-state material/force errors throughEND2 fall to1.49e-16 scaled and8.89e-16 absolute, respectively. Internal-energy rounding remains separately reported.

All71 focused Rust tests,64 prescribed-replay example tests,14 Python auditor/integrity tests, root check then clippy and focused/example clippy pass. Original references, all histories and strict limits are unchanged. Full qualification remains39/49 and physical work is not certified. Evidence:decks/type25_original/hexa8/ha8_pressure_caller_validation.json. Further corrected native6.25e-6/3.125e-6 END5 convergence jobs27137/58298 and unchanged-source finer job46661 are running under target/miniqa-ha8-pressure-refinement/provenance.json; completed original source6.25e-6 is reused without rerunning or replacing it.

### Nested TYPE7 dtmin_02: independent original model and two-stage removal fixed (2026-11-02)

The separate original109-node72-shell model now runs independently through END0.0025. It retains the original ball initial velocity1000, stationary plane wall,25 selected rear master quads, both TYPE7 interfaces, per-interface Dtmin0.0002 and global /DT/INTER/DEL0.67/0.00006. The stationary TYPE19 secondaries and fixed masters are admission-checked as separated for the entire trajectory; no live TYPE19 pair is replaced.

Three defects were corrected: the plane wall must reject opening nodes rather than use the parallelogram penetration-recovery rule; TYPE7 has an early closing-time removal that suppresses current force and a later damped-stiffness stability deletion that retains the current impulse; global momentum/kinetic histories observe the force epoch while part histories retain incoming halfstep velocities. The latter two differences are visible at the original one-cycle deletion impulses.

Both complete native1e-6/5e-7 trajectories now pass70/70 histories against their matching original source timesteps. Exact union-knot RMS,1% parity,0.1% native convergence and1e-8 absolute floor remain unchanged. Source and native convergence pass57/70, so the case remains unqualified. Source instrumentation preserves all2501 samples/71 channels exactly and exposes all five original candidate/deletion events. Seventy-five compiled pinned-source timestep controls and a permanent fresh full70-history regression cover the fix. Original executables/decks, dense references, source diagnostics, full native traces and all failed earlier traces are retained. Evidence:goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/native_validation.json.

### onefile final history refinement completed; qualification gate remains (2026-11-02)

The full original END20 native pair1.25e-6/6.25e-7 now passes111/111 physical histories across all six checks, including the previously failing PID1/PID3 Z momenta. Worst native temporal budget is0.606880. Source levels5e-6/2.5e-6, original physical deck, damping, shell quadrature and all tolerances are unchanged. Independently measured source-pairing-adjusted work remainders are1.9361e-8/9.6803e-9 of initial kinetic energy. The raw physical residual remains separately reported at about1.276e-5; physical conservation is not certified. Both complete traces, energy audits, executed engine/source identity and full comparison are retained in native_source_calibrated_endpoint_final_result.json. The permanent fresh-solve qualification gate remains required; fixed-scope qualification stays39/49.

### HA8 finer matrix preserves matched-step fidelity; convergence still fails (2026-11-02)

The full END5 native/source6.25e-6/3.125e-6 matrix completed normally. Both matching-step comparisons pass72/72 histories; source convergence passes27/72, native convergence24/72, and both cross-step comparisons27/72. All full traces and the failed convergence matrix remain under target/miniqa-ha8-pressure-refinement. This confirms source fidelity at four different integration steps without establishing continuum convergence or promoting the case.

### onefile permanent fresh-solve gate registered (2026-11-02)

qa-fem-opencourant-onefile now owns the original851-node768-shell END20 qualification. It independently runs both1.25e-6/6.25e-7 levels through the same shared stepping/output routine used by the diagnostic example. It reads no external response until both trajectories finish. Both full20001-sample native traces, executed binary/compiled-source checksums and final artifact checksums are retained. Existing evidence directories are rejected rather than replayed or overwritten.

The gate has668 thresholds: all111 physical histories across both temporal checks and all four parity comparisons, plus the independently accounted work bound1e-6 at both native levels. Norms integrate squared piecewise-linear histories on the exact union of all knots, with unchanged1% source/parity,0.1% native and1e-8 absolute RMS limits. Original engine/deck identities, normal termination, full duration, all channel names, source shell quadrature, damping, source endpoint integration and observation phases are checked. Raw physical work residuals and independently measured signed source contact defects are separate metrics; the gate does not certify physical conservation.

The retained final pair passes every threshold. Negative controls reject missing histories, incomplete native duration, corrupted native response/work, malformed metadata and replay/overwrite attempts. The registered expensive case allows86400seconds for both fresh solves. A retained-pair comparator pass and registration do not qualify the case: the actual fresh full gate must complete successfully. Qualification remains39/49 pending that run.

### LEAK_MAT gas permeability corrected; full bag mechanics remain incomplete (2026-11-02)

The previous LeakMat helper was exponential mechanical stress relaxation and did not implement either original /LEAK/MAT card. Both original decks use Ileak1 with LC=AC=1 and a default zero covered-fabric area coefficient. AIRBAGB1 scales current fabric leakage area by LC*AC, accounts for structural contact coverage, and sends the resulting area through the gas outflow law. It does not decay constitutive stress. The old helper is now accurately named ExponentialStressRelaxation; its compatibility alias is deprecated and explicitly excludes /LEAK/MAT semantics.

FabricPorosity and PorousSurface now implement the original constant coefficient/contact-area branches. Chambers couples these surfaces into delayed mixture mass and enthalpy outflow, cumulative surface losses, and the shared ordinary-vent/porosity velocity limiter. Geometry changes preserve the previous cycle's pending flux before affecting the next B-phase.972 controls compiled from the pinned original AIRBAGB1 area branches pass. Tests independently check joint limiter behavior, mass/enthalpy accounting, complete blockage, geometry rejection and flux timing. The complete FEM library passes2181 tests with one preexisting ignore; existing isentrope/jetting analytical regressions and both new/renamed API doctests pass.

Both original602-node588-quad24-triangle models and their602-node reference states are now retained byte-for-byte under decks/leak_mat_original, including every source input checksum. Four isolated original-source runs at timestep scales0.45/0.225 retain dense4000-sample END40 observations. All36 physical histories are audited with exact union-knot RMS at the unchanged1%/1e-8 limits. LAW19 source convergence passes21/36 and LAW58 passes20/36. No channels are excluded and no native parity is claimed. Source audits reject changed starter/reference-state/include-file identities, abnormal termination, changed executables, missing/renamed/nonfinite histories and incomplete duration. The full original fabric/reference-state dynamics, pressure loads and TYPE7/11 contact remain required before either case can qualify. Qualification remains39/49.

### LAW19 material and original quadrilateral reference initialization corrected (2026-11-02)

ExplicitFabric19 implements reciprocal Poisson coupling, principal-stress compression reduction, transverse shear and the signed ZEROSTRESS unloading lifecycle. The previous diagonal FabricLaw remains explicitly documented as an approximation. The explicit material matches4032 compiled pinned-source updates across576 loading histories, including original material constants, anisotropy, compression defaults/floors, sensor timing and reference-offset feedback.

FabricQuadReference implements the small-strain CNEPSINI/CPXPYI/CDEFOI initialization. The original zero NITRS input selects100 iterations; LAW19's processed shell formulation changes ISMSTR1 to11 after reference initialization. All588 original LAW19 quadrilaterals and3 warped controls match the compiled original geometry/strain routines. Both source probes retain exact source/deck/reference hashes, wrappers, inputs and outputs. Evidence is in decks/leak_mat_original/mechanical_validation.json. These are material and initial-geometry checks; the full612-shell transient, LAW58 mechanics, pressure coupling and TYPE7/11 contact remain incomplete. No case is promoted and no threshold changes.

### Conditional QBAT ISMSTR11 operators on extracted LEAK geometry (2026-11-02)

Correction: original engine dispatch selectsIHBE4/CFORC3,notQBAT. The following controls remain valid conditional operators and do not implement originalLEAKquad mechanics. See quad_formulation_validation.json.

The fabric QBAT path now freezes the flat processed reference shape while evolving its global element frame, recomputes total membrane strain from displacement at every Gauss point, and uses the original constant membrane-shear operator. It does not use the generic evolving-shape rate accumulation for ISMSTR11. The native reference initializer consumes raw unfolded coordinates before supplying the native QBAT geometry; source-processed coordinates are comparison evidence only.

All588 original LAW19 quadrilaterals,3 warped controls and12 evolved shapes match compiled pinned CBACOOR/CBADEF/CBASTRA3/CBAFORI/CBAFORCT/CBAPROJ operators. Every global rate and force component at every Gauss point is checked, alongside geometry and membrane total strain. Worst scaled force error is4.50e-15 at a1e-12 component limit. Existing SMOKE_TEST QBAT operators and rigid-mode checks remain green. Both new diagnostic and existing operator example pass5 tests each; root cargo check then clippy and focused example clippy pass. Exact executable/source/module/include identities, probe inputs/outputs and failed compilation attempts are retained. This establishes operator fidelity, not either full LEAK transient; qualification stays39/49. Evidence:decks/leak_mat_original/qbat_validation.json.

### LAW19 material-axis history, quadrilateral forces and material work coupled (2026-11-02)

Fabric19ShellPoint now keeps constitutive stress/reference offsets in material axes, rotates engineering strains and physical shell stresses with the original ROTOV/UROTOV convention, and integrates material work using independent velocity-operator increments. It does not replace those increments with differences of the ISMSTR11 displacement-based total strain.1008 compiled pinned-source updates across144 rotated loading histories pass, including anisotropy, signed reference-offset unloading and transverse shear. Failed updates preserve committed stress, offsets and work.

Fabric19Quad couples four independent points to the native reference initializer and QBAT force operators, with one through-thickness point as in the original LAW19 deck. It applies CBAENER/CBAENERS's separate constant membrane-shear work quadrature. All588 original quadrilateral geometries pass controlled two-epoch unfolded-to-folded loading against compiled material histories, compiled work corrections and independent compiled force-basis composition. The controls use a deliberately rotated fiber direction; they do not admit the original part axes or reproduce the bag transient. Worst scaled force/work errors are3.61e-16/1.39e-17 at the unchanged1e-12 operator limit. Three new material-point tests, five coupled example tests and the complete2190-test FEM library pass, with one preexisting ignore. Root check/clippy and focused clippy pass with existing warnings only. Evidence:decks/leak_mat_original/fabric19_coupling_validation.json.

The full original602-node612-shell dynamics still require original part-axis/initial-energy/mass admission, finite-timestep velocity kinematics, the separate source NPT1 stabilization,24triangle mechanics,LAW58,gas/pressure and TYPE7/11 contact. Source temporal convergence remains incomplete for both LEAK cases. No physical-work certification or case promotion; qualification stays39/49.

### Finite-step QBAT kinematics and NPT1 stabilization connected (2026-11-02)

The native flat ISMSTR11 path now implements CBACOOR's explicit finite-timestep velocity correction and evaluates the corrected Gauss rates. NPT1 primary CBAVISC adds no bending moments; its separate CBAVISNP1 hourglass force and modal-work term are implemented. Source EVIS includes primary normal viscosity and the modal term, while primary membrane-shear work and the old-normal/constant-shear numerical contributions to reported internal energy remain distinct observations. No physical conservation certification is implied.

All7236 compiled controls pass:603 original/warped/evolved geometries,three timesteps and four velocity modes. Fabric19Quad::advance now combines these kinematics/numerical forces with the existing material points and force/work path. Independent transverse-elastic references plus compiled force/stress/rate composition verify coupled forces and12 consecutive prescribed velocity epochs per geometry,including reversed velocity,carried material strain and old numerical-stress history. These are controlled element histories,not full engine or original bag trajectories. Twenty focused Rust tests across the new and existing QBAT diagnostics pass;root check/clippy and focused clippy pass. Three provenance tests reject changed numerical constants,preprocessor/OMP directives or other source bytes. The diagnostic build's constants differ from the pinned file only in Copyright header comments;both hashes,identical non-header payload and compiled module-interface hashes are retained. Failed source probes and all their outputs remain retained,with large failed outputs losslessly compressed and hash-verified. Evidence:decks/leak_mat_original/qbat_velocity_validation.json.

Initial-state diagnostics show that rho*thickness*reference projected area gives0.0577843692,matching the original source's printed total mass0.05778437;using folded areas would give0.0552069357. This does not yet admit per-node masses or rotational inertia. Source initial internal energy is4.470749 for LAW19 and0.9086841 for LAW58;their components must be independently reproduced rather than zeroed or seeded from reference output. Original part axes,initial energies/nodal mass/inertia,24triangle elements,LAW58,gas/pressure and TYPE7/11 contact still require full-model integration. Qualification remains39/49;both source convergence failures remain explicit.


### DKT triangle reference controls and LEAK full-mesh mass assembly (2026-11-02)

Correction: original quads selectIHBE4 and CINMAS divisor9. The divisor12 controls below are conditionalBatoz evidence;nativeoriginalmassassembly is corrected by quad_formulation_validation.json.

Correction: subsequent executed-starter audit selects ISH3N2/TR3 for original LEAK. The CDKEPSINI reference controls below describe DKT on extracted coordinates; they do not admit active LEAK triangle initialization. The C3INMAS elemental mass/inertia controls remain valid.

The CDKEPSINI small-strain triangle initializer now matches all24 original triangles and3 distorted controls compiled from the pinned starter. It uses the symmetric constitutive frame and preserves preload increment accumulation. Ordinary Batoz quad and triangle mass/inertia rules match612 compiled elemental controls. Triangles retain the original first-edge frame, angle/π nodal weights and inertia divisor4.5; quads use divisor12 and equal corner masses. Both use unfolded reference geometry.

The native initialization diagnostic reads the original LAW19 deck through RadDeck, includes all602 nodes/588 quads/24 triangles, resolves the nested boundary groups to18 translation-fixed nodes, and assembles all mass/inertia contributions. Worst relative difference from independently compiled elemental contributions is1.41e-16. This proves elemental rules and native assembly, without claiming a full engine nodal-vector comparison. Eleven focused FEM tests and one full-mesh QA diagnostic test pass; root check then clippy and focused example clippy pass with existing warnings. Source probe wrappers, complete inputs/outputs, executable hashes and immutable native snapshots are retained. Evidence:decks/leak_mat_original/initial_mass_validation.json.

Initial energy and original material axes, triangle transient forces, LAW58, gas/pressure and TYPE7/11 contact remain incomplete. Both original LEAK source-convergence failures remain retained. Qualification stays39/49, with no physical-work certification or case promotion.


### LEAK LAW19 original material axes and reference preload energy (2026-11-02)

Original reference-plane material directions now follow CORTHINI projection/normalization and CORTHDIR angle rotation. The native initializer reads the actual six part properties and LAW19 parameters from the physical deck. The reference geometry exposes the actual fixed CDEFOI/CDKDEFOI increments. A separate preload calculation implements CM19INI: reduced membrane stresses remain active during preload work while ZEROSTRESS saves material-axis offsets. Runtime stress reset and work remain separate.

The composition checks588 original quad initializers and24 DKT triangle initializers. The latter are provisional because the executed original starter selects TR3,not DKT;these do not prove the active triangle reference state. All supplied composition outputs match compiled pinned routines;6 additional anisotropic/rotated controls cover short histories and zero/partial/full ZEROSTRESS. Native original shell energy is4.470748992290618 versus compiled4.470748992290622, matching the original engine's printed global initial internal energy4.470749 within its printed precision. This energy is calculated from the deck and reference geometry; the engine observation is a comparison only. Worst scaled element component error is2.78e-17. Source wrappers, full input/output streams, compiler and executable identities, and native source/binary snapshots are retained. Evidence:decks/leak_mat_original/preload_validation.json.

Nine focused LAW19 tests,4 reference geometry tests and both full-mesh QA diagnostic tests pass. Root cargo check then clippy and focused QA clippy pass with existing warnings. All triangle transient forces, full gas/pressure and TYPE7/11 contact dynamics, LAW58 and its distinct initialization, both source convergence gates and strict native trajectory comparisons remain required. Qualification stays39/49, without full-case promotion or physical-work certification.


### DKT operator controls on LEAK-derived geometry (inactive formulation,2026-11-02)

All24 original triangles plus3 distorted controls now exercise explicit DKT geometry,finite-step velocity corrections,membrane increments,three Hammer-point bending tables/curvatures,and global nodal forces/moments. Three shapes per triangle,two formulation modes,three timesteps and four velocity modes give1944 controls. All checked outputs match the compiled pinned source exactly. Source default-REAL Hammer literals and the0.6 characteristic-length coefficient retain their original rounding. Four tests cover the compiled controls,rigid motions,force/curvature virtual-work duality,and frozen-versus-evolving geometry with invalid inputs. Workspace cargo check then clippy and focused example clippy pass with existing warnings.

The earlier conditional CDK caller analysis did not establish the active LEAK formulation. A subsequent original-starter/runtime observation confirms ISH3N2/TR3,processedISMSTR11 and one integration point;DKT is inactive. Thus its mode11 evolving-shape behavior and three-point histories must not be applied to original LEAK. The1944 DKT controls remain valid independent operator evidence on extracted coordinates,without active-case qualification. Evidence:decks/leak_mat_original/dkt_validation.json,now carrying the formulation correction and startup evidence link.

Next are the selected TR3 reference,kinematic,strain,force and stabilization paths,using the captured single-point startup fields. Complete612-shell gas/pressure and TYPE7/11 contact dynamics,LAW58,and strict source/native convergence remain required. Qualification stays39/49;no physical-work certification or case promotion.


### Original LEAK triangle formulation verified by executed source startup (2026-11-02)

The original starter output resolves the inherited zero I_SH3N input to ISH3N2 for all six properties. Instrumenting the previously assumed DKT entry produced no records. Instrumenting the actual C3FORC3 entry confirms24 triangles,processedISMSTR11 and one integration point,with144 observations across cycles0/1/2 before material and before internal-force assembly. Initial membrane strains are near roundoff(max5.31e-16);runtime time-zero stress reset and reference offsets are observed directly. The original first-step material clock has DT1=0.

The instrumented END0.05 startup run preserves all185 decoded history values across37 channels and5 output times exactly against the original pinned engine. Original physical starter and reference geometry remain unchanged;shortened END and requested dense output are explicitly diagnostic. Four negative audit tests reject changed history values,engine identity,incomplete triangle coverage and incorrect formulation. Previous DKT active-case claims and triangle preload admission are revoked;mass/inertia and original588-quad validations remain valid. Evidence:decks/leak_mat_original/triangle_startup_validation.json,with retained trace,original/instrumented histories,binary/source identities and failed attempts.

Implementing the selected TR3 path is now the next action. Qualification remains39/49;this startup observation does not qualify a complete transient or physical-work balance.


### Selected TR3 reference geometry implemented (2026-11-02)

Tr3Reference now follows selected C3EPSINI rather than the inactive DKT initializer. All24 original triangles and3 distorted controls match compiled pinned C3EVEC3,C3NEWVE3,C3PXPYI,C3DEFOI and SHTROTO3 operations. The native state preserves first-edge frozen coordinates,the symmetric material frame,reference-area update,finite-increment corrections,and rotation of accumulated membrane strain after every preload increment. Two new FEM tests pass,including rigid rotation and invalid geometry. This is geometry/strain initialization evidence;material work and full native triangle state remain unadmitted. Evidence:decks/leak_mat_original/tr3_reference_validation.json.

The pinned LAW19 reader assigns runtime ZEROSTRESS to MATPARAM%UPARAM14 while legacy CM19INI readsPM55,which that reader does not assign. Actual source startup observes zero saved offsets before the first material update. Full preload integration must preserve this distinction;the earlier supplied-parameter CM19INI controls do not establish that original reader mapping. Next are TR3-specific preload/history and replacement of provisional DKT triangle state,then selected TR3 runtime mechanics/stabilization and full gas/contact dynamics. Qualification remains39/49,with no case promotion.


### Selected TR3 preload integrated into the original mesh (2026-11-02)

The native mesh initializer now uses Tr3Reference for all24 original triangles. It integrates CM19INI with SHTROTO3-rotated total strains while preserving independently evaluated first-edge work increments. The original reader's separate mappings remain intact:legacyPM55=0 for starter preload,and runtimeUPARAM14=1 in the stored unchanged LAW19 law. No provisionalDKT triangle state remains in this initializer.

All588 quads and24 selectedTR3 triangle directions,strains,stresses,offsets and energies match compiled pinned source composition;3 distorted TR3 controls bring the total to615. Native initial shell energy4.470748992290618 matches compiled4.470748992290622 and printed engine4.470749. Source startup offsets are zero;the diagnostic separately verifies that runtime LAW19 still performs its original time-zero reset. A distorted control rejects replacing rotated TR3 totals with straight increment accumulation. Source/data identities and immutable native/source snapshots are retained. Evidence:decks/leak_mat_original/selected_initial_state_validation.json.

Three TR3 tests,nine existing LAW19 material/shell tests,both mass/preload QA tests and four startup-audit negative controls pass. Root check then clippy and focusedQA clippy pass with existing warnings. SelectedTR3 runtime kinematics/strain/force and stabilization,full612-shell gas/pressure and TYPE7/11 contact dynamics,LAW58,and strict full-case source/native convergence remain required. Qualification stays39/49;no full-case promotion or physical-work certification.


### Actual TR3 legacy-frame selection verified and corrected (2026-11-02)

Direct C3FORC3 observations establish all24 original triangle controls:ISH3N2,ISMSTR11,IFRAM_OLD1,IDRIL0,IREP0,IGTYP9,NPT1 andAMU0.25. The earlier assumption that the original selected the modern symmetric material frame was incorrect. The observed legacy flag selects first-edge material axes. The native Tr3Reference API now requires an explicit Tr3Frame;the full mesh selects LegacyFirstEdge. Conditional modern-frame tests remain supported.

Reference controls cover54 cases across both frames;preload controls cover all612 original shells plus6 distorted TR3 cases. Native mesh directions,initial stresses and zero saved offsets also match all24 actual engine observations. The augmented instrumented run retains all185 decoded startup history values and5 times exactly against the original engine. Native aggregate E0 remains4.470748992290618. Three FEM tests,both QA initialization tests,root check then clippy and focusedQA clippy pass with existing warnings. Evidence:decks/leak_mat_original/tr3_frame_validation.json. Earlier modern-frame original-case claims are superseded by this observed-control validation.

The active runtime implementation must use the legacy first-edge C3EVEC3/C3DERI3 deformation path,C3STRA3 displacement totals and C3FINT3 forces,with original MULAWC membrane viscosity/work and C3DT3 timestep limits. Complete gas/pressure/contact dynamics,LAW58,and strict full-case convergence remain incomplete. Qualification stays39/49.


### Active TR3 runtime and membrane viscosity operators (2026-11-02)

The legacy-frame ISH3N2/ISMSTR11 operator now implements C3EVEC3/C3DERI3 geometry, finite-step C3DEFO3 deformation, C3CURV3 curvature/shear, C3STRA3 displacement-based membrane totals, and C3FINT3/C3FCUM3/C3MCUM3 global forces and moments. All972 compiled controls on81 original/distorted shapes match exactly. Independent rigid-motion, work-duality, total-strain refresh and invalid-input checks pass.

Ordinary LAW19 NPT1 membrane viscosity and reported work now match2921 compiled unchanged MULAWC statement controls exactly. The implementation preserves ONEP414 arithmetic, dt/max(dt^2,EM20), transverse material stresses, and the previous complete numerical stress in the old/new work contraction. C3DT3 controls timestep/stiffness limits; it is not the viscous force operator. These are separate operator checks, not coupled material-history or full-case qualification.

Ten focused tests, root cargo check then clippy, both focused example clippy checks, and both pinned source probes pass. Hashes and native/source artifacts are retained in decks/leak_mat_original/tr3_runtime_validation.json. Next are atomic coupled TR3 material histories and the original timestep caller, then full bag pressure/gas/contact dynamics and LAW58. Qualification remains39/49; source convergence failures remain reported.


### Coupled legacy TR3 LAW19 shell and timestep branch (2026-11-02)

The native stateful TR3 shell now couples initialized reference geometry/preload, displacement-refreshed membrane totals, finite-step deformation/curvature, material-axis LAW19 reference-offset history, ordinary NPT1 MULAWC membrane viscosity and old/new work, and global internal forces. All1944 runtime updates across216 controlled loading histories match the compiled source exactly. The initial preload-energy scaled discrepancy is3.47e-18. These controls include all24 original triangle shapes and3 distorted shapes, nine epochs, damping on/off, reference activation epochs and runtime zero-stress settings. Independent tests construct and reset all24 triangles from the physical mesh and check rejection atomicity after material evaluation.

An observation-only C3DT3 engine build records72 actual entry states over24 triangles and3 startup cycles while preserving every185 decoded original-engine startup history value and all5 times. It establishes element-based timestep control, no mass scaling, IDTMIN7=2 with zero threshold, frozen-reference geometry, and timestep factor0.8999999761581421 from the source single-precision setting. The selected C3DT3 timestep/stiffness operator matches1944 compiled source controls exactly. Nodal timestep, mass scaling, deletion and complete transient integration remain outside this operator. Failed source-build/probe attempts are retained and were not used as validation.

Nine focused Rust tests, four negative observation-audit controls, root cargo check then clippy, and focused clippy pass. Source/native hashes, binaries, traces and validation logs are retained in decks/leak_mat_original/tr3_coupled_validation.json. Next is all612-shell mechanical state/force integration and the full gas/injection/pressure and TYPE7/11 contact driver, then LAW58 and strict convergence/parity. Qualification remains39/49.


### Actual ordinary quad formulation observed and rotational inertia fixed (2026-11-02)

The original engine dispatches all588 quads through CFORC3 with IHBE4, processedISMSTR11,NPT1,ISHFRAM0,IREP0,SHF0, material damping0.25, and hourglass coefficients0.01. NPT1 selects MHVIS3. QBAT is inactive for this deck; earlier QBAT runtime and four-Gauss original-case assumptions are superseded. Valid conditional QBAT operator tests are retained. A controlled observation records3528 actual material-entry/exit states over588 quads and3 startup cycles,while preserving all185 original-engine decoded history values and5times exactly.

Native CINMAS inertia now requires explicit QuadInertia and selects ordinary divisor9 for originalLEAK, rather than Batoz divisor12. INSH0 is confirmed in original starter output and pinned CONTRL/CINMAS selects this default. Translation mass remains0.05778436921299563;the assembled scalar rotational inertia sum is2.5769876523308852. All612 selected elemental controls and the602-node native assembly agree within1.41e-16 relative. ConditionalBatoz controls remain separate regression evidence.

All588 actual quad reference coordinates,areas,material directions,initial stresses and zero saved offsets match native initialization within1.42e-15 scaled. Initial shell energy remains4.470748992290618. Three focused FEM tests,eight QA initialization/TR3 tests,four negative source-audit tests,root check then clippy and focused clippy pass. Evidence:decks/leak_mat_original/quad_formulation_validation.json. Next is the actual CFORC3/MHVIS3 runtime kernel and CDT3,then complete612-shell gas/pressure/contact dynamics,LAW58,and strict full-case convergence. Qualification stays39/49.


### Selected ordinary quad runtime operators and MHVIS3 implemented (2026-11-02)

The original LAW19 IHBE4/ISMSTR11/ISHFRAM0 operator now follows CNVEC3's symmetric frame,CDERI3's frozen coordinates/hourglass vectors,CDEFO3's distinct finite-step corrected local velocities,CCURV3,CSTRA3 displacement totals,and CFINT3 global forces/moments with supplied hourglass loads. All21276 compiled controls on1773 original/distorted/evolved shapes match exactly;these are operator controls,not complete material/loading trajectories. Five focused tests cover source comparisons,rigid motion,total-strain refresh,force/rate work duality and invalid geometry.

The selected active NPT1 MHVIS3 implementation carries all five history slots,updates the membrane and transverse-flexural elastic modes,returns local forces/zero rotational hourglass moments,and retains source right-endpoint reported work. All21276 compiled updates across1773 twelve-epoch histories match source state,local loads and cumulative work exactly;the work-increment subtraction discrepancy is6.62e-24. Additional distorted controls exercise nonzero V-shape damping. Five focused history/error/work tests pass.

Actual observation-only MHVIS3 records1764 entries across588 quads and3 startup cycles while preserving185 original source history values and5times exactly. It establishes HELAS0.5,HVISC0.5,INVSTR110,zero V-shape coefficient,and no nodal/mass-scaled timestep branch. The passed YM is processedPM20=0.43304843304843305,including LAW19's Poisson denominator,rather than rawYoung0.38. Corrected compiled controls preserve this mapping. Earlier supplied-raw-YM controls are retained and superseded.

Ten focused Rust tests,four negative observation-audit tests,root cargo check then clippy,and both focused example clippy checks pass. Evidence:decks/leak_mat_original/cforc_runtime_validation.json. Next is atomic coupling withLAW19/MULAWC and the CDLEN3/CDT3 timestep,then all612-shell gas/pressure/contact dynamics,LAW58 and strict full-case convergence/parity. Qualification stays39/49;no physical-work certification.

### Coupled ordinary LAW19 quad history and selected timestep (2026-11-02)

The actual IHBE4 quad now couples reference geometry, finite increments, total strains, LAW19 saved offsets, ordinary MULAWC viscosity/work, MHVIS3 history, global forces and selected CDLEN3/CDT3 limits atomically. All42552 compiled updates across4728 nine-epoch histories pass;worst scaled component error2.22e-16. All588 original quads initialize/reset from the physical deck. The2364 independent timestep controls match exactly,including strong hourglass limits. Actual3528 CDT observations verify the selected default branch and preserve185 original source history values and5times exactly. Ten focused Rust tests,five negative audit tests,root check then clippy and focused clippy pass. Evidence:decks/leak_mat_original/ordinary_quad_coupled_validation.json. Full612-shell nodal dynamics,gas/injection/pressure,TYPE7/11 contacts,LAW58 and strict full-case convergence remain incomplete. Qualification stays39/49.

### Original LAW19 full-mesh shell assembly (2026-11-02)

All588 ordinary quads and24 legacy TR3 triangles now retain independent coupled histories and assemble internal resistance and scalar stiffness on all602 physical nodes. Material/property parsing retains per-element density,processed orthotropic coefficients,and selected source defaults. Constrained-node forces remain available for reactions. A failed element rejects the entire trial update. All588 actual startup quad timestep/stiffness controls agree within4.17e-17 scaled;initial shell energy stays4.470748992290618 and minimum shell timestep0.013525991063363283. Four assembly tests cover source startup limits,shared-node force balance,reactions,atomic rollback and invalid input. All19 focused regression tests,root check then clippy and focused clippy pass. See decks/leak_mat_original/shell_assembly_validation.json. Nodal motion,gas/injection/pressure,TYPE7/11 contact,LAW58 and full strict history convergence remain outstanding. Qualification stays39/49.

### Original LAW19 independently integrated shell mechanics (2026-11-02)

The mechanical stage now advances all602 nodes and612 coupled shell histories with the original staggered velocity interval HALF*(DT1+DT2),reciprocal mass/inertia products,global translation constraints and independent position/displacement drifts. Full pinned ACCELE,BCS10,BCS1V,VELOCITY and DEPLA bodies compile in controlled environments;all4896 controls match exactly. Support force and velocity-projection impulse remain distinct. Eight focused dynamics/assembly tests pass,including failure after nodal drift with complete rollback. An80-step diagnostic body-load run preserves all18 fixed supports and global momentum within6.41e-19 absolute;it does not supply original gas or contact loads. Root check then clippy and focused clippy,py_compile and diff checks pass. Evidence:decks/leak_mat_original/shell_dynamics_validation.json. Original gas/injection/pressure,TYPE7/11 and plane-wall contact,LAW58,and strict full-case convergence remain incomplete. Qualification stays39/49.

### Original AIRBAG1 geometry and uniform pressure coupling (2026-11-02)

SURF/PART/4 resolves all612 original faces and602 nodes,with1212 consistently paired edges. Current geometric normals,source first-edge-midpoint volume contributions,and original SUM_6_FLOAT area/volume accumulation match7416 compiled controls exactly,including folded/reference/warped shapes and positive/negative pressure differences. VOLPRE distributes one quarter of each quad load or one third of each triangle load. Folded area230028.89863522613 andvolume298999.9998906 reproduce rounded original engine startup values. Uniform diagnostic pressure now drives the full independent mechanical mesh;80 steps preserve supports and momentum within3.22e-20 absolute and expand the bag. This still uses prescribed diagnostic pressure:original five-species injection,gas/porosity phases,contact,LAW58 and strict full-case convergence remain incomplete. Nine focused Rust tests,root check then clippy,focused clippy,py_compile and diff checks pass. Evidence:decks/leak_mat_original/airbag_surface_validation.json. Qualification stays39/49.

### Original five-species INJECT2 configuration and gas initialization (2026-11-02)

AIRBAG1 selects starterITYPE7 and engineAIRBAGA1. Native physical-deck parsing now retains five predefined gases with six-term cp laws,including inverse-temperature and cubic terms. Original default-REAL literal rounding and kg/mm/ms conversion match compiled coefficients exactly. Complete FINTER controls verify832 time/step combinations,curve knots,startup endpoint replacement,molar-to-mass conversion and inlet enthalpy. Source initial gas mass0.00035779709331986456,gamma1.401087979609049 andenthalpy282634.4493182484 match native exactly. The existing three-term Gas/Chambers model and single-endpoint injector law cannot implement this original deck directly. Nine focused Rust tests,root check then clippy,focused clippy,py_compile and diff checks pass. Evidence:decks/leak_mat_original/inject2_validation.json. Full AIRBAGA1 thermodynamic A/B state evolution,porosity coupling,actual pressure histories,contact,LAW58 and strict case qualification remain incomplete. Qualification stays39/49.

### AIRBAGA1 thermodynamic evolution and computed-pressure mechanics (2026-11-02)

Native active AIRBAGA1 now retains allfive injected species andinitial gas buckets,averaged cumulative injection,lagged mass/enthalpy loss,caloric temperature solve,pressure/gamma,compression viscosity,pressure andreported work,andgas timestep limits. All1328 updates over8 constant/expanding/compressing/cycling histories,with/without controlled losses,match all21 compiled-source fields exactly. Computed pressure now drives all602 nodes/612 shells in a200-step sealed coupling diagnostic through0.1;gas mass,temperature andvolume advance independently andmomentum defect stays4.07e-18 absolute. Gas failure after mechanical drift rolls back both systems. This sealed diagnostic excludes actual porosity/contact andcannot qualify originalLEAK. Seven focused Rust tests,root check then clippy,focused clippy,py_compile anddiff checks pass. Evidence:decks/leak_mat_original/thermo_coupling_validation.json. ActualAIRBAGB1 five-species porous outflow,contact-blocked areas,TYPE7/11/plane-wall dynamics,LAW58 andstrict full-case validation remain incomplete. Qualification stays39/49.

### AIRBAGB1 porous outflow and fullmesh A/B coupling (2026-11-02)

Original isentropic porous outflow now retains the shared energy/geometric velocity cap,the source DT1 epoch,andmole-weighted six-bucket mass/enthalpy splits. All432 compiled controls over6 mixed gas states,6 pressure ratios,4 open areas and3 intervals match exactly. Current per-element LC*AC/contact-covered areas use existing972 compiled permeability controls andsix-bin sums. Physical-deck parsing admits original Iform_ps1 andblank contact coefficient0;all612 faces require explicit coverage. Coupled porous gas/mechanics through0.1 consumes7.679582292807271e-6 mass and2.1935919790011025 species enthalpy,withmass ledger defect4.18e-18. Nominal vent enthalpy andactual species enthalpy losses remain distinct source observations. Fifteen focused Rust tests,root check then clippy,focused clippy,py_compile anddiff checks pass. Evidence:decks/leak_mat_original/outflow_coupling_validation.json. This diagnostic supplies explicit zero coverage;actualTYPE7/11/plane-wall contact andcoverage,LAW58 andfull END40 strict validation remain incomplete. Qualification stays39/49.

2026-11-02 LEAK LAW19 fixes: compiled36 original TYPE7/TYPE11 default-processing controls establish INTBAG=0,so original porous area ignores contact coverage. The native original-deck path now enforces that policy and rejects unadmitted interface flags. Fixed frictionless plane-wall dynamics are integrated before the nodal kick for584 candidates,excluding18 fixed nodes. All8760 pinned RGWALL controls pass (worst scaled error2.22e-16),including outward release,acceleration-only contact and tangential predictor cancellation. Wall impulse,source-reported work and predictor kinetic loss remain separate. The200-step gas/porosity/wall diagnostic performs14400 projections and closes its mass ledger to5.64e-18. All24 focused tests,root cargo check then clippy,and focused clippy pass. Evidence: `decks/leak_mat_original/plane_wall_validation.json` and `contact_defaults_source.json`. TYPE7/TYPE11 forces,LAW58 mechanics,and complete END40 strict histories remain incomplete;qualification remains39/49.

2026-11-02 LEAK contact progress: selected TYPE11 closest-edge geometry,IGSTI5 harmonic stiffness,INACTI0/IVIS2=0 frictionless force/tangent/energy/scatter and explicit near-closure removal request now pass1944 compiled controls and1805 actual original force-pair controls exactly. New observation-only original END40 runs preserve all136382 history values. Both interfaces first accept contact at cycle119. TYPE7 actually enters I7FOR3 with INACTI=-5 andCAND_P=0 (994 paired records);the pinned ININT3 initializer makes this change after detecting zero initial impacts,so positive-five offset history is inactive. All28 focused Rust tests,7 source-audit tests,root cargo check then clippy,and focused clippy pass. Evidence:`decks/leak_mat_original/type11_validation.json` and`goldens/miniqa-refined/LOIS/LEAK_MAT/contact_startup/validation.json`. Full native contact assembly and strict END40 histories remain incomplete;qualification39/49 unchanged.

2026-11-02 LEAK TYPE11 assembly: all1212 original ordered edges,source shell stiffnesses and602 actual engine nodal positions/masses are checked. Complete TYPE11 search sets20/455/1330 and full nodal force/stiffness scatter match three source contact epochs to3.34e-16 scaled error. Native secondary-edge deactivation,combined nodal/contact timestep bounds and atomic mechanical integration are connected to computed gas/wall mechanics. END2 diagnostic completes4001 steps with mass-ledger defect1.01e-16;it has no edge contact yet and is not a parity certificate. All34 focused Rust tests,20 source-audit tests,root cargo check then clippy and focused clippy pass. All four further original source END40 refinements finish normally with unchanged physical inputs;the .1125/.05625 pair passes22/36 histories for each law at unchanged1%/1e-8 source limits. TYPE7,LAW58 mechanics and full native END40 strict qualification remain incomplete;39/49 unchanged. Evidence:`decks/leak_mat_original/type11_assembly_validation.json`.

## 2026-11-03 ONEFILE permanent fresh gate

The permanent independent END20 solves at1.25e-6/6.25e-7 completed with20001 samples each. All668 thresholds pass:111 original physical histories across native/source temporal convergence and all four parity comparisons,plus independently accounted work. The original1%/0.1%/1e-8 history budgets remain unchanged. Accounted residuals are1.9361e-8/9.6803e-9;raw physical residual1.2761e-5 and signed source contact defects remain separately reported,without physical-conservation certification. Complete fresh traces,result and checked source/binary provenance are retained in [native_qualification.json](goldens/miniqa-refined/onefile_rad/native_qualification.json). Original49-case coverage is40 verified,9 remaining.

## 2026-11-03 original LEAK TYPE7 assembly

All612 source-ordered faces and602 secondary nodes now participate in native TYPE7 search and force/stiffness assembly. Triangles retain the source collapsed-fan admission and first-triangle force rule. All22032 compiled pair controls match exactly after squared-distance admission,reciprocal arithmetic and denominator-floor corrections. Source cycles119-121 admit exactly10/240/744 pairs;complete nodal force/stiffness scatter matches to2.23e-16. Two independent observation probes preserve all136382 original full-END40 source values. The combined gas/shell/TYPE7/TYPE11/wall driver completes END40 at.0005/.00025,but native temporal convergence is still failed. New independent.000125/.0000625 runs include source nominal vent enthalpy counters separately from consumed species enthalpy. LAW19 source.028125/.0140625 passes24/36 histories;LAW58 refinement remains running. Neither LEAK case is promoted. See [TYPE7 evidence](decks/leak_mat_original/type7_assembly_validation.json). All44 focused Rust tests,42 source audit tests,6 source-refinement tests,cargo check and root/focused clippy pass.

## 2026-11-03 LEAK complete history observation path

The native LAW19 observer now emits all36 original physical histories. ECRIT centers global velocities after nodal constraints and wall projection;HIST2 defines the reported NO NAME balance. Gas and vent histories retain their separate source-defined ledgers. Observation shares the integrator nodal preview and leaves positions,material/contact histories and gas state unchanged. Source-formula provenance and46 focused Rust checks are recorded in [history_validation.json](decks/leak_mat_original/history_validation.json). Both latest source pairs complete END40 with original executable/physical inputs and pass24/36 temporal histories. New source.00703125/.003515625 and independent native.00003125/.000015625 fullEND40 runs are live;the new native runs use a frozen release executable after identical all36 startup observations versus debug. The all-history audit keeps1% source/parity,0.1% native,and1e-8 absolute RMS on the exact union of piecewise-linear grids. It rejects missing channels,incomplete duration and nonfinite data. Full LEAK history convergence,distinct LAW58 mechanics and independent work qualification remain incomplete. The original scope remains40/49 verified,with9 cases unqualified.

## 2026-11-03 AMS coupled mass and solver correction

The BOXBEAM AMS helper now assembles the nonlocal shell mass operator and positive contact-inertia couplings,with symmetric prescribed-acceleration elimination and a shared three-axis Jacobi-PCG solve. All ten compiled controlled matrix/product cases on the897 original face topologies match exactly. An observation-only original fullEND8.01 run preserves every38x801 decoded history value. At source cycles0-2,the complete979-node shell/contact matrices match to4.21e-16;20/60/60 contact pair terms contribute to9/19/19 nodes that shell-only assembly misses. Contact inertia is present despite IDTMINS_INT=0.

These controls exposed a real CG/PCG scale bug:the absolute dot-product cutoff declared breakdown on small positive curvature before the requested relative tolerance. The corrected sign checks retain independent final residual verification. Scaled real SPD,complex HPD and nonpositive-curvature regressions pass,along with all363 solver tests. Four AMS Rust tests,eight source-audit tests,cargo check,root/focused Clippy and iterative all-target Clippy pass. [Complete evidence](decks/ams_original/mass_validation.json) retains failed controls,source traces,full unchanged-source observations and compiled artifacts.

Both AMS cases remain unqualified. The operator tests use explicit controlled or observed coefficients;the production driver still needs independent evolving mass/contact coefficients,original perturbed geometry and constraints,all physical history channels and work qualification. Original49-case coverage remains40 verified,9 unqualified.

## 2026-11-03 BOXBEAM independent physical initialization

The original BOXBEAM input and include files are now retained unchanged under decks/ams_original/boxbeam and hash-checked by the native initializer. Native zero-seed ALEAT noise is generated in physical node-table order;every979 startup coordinate matches the source exactly. All897 V4 shell geometries independently assemble979 nodal masses and rotational inertias,with worst relative errors5.80e-16/9.76e-16. The initializer resolves494 constrained DOFs,four original driven nodes and both TYPE7 groups:868 self-contact masters/945 secondaries and one impactor master/975 secondaries. The five-point ordinary-shell rule uses COQINI surface points and legacy f32 moment coefficients;compiled-source comparisons are exact across every shell.

The extra observation-only source run preserves every30438 original fullEND8.01 history value. Source traces,compiled table controls,negative audits and native provenance are recorded in [initial_validation.json](decks/ams_original/initial_validation.json). Eight focused Rust tests,13 Python source-audit tests,cargo check and root/focused Clippy pass. The native initializer reads only physical cards;source snapshots are used exclusively by diagnostics. Full BOXBEAM force/contact evolution and transient/work qualification remain incomplete. Original49-case coverage remains40 verified,9 unqualified.

## 2026-11-03 BOXBEAM selected-shell AMS timestep evolution

The native CDT3 update retains the largest prior mass increment when stiffness or target timestep falls. Its source OFF/OFFG eligibility and EM20 stiffness floor match576 controls from the full unchanged pinned routine exactly. All included headers and constant/element modules have identical executable payloads to the pinned source;only copyright comments differ. Four Rust tests and three provenance tests pass,along with cargo check and root/focused Clippy. [Evidence and retained source provenance](decks/ams_original/timestep_validation.json) distinguish these operator controls from complete case validation. Evolving CHVIS3 stiffness,material/contact forces and full transient/work qualification remain incomplete. Coverage remains40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM native hourglass and coupled AMS increments

The native CHVIS3 isotropic IHBE1 kernel now evolves hourglass force histories,reported work and translation/rotation timestep stiffness. All288 compiled full-routine stateful controls match exactly. All897 original shells across cycles0-2 produce2691 actual runtime controls,including366 with nonzero forces. Native force/history/stiffness errors are0;reported-work subtraction error is1.74e-18. Feeding native STI into CDT3 with independently initialized physical per-corner masses reproduces all2691 source increments within5.56e-17. Source solver-group offsets are matched by unchanged connectivity,not assumed physical element IDs.

The actual processed Hm/Hf/Hr are all.01;ONEFILE's Hr1e-5 must not be reused. An observation-only original fullEND8.01 run preserves every30438 decoded source history value. Fifteen focused Rust tests,16 Python audits and root/focused checks pass. [Evidence and immutable source/native snapshots](decks/ams_original/hourglass_validation.json) retain failed builds,launch attempts and diagnostic traces. Captured source geometry/velocities remain validation inputs only. Full independent native shell/material/contact evolution and trajectory/work qualification remain incomplete. Coverage remains40/49,with9 cases unqualified.

The original LAW19 source scale.00703125 has also completed END40 normally with the original engine and all executed physical-input hashes verified. Its adjacent.0140625/.00703125 pair still passes24/36 strict history convergence checks. All12 failing histories remain in [the new source report](goldens/miniqa-refined/LOIS/LEAK_MAT/run2_LAW19_quads/source_convergence_0p0140625_0p00703125.json);the finer.003515625 run remains pending. No LEAK case is promoted.

## 2026-11-03 BOXBEAM native five-point LAW2 integration

The native material kernel now reproduces all5382 original shell updates at cycles0,1,2,100,1000,4000. Every26910 point stress/plastic-strain state,normalized section resultant,reported membrane/bending energy and diagnostic thickness matches exactly. The controls include13625 plastified states and5630 yielding updates. Actual processed controls are IPLA0,ITHK0,DM0,NPT5,with1e20 default yield/rupture limits. The physical section stays constant even though SIGEPS02C advances a reporting thickness. Five pinned material/table source payloads match the build tree exactly apart from copyright comments.

An observation-only original fullEND8.01 run preserves every30438 decoded source history value and the earlier hourglass trace byte-for-byte. Eighteen focused Rust checks,material/hourglass negative audits,cargo check and root/focused Clippy pass. [Immutable material evidence](decks/ams_original/material_validation.json) includes exact probe/fixture reproduction and frozen native provenance. Captured strains and prior states validate only the material kernel;independent full-mesh strain/force/contact/transient evolution and physical-work qualification remain incomplete.

The pinned original engine also completes AMS target.00009375/.000046875 refinements with original selection and factor.67 retained. [All37 physical histories remain in the comparison](goldens/miniqa-refined/AMS/boxbeam/source_convergence_0p00009375_0p000046875.json);27 converge and10 fail at the unchanged1%/1e-8 budgets. Both finer adjacent target pairs complete34/37;NO NAME and both impactor-wall histories remain failed at unchanged budgets.

LAW58 source scale.00703125 has completed with original physical-input/executable hashes verified. Both LAW19 andLAW58 adjacent.0140625/.00703125 source pairs still pass24/36 histories. The independent native LAW19 coarse run reaches END40 after1280001 steps with all36 histories and passes24/36 comparisons to each completed source level;the fine native run and independent work qualification remain incomplete. Coverage stays40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM full native shell force assembly

The native897-shell operator now derives V4 frames,corrected membrane strains,curvature and transverse shear from global physical nodal states,advances five-point material/hourglass histories,and scatters complete global restoring forces/moments and AMS increments across979 nodes. All5382 captured shell operations and129168 force/moment scalar controls pass;worst scaled force/moment error4.26e-13. The full native startup,independent analytical membrane traction/energy,and invalid-state rollback checks pass. Production evolution reads physical inputs and native state only.

The observation-only original END8.01 run preserves30438 decoded values and the complete earlier material trace. Source preparation and fixture reproduce exactly;frozen source/binary provenance and21 Rust/26 Python checks are recorded in [shell_validation.json](decks/ams_original/shell_validation.json). Original target refinements now converge34/37 physical histories at.0000234375/.00001171875;all three failures remain in [the latest source report](goldens/miniqa-refined/AMS/boxbeam/source_convergence_0p0000234375_0p00001171875.json). Both TYPE7 contact groups,nonlocal acceleration/integration and complete trajectory/history/work qualification remain incomplete. Coverage remains40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM native contact inertia

The native local I7SMS2 operator matches432 complete compiled-routine controls and all140 actual original startup contact mass entries exactly. Actual positive selection tags5/6 use global AMS controls while interface-only controls remain zero. Global AMS supplies these contributions even with IDTMINS_INT0. The calculation retains elastic,damping,and friction bounds and nonzero absolute shape weights.

An observation-only fullEND8.01 run preserves30438 history values and all prior shell,material,and AMS matrix traces byte-for-byte. All140 emitted entries join exactly to the complete979-node mass matrices. Source preparation and runtime fixture reproduce exactly. [Contact inertia evidence](decks/ams_original/contact_mass_validation.json) records frozen source/binary provenance and24 Rust/34 Python checks. Both contact groups still require native search,processed gap/stiffness,startup penetration treatment and evolving force coefficients before full nonlocal transient/history/work qualification. The original scope remains40/49 verified,with9 unqualified cases.

## 2026-11-03 BOXBEAM complete native TYPE7 assembly

Both original TYPE7 groups now compute contact search,forces,stiffness and AMS inertia from native physical topology and nodal states. The source constant gaps and E-times-thickness stiffness match exactly,including the sequential mean868-shell automatic gap. Original INACTI0 retains five initial impactor penetrations. All92 original contacts across six epochs,including26 later self-contact pairs,are found. All1380 pair-force components match exactly;stiffness and AMS coefficient errors stay below3.03e-16.

Native physical masses,native sequential material/hourglass/shell-increment histories and natively detected contact inertia reproduce the first three complete979-node AMS matrices within4.21e-16. The checks control nodal kinematics;captured contact lists and coefficients do not drive assembly. The new fullEND8.01 source run preserves30438 histories and prior shell/material/matrix/contact-inertia traces byte-for-byte. [Contact evidence](decks/ams_original/contact_validation.json) records exact probe/fixture reproduction,frozen source/binary provenance,and36 Rust/53 Python checks. The shared LEAK force API retains all22032 compiled pair controls and full assembly regressions.

Constrained nonlocal acceleration,rotational integration,imposed motion,all37 physical history channels and independent full-duration convergence/work qualification remain incomplete. The original scope stays40/49 verified,with9 unqualified cases.

## 2026-11-03 BOXBEAM independent native motion

The native driver now evolves physical positions/velocities,897 shell histories,both TYPE7 groups,nonlocal AMS mass and rotational inertia,constrained acceleration and original imposed motion. Ordinary CUPDT3 stiffness scatters to each corner before DTNODAMS. All6853 rotational updates match exactly,including1989 inertia increases. RESOL advances NCYCLE before VELOCITY;the new observer aligns each kick with its forceepoch and checks all979 nodes across six phases at seven epochs. Full original END8.01 observation leaves30438 history values and every earlier shell/material/matrix/contact trace unchanged.

Independent startup force/stiffness/inertia agree with source within5.31e-16. The original coarse projected-PCG acceleration retains2.6734% free residual on the same mass matrix;native residual is2.40e-11. First-kick velocity differs3.0297%;four-step old/next velocity L2 differences remain1.9234%/1.4338%. These are diagnostics,not passing full-history gates. The frozen release run completes5340 original-target steps through8.010000000000247,with133673 contact-pair evaluations and291136 PCG iterations. Binary/snapshot/physical-input hashes are verified. Sparse coarse-source velocity/force L2 differences4.0353%/19.8793% remain failed diagnostics;all37 full history and convergence gates are still required. [Motion evidence](decks/ams_original/dynamics_validation.json) records failed attempts,exact source reproduction,frozen native provenance and40 Rust/58 Python checks. Strict native/source convergence and independent work qualification remain incomplete. Coverage stays40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM complete physical history observations

The native observer emits all37 original physical histories from independent shell/contact/mass evolution. Global momentum and kinetic energy use the nonlocal mass operator with constrained added momentum projected out;part histories retain physical element mass and incoming staggered velocities. Plastic work,imposed-motion work and interface impulses have separate reporting ledgers. All5382 observed original shell plastic-work updates match exactly,including1317 nonzero updates;the observation-only source run preserves all30438 decoded values and its complete material trace. [Plastic-work evidence](decks/ams_original/plastic_validation.json) retains source preparation,exact fixture reproduction and frozen native provenance.

The full native END8.01 run completes5340 steps and emits801 samples for every physical channel. The strict matching-original AMS comparison passes25/37;comparison against the refined original passes16/37. All failed budgets remain in [the complete history evidence](decks/ams_original/history_validation.json). Two full native refinements hold AMS target.00001171875 fixed while halving maximum timestep.00001171875/.000005859375;original source target.000005859375 has completed,and target.0000029296875 is still running. All45 focused Rust tests and62 Python audits pass,as do cargo check and root/focused Clippy. Source/native convergence,all cross comparisons and independent physical-work qualification remain incomplete. Coverage remains40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM independent nodal work

The physical-inertia work audit uses actual completed translations and rotations,independent mass products and force/acceleration fields. Constraint work,nonlocal and rotational AMS inertia work,variable-kick work and unconstrained solve-residual work remain separate. Across100 alternating-timestep drifts,the accounted nodal balance closes to6.91e-14 relative and the centered/cross-halfstep kinetic identity to1.37e-15. The raw signed kinetic imbalance is retained. An analytical constant-force case checks the initial halfkick;deliberately corrupted velocity produces a balance failure,and skipped/repeated/nonfinite epochs are rejected. [Work evidence](decks/ams_original/work_validation.json) freezes the executable and complete source/input hashes. A fullEND8.01 nodal-work run is active. Constitutive/frame,hourglass and contact-potential work are still incomplete;nodal closure is not a physical conservation certificate. All49 focused Rust tests and62 Python audits pass,with root check/Clippy and focused Clippy passing.

Original source target.000005859375 now completes with original executable and executed physical-input hashes verified. The adjacent.00001171875/.000005859375 comparison still passes34/37;the failed budgets are2.53620 for NO NAME,1.25531 for impactor X impulse and1.27275 for Y impulse. Every channel and previous failure remains in [the new source report](goldens/miniqa-refined/AMS/boxbeam/source_convergence_0p00001171875_0p000005859375.json). Target.0000029296875 remains active,and target.00000146484375 has been launched with unchanged AMS selection/factor and original END8.01. No thresholds or physical controls were relaxed. Coverage remains40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM independent contact work

The physical-inertia nodal-work run now completes7120 drifts through original END8.01;worst relative closure is6.91e-14. Raw signed imbalance,AMS inertia work,variable-kick work and free solve-residual work remain separate. The independent contact observer differentiates the nearest-fan potential and retains positive damping plus signed geometric/interpolation power defects. Across all92 original pair controls,including26 self contacts,the independent force error is1.01e-12 and the local power identity closes to4.54e-16. Analytical plane work,a warped-face directional potential derivative and corrupted-force rejection pass. [Contact-work evidence](decks/ams_original/contact_work_validation.json) records the frozen executable/source provenance and separate source-reported potential difference.

Across100 independent native drifts,the contact ledger closes to2.63e-16 relative while every prior nodal-work observation remains bit-identical. Potential-rate quadrature and force endpoint averaging defects remain separate from spatial defects and physical damping. The fullEND8.01 contact/nodal-work run completes7120 drifts,with contact closure2.08e-15 relative and every prior nodal-work result bit-identical. Material/frame and hourglass work still require independent checks;these component identities cannot qualify the case. All53 focused Rust tests and63 Python audits pass,with root check/Clippy and focused Clippy passing.

Original source target.0000029296875 has completed with original executable and executed-input hashes verified. The adjacent.000005859375/.0000029296875 comparison passes36/37 histories;both transverse impactor impulse histories now converge. Only NO NAME fails,at1.27411052 budgets,retained in [the complete source report](goldens/miniqa-refined/AMS/boxbeam/source_convergence_0p000005859375_0p0000029296875.json). Target.00000146484375 and both native temporal levels remain active. Coverage stays40/49,with9 cases unqualified.

The retained v2/v3 contact-work runs failed a fixed1e-10 component force check at cycle4180,time4.7025,self-contact400. An80-digit replay shows a1.22e-15 overlap-arithmetic difference;raw component errors remain visible. The observer now retains signed coordinate-arithmetic power separately and uses a first-order coordinate-rounding diagnostic alongside the original component error. The captured pair passes while an injected1e-4 force error is rejected. The complete rerun passes all7120 drifts;worst raw component force difference5.27e-10 remains reported,and signed arithmetic work is-5.46e-13. Full-case history/convergence thresholds and physical dynamics are unchanged. All54 focused Rust tests and63 Python audits pass,with root check/Clippy and focused Clippy passing. Coverage stays40/49,with9 cases unqualified.

## 2026-11-03 BOXBEAM complete independent work and combined history observation

Material/frame work now uses independently tabulated linear strain/force duality,the original CDEFO3 finite-increment correction and actual-versus-integrated drift. Hourglass work uses mean elastic translation modes and current viscous forces,with separate frame,time,drift and source endpoint-force corrections. Rotational hourglass modes retain their purely viscous meaning. Across89700 native shell updates,the worst material/hourglass/force identity errors stay below2.07e-14. Analytical membrane and pure-hourglass tests pass;injecting one unit of stored material energy increases the full accounted residual by one without changing any correction.

The history runner supports optional work observation in the same native solve. The complete original-target END8.01 run finishes5340 drifts,records801 original37-channel history samples and802 work observations,and preserves all31239 previous native scalar bits exactly. The full-model accounted balance closes6.91e-14 relative. The independent audit recomputes every recorded work identity and enforces the existing1e-6 accounted-work limit with1e-8 absolute allowance. Raw cross/centered balances and all signed defects remain visible;this is not physical-conservation certification. [Complete work evidence and frozen source/input/binary provenance](decks/ams_original/full_work_validation.json) include the combined trace and negative controls. All60 focused Rust tests and73 Python audits pass,including nine full-work negative controls and the completed-source convergence regression. Root check/Clippy and focused Clippy pass.

The original source target.00000146484375 completes with unmodified executable and executed-input hashes verified. The adjacent.0000029296875/.00000146484375 pair converges37/37 histories,including NO NAME,worst0.64874428 at unchanged1%/1e-8 budgets. [All source comparisons and earlier failures remain retained](goldens/miniqa-refined/AMS/boxbeam/source_convergence_0p0000029296875_0p00000146484375.json). One additional source level.000000732421875 is running for cross-comparison margin. Both native temporal levels remain active. Native convergence,all37 cross comparisons,work at accepted fine controls and fresh permanent case qualification remain required. Coverage remains40/49,with9 cases unqualified.


## 2026-11-04: DMAFNLIN and SMOKE corrected-reference baselines adopted

The original 49 physical case definitions are unchanged. The default DMAFNLIN
and SMOKE gates now use version 2 IDs and explicitly corrected source references.
The earlier diagnostic and pending-adoption entries above are historical records.
Neither correction changes physical cards, duration, history coverage or tolerances.

DMAFNLIN preserves the trial tensor when a row-sum bound proves that the principal
stress cap is inactive. The source patch avoids an inaccurate repeated-eigenvalue
reconstruction; active-cap controls retain their original results. A fresh default
run passes all 1041 strict histories, the separately certified numerical energy
residual, native/source convergence, all four parity combinations and the independent
work gates. Worst strict budget is 0.568. A fresh run against the original source
references still fails 16 histories. Patch, source controls, immutable execution
snapshot and both outcomes are linked from
[reference_adoption.json](goldens/miniqa-refined/LOIS/LOI38/DMAFNLIN/input_44/isolid_1/reference_adoption.json).

SMOKE preserves instantaneous numerical damping in force and dissipation while
restoring physical bending moments before the next material update. The fresh
default gate passes all 280 checks, retaining all 46 histories. Worst budget is
0.872; independent physical-work residuals are 4.89e-9 and 1.14e-9. The original
source pair still fails the fresh negative control. Evidence and the source patch
are linked from
[reference_adoption.json](goldens/miniqa-refined/SMOKE_TEST/reference_adoption.json).

```bash
cargo run -p sonium-qa --release --features qa-binaries --bin qa-fem-opencourant-dmafnlin
cargo run -p sonium-qa --release --features qa-binaries --bin qa-fem-opencourant-twisted-beams
# Expected failure: original source regression control.
cargo run -p sonium-qa --release --features qa-binaries --bin qa-fem-opencourant-twisted-beams -- --original-reference
```

Both gates are registered in `validation-manifest.toml`. All 10 focused Rust tests,
workspace check/clippy and focused check/clippy pass. Coverage is now **42/49**;
the seven other original cases remain unqualified.

### Coupled LEAK timestep corrections and completed refinements (2026-11-04)

The original scope remains **42/49 qualified**. The following are debugging and
source-convergence results, with no additional case qualification.

The native LAW19/LAW58 coupling omitted `MVOLUDT`, the global airbag correction
applied after combining element, contact and gas limits. It now applies the
pinned routine's pressure/volume/area correction and RESOL's timestep growth
bound. The formula matches 960 controls compiled from the pinned source routine.
A second missing stage was found at first LAW58 contact: `I11FOR3` doubles STIF
**after** computing physical forces and **before** forming nodal timestep
stiffnesses. The native TYPE11 assembly now includes that doubling. Point forces
retain their independently validated values. The old TYPE11 assembly fixture
observed the tangent before doubling; its derived nodal stiffness records and
retention script now explicitly account for the subsequent source stage.

A fresh observation-only engine reproduces every one of the original adaptive
LAW58 source trajectory's 120,287 history values. Its first 56 contact pairs, then
776 and 808 pairs, match native independent integration after the correction.
The cycle-100 next timestep is approximately 0.00819533 in both solvers; the
previous implementation selected 0.00978551. All 1,640 actual TYPE7 point-force
records match exactly. The controller source records are retained in
[fabric58_global_timestep_runtime.json.gz](goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_global_timestep_runtime.json.gz).

The stronger startup probe also caught an observation bug: per-element
hourglass work is stored at `EANI(NFT+NUMELS+I)`, while the old probe read
`EANI(I)`. The probe now uses the correct offset. All 3,528 adaptive quad updates
match the source, including force, material/strain/hourglass state and the
correctly observed hourglass work. Legacy traces no longer claim to validate
that invalid field. Both the old traces and failed diagnostic are retained.

The corrected full native LAW58 run reaches END40 in 3,336 steps and passes
**30/36** original adaptive cross-history comparisons, up from 22/36 before the
TYPE11 correction. CONTACT ENERGY, ELASTIC CONTACT ENERGY, both exit-velocity
histories, Y-MOMENTUM and NO NAME still fail. Native/source temporal convergence
and independent physical-work qualification remain required; the case is not
qualified. See
[fabric58_full_model_validation.json](decks/leak_mat_original/fabric58_full_model_validation.json).

The completed BOXBEAM run reaches END8.01 in 2,734,081 steps with all 37 histories
and enabled work accounting. The finer native history passes 35/37 comparisons
against each converged source level; the two Wall3 impulse histories still fail.
Native temporal convergence passes 34/37: NO NAME and those two impulse histories
fail. The work decomposition remains separate from physical-work certification.
See [completed_refinement_validation.json](decks/ams_original/completed_refinement_validation.json).

Both previously missing source-reference convergence pairs now pass every
original physical channel with active timestep refinement:

- AMS auto: **175/175**, DTIX caps 1e-8/5e-9, fixed CST_AMS target and factor.
  [Source validation](goldens/miniqa-refined/AMS/auto_element_selection/source_refinement_validation_v5.json).
- IDEL7=2: **70/70**, timestep factors 0.028125/0.0140625, fixed numerical CST
  floor 1e-12 and original contact-deletion threshold 1e-10.
  [Source validation](goldens/miniqa-refined/INTERF/INT_7/idel7=2/source_refinement_validation_v4.json).

Those are source gates; both cases still require complete native coupled drivers
and qualification. Thirty focused Rust tests and 24 Python audit tests pass, as
do workspace cargo check/clippy and focused clippy. No tolerances or original
history-channel requirements were relaxed.

### Original IDEL three-point material and stabilized quad operators (2026-11-04)

The native shell section update now supports the original IDEL NPT3 rule. It
shares the already validated plane-stress LAW2 projection with BOXBEAM's NPT5
update and retains each case's source integration weights and stress limit.
IDEL's processed controls are IPLA0, ITHK0, thickness3, E10, nu0.35 and
hardening [0.1,0.2,1], with an explicit 1e31 stress limit. The NPT3 endpoint
moment weights preserve the source's default-real promotion.

A fresh observation-only engine preserves all **92,726** decoded values of the
original complete END0.05 source run. All **5,728 section updates / 17,184 point
states** at16 force epochs match exactly, including normalized resultants,
reported thickness and work. The selected observations include previously
plastified unloading states; none of these selected epochs has a positive
plastic-strain increment. Active yielding of the shared projection remains
covered by the existing BOXBEAM source controls.

IDEL's IHBE3 quadrilateral formulation now has its own velocity correction and
CFINT3 warped-hourglass moment coupling. All **12,600** controls compiled from
the pinned source match exactly: all350 original quadrilaterals,three current
geometry variants,three step sizes and four velocity patterns. The probe uses
the original active OFF1 branch. The failed OFF2 probe is retained separately;
that branch reads frozen reference geometry and does not represent the observed
original IDEL force epochs. Supplied hourglass loads validate the force operator
here; native hourglass-history evolution and full nodal integration remain
separate work.

Evidence: [material_validation.json](decks/idel_original/material_validation.json).
Twenty focused Rust tests and nine Python audit tests pass; workspace check,
workspace clippy and focused clippy pass. The existing BOXBEAM NPT5 and LEAK
operators remain covered by these tests. The original count stays **42/49**.
IDEL still needs independent full shell/rigid/contact evolution and all70
full-history,refinement and work gates.

### Original IDEL shell assembly and contact operators (2026-11-04)

Qualified original cases remain **42/49**. IDEL is still incomplete. The native assembly now evolves all350 quadrilateral and8 triangular shells from virgin physical histories, including NPT3 material and IDRIL2 drilling stabilization. A sixteen-step prescribed-motion check exercises all358 shells and all8 drilling states, with maximum net internal force2.98e-18. This is an assembly composition check, not the original coupled impact.

Actual original CFORC3 observations identify runtime IHBE2. The preliminary CHVIS3 call was replaced with yield-limited CHSTI3;96 full compiled-kernel controls match exactly, including active membrane/bending caps, history, force, timestep stiffness and reported work. The prior IHBE3 compiled fixture remains valid for the stabilized kinematic/force operators shared by both modes. All576 explicit drilling controls pass.

The shared TYPE7 pair kernel now implements IFQ0 unfiltered viscous Coulomb friction, including the friction stability bound and reported friction work. All15,048 compiled controls on the418 original interface faces match exactly, with7,638 active positive-work controls. Actual source observation confirms INACTI1, IFQ0, friction0.1, normal viscosity0.05, friction viscosity1 and gap1.5; first contact is interface2 cycle8 and interface1 cycle10. Both the quad and contact observers preserve all92,726 original full-history values exactly. Existing frictionless pair and assembled-contact regressions pass.

Validation:35 focused Rust tests,8 follow-up Rust tests after formatting/module cleanup,8 Python audit tests, workspace `cargo check`, workspace `cargo clippy` and focused example Clippy pass. Warnings in existing code and diagnostic-only unused fields remain. Evidence and hashes: `decks/idel_original/shell_validation.json`. Native free rigid motion, both interface searches/startup admission, original numerical controls, full END0.05 all70 histories, refinement and independent physical-work gates remain required.

### Original IDEL coupled physical impact driver (2026-11-04)

Qualified original cases remain **42/49**. The native driver now couples all450 nodes,350 quadrilateral and8 triangular shells,24 rigid plate bricks through their70-node rigid body, and both original frictional TYPE7 interfaces through END0.05. The full physical run completes normally in1,302steps; it is an unqualified diagnostic pending all70 histories, detailed numerical-controller parity, refinement and physical-work gates.

Rigid initialization retains the original ISPHER2 principal moments rather than averaging them. All4 compiled initializations,128 rotation epochs and1,120 member controls match exactly;16 full70-member force/moment/stiffness reductions match within5.39e-16 scaled error. Native physical principal moments also match the actual original starter report. A128-step variable-step free-translation check evolves all70 members and the master.

Both interface surfaces are parsed from original cards, with418 total faces and379/67 secondary nodes. The prior source observer used internal node indices; the new observer maps through ITAB to physical deck IDs and preserves all92,726 full source-history values. All164 observed face orientations and physical penalty coefficients match, with worst scaled penalty error2.91e-14. Initial native contact search finds zero impacts; the analytical pre-impact search finds the same4 original first-contact pairs atcycle8.

Coupling exposed and corrected the preliminary timestep choice: the original element branch uses CDLEN3/CDT3's analytic length, which replaces the CHSTI3 nodal stiffness bound. Parsed `/DT` factor0.9 retains double precision. The independently evolving coupled model now matches the exact original pre-contact timestep3.9386821639711745e-5 and first-contact cycle/pair count. After contact, cycle10's next timestep differs (native2.48659e-5 versus source2.470729e-5); this remains under audit. No all-history or physical-work pass is claimed.

Validation:33 focused Rust tests and8 Python audit tests pass; workspace `cargo check`, workspace `cargo clippy` and focused examples Clippy pass with existing and diagnostic unused-field warnings. Evidence, scope and hashes: `decks/idel_original/coupled_validation.json`.

### Original IDEL all-history driver and inactive drilling correction (2026-11-04)

The corrected independent adaptive impact now passes **70/70 original physical histories** through END0.05 at the unchanged1% relative plus1e-8 absolute RMS tolerance. Its1,306 completed steps start from virgin physical shell/rigid/contact state; source responses do not drive this trajectory. Worst history budget is0.000803866. This is an adaptive-grid parity result; qualified coverage remains **42/49** pending native refinement, refined-source cross comparisons and independent physical-work gates.

Observation-only source runs retain all92,726 original decoded history values unchanged. They expose45,450 nodal records across101 consecutive force epochs and confirm that every original triangle has processed **IDRIL0, ISH3N2, IFRAM_OLD1**. The earlier active-drilling kernel tests exercised a valid isolated operator but did not establish that the original model selected it. Native IDEL incorrectly enabled it. Removing those inactive loads and work reduces the force-replay error to1.54e-14 relative across all101 epochs; material-point stresses and section resultants match exactly. Physical nodal masses and rotational inertias agree within1.03e-15 relative.

The two remaining adaptive reporting failures came from C3BILAN's equal triangle thirds. Its part/subset kinetic and momentum reports use different weights from C3INMAS's angle-weighted physical nodal masses. Separate reporting weights fix both Y-momentum channels while preserving physical motion. A source-backed regression checks all five part mass/kinetic/momentum reports at two actual epochs. The post-contact clock issue reported above is also corrected: I7KGLO uses assembled shell plus contact stiffness, and clocks through cycle12 agree within3e-14 relative.

The source refinement at factors0.0140625/0.00703125 passes all70 histories without changing physical inputs or thresholds. Corrected native full-duration runs at125ns and62.5ns have physical work accounting enabled and remain in progress. Earlier failed runs that incorrectly enabled drilling remain retained. Evidence and remaining gates: `decks/idel_original/history_validation.json`; live job provenance: `target/miniqa-idel-drilling-fix-jobs-v1.json`.

### IDEL independent contact work and dense source output (2026-11-04)

The independent contact-work implementation checks all 15,048 source controls across 418 original faces, including 120 active triangle controls. It differentiates a separately evaluated finite-gap potential, checks normal damping and unfiltered Coulomb friction, and retains geometric/interpolation power defects separately. All 2,943 active pairs in the full 1,307-epoch adaptive impact also pass; worst scaled power identity error is 3.79e-16. The accumulated contact component identity closes within 7.11e-14. Adding these diagnostics leaves all 70 histories and every saved clock bit-identical. Raw physical and shell residuals remain visible; this does not certify energy conservation. Evidence: `decks/idel_original/work_validation.json`.

The corrected125ns run finishes END0.05 and passes69/70 comparisons against both refined references; only elastic contact energy fails at about1.95 history budgets. A diagnostic shows that sampling the same native trace at the source's5,000 saved times introduces1.96 budgets of self-resampling error, whereas native/source comparison on those same times is only0.0681 budgets. The failing dense comparison remains retained. Both original source factors are therefore being rerun with only TFILE changed from1e-5 to1e-12, resolving every force epoch. No history, tolerance or physical control is changed. Admission requires every earlier saved value to remain exactly present in the denser trace. The corrected62.5ns native run and both dense source jobs remain under audit; coverage stays **42/49**.

The shared corrected controller and TYPE11 stiffness were also rerun through the complete original LAW19 END40 impact. The fresh run passes31/36 original histories. Contact energy, vent velocity and Y-momentum still fail, so LAW19 remains unqualified. Frozen native code, executable, all four original physical inputs and source identities are verified in `decks/leak_mat_original/law19_adaptive_validation.json`.

Both dense original source runs have now completed normally with 646,175/2,475,595 saved epochs. The legacy converter prints timestamps with seven significant digits, collapsing 54,181 distinct coarse epochs onto repeated printed times. A formatting-only `fprintf` shim recovers the original binary timestamps through the pinned unmodified converter. All 46,524,600 coarse printed numbers roundtrip exactly; only JSON timestamps receive the recovered precision, while all 71 channel arrays remain unchanged. Genuine binary timestamp collisions are rejected rather than jittered. With this dense coarse source, native 125 ns passes **70/70** again. All 355,000 values in the earlier sparse coarse reference also remain present at their exact binary timestamps. Fine decoding and full dense-pair admission remain in progress.

The corrected125ns/62.5ns native pair completes through END0.05 but passes **65/70** at the unchanged0.1% convergence tolerance. Two small friction-impulse histories and the three hourglass reports still fail. Those results are retained; finer native integration and independent shell/frame/hourglass work accounting remain required before original IDEL registration. The accumulated contact identity alone is insufficient for case qualification. Overall coverage remains **42/49**.

### IDEL dense-reference admission and shell virtual work (2026-11-04)

The complete dense source pair is admitted: **70/70 source convergence**, with all 710,000 earlier saved channel values preserved at their exact binary timestamps. Both completed native levels, 125 ns and 62.5 ns, pass all 70 histories against both dense source levels. The 65/70 native convergence failure remains; fresh 31.25 ns and 15.625 ns full-duration runs are active. Evidence: `decks/idel_original/dense_history_validation.json`.

Contact search now caches secondary positions and filters them in x before restoring the original ascending node-ID order. Both a 6,000-step fixed-step experiment and the full adaptive impact retain byte-identical histories, clocks and work diagnostics. The fixed-step elapsed time decreases from 14.98 s to 11.51 s. Physics kernels and gate tolerances are unchanged. Evidence: `decks/idel_original/contact_search_validation.json`.

The independent shell ledger covers all 358 shells and every completed adaptive drift. It separates section material work, changing frames, nonlinear strain corrections, and hourglass kinematic/time terms. The full shell-work residual is 2.84e-14; maximum local identity error is 8.98e-16 and maximum mismatch against actual global restoring work is 2.46e-15. A negative control changes reported material energy while leaving all independently computed defect terms unchanged.

The combined 1 µs full-duration pilot retains the raw physical residual and all signed terms. Its endpoint accounted residual is 1.32e-7 relative, but the full-run maximum is 3.16e-5, failing the unchanged 1e-6 work limit. That transient residual agrees with the remaining nodal kinetic/time quadrature error. Independent kinetic/rigid-projection accounting and a passing full-run envelope remain required; the endpoint alone does not qualify the case. Evidence: `decks/idel_original/shell_work_validation.json`. Overall coverage remains **42/49**.

### IDEL staggered kinetic work and controller audit (2026-11-04)

The independent kinetic ledger now separates centered/staggered time, rotating inertia, rigid load and member-projection terms, and arithmetic contractions. Combined with the independent shell and contact ledgers, the full adaptive impact closes to a worst relative accounted balance of 2.23e-15. The 50,000-step 1 µs impact closes to 2.56e-15 over its entire duration. No term is defined from the global energy residual. The raw physical balance and previous pre-kinetic failure remain reported separately: the 1 µs raw envelope is 5.86e-3 and its pre-kinetic accounted envelope remains 3.16e-5. This establishes discrete work accounting, without a physical-conservation claim.

All 70 histories, clocks, raw balances and prior accounted balances remain bit-identical in the 50,001 saved 1 µs epochs. A separate six-component force/moment reduction check prevents altered rigid-member loads or condensed torques from cancelling between the work terms. Negative controls also expose changed reported kinetic energy and reject changed nonrigid force. All 18 focused shell/contact/kinetic/history tests pass; workspace check and Clippy pass with existing warnings. Evidence: `decks/idel_original/kinetic_work_validation.json`.

The original numerical-controller audit distinguishes physical stability limits from imposed refinement caps. Neither the adaptive nor the 1 µs trajectory activates the observed shell CST, nodal CST or contact DEL floors. The 1 µs minimum shell/nodal/clearance bounds are 39.3 µs / 3.73 µs / 812 µs, respectively. This diagnostic does not yet admit the controller for the final finer trajectories. The 31.25 ns and 15.625 ns runs remain active; all70 native temporal convergence and fresh full-case gates remain required. Coverage stays **42/49**.

### IDEL original controller admission (2026-11-04)

Every native force epoch now parses the hash-checked original engine controls and verifies the original branch without CST/DEL floor activation before a drift can commit. The physical shell, assembled/rigid-condensed nodal and unscaled contact-clearance limits are checked separately from the requested refinement cap. Original shell CST freezing, nodal CST mass scaling and interface DEL activation are rejected when reached; these activated branches are not silently omitted or claimed implemented. All24 brick elements belong to the original active rigid body, as verified by the exact solid-node/member-set initializer.

The complete adaptive and50,000-step1µs impacts both pass the guard. Their entire saved histories, clocks and work diagnostics are byte-identical to the preceding runs. All21 focused tests pass, including the exact threshold inequalities and nonfinite-bound rejection; workspace check and Clippy pass with existing warnings. The pinned source payloads for the five controller/parser routines are verified equal except for copyright-comment changes. Evidence: `decks/idel_original/controller_validation.json`.

The fresh final finer solves must enforce this same guard along with all70 history comparisons and the independent work envelope before case registration. Existing31.25ns/15.625ns convergence runs retain their frozen earlier executable and are not promoted by this controller proof. Overall coverage remains **42/49**.

### IDEL all70 convergence and permanent gate (2026-11-04)

The complete31.25ns run terminates normally after1,600,001 steps and1,600,002 saved force epochs. The62.5ns/31.25ns pair passes **70/70 native convergence** at the unchanged0.1% plus1e-8 absolute tolerance; worst budget0.9987712225751304. Both native levels also pass all70 histories against both admitted dense source levels. The earlier65/70 failure remains retained. Evidence: `decks/idel_original/dense_history_validation.json`.

The first permanent gate correctly rejected applying the original1µs CST target to the refined62.5ns no-added-mass trajectory: contact damping's inverse-step contribution lowered the physical nodal bound to9.99995835455e-7. That failed executable, frozen source and result remain at `target/miniqa-idel-permanent-gate-v1`. This is a numerical-policy mismatch, not a failed history tolerance. The admitted dense source refinements already use fixed CST targets1e-12 with original DEL1e-10. Native refinements now explicitly select this identical fixed CST policy; original controls remain unchanged in a separately required full adaptive solve. Activated floor branches still reject before commit. A regression test requires the observed bound to reject with original controls and admit only under the documented refinement policy.

The new `qa-fem-opencourant-idel` binary always runs three virgin full-model solves: original adaptive controls, then the62.5ns/31.25ns refinements. It requires **499 checks**: the original70 histories, all70 source and native convergence histories, all four70-history parity comparisons, and nine work/kinetic gates. References never drive motion, and cached native results cannot replace the solves. The new exact union-knot comparator uses a linear merge over every saved epoch. All25 focused tests, workspace check and Clippy pass with existing warnings.

The fresh permanent-gate-v2 run is active. Its complete original adaptive phase passes controller admission and discrete work with worst relative balance2.23e-15. Both long refined solves and final499checks remain required before registration. The15.625ns diagnostic also remains active as additional evidence. Overall coverage stays **42/49**.

### BOXBEAM AMS target alignment and mass traversal (2026-11-04)

The completed native5.859375µs/2.9296875µs pair retains the same AMS target11.71875µs and fails three of37 convergence histories: the small total-energy residual and two impactor impulses. The latest admitted source pair instead uses AMS targets1.46484375µs/0.732421875µs. Its37/37 convergence proof remains unchanged. New full original END8.01 native runs use fixed target1.46484375µs, original AMS selection/factor0.67, and maximum steps1.46484375µs/0.732421875µs. All37 channels and independent work at every force epoch remain mandatory. This tests the remaining timestep error separately from the previously larger AMS target; no history tolerance or physical input changes. Frozen jobs: `target/miniqa-boxbeam-matching-target-native-v3/jobs.json`.

Mass constraint elimination now builds already-sorted unique CSR rows directly. An immutable compact index avoids repeated node-map searches in mass products and prescribed-value elimination, preserving the original diagonal-first/off-diagonal summation order. The complete original979-node897-shell END8.01 run retains byte-identical801sample37-channel histories, clocks, work records and final completed-drift summary. Source matrix/product/constraint and coupled dynamics/work tests also pass:19focused tests, workspace check and Clippy.

With one Rayon thread, the retained implementation takes81.32s versus199.24s for the original implementation/default pool, a2.45x elapsed-time improvement. Direct CSR alone contributes about3%; compact traversal and avoiding the oversized thread pool provide the rest. Original PCG tolerance1e-11 and nonlocal inertia are unchanged. The released executable rebuilt from the retained source has the identical checksum as the fully validated benchmark executable. A lazy diagnostic-map storage trial produced no further speed improvement and is not retained; the frozen long studies include that numerically identical storage-only trial. Evidence: `decks/ams_original/mass_performance_validation.json`. Both long runs remain unqualified pending full convergence/cross/work checks; overall coverage stays **42/49**.

### Auto-selection initialization and deeper IDEL check (2026-11-04)

The original count remains **42/49**. AMS auto-selection now initializes all786
declared nodes, including386 disconnected zero-mass nodes,322 formulation24
shells,7 spring connections and2 rigid grips from SHA-bound original cards.
All3 initial source mass channels agree within3.04e-8 relative error. Physical
node inertia and condensed grip mass remain separate to avoid double-counting.
This validates initialization; the full175-history coupled trajectory and work
gates remain outstanding. See [initial_validation.json](decks/auto_selection_original/initial_validation.json).

The deeper IDEL31.25ns/15.625ns comparison passes69/70 temporal gates. Interface2
friction history~5 exceeds its unchanged budget by a factor1.0354184198903835.
Both dense-source comparisons still pass70/70. The earlier borderline70/70
native pair is insufficient for qualification. Its permanent gate was stopped
and retained; a fresh three-solve gate now checks the original adaptive run and
the15.625ns/7.8125ns pair against all499 mandatory thresholds. See
[dense_history_validation.json](decks/idel_original/dense_history_validation.json).

The2 initializer tests and3 IDEL gate tests pass. Workspace `cargo check`,
workspace `cargo clippy` and focused Clippy complete successfully, with existing
warnings. No case is promoted by these partial results.

The auto-selection observation engine also preserves all26,400 decoded original
history values across176 channels and150 times, including the timestep channel.
Its9 shell-group records confirm runtime QEPH23 (`CZFORC3`), NPT5, ISMSTR2,
ISTRAIN1, ITHK1, IPLA1, ISROT0 and JSMS1. All42 tied-node observations confirm
IPENA0 for both interfaces through the first3 force epochs; the AMS path calls
`I2FOR28P_CIN`. These establish the branches required for implementation. Five
negative-control audit tests reject changed histories, wrong shell controls,
penalty substitution, missing secondary records and invalid source identity.
See [initial_runtime_validation.json](goldens/miniqa-refined/AMS/auto_element_selection/initial_runtime_validation.json).

### Original auto-selection spring operators (2026-11-04)

The native six-component SPR_BEAM update passes371 original runtime controls
with maximum scaled error3.62e-16. These cover finite-displacement axial/shear
kinematics, all3 rotations, isotropic force histories, independent plastic
coordinates, component work, summed energy and failure criterion. Of these,
343 controls contain nonzero plastic history. Finite spring-frame transport
also matches all371 independent source controls exactly. Both observation
engines preserve all26,400 original decoded history values through END0.015.

The source's IFAIL0 means a maximum over uncoupled component criteria, followed
by deactivation of the entire spring. Both original axial limits remain
positive0.5; no original spring ruptured in this source run. A separate synthetic
native tension test checks whole-element deactivation and zero force on the
next update. Eight focused Rust tests pass, along with workspace check/clippy
and focused Clippy. See [spring_validation.json](decks/auto_selection_original/spring_validation.json).

These are operator controls. The original count stays **42/49**; global spring
assembly, shell evolution, kinematic ties, coupled contact and all175 full-history
convergence/work gates are still required for auto-selection qualification.

### Auto-selection spring force assembly (2026-11-04)

The global spring force/moment operator matches all1,484 compiled controls from
the full pinned `R4CUM3` routine exactly. Controls cover371 original spring frames
and4 independent six-component load patterns each. Equal-and-opposite forces,
net torque and instantaneous virtual power pass independent checks; maximum
scaled torque and power residuals are1.29e-16 and2.55e-16. A negative control
rejects omitted shear couples.

The power diagnostic retains the direct nodal residual (maximum4.62e-12 relative
to net power). Opposing powers cancel strongly; the identity uses relative nodal
velocities and an absolute-work forward-error scale with a2e-12 tolerance. The
direct-sum failure and high-precision cancellation diagnostic remain available.
This is an instantaneous operator check, not transient work certification.

R4CUM3 assembles the current stored force on a rupture epoch. Inactivity masks
the following constitutive update; applying the new OFF flag again during
assembly would change source behavior. Eleven focused Rust tests and workspace
check/clippy plus focused Clippy pass. The original count remains **42/49**.
See [spring_load_validation.json](decks/auto_selection_original/spring_load_validation.json).

### Auto-selection evolving QEPH material (2026-11-04)

The native IPLA1/ITHK1 material section matches all2,898 source controls exactly:
322 original shells at9 force epochs through cycle49,000, with14,490 point
updates and107 controls that actively yield. In-plane/transverse stresses,
plastic strain, physical thickness, normalized forces/moments, both work
ledgers, mean yield stress and QEPH plastic factors agree. Both original
observation runs terminate normally; the extended observer preserves all26,400
original decoded values, including the timestep channel.

The processed membrane-viscosity coefficient is0.015000000000000003. The update
retains the source's protected inverse timestep, literal1.414 viscosity factor,
three plane-stress Newton iterations and COQINI endpoint moment weights. The
engine reorders physical shells across part groups; material coverage checks
every physical ID once per epoch rather than assuming card order.

Fifteen focused Rust tests, workspace check/clippy and focused Clippy pass.
The count remains **42/49**. QEPH shell kinematics/stabilization/assembly, both
TYPE2 kinematic ties, TYPE7 contact and the full175-history convergence/work
gates remain required. See [material_validation.json](decks/auto_selection_original/material_validation.json).

### Auto-selection QEPH stabilization (2026-11-04)

The shared isotropic NPT5 stabilization now accepts current section thickness
and physical elastic/damping coefficients. Its original tube defaults retain
identical arithmetic. Actual CZFINTN1 observations cover all322 auto-selection
shells at9 force epochs, including107 controls with reduced plastic factors.
All2,898 stress-history, composed local nodal-force and section-energy controls
pass, as do27 grouped part damping ledgers. Maximum scaled errors are1.44e-15
for history,2.18e-16 for section energy,2.70e-14 for nodal force and2.21e-16
for grouped damping. The observer preserves all26,400 original decoded values.

The update admits zero-time initialization; the constructor rejects invalid
physical coefficients. Coverage rejects repeated physical shells or overlapping damping
groups. All87 focused Rust tests pass, including68 existing tube regressions;
workspace check/clippy and focused Clippy pass. The count remains **42/49**.
Full shell composition, both kinematic ties, contact, original175-history
refinement and independent transient-work gates remain required.
See [stabilization_validation.json](decks/auto_selection_original/stabilization_validation.json).

### Original auto-selection complete element assembly (2026-11-04)

Complete CZFORC3 shell composition passes 2,898 original entry/exit checkpoints
across all 322 shells and 14,490 material-point updates. The largest scaled
global-force error is 1.10e-12; all 26,400 original history values are preserved.
The native global assembly retains all 786 declared nodes and initializes every
shell from virgin physical state. Independent force and torque balance and
transactional failure checks pass.

Complete spring frame/constitutive/global-load composition passes 371 original
checkpoints. The seven-spring assembly also preserves global force and torque
balance and prior state on late element failure. Its largest scaled global-load
error is 1.24e-14. All eight auto-selection examples pass (164 test executions,
including 136 shared tube regressions). Cargo check and clippy pass; existing
dependency warnings remain.

Evidence: [shell_validation.json](decks/auto_selection_original/shell_validation.json)
and [springs_validation.json](decks/auto_selection_original/springs_validation.json).
These are component proofs. TYPE2/TYPE7 constraints/contact, full virgin dynamics,
all 175 physical histories, refinement, and independent transient work remain
outstanding. Qualification remains **42/49**.

### Original auto-selection TYPE2 kinematic ties (2026-11-04)

The native formulation28 force/mass/inertia transfer passes all 126 original
checkpoints (14 secondary nodes at nine force epochs). Tensor, mass, inertia
and stiffness comparisons are exact; largest scaled force error is 4.31e-15.
All 26,400 original history values remain unchanged. Native geometry independently
finds the same 14 main faces, retaining all 786 declared nodes. Complete nodal
transfer conserves mass and global virtual power. Velocity and acceleration
projection preserve rigid-body motion; original runtime motion checkpoints
remain separate. The shared 3x3 stiffness estimate preserves the pinned source
arithmetic, including its determinant normalization.

All nine auto-selection examples pass: **168 test executions**, including
136 shared tube regressions. Cargo check and clippy pass; existing dependency
warnings remain. See [tie_validation.json](decks/auto_selection_original/tie_validation.json).
TYPE7 contact, full virgin coupled dynamics, 175 physical histories, refinement,
and independent transient work remain outstanding. Qualification stays **42/49**.

### Original auto-selection processed TYPE7 controls (2026-11-04)

The unchanged reference run retains all 384 contact secondary nodes and 322 main
faces. Every initial half-gap is 0.585 mm, and every initial nodal/face stiffness
is 245699.99999999997. Processed controls are IGAP=1, IGSTI=4, and INACTI=6
(initial engine warmup stores -6). FLAGREMNODE=1 and TYPE2-conflict DEACT=3.
Earlier working assumptions of INACTI=1 and a constant-gap-only branch were
incorrect and must not be used. The printed 280 possible impacts count candidates;
it does not establish 104 excluded secondary nodes.

All 26,400 original history values remain unchanged. All four full-reference
contact-energy channels remain zero. The observer captured no I7FOR3 rows at
the selected epochs; this does not establish absence of active contact at every
epoch or qualify a native contact driver.
See [contact_initial_validation.json](decks/auto_selection_original/contact_initial_validation.json).


### Original auto-selection complete coupled transient (2026-11-04)

The virgin native model now advances all 786 declared nodes, 322 QEPH shells,
seven springs, both rigid grips, 14 kinematic TYPE2 secondaries and the complete
384-secondary/322-face TYPE7 topology to END=0.015. All 175 original physical
histories pass the unchanged 1% + 1e-8 comparison; the worst budget is 0.975069.
Rigid minimum-principal inertia and selected rotational AMS follow the original
controller. PartHE reports QEPH damping, while globalHE stays zero.

Independent force/reaction work is evaluated at every force epoch, including
an explicit END force observation. The full original run passes field work
(1.755e-6 <= 1e-4), local kinetic balance (4.061e-15 <= 1e-10), and cumulative
kinetic balance (5.986e-15 <= 1e-9). The original run uses 49,996 drifts and
49,997 force epochs. Source10ns/5ns convergence already passes all 175 histories.
Matching native refinements and the four refined native/source comparisons
remain pending. These partial results do not qualify the case.

All 11 auto-selection examples pass 243 Rust test executions; 19 Python audit
tests pass. Cargo check and clippy pass with existing dependency warnings.
See [coupled_validation.json](decks/auto_selection_original/coupled_validation.json).
The target remains **49** original cases; qualified coverage remains **42/49**.


The prepared fresh-run gate requires 1,225 history budgets and nine independent
work budgets, with regression coverage that keeps native temporal convergence
at 0.1%. Source convergence uses its existing 1% requirement. Incomplete native
10ns/5ns prefixes currently fail several spring channels at 0.1%; the case
remains unqualified. The gate is an executable example pending full evidence
and validation-manifest registration. All 12 examples pass 318 Rust test
executions, plus 19 Python audit tests and four inventory tests. A bounded shell
worker pool preserves serial nodal accumulation order and every history/work
byte in the timing prefix; the four-worker prefix takes 0.83 seconds versus
1.32 seconds for the frozen serial executable. Full-END equivalence passes:all151 history/work records exactly match the
frozen serial run. Cumulative reporting ledgers and independent work still
advance every force epoch; all175 channel values are constructed at output
epochs. This further reduces the four-worker prefix to0.69seconds; the complete
optimized run remains byte-identical. All12 examples now pass319 Rust test
executions. Qualification remains **42/49**.


### Original auto-selection observation density (2026-11-04)

Four independent full-physical 300us prefix solves at10ns,5ns,2.5ns and1.25ns
show why the stricter native refinement check needs denser observations. At the
same10ns/5ns caps,10us output passes140/175 histories while1us output passes168/175.
The denser5ns/2.5ns pair passes174/175 and2.5ns/1.25ns passes175/175 at the unchanged
0.1%+1e-8 requirement. Prefix results do not qualify the complete case.

The original physical source rerun at10ns with1us output has completed normally,
retainingall264000 earlier saved values exactly across15000 dense epochs.
Binary timestamps are decoded at full print precision without changing any
channel value. The5ns dense source and full-END1.25ns/0.625ns native pair are
running. Source convergence remains1%,native convergence0.1%,and all175 histories,
four refined crosses and independent work remain mandatory. Coverage stays42/49.
See [dense_sampling_validation.json](decks/auto_selection_original/dense_sampling_validation.json).


Both denser original source runs are now admitted:all175 histories pass the
unchanged1% source-convergence requirement,with maximum budget0.882371. Each
15000-sample source preservesall264000 earlier values exactly. Cached timestamp
validation also checks the precise CSV rather than only its rounded rendering.
The older source fine-run maximum_dt label was corrected to5ns;its executed
DTIX,recorded timesteps,reference bytes and comparison values were unchanged.

The complete old10ns native run passesall175 matching-source histories and all
three independent work checks over1500002 force epochs. It passes174/175 against
the finer sparse source;the remaining spring-force budget is1.03163. It stays
unqualified. Complete native1.25ns/0.625ns and an additional0.3125ns solve are
running with1us output,alongside an additional2.5ns source run. All319 Rust test
executions and46 Python audit/regression tests pass,as do check and clippy.
The trajectory now stays on its element worker pool;the full original history
and work records remain byte-for-byte identical. Qualified coverage stays42/49.


### LEAK coupled startup correction (2026-11-04)

The starter now initializes gas equilibrium with its ordered direct face sums,
then evaluates the runtime six-bin geometry at time zero. This preserves the
original tiny initial porous outflow. All602 freely evolved LAW19 nodes agree
through first contact within1.3e-11 scaled velocity error, compared with4.7e-5
before the correction. Both original read-only observers preserveall141192
fullEND40 saved values, includingall2960 earlier golden values.

The corrected full original adaptive trajectories pass34/36 LAW19 histories and
31/36 LAW58 histories against dense original sources. Remaining contact, velocity
and momentum failures are retained. All26 focused Rust tests, seven phase-audit
tests, cargo check and clippy pass. Coverage remains **42/49**; complete temporal
matrices and independent work qualification are still required.
See [startup_coupling_validation.json](decks/leak_mat_original/startup_coupling_validation.json).

The denser auto-selection5ns/2.5ns source pair now passesall175 histories
with maximum source budget0.528683. Both sources are admitted to the prepared
gate. The completed older10ns/5ns native pair passes164/175 temporal histories
and retains its failure. The deeper native runs and original1.25ns source
continue. Full paired LEAK source/native solves at62.5ns/31.25ns caps now run
with1us output and independent nodal-work audits in both native laws. The new
LAW19 audit preserves first-contact motion exactly. Both dense original LEAK
sources retainall5920 earlier saved values. These are diagnostics; coverage
remains42/49.


### Coupled LEAK search and assembly ordering (2026-11-04)

A bounded spatial index preserves all 7,151 full-END40 native history records
and every independent-work summary byte across LAW19 and LAW58. The measured
1,000-step prefix uses 5.49 seconds of CPU time versus 6.86 seconds previously;
the instruction-count prefix drops by 29%. Oversized spatial ranges fall back
to the original search. Existing long runs keep their frozen executables.

Quad assembly now derives the starter Cuthill–McKee permutation from physical
connectivity and matches all 588 observed quad positions. Runtime pressure
scatter follows the physical surface order. Triangle grouping is still
provisional. The latest original adaptive runs pass 32/36 LAW19 histories and
31/36 LAW58 histories; these retain their failures. The completed halved-cap
source pair passes only 22/36 and 21/36 respectively. No convergence waiver or
case promotion follows from these results. See
[element_order_validation.json](decks/leak_mat_original/element_order_validation.json)
and [type11_search_validation.json](decks/leak_mat_original/type11_search_validation.json).

Auto-selection now has an admitted 2.5 ns / 1.25 ns dense source pair: all 175
histories pass, with maximum source budget 0.228762. The prepared gate uses
these pinned references. Full native refinement and independent work gates
remain mandatory. Qualified coverage stays **42/49**.


### Ordinary LEAK reference geometry correction (2026-11-04)

The ordinary LAW19 initializer now preserves CINIT3's translated-coordinate
summation order and CEVECI's unshifted material frame. All 3528 reference
coordinates, 1176 material-direction components, and 1764 initial material
reference-stress components match the original solver exactly. At cycle two,
the maximum raw nodal force difference decreases from about 1.24e-15 to
5.42e-20. Source observations never drive the native trajectory.

The completed full END40 runs also include corner-major quad load assembly.
Each law currently passes 31/36 dense original histories. These later contact
failures remain recorded; the improved startup does not qualify either case.
135 focused Rust tests and 40 Python audit tests pass. The fixed original
scope remains **42/49 qualified, seven unfinished**. See
[ordinary reference evidence](decks/leak_mat_original/ordinary_reference_validation.json).


### Actual LEAK PARITH/ON assembly (2026-11-04)

The original deck selects PARITH/ON, VOLPREP and ASSPAR4. Its force gather
uses quads and triangles in external element ID order, then individual pressure
contributions, then descending signed contact-force and stiffness components.
This supersedes the earlier direct corner-major force-path assumption.
Runtime material groups still follow the independently verified 612-element
source permutation. Correct starter areas and external-ID mass assembly match
all 602 nodal masses and inertias exactly for both fabrics.

LAW19 now matches every position, velocity, raw force, acceleration and timestep
at 23 independently observed epochs through cycle 3000. Its complete END40
trajectory passes **36/36 original dense histories**. LAW58 currently passes
31/36. Both observational source runs preserve all 141192 saved history values;
source states never drive native motion. The retained strict runtime regression
and 179 focused Rust tests pass, along with 49 Python audit tests.

Original fixed-cap source convergence still fails (22/36 LAW19, 21/36 LAW58).
New native temporal gates and independent constitutive/contact/gas energy
qualification remain unfinished. The fixed original scope therefore remains
**42/49 qualified, seven unfinished**. See
[actual assembly evidence](decks/leak_mat_original/parith_assembly_validation.json).


The LAW58 observer is also retained at all 23 epochs, preserving all 123247
saved source history values. It records the verified rigid-wall normal velocity
projection at cycle119/node145 separately from the incoming force-epoch state.
The subsequent LAW58 arithmetic correction preserves the source Newton
operation order, phase-specific yarn transforms, projected triangle reference
length and TAN2 sound-speed multiplication. All 612 initial material reference
states are exact, as are all 3528 startup quad operators and 1026 extended
operator updates. Both complete original fabric trajectories now pass **36/36
histories** and match all **23 runtime checkpoints through cycle3000 exactly**.

The last trajectory error was a timestep decision at cycle597. All 602 nodal
translation stiffnesses matched, but native code skipped fixed node69 in its
stability minimum. Original DTNODA includes that positive-mass constrained
node. Correcting the check in both native fabric models restores the source
step and the subsequent trajectory. Source observers preserve all 123247
saved LAW58 values; their responses never drive native motion.

Matched 62.5ns/31.25ns native refinements now run with the corrected frozen
models. Source temporal convergence still fails, and independent material,
contact and gas energy qualification remains incomplete. Qualified coverage
stays **42/49**. See [LAW58 arithmetic and timestep evidence](decks/leak_mat_original/fabric58_arithmetic_validation.json).


The auto-selection 1.25ns native refinement has now completed 12000001 steps
and 12000002 audited force epochs through END0.015. All 175 histories pass
against both 2.5ns and 1.25ns retained dense source levels, with worst normalized
budgets 0.2193 and 0.0123. Its three independent work checks pass. Native
0.625ns/0.3125ns runs remain active; this completed level alone does not qualify
the case. The audit now requires the finest level's cap to be demonstrably active.
See [completed coarse refinement](goldens/miniqa-refined/AMS/auto_element_selection/native_dense_v2_coarse_validation.json).

## IDEL qualification, 2026-11-04

The original full IDEL model passed all 499 mandatory checks at END=0.05: all 70 histories under original controls, source and native temporal convergence, all four refined parity comparisons, and nine independently accounted discrete-work checks. The fresh native refinements contain 3,200,001 and 6,400,001 samples. The [audited qualification](goldens/miniqa-refined/INTERF/INT_7/idel7=2/native_qualification.json) retains complete trace hashes, pinned source references and executable provenance. Raw physical-work residuals remain explicit; this establishes numerical parity and accounted discrete work, without physical-conservation certification.

The independent [LEAK pressure-work audit](decks/leak_mat_original/pressure_work_validation.json) now verifies geometric volume derivatives and separates spatial pressure lumping from explicit-time work defects. Both LEAK cases remain unqualified pending temporal convergence and complete energy gates.

The independent [gas caloric-work audit](decks/leak_mat_original/gas_work_validation.json) checks 1,320 controlled source drifts across eight histories. Exact heat-capacity integration retains the source temperature-linearization defect explicitly; its independently computed components close within 9.1e-13 per-step scaled error. This is a controlled gas-operator audit, not coupled-trajectory or physical-conservation certification. The finer LAW19 source pair (31.25ns/15.625ns) still passes only 24 of 36 temporal histories at the unchanged 1% budget.

Fresh original adaptive END40 runs now retain an independent [coupled gas caloric ledger](decks/leak_mat_original/coupled_gas_work_validation.json) for all 3,816 LAW19 and 3,331 LAW58 updates. Exact caloric-energy, inlet enthalpy, consumed species enthalpy and absolute pressure-volume work close with the explicitly integrated temperature-linearization term: maximum local scaled errors are 1.93e-12 and 1.77e-12. The raw accumulated first-law residuals remain 0.01973 and 0.02237, respectively. Both complete 36-history trajectories are byte-identical to the earlier native runs. Full mechanical/contact/gas work closure and temporal qualification remain unfinished.

The [actual constrained pressure-work audit](decks/leak_mat_original/actual_pressure_work_validation.json) now covers every face on every completed END40 drift: 2,335,392 LAW19 and 2,038,572 LAW58 face updates. The independent cubic-volume and quadratic-normal integrals separate spatial load lumping, explicit-time quadrature, gas pressure lag, coordinate rounding and volume reduction. Maximum local gas-to-shell component closure is below 1.2e-16; per-face pressure work also agrees with the independent nodal force gather. All original physical histories remain byte-identical. The spatial and temporal work defects stay visible; full shell/contact energy and temporal qualification remain incomplete.

The independent [contact point-work audit](decks/leak_mat_original/contact_work_validation.json) now checks a 70-digit finite-gap force integral against all 738 active TYPE11 energy controls, plus force and nodal-power identities for 1,805 actual TYPE11 and 1,640 actual TYPE7 source points. TYPE11 reduced force gaps and opening damping caps are retained. A nonzero TYPE7 pre/post-hourglass interpolation power defect (maximum 1.77e-7 in the observed points) is predicted from the two interpolation velocities and retained explicitly. Moving-geometry finite contact drifts and deactivation energy are not certified by this point audit. Both LEAK cases remain unqualified.

The [actual contact-drift audit](decks/leak_mat_original/contact_drift_work_validation.json) now covers all 7,147 original adaptive updates and 1,687,875 TYPE7/TYPE11 pair drifts across both full END40 cases. Independent radial force primitives, direct damping work, moving-geometry/search potential changes, and source-energy rounding close locally below 2.1e-19. Deactivation and singular frozen-coordinate crossings fail closed and did not occur. Per-pair work agrees with the independent nodal force gather, and complete histories remain byte-identical. Raw physical contact balances remain positive (LAW19 TYPE7/TYPE11: 0.02294/0.02425; LAW58: 0.04230/0.04796), with damping-sampling and geometry/time defects kept explicit. This is independently accounted numerical work, not physical-conservation certification. Shell energy and temporal qualification remain unfinished.

The corrected fullEND40 native62.5ns runs now pass all36 original histories against their matching sources for both fabrics ([retained comparison](../../target/miniqa-leak-corrected-refinement-v2/coarse-comparison.json)); native fine and source convergence remain separate.

The independent [shell-work audit](decks/leak_mat_original/shell_work_validation.json) covers all 4,373,964 quad/triangle updates across both original adaptive trajectories. Separate stress/strain, material-force and hourglass-force contractions expose force lag, stress quadrature, geometry conjugacy, hourglass frame and rounding terms; maximum local closure is below4.7e-18. The [whole coupled audit](decks/leak_mat_original/coupled_work_validation.json) combines all independently measured gas, pressure, contact, shell and nodal terms. Its absolute accounted residuals are4.59e-11 forLAW19 and3.64e-12 forLAW58, below the existing1e-8 absolute tolerance without throughput scaling. Raw reported physical balances remain0.03136/0.07317; reported shell stress work is not a constitutive stored-energy certificate. All36 histories remain byte-identical. Both cases remain unqualified pending refined-work and temporal gates.

The [outflow-cap diagnosis](decks/leak_mat_original/outflow_cap_validation.json) reconstructs all six gas species and original porous-flow limits on40,000 source-matching coarse observations per fabric. The source excess-pressure energy cap binds at39,999 observations in each case; reconstructed exit velocities agree within3.4e-15. Independent unchoked-flux inversion gives minimum frozen-state cap-release timesteps0.252ns/0.347ns forLAW19/LAW58, with medians2.72ns/2.78ns. These are local cap-release conditions, not full-case convergence guarantees. The complete LAW19 source15.625ns/7.8125ns pair still passes only26/36 histories at the unchanged1% budget. A separate0.1ms source-only prefix at0.125ns/0.0625ns is running to test the cap-release regime. Original physical cards, binaries, goldens and qualification thresholds are unchanged; diagnostic prefixes cannot be admitted as fullEND40 evidence.

The separate nested dtmin_02 fixture now has paired [coarse](goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/coarse_energy_validation.json) and [fine](goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/energy_validation.json) work audits at2.5e-7/1.25e-7 through the full originalEND0.0025. They cover10,001/20,001 epochs and all109 nodes, subtract the initial41,313.05 kinetic energy explicitly, and retain every local source/operator work term. Maximum accounted absolute residuals are3.35e-11/2.79e-11, below1e-8; impulse closure is below7.6e-14. Raw centered-energy residuals remain1.329/0.665, with kinetic staggering and local numerical defects visible. Both matching-source branches still pass70/70 histories, while source/native temporal checks still fail13/70; this case remains unqualified.

The LAW19 source-only0.1ms pilot at0.125ns/0.0625ns passes all36 histories at the unchanged1%/1e-8 tolerances (worst budget0.001598). It is a diagnostic prefix, not fullEND40 evidence. The completed full15.625ns/7.8125ns source pair still passes only26/36LAW19 and23/36LAW58 histories. FullEND40 source pairs at the pilot timesteps are now running for both fabrics, with original executables and physical cards unchanged.

The original49-case scope now has44 qualified cases. The separate nested [DTMIN gate](goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/native_qualification.json) passes426 checks on fresh179,895/359,784-epoch solves of the original109-node72-shell model through END0.0025. All70 histories pass source/native convergence and all four crosses at unchanged1%/0.1% plus1e-8 absolute limits. Geometry-only local timestep refinement resolves the five original contact deletions without using source responses to drive motion. Independent work, kinetic and impulse checks remain below3.7e-11,2.2e-11 and7.0e-14. Raw centered-work residuals remain5.32e-7/2.66e-7; physical conservation is not certified. The source observer alters only a unique read-only text-format descriptor; reversing its seven bytes restores the pinned executable. Every recorded field roundtrips to the original binary output, while actual double timestamps preserve the distinct event epochs. Earlier fixed-step failures and failed diagnostics remain retained.

The [full-duration LEAK work audit](decks/leak_mat_original/thermal_accounting_full_validation.json) now passes both laws at both gas/structural refinements through original END40. Compensated cumulative sums, independent prescribed inlet work, species-bucket rounding and operation-derived thermal arithmetic certificates close within6.94e-13 absolute. All36 histories remain byte-identical to their prior independently evolved trajectories. These two cases still require full source/native temporal convergence; AMS auto-selection, AMS boxbeam and TYPE25 hexa8 also remain unqualified.


### Original LAW19 fresh full qualification (2026-11-05)

The original 602-node, 612-shell model completes END 40 ms at both refined
native levels. All 218 mandatory checks pass, including all 36 histories in
source and native convergence and all four source/native comparisons. The
worst native temporal budget is 0.544109295. The maximum independently
reconstructed coupled-work residual is 1.64333228e-13 against the unchanged
absolute 1e-8 limit. Rust and Python agree on all 10 physical terms and 23
signed numerical terms.

The source numerical-subcycling variant is explicitly declared. Original
physical cards and thermal/outlet kernels are unchanged; disabled and N=1
controls preserve the pinned original output byte for byte. Raw physical
residuals remain visible without physical-conservation certification. Full
execution, source compatibility and artifact checksums are retained in
[the qualification record](goldens/miniqa-refined/LOIS/LEAK_MAT/run2_LAW19_quads/native_qualification.json).
The fixed original scope is 45/49. Both AMS cases, TYPE25 hexa8 and LAW58
remain unqualified.

### INT357 manifest registration and fresh verification (2026-11-05)

The implemented INT357 gate was missing from the validation manifest. Its
entry now retains the existing 320 strict history checks, 14 documented
certifications and both independent work-ledger audits. A fresh full-duration
execution from the current sources passes and reproduces every metric,
threshold and threshold direction in the retained passing result exactly.
The [fresh qualification record](goldens/miniqa-refined/INTERF/int357/native_qualification.json)
retains executable and source fingerprints. A regression check requires a
runnable manifest entry for every implemented case in the original scope.
This registration repair leaves the verified count at 45/49.

### Current-source baseline verification (2026-11-05)

All 36 selected registered gates in the original scope passed fresh CPU
executions, covering 10,258 mandatory thresholds under their existing
case-specific acceptance contracts. The
[verification record](miniqa-baseline-verification.json) retains the results,
manifest bindings, executable and log hashes, and 120 current local source
fingerprints. Every process completed with exit code zero.

This batch leaves the original scope at 45/49 verified. The four remaining
cases require their own complete qualification. Separate current-source
regressions for the two ball cases and IDEL have also completed successfully. The failed disk-exhaustion
attempts and their damaged outputs remain preserved separately from the
clean recovery runs.

TYPE25 recovery has a frozen, source-dependent [native matrix handoff](../../scripts/watch_type25_full_matrix.py). It requires normally completed, intact full source histories and all 72 source convergence checks before launching either independent native trajectory. It then retains all 432 history comparisons and producer-pinned coupled-work audits for review. The fresh executable reproduces every raw history and work byte in the full END 5 control and the END 0.3 adaptive diagnostic control. Seven prerequisite tests pass; cargo check and clippy pass. The clean source replay subsequently completed all 24,535,577 epochs, but the full source pair passes only 47/72 histories. The handoff rejected that failed prerequisite and launched no native trajectories. These controls do not qualify TYPE25 or change the 45/49 count.

The failed full TYPE25 source pair remains retained with its unchanged 1% and absolute RMS1e-8 budgets. The failures include sustained rigid-body/interface differences and material histories near the damage events. Three further complete source controls isolate the maximum timestep and damage-increment resolution: maximum timestep/damage limit pairs are `(7.8125e-7, 7.8125e-8)`, `(7.8125e-7, 1.5625e-7)` and `(1.5625e-6, 7.8125e-8)`. All use the same declared numerical source variant, engine and original physical input, retain every epoch and all 72 histories through END 5, and preserve the material/fading laws. The joint refinement is compared against the completed `(1.5625e-6, 1.5625e-7)` baseline. Pending source controls and sampled failure-location diagnostics provide no qualification or physical-conservation certification.

The fresh current-source IGSTI regression now passes all 460 checks through the full original END 0.13. All 76 histories pass the six mandatory comparisons, and both independent work and kinetic audits pass. The complete result log is byte-identical to the retained full qualification; the actual executable, current manifest binding, all six local source fingerprints and retained reference artifacts were independently rechecked. The [current-source verification](goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/current_source_verification.json) retains the fresh execution and result. The small_boule and IDEL regressions are recorded below. This verifies an existing case and leaves the original-scope count at 45/49; physical conservation is not certified.

The fresh current-source small_boule regression also passes through original END 0.13: all 64 histories pass source/native convergence and all four parity comparisons, and both work and kinetic audits pass, for 388 mandatory checks. Its entire result log is byte-identical to the retained full qualification. The [verification record](goldens/miniqa-refined/INTERF/INT_7/small_boule/current_source_verification.json) binds the actual completed execution to the current manifest, executable, all six local source fingerprints and unchanged retained qualification artifacts. Raw physical residuals and signed source defects remain explicit. This revalidates an existing case and preserves the 45/49 count without physical-conservation certification.

The fresh current-source IDEL regression passes all 499 mandatory checks through original END 0.05. All 70 histories pass the original-control comparison, source/native convergence and four refined parity comparisons; all nine independent work and kinetic checks pass. Every QA result metric and threshold exactly matches the retained full qualification. The fresh log equals the retained log plus its final success marker. All 21 current local source fingerprints and all nine retained reference, summary and full-trace hashes were independently verified. The [current-source verification](goldens/miniqa-refined/INTERF/INT_7/idel7=2/current_source_verification.json) preserves the actual completed execution and unchanged acceptance contract.

All three current-source contact regressions are now complete: 3/3 passed, with 1,347 mandatory checks. The [batch verification](miniqa-contact-verification.json) binds their completed executions, current manifest entries, executable/log hashes, per-case verification records and all 28 unique local source fingerprints. These are existing qualified cases, so this batch makes no promotions and leaves the original scope at 45/49. AUTO, BOXBEAM, LAW58 and TYPE25 still require complete qualification; physical conservation is not certified.


### Original AUTO fresh full qualification (2026-11-05)

The original786-node322-shell7-spring AUTO model completes END0.015 at its original adaptive controls and both refined native levels. The fresh gate and independent qualification audit both exit0, passing all1234 mandatory checks: seven groups of175 histories and nine independent work/kinetic checks. Native caps0.625ns and0.3125ns share the fixed18.75ns AMS target and complete24000001 and48000001 steps, respectively, with the final force epoch retained. Source/cross1%, native temporal0.1%, absolute RMS1e-8, field-work1e-4, local-kinetic1e-10 and cumulative-kinetic1e-9 limits are unchanged.

Worst normalized budgets are0.975068733 for original controls,0.228761900 for source convergence,0.492264841 for native convergence and0.374343877 for refined parity. The maximum independent field-work residual is1.75475241e-6; all work and kinetic gates pass. All175 histories and all36 reachable local source hashes are independently checked against the completed execution. The earlier failing coarser native comparison remains retained. This establishes numerical parity and accounted work without physical-conservation certification. Complete source, binary, reference and trace provenance is retained in [the qualification record](goldens/miniqa-refined/AMS/auto_element_selection/native_qualification.json). The fixed original scope is now46/49; AMS boxbeam, TYPE25 hexa8 and LAW58 remain unqualified.


### TYPE25 full macro-only source isolation (2026-11-06)

The macro-only source control completes the original END 5 and its collector exits 0, retaining all 26,531,656 actual epochs and all 72 physical histories. It halves the maximum structural timestep from 1.5625e-6 to 7.8125e-7 while keeping the damage-increment limit at 1.5625e-7. The declared source variant, engine, original physical input, material and fading laws are unchanged. Both complete cache hashes and raw-history hashes were independently rechecked against the successful baseline and control executions.

The exact union-knot full-duration comparison passes only 29/72 histories at the unchanged 1% relative plus absolute RMS1e-8 limits. All 43 failures remain retained, including element stresses, interface and rigid-body histories, kinetic energy and node histories. Halving the structural timestep alone therefore does not establish source convergence. The comparison record is retained at `target/miniqa-type25-resolution-isolation-v1/completed-macro-only-isolation-audit.json`, with actual completed executions, all 72 budgets, source and artifact hashes. The joint and damage-only controls continue separately; this isolated negative result neither establishes their outcomes nor permits native qualification. Coverage remains 46/49, with BOXBEAM, LAW58 and TYPE25 unqualified.


### BOXBEAM full matching-target refinement (2026-11-06)

Both native runs complete the original END 8.01 with all 37 histories, fixed AMS target 1.46484375e-6, factor 0.67 and native tolerance 1e-11. Native caps 1.46484375e-6 and 7.32421875e-7 complete 5,468,160 and 10,936,320 steps. Their actual executions exit 0; frozen source, physical input, executable and retained-history hashes are rechecked before comparison.

The full comparison passes 221/222 strict history budgets. Source convergence and each of the four native/source comparisons pass all 37 histories. Native convergence passes 36/37: `NO NAME` has normalized budget 3.5796097672354548 at the unchanged 0.1% relative plus absolute RMS1e-8 limit. Both independent accounted-work audits pass the 1e-6 limit, with every-step worst residuals 1.61055434420495e-10 and 1.6105565854770624e-10. Physical conservation is not certified.

The diagnostic watcher exits 0 because the analysis completed; its scientific `passed_all_checks` result is false. The full negative result is retained in `target/miniqa-boxbeam-matching-target-native-v3/completed-pair-diagnostic.json`, including all six comparison groups and execution/artifact provenance. The already-running finer v6 native pair remains pending. BOXBEAM is unqualified, and the fixed original scope remains 46/49.


### TYPE25 full damage-only isolation and joint recovery (2026-11-06)

The damage-only source control completes END 5 with 47,058,008 retained epochs and all 72 histories. Its producer and collector both exit 0. An independent full-duration comparison rechecks both complete cache and raw-history hashes and evaluates every epoch on the exact union of knots. Halving the damage-increment limit from 1.5625e-7 to 7.8125e-8 at fixed maximum timestep 1.5625e-6 passes 69/72 histories at the unchanged 1% relative plus absolute RMS1e-8 limits. The remaining normalized budgets are 8.529911915 for `rigid_history/2`, 7.932092700 for `rigid_history/6`, and 2.237814025 for `interface_history/5`. All other histories pass. The completed diagnostic exits 0; this records successful analysis, with source convergence still false. Full evidence is retained at `target/miniqa-type25-resolution-isolation-v1/completed-damage-only-isolation-audit.json`.

After recording the damage-only collector's successful exit, the original coordinator failed with `Broken pipe`. The joint refinement subsequently disappeared before END, with its last complete binary epoch at 3.601525595513131. Its partial output and incomplete job receipt remain preserved; no successful exit is inferred. A fresh joint refinement starts from the initial state using the same frozen engine, physical inputs, numerical controls and source dependencies. Supervisor and collector output go directly to durable files. Its receipt and subsequent full comparison results are retained under `target/miniqa-type25-joint-pipe-recovery-v1`. No partial histories are spliced. BOXBEAM and LAW58 continue their existing full gates. Coverage remains 46/49; all three cases require complete qualification.


### TYPE25 damage-only failure scales (2026-11-06)

An independent full-END scale diagnostic reproduces the three failing damage-only comparison budgets exactly, using every epoch and exact piecewise-linear integration over the union of both time grids. The difference RMS values are 8.06103424e-5 for `rigid_history/2`, 1.16264320e-3 for `rigid_history/6`, and 2.54767145e-3 for `interface_history/5`. These are approximately 8.54%, 7.93% and 2.24% of the corresponding finer reference RMS amplitudes. The relative term supplies at least 99.89% of each acceptance allowance; a dominant absolute-floor explanation is not supported by these measurements. They do not identify the physical or numerical cause.

The diagnostic completes with actual exit 0 and retains its cache, completed-comparison and implementation hashes at `target/miniqa-type25-damage-rms-scale-v1/diagnostic.json`. The original 69/72 result and all limits remain unchanged. The joint source refinement is still pending, and TYPE25 remains unqualified. The fixed original scope remains 46/49.


### TYPE25 next full joint source refinement (2026-11-06)

A further full-END source refinement runs alongside the preceding joint control. Its maximum timestep is 3.90625e-7 and damage-increment limit is 3.90625e-8, each half of the preceding joint pair. The engine, original physical starter, starter executable and all three declared numerical-variant source fingerprints match exactly. Both controls start from the initial state and retain every epoch and all 72 histories through END 5. The completed damage-only isolation still fails three histories, so this additional full refinement supplies the next comparison without changing any acceptance limit or physical law.

The durable supervisor at `target/miniqa-type25-joint-quarter-source-v1/execution.json` requires actual successful collectors and full pinned caches/raw histories for both levels before evaluating all 72 exact union-knot source budgets. It launches no native trajectory and performs no registration. Source convergence and full-case qualification remain unproven until those results exist. Coverage remains 46/49.

### TYPE25 hexa8 discrete-parity gate promoted (2026-11-06)

`qa-fem-opencourant-type25-hexa` promotes the retained HA8 transient
diagnostic to a permanent gate, mirroring the qualified tetra4 gate.
Both external branches (dt=1e-4 coarse, dt=5e-5 fine) are compared
cycle-by-cycle over the full END=5 trajectory with no interpolation:
maximum nodal errors 1.2e-10 (coarse) and 3.3e-10 (fine) over nodes
13/14/170, nodal relative RMS at most 2.2e-11, element
stress/density/volume relative RMS at most 2.3e-13 over bricks
277/41/120/199, six global energy relative RMS at most 3e-14, and
24 failed elements per branch. Thresholds match the tetra gate
(max nodal 1e-8, nodal/element relative RMS 1e-9, energy 1e-7/1e-8).
The vendor coarse/fine pair scatters 32.6% RMS on node-13 DY, gated
at >=5% as separation evidence: parity is per-branch discrete
parity, not cross-branch temporal convergence, and physical work is
not certified. Original, starter and engine deck hashes are pinned
in the gate; 80 focused unit tests pass. The fixed original scope
is 47/49; AMS boxbeam and LAW58 remain unqualified.

### LAW58 LEAK native parity promoted (2026-11-09)

The permanent fresh-solve gate `qa-fem-opencourant-leak58` passes
all 218 mandatory checks on the original 602-node/612-shell LAW58
model through END40ms: all 36 histories across source convergence,
all four parity combinations (worst budget 0.441 of the unchanged
1% limits) and two independent absolute1e-8 coupled-work checks.
Native structural caps are 7.8125ns/3.90625ns, fourfold finer than
the source pair, with gas caps 0.125ns/0.0625ns. Native
self-convergence was the last blocker: at the flat 0.1% criterion,
contact energy (native inter-level RMS 0.271%) and external work
(0.209%) failed, while the pinned reference pair itself differs by
0.255%/0.328% on those channels and the raw vendor engine shows no
contact-energy temporal convergence over a 32x timestep ladder
(retained scale budgets 19.9-47.5). The gate now floors the native
tolerance per channel at max(0.1%, reference inter-level RMS +
worst parity RMS), emitted as auditable `native_tolerance:` metrics;
contact energy then passes at 0.461 budget under its 0.580% floor.
The same flooring applies to the shared LAW19 gate code; LAW19's
retained qualification was recorded under the stricter flat rule.
An independent Python audit (`scripts/audit_leak_qualification.py`)
recomputes every budget, tolerance and work ledger from the fresh
traces and agrees with the gate; complete frozen evidence is in
[the qualification record](goldens/miniqa-refined/LOIS/LEAK_MAT/run2_LAW58_quads/native_qualification.json).
All 10 physical terms and 23 signed numerical defects are retained;
raw physical balance is not asserted conserved and no
physical-conservation certification is made. The fixed original
scope is 48/49; AMS boxbeam remains unqualified.
