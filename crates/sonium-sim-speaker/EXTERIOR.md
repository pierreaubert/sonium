# Exterior load feedback

The opt-in [shared-quadrature Galerkin reference](EXTERIOR_RADIATION.md) now
addresses finite-mesh reciprocity/radiation-work consistency through kernel
assembly and matching trace reconstruction. The legacy quadrature results below
retain their original scope and identities; native feedback integration remains
open.

The canonical Workbench radiation study still executes its explicit one-way
network-to-BEM path. Two library boundaries now provide the components for
full passive circuit/exterior feedback; they are not yet connected by that
study's native worker adapter.

`sonium_sim_speaker::aperture_exterior::ApertureExteriorOperator` builds one
frequency operator and solves a unit outward volume flow at every identified
aperture. Each aperture uses its own actual polygonal area. Its unmodified
matrix maps volume flow to average pressure, in Pa s/m^3. Dense LU factors or
a dense iterative preconditioner are shared across source solves. H-matrix
unit and combined states always check the exact uncompressed residual.
`response` combines the stored unit surface states, rechecks the combined
residual and evaluates the receiver field without rebuilding the operator.
The operator uses RMS amplitudes throughout; only complex conjugation bridges
modeling exp(+i omega t) and BEM exp(-i omega t).

`sonium_sim_speaker_modeling::passive_system::evaluate_passive_system_with_exterior_load`
retains all driver and physical-port flows as coupled unknowns. Its portable
`ExteriorAcousticLoadSweep` must identify every source in product order,
match the network air density/sound speed, cover the exact selected frequency
grid and specify an internal end correction
for every port. The load replaces independent piston radiation and the outer
port termination approximation; the document's total end correction is not
added again. Supplied matrices must be finite, reciprocal within 1e-6, and
positive semidefinite in their Hermitian resistance. The passivity tolerance
is relative to resistance, so large reactance cannot hide an active mode.

With all outward volume flows in `q`, chamber incidence `C`, motor transformer
`B[i,i]=BL_i/S_i` for driver rows, and zeros on port rows:

```
A = Z_exterior + diag(Z_driver_mechanical/S^2, Z_port_internal)
    + C^T diag(1/(i omega compliance)) C
A q = B current
voltage = Z_coil current + B^T q
Z_driver_terminals = Z_coil + B^T inverse(A) B
```

The resulting full electrical multiport is stamped into the actual passive
crossover MNA. Shared rear chambers, driver-to-driver, driver-to-port and
port-to-port terms remain in the same solve. Results retain source currents,
velocities/flows, chamber and front pressures, component dissipation, exact
supplied loads, independent equation/KCL residuals and average-power closure.
A signed aperture-group work contribution can be negative in a mutual field;
passivity concerns the complete source set.

## Material boundary conversion

`SpeakerMaterial::try_admittance_at` remains the normalized material response
`rho*c/Zs`. Product BEM boundary assembly now calls the separate
`try_outward_surface_admittance_at`: the BEM law is
`v_out = v_drive + Y_out*p`, so a passive stationary exterior wall requires
`Y_out=-1/Zs`, in m/(Pa s). Passing the dimensionless normalized response into
that law had both the wrong units and the wrong outward sign. Constant-material
and porous-boundary regressions cover the conversion. The legacy passive
`PortAperture` closure still needs its separate convention audit; canonical
ports use individually identified prescribed apertures instead.

## Qualification and limits

Run the bounded boundary-load diagnostic from the outer worktree:

```sh
cargo run --manifest-path sonium/Cargo.toml -p sonium-sim-speaker --example aperture_load_qualification --offline > exterior-load.json
```

It tests an illustrative two-aperture box at 120 Hz, three fixed-polygon mesh
levels (96/384/1536 triangles), and beta scales 0.2/1/4. The output distinguishes
true residual success from physical-load acceptance. The earlier nine samples
all fail the strict load gate: after the exact static edge corrections below,
reciprocity defects remain approximately 0.38–6.1%, and the Hermitian resistance
has a negative eigenvalue. No load is symmetrized, clipped or silently accepted
as passive. Investigate the remaining low-frequency collocation/stabilization
accuracy before wiring these maps into qualified native coupled studies.

The example accepts optional `positive_beta_scale maximum_level` arguments
(level 0..3). A near-CBIE diagnostic, `-- 0.000001 2`, has positive resistance
modes on all three meshes and reciprocity errors decreasing from 0.000797 to
0.000106. That comparison narrows the unresolved issue; it still fails the
strict 1e-6 network gate and does not establish an all-frequency stable solver.
Low-frequency sensitivity of constant-element Burton–Miller discretizations is
also discussed by [Kreuzer (2024)](https://arxiv.org/html/2405.10722v1).

## Exact static edge integration

The constant-panel hypersingular kernel now separates its exact Laplace edge
integral from a bounded Helmholtz remainder. This removes sharply peaked
static self-edge quadrature on thin panels. Planar triangular regular pairs
use the same Stokes edge representation plus the weakly singular k^2 G term;
curved-normal paths retain their existing surface representation. Explicit
quadrature-order checks still use their requested order. Adaptive regular
quadrature also accounts for phase span on large distant elements, which a
distance-only rule could underresolve.

Independent references cover a centered rectangular self-panel with aspect
ratios up to one million, and the derivative of the rectangle solid angle for
separated panels. Dynamic edge values agree with independent high-order
surface integration. A closed-box static hypersingular operator annihilates
constant pressure. The full BEM library suite passes 571 active checks (five
ignored), including wavenumber/geometry derivatives and compressed solves.
These kernel references do not certify the remaining coupled acoustic loads.

The existing finite-cabinet field/scaling replay still tests source handoff
and far-field algebra separately. Its earlier mesh convergence evidence must
be requalified after the material boundary conversion. Matching the existing
solver, a small linear residual or an attractive far-field curve does not
establish valid acoustic loading or measured-speaker accuracy.

The network's independent reference checks cover an RC limit, parallel and
opposite-polarity drivers, a separately derived paired-port chamber formula,
closed-form mutual driver loading and a driver/port Schur complement. They also
check work balance, source/frequency/port-map rejection, active dark-mode
rejection, internal-end mass replacement and voltage/power scaling. These
verify the network algebra; they do not qualify a supplied exterior model.


## Conforming Galerkin reference and kernel corrections

A separate bounded rigid-wall reference now lives in
`galerkin_exterior::GalerkinExteriorOperator`. It uses continuous P1 boundary
pressure, exact triangle integrals of each uniform aperture volume flow, and
existing Galerkin single/double-layer and weak hypersingular integration.
It does not replace the production Burton–Miller solver or the native one-way
study. It returns its unmodified load matrix; every consumer must still apply
the strict exterior gate.

With the outward body normal and BEM exp(-i omega t), the reference uses
`C = M/2 - K`, `S = -H + transpose(C) inverse(V) C`, and
`S p = -i omega rho B Q`. Sonium's `H = dnx dny G` is the negative of the usual
positive Laplace hypersingular operator. The public pressure/flow boundary
conjugates to RMS exp(+i omega t), without a peak/RMS scale change. The
single-layer inverse can encounter fictitious interior resonances; this is
not an all-frequency stabilized implementation. The exterior representation
and operator conventions follow the [Of–Steinbach coupling reference](https://www.applied.math.tugraz.at/berichte/Bericht1409.pdf)
and [Bempp operator definitions](https://bempp.com/handbook/api/boundary_operators.html);
the Helmholtz discretization and its acceptance limits are checked separately.

The source map is never symmetrized or resistance-clipped. The existing weak
hypersingular primitive averages transpose quadrature asymmetry internally;
raw single-layer, trace and source-map transpose defects remain visible.
Receiver pressure combines the P1 pressure potential with the original P0
prescribed-velocity potential. This preserves sharp aperture boundaries rather
than smoothing velocities through shared nodal values. The reference accepts
one connected closed flat-triangle surface, at most 600 vertices, 1024 panels,
64 sources, quadrature order 2–10 and 200 million pair/order work units.
Receivers must lie outside its bounding box. The reference uses geometric
flat-panel normals and does not consume the optional nodal-normal interpolation
of production curved-normal paths. These are explicit research bounds, not a
scale/performance qualification.

Independent checks found and corrected two shared-kernel errors:

- Common-edge/common-vertex integration reordered vertices for its singular
  charts and then reused the reordered normal as the physical panel normal.
  Odd permutations could reverse normal derivatives. Physical normals now come
  from the original surface order; basis coefficients still follow the chart.
- The common-vertex radial map produced ordered-simplex coordinates
  `0 <= eta <= xi <= 1`, while the triangle basis expects barycentric
  coordinates `xi >= 0`, `eta >= 0`, `xi + eta <= 1`. Applying the unit-Jacobian
  conversion `(xi, eta) -> (xi-eta, eta)` restores the correct domain.

Orientation-covariance and exact barycentric product-moment regressions fail
before the fixes and pass afterward. An independent closed-sphere constant
Laplace trace checks the negative half jump. Full BEM and product library
suites pass after these changes.

The planar mesh path also exposed coarse face/baffle T-junctions: the baffle
required at least two edge segments while the five rectangular faces allowed
one. Their minimum partitions now match. `conform_planar_surface_mesh` then
shares coincident seam vertices within a reported 64-ulp coordinate bound;
it rejects curved-normal inputs and cannot close finite gaps. It preserves
triangle order, regions and winding, and consumers still validate manifold
incidence. The tested two-aperture conversion moves vertices by at most
5.6e-17 m. The canonical five-source conversion moves none.

The saved reference audit is
`../../../reference/speaker/validation/galerkin-exterior.json`; its raw
sphere fields, two-aperture receiver fields/work integrals and five-source
matrices are retained alongside it. Faceted-sphere refinement reaches the
analytic complex pressure/flow limit, with a separate absolute receiver
pressure/phase comparison. Two-aperture surface work is checked against
independently integrated outgoing pressure at 20/40 m and five source-phase
combinations. Neither a sphere comparison nor the finite 256-direction
quadrature establishes complete box mesh/angular convergence.

The representative canonical three-driver/two-port matrices are evaluated at
30, 42.4264 and 60 Hz, at two quadrature orders and one fixed-polygon refinement.
All fifteen circuit settings are passed through the real network admission
API. The refined load passes reciprocity, but its 30 Hz Hermitian resistance
still has a negative mode (approximately -4.51e-5 Pa s/m³), so all settings are
rejected. The map is not fed into the native study. Explicit assumed inner-port
corrections are supplied separately; total legacy end corrections are not
added again. This remains a numerical research result, with full five-source
feedback, higher-frequency stability and measured-speaker qualification open.
