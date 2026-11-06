# Shared-quadrature exterior radiation reference

`GalerkinExteriorOperator::build_radiation_consistent` is an opt-in closed,
rigid, affine P1 exterior reference. It integrates reciprocal reactive kernels
and outgoing radiation consistently before solving for pressure. It does not
symmetrise a load matrix, clip resistance eigenvalues, add damping, or weaken
the existing network admission gates. The original `build` method retains its
earlier operator quadrature for explicit comparisons; continuous P1 receiver
shapes now match its pressure basis. The optional
[quadratic trace reference](EXTERIOR_QUADRATIC.md) shares this radiation identity
while keeping affine geometry unchanged.
An explicit [separated-pair policy](EXTERIOR_SEPARATED_QUADRATURE.md) can reduce
real-kernel work; the original fixed-order builders retain their behavior.

This is a bounded low-band reference. Dense scaling, single-layer interior
resonances, rigid walls and limited geometry admission remain. It is not yet
the canonical native radiation study's executor or an all-frequency replacement
for Burton–Miller, and it does not establish L150 measurement agreement.

## Discrete radiation identity

Use the existing BEM exp(-i omega t) convention and outward body normals.
V is the single layer, K the source-normal double layer, and H the
mixed-normal derivative, the negative of the frequently used positive W.
The operator definitions follow the
[Bempp handbook](https://bempp.com/handbook/api/boundary_operators.html).
The symmetric trace construction follows the exterior representation and
Schur-complement structure in
[Of and Steinbach](https://www.applied.math.tugraz.at/berichte/Bericht1409.pdf);
the Helmholtz quadrature and radiation identity below are checked separately.

Split `G = cos(kr)/(4 pi r) + i sin(kr)/(4 pi r)`. For real k,

```
Im G(x,y) = k/(16 pi²) integral_S² exp(ik d.(x-y)) dOmega
b_i(d) = integral_Gamma phi_i(y) exp(-ik d.y) dS
d_i(d) = -ik integral_Gamma (d.n_y) phi_i(y) exp(-ik d.y) dS

J = [ Im V    Im K  ] = k/(16 pi²) integral Re( [b;d]† [b;d] ) dOmega
    [ Im K^T  Im H  ]
```

Here each directional `[b;d]` is a row of single/double moments. Antipodal
directions make the integral real. A positive Gauss-Legendre rule in polar
cosine and a uniform even azimuth grid preserve that Gram structure at finite
angular order. Triangle Fourier moments use tensor Gauss quadrature after a
Duffy triangle map. This integrates the exact smooth imaginary kernels through
a different representation; it is not a modification of a completed impedance.

Real V and H use the existing singular panel-pair charts, evaluating each
unordered panel pair once and scattering its reciprocal transpose contribution.
A self-panel block uses reciprocal basis-product quadrature before selecting
its upper triangle, consistently across P1/P2 restriction. Both off-panel integration domains
contribute even when they share a global DOF. No independently assembled
matrix entries are averaged. Real K uses both normal-derivative channels of
that same unordered pair, retaining principal-value charts. Its reverse uses
the other derivative; K is not made symmetric. The separate ordered K sweep
has been removed. [Feature-aware refinement](EXTERIOR_REFINEMENT.md) uses the
work saving to admit finer meshes within the same work budget.
Quadrature refinement remains necessary for those real kernels.

For the consistent P1 mass M and exact uniform-source integrals B,

```
C = M/2 - K
t = inverse(V) C p
S = -H + C^T inverse(V) C
S p = -i omega rho B Q

Im(p† S p) = -[t;p]† J [t;p] <= 0
P_boundary = -Im(p† S p)/(omega rho)
```

Symmetric V/H and `C^T inverse(V) C` give complex reciprocity. The Gram identity
gives nonnegative total resistance, including mutually cancelling source
combinations. B uses each source's actual polygonal area and a uniform source
velocity; the conjugate B transpose returns work-conjugate aperture-average
pressure. Public results conjugate to RMS exp(+i omega t), with no sqrt(2)
conversion. Physical power uses RMS quantities, with no peak-amplitude factor.

## Reconstructing the same field

The field is `Double(p) + Single(t)`, using the solved auxiliary P1 trace.
Its weak pressure trace is `(.5M+K)p+Vt = M p`; its weak normal derivative is
`H p-C^T t = -S p = i omega rho B Q`. Thus prescribed uniform aperture flow
enters through exact B, while t is an auxiliary trace, not a smoothed assignment
of the original source velocity to nodes.

The outgoing amplitude is `[b;d] [t;p] / (4 pi)`. Its integrated power is the
same Gram expression as the boundary work. Receiver quadrature uses the same
requested triangle order and evaluates both potentials together. The older
fixed-order field evaluator lost relative accuracy for a strongly cancelling
five-source test; using its default rule would defeat this identity even when
the boundary solve passed. Receivers remain restricted to finite positions
outside the surface bounding box; near-boundary evaluation is not qualified.

Independent Fibonacci observation spheres use different directions from the
assembly rule. Their pressure-only power estimate tends to true radiated power
as radius increases; reactive contributions matter especially for dark modes.
The five-source checks retain results at 200 and 400 m and audit every Hermitian
resistance eigenvector, rather than selecting only a convenient in-phase drive.

## Reproduction and acceptance scope

From the outer implementation worktree:

```sh
cargo build --manifest-path sonium/Cargo.toml -p sonium-sim-speaker --offline \
  --example galerkin_sphere_reference --example galerkin_load_qualification \
  --example galerkin_passive_reference
python3 tests/speaker-contract/validate_radiation_consistent_exterior.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/radiation-consistent-exterior.json
```

The output directory must be new. The reproducer records actual raw outputs,
executable hashes, Rust source/manifests, inputs and independent audit identities.
It refuses sources or executables changing during execution. Existing historical
reports are not rebound to a new build.

The campaign checks a faceted pulsating sphere at three refinements, absolute
complex receiver pressure, a separate two-aperture work balance, and the actual
three-driver/two-port circuit fixture at 30, 42.4264 and 60 Hz. It tests all fifteen
switch states, three triangle orders, two angular orders and one fixed-polygon refinement.
Its independent Python checks cover resistance eigenvalues, reciprocal loads,
the coupled acoustic/mechanical equations, electrical driver constitutive laws,
power ledgers and outgoing eigenmode work. Numerical reference checks do not
complete the original paper-example acceptance gates.

Bounds are 600 DOFs, 1200 triangles, 64 product sources, triangle orders 2–10,
angular orders 2–24, at most 200 million singular-pair work units and 200 million
three-block Gram work units. Singular work is the actual unordered count
`T(T+1)/2 * order^4`. The original `build` method retains its 1024-panel and
ordered-work bounds. There is no automatic order promotion or hidden
fallback. Mesh/angle/frequency error-controlled qualification, physical wall
losses, larger scale, all-frequency stabilisation and native feedback integration
remain further work.

## Retained numerical results

The preceding build's [audit](../../../reference/speaker/validation/radiation-consistent-exterior-v3.json)
retains all raw inputs/outputs and source/executable identities. Its
[plot](../../../reference/speaker/validation/radiation-consistent-exterior-v3.png),
CSV and export manifest are produced by
`tests/speaker-contract/export_radiation_consistent_exterior.py`; repeated exports
have identical hashes. This evidence is numerical reference qualification only.

- All 75 switch-state evaluations pass the unchanged strict network gates:
  five assembly settings, fifteen distinct Cartesian LF/HF combinations each,
  with three frequencies per state (225 frequency/state checks).
- All five resistance eigenmodes are positive at every retained frequency.
  The lowest eigenvalue is approximately 8.998e-6 Pa s/m³ in the refined mesh.
  Independent 200/400 m outgoing integrals differ from eigenmode boundary work
  by at most 0.026%; the separate two-aperture work comparison differs by at
  most 0.057%. These are finite observation-sphere comparisons, not complete
  angular or mesh error bounds.
- Sphere impedance errors at 120 Hz fall from 18.71% to 5.01% to 1.32%; the
  finest receiver complex-pressure error is below 0.058%. This checks the
  expected faceted-geometry limit, not a measured speaker.
- Angular order 6→8 changes the low-band load by approximately 2.3e-15
  relatively. Triangle order 5→7 changes it by 0.520%, and 7→9 by 0.295%.
  At matched triangle/angular order, 136→544 panels change it by **18.96%**.
  The comparison uses `max|delta Z|/max|Z|` across the retained band. Passing
  reciprocity and radiation work therefore does not establish acoustic accuracy.

The next required step is feature-aware refinement and an error-controlled
acceptance path for real/reactive kernels and source loads. Native full-feedback
integration, larger scale and full-band qualification remain open. All seventeen
original paper-example acceptance statuses remain pending.
