# Interior pressure and volume-flow reference

`interior_load::InteriorAcousticOperator` consumes the existing
`ProductInteriorMesh`, including its typed driver-rear and port-mouth patches.
It assembles the existing P1 tetrahedral Helmholtz FEM and condenses it onto
all identified acoustic interfaces. Multiple sources share the same pressure
field and full mutual load matrix. The supplied rectangular/ported/brace
geometry remains the actual fluid domain; no equivalent cylinder is created.

The reference is rigid and lossless. For RMS exp(+iωt) phasors, source flow
`Qin` is positive **into** the fluid, pressure is the patch-area mean, and

```text
A = K − (ω/c)² M
B_ij = (1 / actual_patch_area_j) ∫patch_j φ_i dS
A p = iωρ B Qin
Zin = iωρ Bᵀ A⁻¹ B
p_mean = Zin Qin
```

The same area weights inject flow and test pressure. This makes pressure and
flow power-conjugate and retains mutual terms. No square-root-of-two scaling,
symmetrization, eigenvalue clipping, artificial loss or pole removal is used.
Actual patch areas, not nominal circular areas, set the weights. Mesh aperture
accuracy remains a separate geometric qualification requirement.

Each column retains the full nodal pressure for one unit inward flow. Arbitrary
finite complex flows can be recomposed with `pressure`. The constant test
function independently requires `iω ∫p dV / (ρ c²) = sum(Qin)`. The operator
checks true equation residual, integrated continuity and raw complex-transpose
reciprocity to 1e-8. These numerical checks do not establish mesh convergence.

The dense reference admits at most 1024 pressure nodes, 4096 tetrahedra and
32 sources. The node cap now includes the canonical 835-node paired-port mesh;
one complex matrix at the cap occupies 16 MiB. It rejects malformed or disconnected meshes, incomplete boundary
registries, repeated source identities, unbound driver/port patches and
inconsistent source areas or fluid volume. Boundary incidence and connectivity
checks do not replace a geometrical intersection or element-quality audit.
Physical cavity resonances are undamped poles; very low frequencies and
near-resonant solves can fail the residual gate. Such failures remain errors.

Three library regressions compare all four entries of a two-ended rectangular
duct against its independent plane-wave solution at 70/220 Hz over four axial
refinements. The finest mutual-map error is below 0.3%. A separate coherent
complex-flow field comparison at 220 Hz uses 504 pressure nodes and a 0.4%
maximum nodal-pressure bound. Low-frequency compliance is checked on its own
mesh; increasing the aspect ratio at 0.5 Hz can make the dense system fail
the unchanged residual gate. Zero drive, source reordering, corrupt inputs
and resource rejection are also checked.

The example accepts existing validated `ProductDesign` JSON, a Cartesian mesh
edge policy and frequencies. `--demo` supplies an explicitly assumed two-driver
sealed rectangular box. It exports geometry, patch/source identities, medium,
raw mutual maps, all unit-flow nodal fields and diagnostics. It refuses supplied
structural feedback because this reference has rigid boundaries. It also
refuses waveguide input that its Cartesian lowering would otherwise omit.

From the outer worktree:

```sh
cd sonium
cargo build -p sonium-sim-speaker --example interior_load_reference
cargo test -p sonium-sim-speaker --lib interior_load::tests
cd ..
python3 tests/speaker-contract/validate_interior_load.py --example sonium/target/debug/examples/interior_load_reference --output reference/speaker/validation/interior-load.json
```

The NumPy replay independently assembles tetrahedral stiffness, consistent mass,
patch injection and pressure testing. It checks every matrix entry and nodal
field at four grid policies and 5/80/200/400 Hz, lossless Hermitian work,
integrated continuity and an exact reopen of the existing product-design JSON.
Cartesian centroid-selected aperture polygons change between these grids;
this is assembly evidence, not a fixed-aperture convergence claim. Raw fields,
the executed binary hash, source hashes and replay hash are retained in
[the reference report](../../../reference/speaker/validation/interior-load.json).

Canonical Workbench now optionally carries explicit rectangular chamber bounds,
identified solid exclusions, rear interface positions and tube-wall thickness.
Its [spatial input contract](../sonium-speaker-contract/CHAMBER_GEOMETRY.md)
audits all three chambers and two separate bores without inventing missing
geometry. [Canonical layered meshes](CANONICAL_INTERIORS.md) now preserve those
domains, exclusions, full physical bores and source planes; native Workbench
can inspect their actual fluid boundaries. All three baseline cavity maps and
nodal unit fields are independently replayed. The canonical
`interior_system::PreparedCanonicalInteriors` library adapter now closes the
complete passive circuit against these maps and reconstructs actual coherent
nodal fields. Its bounded 45-case independent monolithic reference is in
[CANONICAL_INTERIORS.md](CANONICAL_INTERIORS.md). Explicit distributed
`ResolvedInterior` studies now execute this path through the native product worker and reopen complete pressure fields/volume sections;
existing lumped studies retain lumped rear loading. Full-band/pole/refinement
qualification remains open.

Canonical outward driver/port flows have the opposite sign to this reference's
inward flow: `Qin = −Qout`. The compact limit `p_rear = −Zc sum(Qout)`, with
`Zc = 1/(iωC)`, passes an exact analytic regression. The resolved bore replaces
all lumped inertance and inner termination load; exterior loading owns the
outer termination. Raw interface pressures, volume means, actual mouth areas
and signed roundoff work are retained separately. The existing five-source
exterior admission failure is unchanged. No original paper example, full-band or measured-speaker gate is
promoted.


The current backend is real supernodal sparse LU rather than the historical
dense pressure factorization. [INTERIOR_REFINEMENT.md](INTERIOR_REFINEMENT.md)
records actual scaling, 85 independent comparisons and the still-failing
acoustic convergence gates. No bare-cavity pole is shifted or removed.
