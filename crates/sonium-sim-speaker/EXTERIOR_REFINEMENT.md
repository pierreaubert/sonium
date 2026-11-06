# Exterior refinement around actual source patches

`exterior_refinement::refine_graded_exterior_mesh` adds a bounded geometric
refinement path for the closed flat exterior reference. It preserves the actual
polyhedral cabinet and source polygons. It does not change driver radii, fit an
impedance, replace a source, or declare an acoustically converged solution.

## Size field and geometry

For each source patch with actual area A, the target is
`min(maximum_edge_m, aperture_edge_fraction * sqrt(A/pi) + growth_rate * distance)`.
Distance is measured to the original physical source triangles. Across every
patch and an edge's endpoints/midpoint, the most restrictive target is used.
This is a sampled geometric size criterion, not an acoustic error estimate.

The worst violating edge starts longest-edge propagation through its incident
triangles. The selected edge is bisected on both incident faces using one shared
midpoint. Children retain parent winding and region identity. Existing vertices
stay fixed; every new vertex stays on an original face. The routine validates
closed oriented edges, connected vertex fans, a single connected surface,
positive volume, finite nondegenerate triangles and flat normals. It independently
checks source-area and signed-volume preservation after refinement.

The input is never mutated. Exhausting a node, panel, bisection or distance-work
budget returns an error, with no partial result advertised as completed. Curved
normals and implicit unidentified port regions are rejected. Canonical driver
and port patches use stable identified source indices.

The policy records maximum edge size, patch-radius fraction, growth, maximum
bisections, vertices and panels. The dense reference envelope remains 600 pressure
DOFs; the shared-kernel path now supports 1200 panels while checking actual
quadrature and Gram work before allocation. At triangle order four, 1200 panels
require 184,473,600 unordered-pair work units, below the unchanged 200-million
limit. Higher orders can fail that budget on the same valid geometry. This is
explicit admission, not an automatic reduction of quadrature order.

## One real-kernel pair sweep

The existing singular pair integration already computes G, its source-normal
and test-normal derivatives, and the mixed derivative. The shared radiation
assembly now uses both normal-derivative channels for the two directed K blocks
in the same unordered evaluation used for V/H. It does not average K or a
completed load. V/H retain reciprocal scattering and all imaginary kernels retain
the positive shared radiation Gram quadrature.

For T panels this uses `T(T+1)/2` real-kernel pair evaluations, compared with
`T(T+1)/2 + T(T-1)` in the preceding shared reference. At 546 panels these are
149,331 versus 446,901 evaluations. This count reduction is distinct from an
empirical wall-clock speedup. Diagnostics retain actual pair count and work units.
The direct ordered-chart comparison, Green-conjugation and independent sphere
tests remain required, as do strict network reciprocity/passivity and work checks.

## Reproduction

From the outer implementation worktree:

```sh
cargo build --manifest-path sonium/Cargo.toml -p sonium-sim-speaker --offline \
  --example graded_exterior_mesh --example galerkin_passive_reference \
  --example galerkin_sphere_reference --example galerkin_load_qualification
python3 tests/speaker-contract/validate_graded_exterior.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/graded-exterior.json
```

The output directory must be new. The reproducer records actual source/executable
identities, immutable raw outputs, CPU/wall timings and every requested mesh or
acoustic admission failure. It rechecks geometry independently in Python: every
child is contained in an original face with the same source identity and outward
winding; edges close, original vertices stay fixed, and source areas/volume agree.
Repeated successful mesh exports must match exactly.

The source-patch policy ladder is in
`reference/speaker/l150/exterior-grade-*.json`. The current geometric results are
275/546, 307/610, 367/730 and 452/900 vertices/panels for radius fractions
2, 1.5, 1.2 and 1. The 0.75 and 0.5 policies exhaust 600 vertices/1196 panels;
their errors and original geometry are retained, without a partial mesh.

Acoustic comparisons use the same three-driver/two-port project at 30, 42.4264
and 60 Hz. Each admitted case checks all fifteen distinct Cartesian switch
settings through the real coupled network and independent acoustic/mechanical,
electrical and power equations. Independent observation spheres check all
resistance eigenmodes. Matched-order mesh comparisons and matched-mesh quadrature
comparisons remain separate. Load entries, individual source diagonals, driver
velocities, port flows, front pressures and terminal impedance are compared.

## Qualification boundary

This geometry routine is reusable preprocessing for forward solves and design
studies. A successful mesh or a passing radiation-work identity cannot qualify
its acoustic accuracy. The audit reports actual observed changes against an
initial 1% all-channel target and retains unavailable finer references. It does
not infer an absolute error bound from small successive differences or promote
a candidate merely because its terminal electrical impedance barely changes.

The [cached-refinement and explicit-capacity extension](EXTERIOR_REFERENCE_CAPACITY.md)
retains this physical criterion while reusing exact vertex/edge samples.
Geometric preprocessing can now accept explicitly requested 900-vertex/
1800-panel bounds; existing policies and default solver entry points retain
their original limits. Larger references require their own resource and
numerical evidence rather than inheriting this historical qualification.

The full-band/stabilized/scalable exterior operator, error-controlled promotion,
native full-feedback executor and measured L150 acceptance remain unfinished.
No original paper-example status is promoted by this geometric study.

## Retained results

The [current audit](../../../reference/speaker/validation/graded-exterior.json)
and [figure](../../../reference/speaker/validation/graded-exterior.png) retain
source/executable identities, all mesh successes/failures and actual coupled runs.
`export_graded_exterior.py` produces checksum-bound CSV/SVG/PNG and an export
manifest; repeated exports have identical hashes. The figure translates the
centered BEM geometry to height from the cabinet bottom for presentation.

Ten admitted numerical cases pass all fifteen distinct switch settings: 150
state evaluations, 450 independent frequency/state checks and 300 eigenmode/sphere
work comparisons. Minimum sampled resistance is positive (about 8.06e-6 Pa s/m³),
maximum independent coupled residual is below 1.48e-15, and outgoing-work
differences are below 0.027%. All strict physical admission gates are unchanged.

The graded 275→307→367→452-DOF sequence still changes the worst observed channel
by 3.57%, 2.34% and 3.05%. Matched quadrature comparisons change it by 0.238%,
0.160% and 0.105%. Mesh resolution therefore remains the larger observed issue;
the provisional 1% all-channel mesh target fails. These are observed differences,
not measured L150 errors or proven absolute discretization bounds.

A separate fifth-order request on the finest completed 900-panel mesh is
rejected before solving: it requires 253,406,250 pair work units, exceeding the
200-million limit. Its raw failure is retained; no lower order is substituted.
The next work must improve approximation efficiency or the qualified scalable
operator, with stronger convergence evidence before native full-feedback promotion.
