# Affine quadratic rear-fluid pressure

The resolved speaker adapter supports P1 and affine P2 pressure through the
existing Sonium Helmholtz assembler. `CanonicalInteriorMeshConfig.pressure_degree`
is 1 by default and may be 2. Omitting the default preserves old serialized
settings and fingerprints. Quadratic pressure increases approximation order on
the same straight polygonal geometry; it does not fit circles or add cavity loss.

The optional finite-reference coupling in [INTERIOR_REFERENCE.md](INTERIOR_REFERENCE.md)
avoids a bare-cavity inverse while retaining the same P1/P2 physical equations.
It is distinct from increasing approximation order or establishing convergence.

## Mesh, integration and coupling

The canonical builder first constructs the conforming linear geometry, including
any requested graded edge-star refinement. Existing `promote_to_p2` adds one
shared midpoint per global edge. The adapter counts required nodes before
promotion and rejects a node-budget overrun. A quadratic tetrahedron stores four
vertices followed by edge nodes 01, 02, 03, 12, 13, 23. Boundary traces carry six
nodes. They must share the volume's exact affine midpoints; curved/mismatched
traces and mixed cell orders are rejected by this bounded path.

The pressure shapes in barycentric coordinates are `Ni = li(2li−1)` at vertices
and `Nij = 4li lj` at edge nodes. Their exact tetrahedral integrals are −V/20 at
vertices and V/5 at edges. Their triangular trace integrals are zero at vertices
and A/3 at the three edge nodes. These signed volume and consistent boundary
weights are retained; clipping, nodal averaging and mass lumping would change
continuity and interface work. Unit inward flow and average patch pressure use
the same normalized basis integrals, preserving the full reciprocal load map.

The existing generic assembler supplies stiffness and consistent mass at the
requested degree. The lossless matrix remains exactly real; real solutions are
restored to complex RMS pressure before checking original equations. Source
identities, full physical bores and no-double-counting rules stay the same.

## Sparse bounds and ordering evidence

The 50,000-node, 250,000-cell, 2.5-million-CSR-entry and post-factorization
50-million-fill-entry bounds remain. P1 uses existing COLAMD supernodal LU.
P2 uses existing nested-dissection ordering with the same supernodal LU and
strict partial pivoting. The 1e-8 residual, continuity and reciprocity gates
are unchanged. Neither basis removes exact bare-cavity poles.

The actual 37,093-DOF, 23,904-cell P2 bass matrix at 30 Hz has 975,961 CSR entries.
COLAMD produced 51,394,798 factor entries and was correctly rejected by the
production fill bound. The retained COLAMD trial report includes this terminal
native failure and its actual diagnostic result. The initial checker had treated
exit zero as completion; it now checks terminal state and retains rejection
payloads. The original incomplete execution and producer identities remain
archived rather than being relabeled successful.

On that same matrix, AMD produced 23,772,078 entries. Nested dissection produced
19,213,237 and agreed with COLAMD's full three-source fields within 5.95e-12.
Original-matrix residuals remain below 8e-12. Local nested-dissection factor time
was about 13 seconds versus COLAMD's 16 seconds and AMD's 74 seconds in these
runs. These measurements select a bounded backend; they are not general timing,
peak-memory, convergence or release guarantees. Factor fill is checked after
factorization, not a universal allocation predictor.

`interior-quadratic-sparse-backends.json` retains raw data, actual executed
example/binary hashes and example source bodies. Solver-core code was reused
without modification. `interior-quadratic-fill-limit.json`, the initial trial
and `interior-quadratic-colamd-system.json` retain the earlier failed admission
under their original identities.

## Reopenable pressure fields and native viewing

The portable chamber stores corner tetrahedra and optional ten-node connectivity
in exactly the saved pressure-node order. Validation checks corner agreement,
shared affine midpoints, unique edge ownership and complete node use. Straight
six-node boundary traces are split into four display triangles. The original
quadratic pressure is retained, not replaced by a linear solution on that display
subdivision.

Native sections intersect the affine corner tetrahedra and evaluate the original
P1/P2 complex polynomial at each display triangle centroid. Boundary triangles
use their original volume-cell owner for the same evaluation. Analytical tests
exercise a quadratic complex polynomial in every section direction and on every
boundary triangle, including phase, saved-artifact roundtrip and corruption.

The global color range uses all saved frequencies. For P2 it includes a factor-two
bound on nodal amplitude because the sum of absolute P2 shape values is at most
two inside a tetrahedron. This covers polynomial overshoot between saved nodes;
instantaneous pressure uses sqrt(2) Re(P exp(i phase)) with the same phase-independent
range. The pressure degree is editable transactionally in native properties.
General curved geometry, adaptive p-order and physical accuracy remain separate
work.

## Independent equation and convergence evidence

`quadratic_interior_reference.py` independently constructs P2 matrices from exact
barycentric polynomial moments. It integrates quartic mass products as rational
numbers before converting to floating point, and stiffness from exact second
moments of the affine barycentric gradients. It reconstructs source traces from
actual saved ten-node connectivity and the named native boundary; it does not
call the production quadrature or assembler. Physical point probes evaluate the
full P2 polynomial.

`validate_quadratic_interior.py` runs actual worker jobs for P1/coarse and P2/coarse
and refined meshes on the same seventeen frequencies from 30 to 510 Hz. It checks
every nodal pressure and complete monolithic FEM/circuit equations, then retains
all-observable/all-frequency 1% Cauchy differences. Historical uniform comparisons
keep their old executor identities and require identical physical product,
imports, drive, grid and switch settings. Equation agreement alone never promotes
mesh accuracy or an original paper-example gate.

The retained current report has 51 passing full-equation comparisons: P1 on 992
nodes/3,480 cells, P2 on 6,235 nodes/3,480 cells and P2 on 43,403 nodes/27,840 cells.
Maximum flow disagreement is 1.538e-11, field disagreement 3.378e-11, full equation
residual 8.920e-12 and power closure below 1.601e-13 W. Current P1 nodal fields and
impedance match the historical coarse P1 result exactly.

**The quadratic mesh comparison still fails the original 1% gate.** At 120 Hz,
P2 coarse→refined changes left-port flow by 2.545e-6 m³/s (3.303%) and woofer rear
pressure by 0.1704 Pa (4.900%). Terminal impedance changes 0.01067%. Across all
seventeen samples, these three changes reach 59.72%, 40.62% and 2.357%,
respectively. The actual full absolute/relative curves remain in JSON and CSV,
with saved-sample PNG/SVG/PDF. Higher order alone has not qualified this aperture/
junction geometry. Further feature/error-controlled resolution and pole-robust
coupling remain required; no physical damping is added to obtain an easier gate.

The separate `interior-quadratic-switches.json` replay passes all fifteen switch
settings with three frequencies each on the coarse P2 mesh: 45 additional full
equation/field comparisons. Its largest field disagreement is 1.479e-11 and power
closure below 3.414e-14 W. Internal job identities are generated independently
of scientific study names, including HF `+1`/`+2` names. The initial invalid-job-ID
checker attempt is retained explicitly as incomplete.

The real native P2 capture completes 68/68 work units and all seventeen
frequencies on 43,403 pressure nodes/27,840 cells. Its complete saved pressure
fields, quadratic connectivity and impedance match the independently checked fine
job exactly. Reviewed images retain 4,704 section triangles, 240 Hz phase
45/225-degree views and reopen at 30 Hz RMS without another solve or result
rewrite. `interior-quadratic-audit.json` checks these source/binary/raw/export
bindings, the physical baseline inputs, all switch combinations and the seventeen
unchanged pending paper-example statuses.

Run from the outer worktree after building the current worker in `sonium`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tests/speaker-contract/validate_quadratic_interior.py --worker sonium/target/debug/speaker-product-worker --project reference/speaker/l150/native-interior-fine-demo.json --baseline reference/speaker/validation/interior-refinement-real.json --output reference/speaker/validation/interior-quadratic-system.json
```

The retained fine reference ran with 64 BLAS threads and completed in about
296 seconds, after its native solve took about 264 seconds while the separate
GUI job overlapped. A live threading observation was retained; the reference
finished before any proposed stop or replay, so no process was signaled or
restarted. The command above bounds reference parallelism for future runs;
no single-thread timing improvement is claimed from an unexecuted comparison.

`native-interior-quadratic-demo.json` is an explicit assumed-product recipe with
P2 on one uniformly refined geometry and all seventeen frequencies. It is a
capability demonstration, not measured-replica or mesh qualification.
