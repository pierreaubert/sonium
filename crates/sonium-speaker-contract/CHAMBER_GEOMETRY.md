# Spatial chamber inputs

Canonical version-two documents now accept optional `Chamber.geometry`,
`Driver.rear_interface_position_m` and `Port.wall_thickness_m` fields. Absent
fields remain absent on serialization. Legacy migration does not infer boxes,
rear planes or tube thicknesses from net volume, front driver position or end
correction. Older readers that deny unknown fields refuse these additions;
use matching native app and worker builds.

`ChamberGeometry` describes a rectangular envelope in the product frame
(x right, y up from the cabinet bottom, z forward, exterior baffle at z=0).
Identified disjoint box exclusions remove modeled solids or foreign domains.
A nested midrange chamber has its own fluid envelope and an explicit enclosing
exclusion in the woofer chamber; its air is counted in its own chamber only.
The bounded overlap audit requires each shared envelope region to be covered
completely by one exclusion. More general union coverage is not certified.

An explicit rear interface is independent of the front radiation point. Its
effective-area circle must fit the declared box face with an aligned outward
normal. The current family supports axis-aligned faces, straight circular
front tubes, and rectangular exclusions. It rejects missing source planes,
overlapping source openings, tube intersections, passages through another
chamber's fluid, solid double counting, cabinet-wall intrusion and unsupported
shape fields. Audit cost is bounded to sixteen chambers, sixteen exclusions
per chamber and thirty-two drivers/ports. Geometry checks do not establish
fluid connectivity, quality of a future mesh, or a physical approximation's
validity.

Main chamber air volume is checked against `volume_m3` to one part per million:

```text
main_air = envelope − declared exclusions − outer tube envelopes inside cavity
bore_air = Σ π inner_radius² × full physical tube length
resolved_fluid = main_air + bore_air
```

The entire outer tube envelope, including its bore, is removed from main air.
The bore is then added once as a separate fluid domain. Bore length includes
the passage through the front wall; end corrections are acoustic loads and
are never air volume. A tube must end strictly inside its chamber, rather than
terminate against its back wall. These distinctions matter when lowering to
resolved meshes: moving the exterior mouth onto the inner front wall or
truncating its physical length would silently remove a real passage.

`audit_chamber_geometry` returns independent analytic accounting and stable
source identities. `ProjectDocument::validate` enforces it whenever geometry
is supplied. Partial geometry remains partial; unknown chambers do not acquire
defaults. Supplying geometry does not change a study's fidelity, switch state,
physics or conservative lumped limits.

The assumed reference pack supplies three spatial chambers, two straight
tubes and explicit rear planes in `interior-geometry-demo.json`. The separate
`interior-geometry-radiation-demo.json` uses the same geometry with the existing
LF one-way exterior preview. Both can be opened by native Workbench. Its
geometry panel reports known chamber count, main and bore air, physical port
count and rear-interface count, while distinguishing input accounting from
an interior mesh or solved pressure field. Cup/enclosure shapes and dimensions
are assumed; actual driver motor/suspension solids, curved cups, braces,
lining, joints and measured hardware geometry remain missing.

Reproduce from the outer worktree:

```sh
python3 reference/speaker/l150/generate_interior_geometry_demo.py
cd sonium
cargo build -p sonium-speaker-contract --example chamber_geometry_audit
cargo test -p sonium-speaker-contract
cd ..
python3 tests/speaker-contract/validate_chamber_geometry.py --audit sonium/target/debug/examples/chamber_geometry_audit --project reference/speaker/l150/interior-geometry-demo.json --output reference/speaker/validation/chamber-geometry.json
cargo test --manifest-path tests/speaker-contract/Cargo.toml --offline
```

The independent replay integrates cross-sectional slices, including physical
bore air, and checks twelve invalid input cases. Native project tests cover
drive edits, save/reopen, immutable snapshot identity for changed geometry
alone, and rollback on invalid rear-interface edits. Actual worker evidence
in `chamber-geometry-lumped-system.json` covers all fifteen switch states and
voltage scaling at the original lumped fidelity. The inspected Linux native
capture is `native-chamber-geometry.png`; its metadata binds the executed app,
both workers, input and capture script. No wider UI/platform parity follows
from that capture.

The [canonical layered lowering](../sonium-sim-speaker/CANONICAL_INTERIORS.md)
now produces all three volume meshes, exclusions and separate bores, preserving
the front-wall passages and named transforms. Native Workbench's interior-fluid
view shows those actual boundaries. The older single-cavity `ProductDesign`
couplers reject this topology rather than silently dropping another port.
Independent baseline FEM maps/fields exist, but feeding all three cavity
multiports into the passive circuit and native pressure fields remains open.
Geometry/mesh and full-band acoustic qualification are separate requirements.
The common cavity operator is documented in [INTERIOR.md](../sonium-sim-speaker/INTERIOR.md).
