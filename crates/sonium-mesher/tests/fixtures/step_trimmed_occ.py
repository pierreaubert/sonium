"""Generate a two-solid STEP fixture and mesh it after a fresh OCC import."""

import json
import math
from pathlib import Path
import sys

import gmsh


def write_step(path):
    occ = gmsh.model.occ
    lower_left, lower_right, upper_right, upper_left = [
        occ.addPoint(x, y, 0) for x, y in [(0, 0), (2000, 0), (2000, 2000), (0, 2000)]
    ]
    # Millimeter STEP source. The Bezier has x = 2000(1-t), y = 2000 + 3000t(1-t).
    control_right = occ.addPoint(4000 / 3, 3000, 0)
    control_left = occ.addPoint(2000 / 3, 3000, 0)
    trim = occ.addBezier([upper_right, control_right, control_left, upper_left])
    outer = occ.addWire([
        occ.addLine(lower_left, lower_right),
        occ.addLine(lower_right, upper_right),
        trim,
        occ.addLine(upper_left, lower_left),
    ])
    inner = occ.addWire([occ.addCircle(1000, 1000, 0, 300)])
    base = occ.addPlaneSurface([outer, inner])
    first = occ.extrude([(2, base)], 0, 0, 1000)
    occ.extrude([first[0]], 0, 0, 1000)
    occ.synchronize()
    gmsh.write(str(path))


def mesh_step(path, output):
    gmsh.clear()
    gmsh.model.add("qualification")
    # Load millimeter STEP into a meter coordinate system before sizing elements.
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    occ = gmsh.model.occ
    solids = occ.importShapes(str(path))
    assert len(solids) == 2 and all(dim == 3 for dim, _ in solids), solids
    occ.fragment(solids[:1], solids[1:])
    occ.synchronize()

    exact_area = 5 - math.pi * 0.3**2
    for tag in [tag for _, tag in gmsh.model.getEntities(3)]:
        volume = occ.getMass(3, tag)
        assert abs(volume - exact_area) < 1e-6, volume
        _, _, center_z = occ.getCenterOfMass(3, tag)
        marker, name = (101, "lower") if center_z < 1 else (102, "upper")
        gmsh.model.addPhysicalGroup(3, [tag], marker, name)

    patches = {}
    walls = []
    for _, tag in gmsh.model.getEntities(2):
        _, _, zmin, _, _, zmax = gmsh.model.getBoundingBox(2, tag)
        if zmax - zmin > 1e-6:
            walls.append(tag)
            continue
        height = round((zmin + zmax) / 2)
        assert height not in patches
        assert abs(occ.getMass(2, tag) - exact_area) < 1e-6
        edge_types = {gmsh.model.getType(1, edge) for _, edge in gmsh.model.getBoundary([(2, tag)], oriented=False)}
        assert "Circle" in edge_types and "BSpline" in edge_types, edge_types
        patches[height] = tag
    assert set(patches) == {0, 1, 2}
    assert len(gmsh.model.getAdjacencies(2, patches[1])[0]) == 2
    for height, name in enumerate(("inlet", "interface", "outlet")):
        gmsh.model.addPhysicalGroup(2, [patches[height]], 201 + height, name)
    gmsh.model.addPhysicalGroup(2, walls, 204, "walls")

    for size, name in [(0.32, "coarse"), (0.16, "fine")]:
        gmsh.model.mesh.clear()
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(output / f"{name}.msh"))


def solve_transmission(path):
    """Solve a two-material pressure transmission problem on the Rust-imported mesh."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    mesh = json.loads(path.read_text())
    coords = np.array([[p[axis] for axis in "xyz"] for p in mesh["nodes"]])
    tets = np.array([cell["nodes"] for cell in mesh["elements"]])
    marker = np.array([cell["marker"] for cell in mesh["elements"]])
    points = coords[tets]
    affine = np.concatenate([np.ones((len(tets), 4, 1)), points], axis=2)
    gradients = np.linalg.inv(affine)[:, 1:, :]
    volume = np.linalg.det(affine) / 6
    conductivity = np.where(marker == 101, 1.0, 2.0)
    local = (volume * conductivity)[:, None, None] * (gradients.transpose(0, 2, 1) @ gradients)
    matrix = coo_matrix(
        (local.ravel(), (np.repeat(tets, 4, axis=1).ravel(), np.tile(tets, (1, 4)).ravel())),
        shape=(len(coords), len(coords)),
    ).tocsr()
    inlet = {node for face in mesh["boundaries"] if face["marker"] == 201 for node in face["nodes"]}
    outlet = {node for face in mesh["boundaries"] if face["marker"] == 203 for node in face["nodes"]}
    free = sorted(set(range(len(coords))) - inlet - outlet)
    boundary_owners = {tuple(sorted(face["nodes"])): [] for face in mesh["boundaries"]}
    for owner, nodes in enumerate(tets):
        for opposite in range(4):
            key = tuple(sorted(np.delete(nodes, opposite)))
            if key in boundary_owners:
                boundary_owners[key].append(owner)
    rhs = np.zeros(len(coords))
    for face in mesh["boundaries"]:
        if face["marker"] != 204:
            continue
        key = tuple(sorted(face["nodes"]))
        owner, = boundary_owners[key]
        a, b, c = coords[list(key)]
        normal_area = np.cross(b - a, c - a) / 2
        if np.dot(normal_area, points[owner].mean(axis=0) - a) > 0:
            normal_area *= -1
        # Analytic conormal on the faceted wall. Its axial component need not vanish.
        rhs[list(key)] += (2 / 3) * normal_area[2] / 3

    pressure = np.zeros(len(coords))
    pressure[list(outlet)] = 1.0
    pressure[free] = spsolve(matrix[free, :][:, free], (rhs - matrix @ pressure)[free])
    expected = (2 * coords[:, 2] - np.maximum(0, coords[:, 2] - 1)) / 3

    flux_z = -conductivity * (gradients[:, 2, :] * pressure[tets]).sum(axis=1)
    outlet_flux = 0.0
    mismatch = 0.0
    for face in mesh["boundaries"]:
        if face["marker"] not in (202, 203):
            continue
        key = tuple(sorted(face["nodes"]))
        a, b, c = coords[list(key)]
        area = np.linalg.norm(np.cross(b - a, c - a)) / 2
        owners = boundary_owners[key]
        if face["marker"] == 202:
            left, right = owners
            mismatch += area * abs(flux_z[left] - flux_z[right])
        else:
            owner, = owners
            outlet_flux += area * flux_z[owner]

    print(json.dumps(dict(
        max_pressure_error=float(np.max(np.abs(pressure - expected))),
        outlet_flux=outlet_flux, interface_flux_mismatch=mismatch,
    )))


if __name__ == "__main__":
    mode, path = sys.argv[1], Path(sys.argv[2])
    if mode == "mesh":
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.option.setNumber("General.Terminal", 0)
            step_path = path / "trimmed.step"
            write_step(step_path)
            mesh_step(step_path, path)
        finally:
            gmsh.finalize()
    elif mode == "solve":
        solve_transmission(path)
    else:
        raise ValueError(f"Unknown mode {mode}")
