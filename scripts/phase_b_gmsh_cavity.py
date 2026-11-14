#!/usr/bin/env python3
"""Mesh a sealed rectangular product cavity with marked driver rear faces."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import gmsh
import numpy as np


WALL_MARKERS = {
    "left": 20000,
    "right": 20001,
    "bottom": 20002,
    "top": 20003,
    "back": 20004,
    "front": 20005,
}
DRIVER_MARKER_BASE = 21000
VOLUME_MARKER = 30000
DRIVER_AREA_TOLERANCE = 0.02
VOLUME_TOLERANCE = 1e-6
CIRCLE_SEGMENTS = 48


def finite_positive(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def checked_product(model: dict) -> tuple[dict, list[dict], float, float, float]:
    product = model["product_design"]
    cabinet = product["cabinet"]
    if cabinet.get("port") is not None or cabinet.get("braces"):
        raise ValueError("Gmsh cavity path supports sealed cabinets without braces")
    if product.get("waveguide") is not None:
        raise ValueError("Gmsh cavity path does not support a waveguide")
    width = finite_positive(cabinet["box_width_m"], "cabinet width")
    height = finite_positive(cabinet["box_height_m"], "cabinet height")
    depth = finite_positive(cabinet["box_depth_m"], "cabinet depth")
    drivers = product["drivers"]
    if not drivers:
        raise ValueError("product has no drivers")
    for index, driver in enumerate(drivers):
        radius = finite_positive(driver["radius_m"], f"driver {index} radius")
        x, y, z = driver["position_m"]
        normal = driver["normal"]
        if not all(math.isfinite(float(value)) for value in (x, y, z, *normal)):
            raise ValueError(f"driver {index} coordinates must be finite")
        if abs(z) > 1e-10 or any(abs(a - b) > 1e-10 for a, b in zip(normal, (0, 0, 1))):
            raise ValueError(f"driver {index} must face outward on the front plane")
        if abs(x) + radius >= width / 2 or abs(y) + radius >= height / 2:
            raise ValueError(f"driver {index} disk must lie inside the front wall")
        for prior in drivers[:index]:
            px, py, _ = prior["position_m"]
            if math.hypot(x - px, y - py) <= radius + prior["radius_m"]:
                raise ValueError("driver disks overlap")
    return cabinet, drivers, width, height, depth


def physical_area(tag: int, tags: np.ndarray, coordinates: np.ndarray) -> tuple[int, float]:
    count = 0
    area = 0.0
    for entity in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
        element_types, _, connectivities = gmsh.model.mesh.getElements(2, entity)
        for element_type, connectivity in zip(element_types, connectivities):
            if element_type != 2:
                raise ValueError(f"physical surface {tag} contains non-Tri3 element {element_type}")
            indices = np.searchsorted(tags, connectivity)
            if np.any(indices >= len(tags)) or np.any(tags[indices] != connectivity):
                raise ValueError(f"physical surface {tag} references a missing node")
            corners = coordinates[indices].reshape(-1, 3, 3)
            count += len(corners)
            area += float(np.linalg.norm(
                np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
            ).sum() / 2)
    return count, area


def mesh_geometry(tags: np.ndarray, coordinates: np.ndarray) -> tuple[int, float, float]:
    count = 0
    volume = 0.0
    maximum_edge = 0.0
    element_types, _, connectivities = gmsh.model.mesh.getElements(3)
    for element_type, connectivity in zip(element_types, connectivities):
        if element_type != 4:
            raise ValueError(f"cavity contains non-Tet4 element {element_type}")
        for start in range(0, len(connectivity), 400_000):
            nodes = connectivity[start : start + 400_000]
            indices = np.searchsorted(tags, nodes)
            if np.any(indices >= len(tags)) or np.any(tags[indices] != nodes):
                raise ValueError("tetrahedron references a missing node")
            tetrahedra = coordinates[indices].reshape(-1, 4, 3)
            count += len(tetrahedra)
            a = tetrahedra[:, 1] - tetrahedra[:, 0]
            b = tetrahedra[:, 2] - tetrahedra[:, 0]
            c = tetrahedra[:, 3] - tetrahedra[:, 0]
            volume += float((np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6).sum())
            for left in range(4):
                for right in range(left + 1, 4):
                    edges = tetrahedra[:, left] - tetrahedra[:, right]
                    maximum_edge = max(
                        maximum_edge,
                        float(np.sqrt(np.einsum("ij,ij->i", edges, edges)).max()),
                    )
    if count == 0:
        raise ValueError("cavity has no tetrahedra")
    return count, volume, maximum_edge


def build(model_path: Path, output: Path, edge_m: float) -> dict:
    edge_m = finite_positive(edge_m, "target edge")
    model_bytes = model_path.read_bytes()
    model = json.loads(model_bytes)
    _, drivers, width, height, depth = checked_product(model)
    if output.suffix != ".msh" or output.exists() or output.with_suffix(".json").exists():
        raise ValueError("output must be a new .msh path with no existing manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp.msh")
    if temporary.exists():
        raise ValueError(f"temporary mesh already exists: {temporary}")

    gmsh.initialize()
    try:
        gmsh.model.add("phase_b_sealed_cavity")
        box = gmsh.model.occ.addBox(-width / 2, -height / 2, -depth, width, height, depth)
        disks = [
            gmsh.model.occ.addDisk(driver["position_m"][0], driver["position_m"][1], 0,
                                   driver["radius_m"], driver["radius_m"])
            for driver in drivers
        ]
        fragments, mappings = gmsh.model.occ.fragment([(3, box)], [(2, disk) for disk in disks])
        gmsh.model.occ.synchronize()
        volumes = [tag for dimension, tag in fragments if dimension == 3]
        if len(volumes) != 1:
            raise ValueError(f"expected one cavity volume, got {volumes}")
        gmsh.model.addPhysicalGroup(3, volumes, VOLUME_MARKER)
        boundary = {
            tag for dimension, tag in gmsh.model.getBoundary(
                [(3, volumes[0])], combined=True, oriented=False
            ) if dimension == 2
        }
        driver_surfaces = set()
        for index, mapping in enumerate(mappings[1:]):
            surfaces = {tag for dimension, tag in mapping if dimension == 2} & boundary
            if not surfaces or driver_surfaces & surfaces:
                raise ValueError(f"driver {index} has missing or shared boundary surfaces")
            driver_surfaces.update(surfaces)
            marker = DRIVER_MARKER_BASE + index
            gmsh.model.addPhysicalGroup(2, sorted(surfaces), marker)
            gmsh.model.setPhysicalName(2, marker, f"driver_rear_{index}")

        walls = {name: [] for name in WALL_MARKERS}
        for tag in sorted(boundary - driver_surfaces):
            x, y, z = gmsh.model.occ.getCenterOfMass(2, tag)
            distances = {
                "left": abs(x + width / 2), "right": abs(x - width / 2),
                "bottom": abs(y + height / 2), "top": abs(y - height / 2),
                "back": abs(z + depth), "front": abs(z),
            }
            wall = min(distances, key=distances.get)
            if distances[wall] > 1e-8:
                raise ValueError(f"unclassified cavity surface {tag}: {(x, y, z)}")
            walls[wall].append(tag)
        for name, marker in WALL_MARKERS.items():
            if not walls[name]:
                raise ValueError(f"wall {name} has no boundary surface")
            gmsh.model.addPhysicalGroup(2, walls[name], marker)
            gmsh.model.setPhysicalName(2, marker, name)

        circle_edge = min(driver["radius_m"] for driver in drivers) * math.tau / CIRCLE_SEGMENTS
        gmsh.option.setNumber("Mesh.MeshSizeMin", min(edge_m, circle_edge))
        gmsh.option.setNumber("Mesh.MeshSizeMax", edge_m)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", CIRCLE_SEGMENTS)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.model.mesh.generate(3)

        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(node_tags)
        node_tags = node_tags[order]
        coordinates = xyz.reshape(-1, 3)[order]
        tetrahedra, volume, maximum_edge = mesh_geometry(node_tags, coordinates)
        expected_volume = width * height * depth
        if abs(volume / expected_volume - 1) > VOLUME_TOLERANCE:
            raise ValueError("tetrahedral volume differs from the cabinet volume")
        areas = {}
        for name, marker in WALL_MARKERS.items():
            count, area = physical_area(marker, node_tags, coordinates)
            areas[name] = {"faces": count, "area_m2": area}
        for index, driver in enumerate(drivers):
            count, area = physical_area(DRIVER_MARKER_BASE + index, node_tags, coordinates)
            expected_area = math.pi * driver["radius_m"] ** 2
            if count == 0 or abs(area / expected_area - 1) > DRIVER_AREA_TOLERANCE:
                raise ValueError(f"driver {index} surface area exceeds the 2% tolerance")
            areas[f"driver_rear_{index}"] = {"faces": count, "area_m2": area}
        expected_walls = {
            "left": height * depth, "right": height * depth,
            "bottom": width * depth, "top": width * depth,
            "back": width * height,
        }
        for name, expected_area in expected_walls.items():
            if abs(areas[name]["area_m2"] / expected_area - 1) > VOLUME_TOLERANCE:
                raise ValueError(f"wall {name} area differs from cabinet geometry")
        front_with_drivers = areas["front"]["area_m2"] + sum(
            areas[f"driver_rear_{index}"]["area_m2"] for index in range(len(drivers))
        )
        if abs(front_with_drivers / (width * height) - 1) > VOLUME_TOLERANCE:
            raise ValueError("front wall and driver patches do not cover the cabinet face")
        gmsh.write(str(temporary))
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        gmsh.finalize()

    os.replace(temporary, output)
    report = {
        "kind": "phase_b_gmsh_sealed_cavity",
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "mesh_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "gmsh_version": gmsh.__version__,
        "requested_edge_m": edge_m,
        "maximum_tetrahedron_edge_m": maximum_edge,
        "nodes": len(node_tags),
        "tetrahedra": tetrahedra,
        "fluid_volume_m3": volume,
        "expected_volume_m3": expected_volume,
        "patches": areas,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--edge-m", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.model, args.output, args.edge_m), sort_keys=True))


if __name__ == "__main__":
    main()
