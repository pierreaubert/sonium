use meshlang_compiler::{
    compile_projection_native_volume_artifacts, projection_mesh_to_native_volume, ProjectionMesh,
    ProjectionMeshArtifact, PROJECTION_MESH_ARTIFACT_SCHEMA_VERSION,
};

fn tetrahedron_artifact() -> ProjectionMeshArtifact {
    ProjectionMeshArtifact {
        schema_version: PROJECTION_MESH_ARTIFACT_SCHEMA_VERSION,
        mesh: ProjectionMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            bounds: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            cells: [1, 1, 1],
        },
    }
}

#[test]
fn native_volume_sources_emit_one_closed_gmsh_volume() {
    let artifacts = projection_mesh_to_native_volume(&tetrahedron_artifact())
        .expect("oriented tetrahedron is a valid closed shell");
    assert_eq!(artifacts.vertex_count, 4);
    assert_eq!(artifacts.triangle_count, 4);
    assert_eq!(artifacts.volume_count, 1);
    assert!(artifacts.geo_source.contains("Surface Loop(1)"));
    assert!(artifacts.geo_source.contains("Volume(1)"));
    assert!(artifacts.geo_source.contains("Mesh 3;"));
    assert!(artifacts
        .python_source
        .contains("gmsh.model.mesh.generate(3)"));
    assert!(artifacts
        .python_source
        .contains("addPhysicalGroup(3, [v1], 2)"));
}

#[test]
fn native_volume_sources_are_deterministic() {
    let artifact = tetrahedron_artifact();
    let first = projection_mesh_to_native_volume(&artifact).expect("volume source");
    let second = projection_mesh_to_native_volume(&artifact).expect("volume source");
    assert_eq!(first, second);
}

#[test]
fn native_volume_rejects_open_shells_before_emission() {
    let mut artifact = tetrahedron_artifact();
    artifact.mesh.triangles.pop();
    let error = projection_mesh_to_native_volume(&artifact).expect_err("open shell must fail");
    assert!(error.to_string().contains("every shell edge exactly twice"));
}

#[test]
fn native_volume_rejects_inconsistent_or_disconnected_shells() {
    let mut inconsistent = tetrahedron_artifact();
    inconsistent.mesh.triangles[0] = [0, 1, 2];
    let error = projection_mesh_to_native_volume(&inconsistent)
        .expect_err("inconsistent orientation must fail");
    assert!(error.to_string().contains("inconsistent orientation"));

    let mut disconnected = tetrahedron_artifact();
    disconnected.mesh.vertices.extend([
        [2.0, 2.0, 2.0],
        [3.0, 2.0, 2.0],
        [2.0, 3.0, 2.0],
        [2.0, 2.0, 3.0],
    ]);
    disconnected
        .mesh
        .triangles
        .extend([[4, 6, 5], [4, 5, 7], [4, 7, 6], [5, 6, 7]]);
    disconnected.mesh.bounds = [[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]];
    let error =
        projection_mesh_to_native_volume(&disconnected).expect_err("disconnected shells must fail");
    assert!(error.to_string().contains("one connected closed shell"));
}

#[test]
fn native_volume_source_wrapper_rejects_non_manifold_projection() {
    let source = r#"
        geometry model {
            let body = Box(1.0, 1.0, 1.0)
            let projected = body |> project_iso_surface(tolerance: 0.05)
        }
    "#;
    let error = compile_projection_native_volume_artifacts(
        source,
        "volume.mlg",
        "model.projected",
        [[-0.75, -0.75, -0.75], [0.75, 0.75, 0.75]],
        [4, 4, 4],
        0.05,
    )
    .expect_err("volume emission must reject a non-manifold generated projection");
    assert!(error.to_string().contains("every shell edge exactly twice"));
}

#[test]
fn hollow_and_adjoining_volumes_preserve_physical_groups_in_native_backends() {
    check_adjoining_volume_groups(false);
}

#[test]
fn explicitly_fragmented_adjoining_volumes_share_the_interface() {
    check_adjoining_volume_groups(true);
}

fn check_adjoining_volume_groups(conforming: bool) {
    use meshlang_compiler::{compile_to_geo, compile_to_python};
    use std::process::Command;

    let source = r#"
        geometry model {
            let outer = Box(1.0, 1.0, 1.0)
            let void = Sphere(r: 0.2) |> translate(0.5, 0.5, 0.5)
            let hollow = outer - void
            let neighbor = Box(1.0, 1.0, 1.0) |> translate(1.0, 0.0, 0.0)
            {{fragment}}
        }
        physical_region volume hollow_material {
            entities: model.hollow
            material: Steel
        }
        physical_region volume neighbor_material {
            entities: model.neighbor
            material: Aluminum
        }
    "#;
    // OCC preserves the input volume tags for these touching, nonoverlapping solids.
    let fragment = if conforming {
        "let partition = hollow |> fragment(neighbor)"
    } else {
        ""
    };
    let source = source.replace("{{fragment}}", fragment);
    let start = std::time::Instant::now();
    let geo = compile_to_geo(&source, "native-hollow.mlg").expect("GEO source");
    let geo_compile_us = start.elapsed().as_micros();
    let start = std::time::Instant::now();
    let python = compile_to_python(&source, "native-hollow.mlg").expect("Python source");
    let python_compile_us = start.elapsed().as_micros();
    let directory = tempfile::tempdir().unwrap();
    let geo_path = directory.path().join("model.geo");
    let python_path = directory.path().join("model.py");
    std::fs::write(&geo_path, &geo).unwrap();
    std::fs::write(&python_path, &python).unwrap();

    let available = Command::new("python3")
        .args(["-c", "import gmsh"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(
            std::env::var_os("MESHLANG_REQUIRE_GMSH").is_none(),
            "MESHLANG_REQUIRE_GMSH requires importable Gmsh Python bindings"
        );
        eprintln!("native geometry execution skipped because Python Gmsh is unavailable");
        return;
    }

    let probe = r#"
import math
import pathlib
import sys
from time import perf_counter_ns
import gmsh
import numpy as np

path = pathlib.Path(sys.argv[1])
conforming = sys.argv[2] == "conforming"
if path.suffix == ".geo":
    gmsh.initialize()
    gmsh.open(str(path))
else:
    generated = path.read_text()
    assert generated.rstrip().endswith("gmsh.finalize()")
    exec(generated.rsplit("gmsh.finalize()", 1)[0], {})

groups = {
    gmsh.model.getPhysicalName(dim, tag): list(gmsh.model.getEntitiesForPhysicalGroup(dim, tag))
    for dim, tag in gmsh.model.getPhysicalGroups(3)
}
assert set(groups) == {"hollow_material", "neighbor_material"}, groups
assert all(len(tags) == 1 for tags in groups.values()), groups
hollow, neighbor = (groups[name][0] for name in ("hollow_material", "neighbor_material"))
exact = {hollow: 1.0 - 4.0/3.0 * math.pi * 0.2**3, neighbor: 1.0}
assert all(abs(gmsh.model.occ.getMass(3, tag) - value) < 1e-10 for tag, value in exact.items())

gmsh.option.setNumber("Mesh.MeshSizeMax", 0.09)
mesh_start = perf_counter_ns()
gmsh.model.mesh.generate(3)
mesh_us = (perf_counter_ns() - mesh_start) // 1000
tags, coords, _ = gmsh.model.mesh.getNodes()
nodes = dict(zip(tags, np.asarray(coords).reshape((-1, 3))))
flux = []
interface_surfaces = []
interface_facets = []
for volume in (hollow, neighbor):
    types, _, conn = gmsh.model.mesh.getElements(3, volume)
    assert list(types) == [4], types
    tet_tags = np.asarray(conn[0]).reshape((-1, 4))
    tet = np.asarray([nodes[tag] for tag in conn[0]]).reshape((-1, 4, 3))
    signed_volumes = np.linalg.det(tet[:, 1:, :] - tet[:, :1, :]) / 6.0
    assert min(signed_volumes) > 0.0
    assert abs(sum(signed_volumes) - exact[volume]) < 0.005

    # x=1 is the interface. Check each side's integrated normal flux
    # from its actual oriented boundary triangles.
    shared = [
        tag for dim, tag in gmsh.model.getBoundary([(3, volume)], oriented=True)
        if max(abs(gmsh.model.getBoundingBox(dim, abs(tag))[i] - 1.0) for i in (0, 3)) < 1e-6
    ]
    assert len(shared) == 1, shared
    face = shared[0]
    interface_surfaces.append(abs(face))
    assert abs(gmsh.model.occ.getMass(2, abs(face)) - 1.0) < 1e-10
    types, _, conn = gmsh.model.mesh.getElements(2, abs(face))
    assert list(types) == [2], types
    interface = {}
    for tags, coords in zip(tet_tags, tet):
        on_face = np.abs(coords[:, 0] - 1.0) < 1e-9
        if sum(on_face) == 3:
            interface[tuple(sorted(tags[on_face]))] = coords[~on_face][0]
    interface_facets.append(set(interface))
    oriented_x_area = 0.0
    for face_tags in np.asarray(conn[0]).reshape((-1, 3)):
        opposite = interface.pop(tuple(sorted(face_tags)))
        a, b, c = (nodes[tag] for tag in face_tags)
        normal = np.cross(b - a, c - a)
        # The owning tetrahedron determines which normal points outward.
        normal *= -1.0 if np.dot(normal, opposite - a) > 0 else 1.0
        oriented_x_area += float(normal[0]) / 2.0
    assert not interface
    flux.append(oriented_x_area)
assert abs(flux[0] - 1.0) < 1e-10 and abs(flux[1] + 1.0) < 1e-10, flux
common_facets = interface_facets[0] & interface_facets[1]
interface_nodes = [{node for face in facets for node in face} for facets in interface_facets]
common_nodes = interface_nodes[0] & interface_nodes[1]
if conforming:
    assert interface_surfaces[0] == interface_surfaces[1], interface_surfaces
    assert common_facets and interface_facets[0] == interface_facets[1]
    assert common_nodes and interface_nodes[0] == interface_nodes[1]
else:
    assert interface_surfaces[0] != interface_surfaces[1], interface_surfaces
    assert not common_facets and not common_nodes
print(f"REFERENCE mesh_us={mesh_us} nodes={len(nodes)} interface_flux={flux} "
      f"interface_surfaces={interface_surfaces} facet_counts={list(map(len, interface_facets))} "
      f"shared_facets={len(common_facets)} shared_nodes={len(common_nodes)}")
gmsh.finalize()
"#;
    for (path, compile_us) in [
        (&geo_path, geo_compile_us),
        (&python_path, python_compile_us),
    ] {
        let output = Command::new("python3")
            .args(["-c", probe])
            .arg(path)
            .arg(if conforming {
                "conforming"
            } else {
                "disconnected"
            })
            .output()
            .expect("Gmsh geometry probe");
        assert!(
            output.status.success(),
            "{} output failed geometry probe:\n{}\n{}",
            path.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let reference = stdout
            .lines()
            .find(|line| line.starts_with("REFERENCE "))
            .unwrap();
        println!(
            "backend={} compile_us={compile_us} {reference}",
            path.extension().unwrap().to_string_lossy()
        );
    }
}

#[test]
fn reflected_shell_retains_outward_orientation_after_winding_change() {
    let mut reflected = tetrahedron_artifact();
    for point in &mut reflected.mesh.vertices {
        point[0] = -point[0];
    }
    reflected.mesh.bounds = [[-1.0, 0.0, 0.0], [0.0, 1.0, 1.0]];
    let signed_volume = |artifact: &ProjectionMeshArtifact| -> f64 {
        artifact
            .mesh
            .triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|index| artifact.mesh.vertices[index as usize]);
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    };
    assert_eq!(signed_volume(&reflected), -1.0 / 6.0);
    for triangle in &mut reflected.mesh.triangles {
        triangle.swap(1, 2);
    }
    assert_eq!(signed_volume(&reflected), 1.0 / 6.0);
    let artifacts = projection_mesh_to_native_volume(&reflected).expect("outward reflected shell");
    assert_eq!(artifacts.volume_count, 1);
    assert_eq!(artifacts.triangle_count, 4);
}
