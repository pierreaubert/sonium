// Rust guideline compliant 2026-10-09
#![cfg(feature = "mshio")]

use sonium_mesher::mesh::gmsh::load_gmsh;
use sonium_mesher::mesh::{ElementType, FaceKey, Mesh};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;

const AREA: f64 = 5.0 - PI * 0.3 * 0.3;

#[test]
fn spline_trimmed_step_preserves_units_groups_and_consumer_flux() {
    let Some(python) = std::env::var_os("SONIUM_GMSH_PYTHON") else {
        eprintln!("Set SONIUM_GMSH_PYTHON to Python with Gmsh and SciPy to exercise OCC");
        return;
    };
    let workspace = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/step_trimmed_occ.py");
    let run = |mode: &str, path: &Path| {
        let output = Command::new(&python)
            .arg(&fixture)
            .arg(mode)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        println!("{}", String::from_utf8_lossy(&output.stdout));
        output.stdout
    };
    run("mesh", workspace.path());

    let mut errors = Vec::new();
    for level in ["coarse", "fine"] {
        let mut mesh = load_gmsh(workspace.path().join(format!("{level}.msh"))).unwrap();
        mesh.validate_connectivity().unwrap();
        for (dimension, tag, name) in [
            (3, 101, "lower"),
            (3, 102, "upper"),
            (2, 201, "inlet"),
            (2, 202, "interface"),
            (2, 203, "outlet"),
            (2, 204, "walls"),
        ] {
            assert_eq!(
                mesh.physical_groups.by_name(dimension, name).unwrap().tag,
                tag
            );
        }

        let volumes = volume_by_region(&mesh);
        validate_interface(&mut mesh);
        let deviation = max_trim_chord_error(&mesh);
        let volume_error = volumes
            .iter()
            .map(|volume| (volume - AREA).abs())
            .fold(0.0_f64, f64::max);
        let input = workspace.path().join(format!("{level}.json"));
        std::fs::write(&input, serde_json::to_vec(&mesh).unwrap()).unwrap();
        let result: serde_json::Value = serde_json::from_slice(&run("solve", &input)).unwrap();
        let flux_error = (result["outlet_flux"].as_f64().unwrap() + 2.0 * AREA / 3.0).abs();
        assert!(result["max_pressure_error"].as_f64().unwrap() < 2.0e-11);
        assert!(result["interface_flux_mismatch"].as_f64().unwrap() < 2.0e-11);
        println!(
            "{level}: {} nodes, {} tets, volume {volumes:?} m³, max trim deviation {deviation:.6e} m, flux error {flux_error:.6e}",
            mesh.nodes.len(),
            mesh.elements.len(),
        );
        errors.push([deviation, volume_error, flux_error]);
    }
    for (&coarse, fine) in errors[0].iter().zip(errors[1]) {
        assert!(fine < 0.6 * coarse, "coarse={coarse:e}, fine={fine:e}");
    }
    assert!(errors[1][0] < 0.012);
    assert!(errors[1][1] / AREA < 0.003);
    assert!(errors[1][2] / (2.0 * AREA / 3.0) < 0.003);
}

fn volume_by_region(mesh: &Mesh) -> [f64; 2] {
    let mut volumes = [0.0; 2];
    for cell in &mesh.elements {
        assert_eq!(cell.element_type, ElementType::Tetrahedron);
        let origin = mesh.nodes[cell.nodes[0]];
        let [a, b, c] = [1, 2, 3].map(|i| {
            let p = mesh.nodes[cell.nodes[i]];
            [p.x - origin.x, p.y - origin.y, p.z - origin.z]
        });
        let volume = (a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))
            / 6.0;
        assert!(volume > 0.0);
        let region = match cell.marker {
            101 => 0,
            102 => 1,
            other => panic!("unexpected cell marker {other}"),
        };
        volumes[region] += volume;
    }
    volumes
}

fn validate_interface(mesh: &mut Mesh) {
    let tagged: BTreeSet<_> = mesh
        .boundaries
        .iter()
        .filter(|face| face.marker == 202)
        .map(|face| {
            let mut key: [usize; 3] = face.nodes.clone().try_into().unwrap();
            key.sort_unstable();
            assert!(
                key.iter()
                    .all(|&node| (mesh.nodes[node].z - 1.0).abs() < 1e-10)
            );
            key
        })
        .collect();
    assert!(!tagged.is_empty());

    let cell_markers: Vec<i32> = mesh.elements.iter().map(|cell| cell.marker).collect();
    let topology = mesh.try_topology().unwrap();
    let mut incidence = vec![Vec::new(); topology.faces.len()];
    for (cell, faces) in topology.element_faces.iter().enumerate() {
        for (local, &face) in faces.iter().enumerate() {
            incidence[face].push((cell_markers[cell], topology.face_orientations[cell][local]));
        }
    }
    let mut shared = BTreeSet::new();
    for (face, owners) in topology.faces.iter().zip(incidence) {
        assert!(owners.len() <= 2);
        let [(left, left_sign), (right, right_sign)] = owners.as_slice() else {
            continue;
        };
        if left != right {
            assert_eq!(*left_sign, -*right_sign);
            let FaceKey::Triangle(key) = face.sorted_key() else {
                panic!("tetrahedra must share a triangle");
            };
            shared.insert(key);
        }
    }
    assert_eq!(tagged, shared);
}

fn max_trim_chord_error(mesh: &Mesh) -> f64 {
    let radius = |x: f64, y: f64| (x - 1.0).hypot(y - 1.0);
    let spline = |x: f64| 2.0 + 0.75 * x * (2.0 - x);
    let mut deviation = [0.0_f64; 2];
    for face in mesh.boundaries.iter().filter(|face| face.marker == 204) {
        let points: Vec<_> = face.nodes.iter().map(|&node| mesh.nodes[node]).collect();
        let x = points.iter().map(|p| p.x).sum::<f64>() / 3.0;
        let y = points.iter().map(|p| p.y).sum::<f64>() / 3.0;
        if points.iter().all(|p| (radius(p.x, p.y) - 0.3).abs() < 1e-8) {
            deviation[0] = deviation[0].max((radius(x, y) - 0.3).abs());
        }
        if points.iter().all(|p| (p.y - spline(p.x)).abs() < 1e-8) {
            // Vertical deviation bounds the shortest normal distance to the spline.
            deviation[1] = deviation[1].max((y - spline(x)).abs());
        }
    }
    assert!(deviation.iter().all(|&value| value > 0.0), "{deviation:?}");
    deviation.into_iter().fold(0.0_f64, f64::max)
}
