//! Geometry conservation and historical identity under explicit physical grading.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_speaker_modeling::resolved_acoustics::{
    ACOUSTIC_PML, FRONT_DIAPHRAGM, REAR_CAVITY, REAR_DIAPHRAGM,
};
use sonium_sim_speaker_modeling::{
    ResolvedAcousticConfig, ResolvedAcousticModel, ResolvedPhysicalMeshSpacing,
};
use std::{collections::BTreeMap, f64::consts::PI};

#[test]
fn diagonal_sparse_seed_preserves_the_original_native_system_and_field() {
    let model = model(ResolvedPhysicalMeshSpacing::Cosine, 4);
    let system = model
        .assemble_frequency_system(250., Complex64::new(0.01, -0.002))
        .unwrap();
    let values = system.matrix.values.clone();
    let rhs = system.rhs.clone();
    let seed = system.jacobi_sparse_lu_initial_guess().unwrap();
    assert!(system.exact_relative_residual(&seed).unwrap() < 1e-10);
    let ordinary = model
        .solve_assembled_with_external_guess(&system, None)
        .unwrap();
    let seeded = model
        .solve_assembled_with_external_guess(&system, Some(&seed))
        .unwrap();
    let difference = ordinary
        .pressure_rms_pa
        .iter()
        .zip(&seeded.pressure_rms_pa)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let norm = ordinary
        .pressure_rms_pa
        .iter()
        .map(|p| p.norm_sqr())
        .sum::<f64>()
        .sqrt();
    assert!(difference / norm < 1e-8);
    assert_eq!(system.matrix.values, values);
    assert_eq!(system.rhs, rhs);
    let mut invalid = system.clone();
    invalid.matrix.row_ptrs[0] = 1;
    assert!(invalid.jacobi_sparse_lu_initial_guess().is_err());
    let mut zero = system;
    zero.matrix.values.fill(Complex64::new(0., 0.));
    assert!(zero.jacobi_sparse_lu_initial_guess().is_err());
}

fn model(spacing: ResolvedPhysicalMeshSpacing, cells: usize) -> ResolvedAcousticModel {
    let mut config = ResolvedAcousticConfig {
        physical_mesh_spacing: spacing,
        cells_per_physical_interval: cells,
        pml_cells: 40,
        radial_pml_start_m: 0.9,
        upper_pml_start_m: 0.9,
        lower_pml_start_m: -0.9,
        radial_pml_thickness_m: 0.9,
        upper_pml_thickness_m: 0.9,
        lower_pml_thickness_m: 0.9,
        ..Default::default()
    };
    config.configure_pml_for_sweep(100., 1e-4).unwrap();
    ResolvedAcousticModel::build(config).unwrap()
}

fn volumes(model: &ResolvedAcousticModel) -> BTreeMap<i32, f64> {
    let mut result = BTreeMap::new();
    for e in &model.mesh.elements {
        let n = e.vertices();
        let a = &model.mesh.nodes[n[0]];
        let b = &model.mesh.nodes[n[1]];
        let c = &model.mesh.nodes[n[2]];
        let area = 0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs();
        assert!(area > 0.);
        *result.entry(e.marker).or_insert(0.) += 2. * PI * (a.x + b.x + c.x) / 3. * area;
    }
    result
}

#[test]
fn exterior_only_grading_avoids_overrefining_short_pml_tangential_intervals() {
    let all = model(ResolvedPhysicalMeshSpacing::Cosine, 14);
    let exterior = model(ResolvedPhysicalMeshSpacing::CosineExterior, 14);
    let aspect = |model: &ResolvedAcousticModel| {
        model
            .mesh
            .elements
            .iter()
            .filter(|e| e.marker == ACOUSTIC_PML)
            .map(|e| {
                let v = e.vertices();
                let a = &model.mesh.nodes[v[0]];
                let b = &model.mesh.nodes[v[1]];
                let c = &model.mesh.nodes[v[2]];
                let twice_area = ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs();
                [
                    (a.x - b.x).powi(2) + (a.y - b.y).powi(2),
                    (a.x - c.x).powi(2) + (a.y - c.y).powi(2),
                    (c.x - b.x).powi(2) + (c.y - b.y).powi(2),
                ]
                .into_iter()
                .fold(0_f64, f64::max)
                    / twice_area
            })
            .fold(0_f64, f64::max)
    };
    eprintln!(
        "PML longest-edge-squared / twice-area: all cosine {}, exterior cosine {}",
        aspect(&all),
        aspect(&exterior)
    );
    assert!(aspect(&all) > 4. * aspect(&exterior));
    assert_eq!(
        all.mesh_layout_fingerprint(),
        exterior.mesh_layout_fingerprint()
    );
}

#[test]
fn uniform_mesh_retains_original_native_fingerprint() {
    let model = model(ResolvedPhysicalMeshSpacing::Uniform, 14);
    // Original completed 14/20/28 study, before adding a spacing control.
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/resolved-convergence-qa-v1/physical-refinement/cases.jsonl");
    let original = std::fs::read_to_string(root)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|row| {
            row["type"] == "case-completed" && row["case"]["controls"]["id"] == "physical-14"
        })
        .unwrap();
    assert_eq!(
        model.mesh_fingerprint(),
        original["case"]["mesh_sha256"].as_str().unwrap()
    );
    assert_eq!(
        model.mesh.num_nodes() as u64,
        original["case"]["nodes"].as_u64().unwrap()
    );
}

#[test]
fn cosine_spacing_preserves_regions_drive_area_and_normal_pml_layers() {
    for spacing in [
        ResolvedPhysicalMeshSpacing::Cosine,
        ResolvedPhysicalMeshSpacing::CosineExterior,
    ] {
        check_geometry(spacing);
    }
}

fn check_geometry(spacing: ResolvedPhysicalMeshSpacing) {
    let uniform = model(ResolvedPhysicalMeshSpacing::Uniform, 8);
    let graded = model(spacing, 8);
    assert_eq!(uniform.mesh.num_nodes(), graded.mesh.num_nodes());
    assert_eq!(
        uniform.mesh_layout_fingerprint(),
        graded.mesh_layout_fingerprint()
    );
    assert_ne!(uniform.mesh_fingerprint(), graded.mesh_fingerprint());
    let expected = volumes(&uniform);
    let actual = volumes(&graded);
    for (marker, value) in &expected {
        assert!((actual[marker] - value).abs() < 1e-12 * value.abs());
    }
    let cfg = &graded.config;
    assert!(
        (actual[&REAR_CAVITY] - PI * cfg.enclosure_radius_m.powi(2) * cfg.cavity_depth_m).abs()
            < 1e-14
    );
    for marker in [FRONT_DIAPHRAGM, REAR_DIAPHRAGM] {
        let area = graded
            .mesh
            .boundaries
            .iter()
            .filter(|b| b.marker == marker)
            .map(|b| {
                let a = &graded.mesh.nodes[b.nodes[0]];
                let c = &graded.mesh.nodes[b.nodes[1]];
                PI * (a.x + c.x) * (a.x - c.x).hypot(a.y - c.y)
            })
            .sum::<f64>();
        assert!((area - PI * cfg.diaphragm_radius_m.powi(2)).abs() < 1e-14);
    }
    for axis in [0, 1] {
        let coordinates = |m: &ResolvedAcousticModel| {
            let mut values = m
                .mesh
                .nodes
                .iter()
                .map(|p| if axis == 0 { p.x } else { p.y })
                .filter(|v| if axis == 0 { *v >= 0.9 } else { v.abs() >= 0.9 })
                .collect::<Vec<_>>();
            values.sort_by(f64::total_cmp);
            values.dedup();
            values
        };
        assert_eq!(coordinates(&uniform), coordinates(&graded));
    }
    // Long exterior interval begins much closer to the diaphragm, without
    // changing its endpoint or spending additional global degrees of freedom.
    let next = |m: &ResolvedAcousticModel| {
        m.mesh
            .nodes
            .iter()
            .map(|p| p.y)
            .filter(|z| *z > cfg.baffle_half_thickness_m + 1e-12)
            .min_by(f64::total_cmp)
            .unwrap()
    };
    assert!(
        next(&graded) - cfg.baffle_half_thickness_m
            < (next(&uniform) - cfg.baffle_half_thickness_m) / 2.
    );
}
