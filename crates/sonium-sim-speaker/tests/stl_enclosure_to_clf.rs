//! End-to-end interchange smoke test (phase C3 acceptance).
//!
//! Starts from a customer-like binary STL enclosure in millimetres
//! carrying a duplicate facet, imports it through the repair pipeline,
//! solves the exterior BEM problem on the imported surface, and ends
//! with a CLF text balloon that parses back under the strict CLF
//! grammar and shows the expected forward-radiation physics. This is
//! the demo path run as a CI smoke artifact test; no parametric
//! cabinet generation is involved after the STL bytes exist.

// Rust guideline compliant 2026-02-21

use std::collections::HashMap;
use std::fs;

use sonium_sim_speaker::clf_export::{
    ClfArtifactManifest, ClfExportOptions, ClfMetadata, ClfSpeakerType, ClfType, parse_clf_text,
    write_clf_artifact,
};
use sonium_sim_speaker::directivity_export::spherical_eval_points;
use sonium_sim_speaker::mesh_gen::MeshRegion;
use sonium_sim_speaker::model::{
    CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
    SpeakerMaterialAssignment,
};
use sonium_sim_speaker::simulation::{SolverConfig, run_simulation_with_mesh};
use sonium_sim_speaker::stl_enclosure::{StlEnclosureOptions, speaker_mesh_from_stl};

/// Conforming subdivided box (220 x 400 x 280 mm) as binary STL in
/// millimetres, with one duplicated facet for the repair stage.
fn enclosure_stl_mm() -> Vec<u8> {
    let (nx, ny, nz) = (8usize, 14usize, 3usize);
    let (x0, y0, z0) = (-0.11f64, -0.20f64, -0.14f64);
    let (dx, dy, dz) = (0.22 / nx as f64, 0.40 / ny as f64, 0.28 / nz as f64);
    let mut index: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node = |i: usize, j: usize, k: usize, nodes: &mut Vec<[f64; 3]>| {
        *index.entry((i, j, k)).or_insert_with(|| {
            nodes.push([x0 + i as f64 * dx, y0 + j as f64 * dy, z0 + k as f64 * dz]);
            nodes.len() - 1
        })
    };
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    macro_rules! quad {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            triangles.push([$a, $b, $c]);
            triangles.push([$a, $c, $d]);
        }};
    }
    for i in 0..nx {
        for j in 0..ny {
            for k in [0, nz] {
                let a = node(i, j, k, &mut nodes);
                let b = node(i + 1, j, k, &mut nodes);
                let c = node(i + 1, j + 1, k, &mut nodes);
                let d = node(i, j + 1, k, &mut nodes);
                quad!(a, b, c, d);
            }
        }
    }
    for j in 0..ny {
        for k in 0..nz {
            for i in [0, nx] {
                let a = node(i, j, k, &mut nodes);
                let b = node(i, j + 1, k, &mut nodes);
                let c = node(i, j + 1, k + 1, &mut nodes);
                let d = node(i, j, k + 1, &mut nodes);
                quad!(a, b, c, d);
            }
        }
    }
    for i in 0..nx {
        for k in 0..nz {
            for j in [0, ny] {
                let a = node(i, j, k, &mut nodes);
                let b = node(i + 1, j, k, &mut nodes);
                let c = node(i + 1, j, k + 1, &mut nodes);
                let d = node(i, j, k + 1, &mut nodes);
                quad!(a, b, c, d);
            }
        }
    }
    triangles.push(triangles[0]);

    let mut bytes = vec![0u8; 80];
    bytes.extend_from_slice(&(triangles.len() as u32).to_le_bytes());
    for triangle in triangles {
        bytes.extend_from_slice(&[0u8; 12]);
        for vertex in triangle {
            for coord in nodes[vertex] {
                bytes.extend_from_slice(&((coord * 1000.0) as f32).to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes
}

fn fixture_model() -> LoudspeakerModel {
    let driver = |radius: f64, y_offset: f64| DriverConfig {
        radius,
        x_offset: 0.0,
        y_offset,
        piston_velocity: 0.01,
        transfer_function: None,
        driver_model: None,
        cone: None,
    };
    LoudspeakerModel {
        cabinet: CabinetDimensions {
            height: 0.40,
            width: 0.22,
            depth: 0.28,
        },
        woofer: driver(0.065, -0.08),
        // A 30 mm dome: large enough for the coarse fixture baffle
        // tessellation to tag several aperture triangles.
        tweeter: driver(0.030, 0.10),
        additional_drivers: Vec::new(),
        product_design: None,
        separator: SeparatorConfig {
            y_position: 0.02,
            thickness: 0.018,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment::default(),
        // Three log-spaced points land exactly on the 250/500/1000 Hz
        // octave band centres: one solve per exported CLF band keeps
        // this smoke test fast. Multi-frequency band averaging is
        // covered by the clf_export unit tests.
        simulation: SimulationConfig {
            freq_start: 250.0,
            freq_end: 1000.0,
            freq_points: 3,
            speed_of_sound: 343.0,
            air_density: 1.21,
            max_mesh_frequency: Some(2000.0),
        },
    }
}

fn hemisphere_energy_ratio_db(levels_db: &[Vec<f64>], polar_count: usize) -> f64 {
    let energy = |polar_range: std::ops::Range<usize>| -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for row in levels_db {
            for polar in polar_range.clone() {
                sum += 10.0f64.powf(row[polar] / 10.0);
                count += 1;
            }
        }
        sum / count as f64
    };
    let mid = polar_count / 2;
    10.0 * (energy(0..mid) / energy(mid + 1..polar_count)).log10()
}

#[test]
fn stl_enclosure_to_clf_end_to_end() {
    let model = fixture_model();
    let stl = enclosure_stl_mm();

    // 1. Import: millimetre STL -> repaired, watertight, tagged mesh.
    // Explicit re-mesh target: the smoke solve must stay in the
    // direct-solver size range; finer targets are the product path,
    // exercised at unit level.
    let options = StlEnclosureOptions {
        unit_scale_m: 0.001,
        remesh_max_edge_m: Some(0.055),
        ..StlEnclosureOptions::default()
    };
    let imported = speaker_mesh_from_stl(&stl, &model, &options).expect("STL enclosure imports");
    assert!(
        imported
            .remesh
            .is_none_or(|report| report.max_edge_after_m <= 0.055 * (1.0 + 1.0e-9))
    );
    assert_eq!(imported.report.repair.duplicates_removed, 1);
    let volume = imported
        .report
        .repair
        .signed_volume_m3
        .expect("watertight signed volume");
    assert!(
        (volume - 0.22 * 0.40 * 0.28).abs() < 1.0e-6,
        "signed volume {volume} must match the box volume with outward normals"
    );
    assert_eq!(imported.apertures.len(), 2);
    assert!(imported.apertures.iter().all(|tag| tag.triangles >= 3));
    assert!(imported.mesh.region.contains(&MeshRegion::WooferAperture));

    // 2. Solve: exterior BEM on the imported surface, full-sphere grid.
    let origin = imported.baffle_center();
    let horizontal: Vec<f64> = (0..36).map(|i| i as f64 * 10.0).collect();
    let vertical: Vec<f64> = (0..19).map(|i| i as f64 * 10.0).collect();
    let points = spherical_eval_points(origin, 1.0, &horizontal, &vertical);
    // Serial sweep: one dense LU lane at a time keeps the smoke
    // test's memory bounded on CI runners.
    let solver_config = SolverConfig {
        parallel_frequency_sweep: false,
        ..SolverConfig::default()
    };
    let result = run_simulation_with_mesh(&model, &imported.mesh, &points, &solver_config)
        .expect("BEM solve on imported enclosure");
    assert_eq!(result.frequencies.len(), 3);

    // 3. Export: CLF1 balloon over the covered octave bands.
    let clf_options = ClfExportOptions {
        clf_type: ClfType::Clf1,
        band_range_hz: Some((250.0, 1000.0)),
        metadata: ClfMetadata {
            model_name: "Imported STL Two-Way (C3 smoke)".to_owned(),
            manufacturer: Some("Sonium".to_owned()),
            description: Some("BEM solve on an STL-imported enclosure".to_owned()),
            website: None,
            weight_kg: None,
            measurement_contact: None,
            measurement_date: Some("2026-OCT-31".to_owned()),
            measurement_note: None,
            measurement_environment: Some("simulated free field".to_owned()),
            speaker_type: ClfSpeakerType::Passive,
            nominal_impedance_ohm: None,
        },
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let paths = write_clf_artifact(
        dir.path(),
        "imported-two-way",
        &result,
        &points,
        origin,
        &clf_options,
    )
    .expect("CLF artifact writes");

    // 4. Verify: the artifact loads under the strict CLF grammar and
    // carries the expected solved physics.
    let text = fs::read_to_string(&paths.clf).expect("read CLF text");
    let parsed = parse_clf_text(&text).expect("CLF text parses");
    assert_eq!(parsed.clf_type, ClfType::Clf1);
    let band_freqs: Vec<f64> = parsed.bands.iter().map(|band| band.frequency_hz).collect();
    assert_eq!(band_freqs, vec![250.0, 500.0, 1000.0]);
    let axial = parsed.axial_spectrum_db.clone().expect("axial spectrum");
    for (band_index, band) in parsed.bands.iter().enumerate() {
        assert_eq!(band.levels_db.len(), 36);
        for row in &band.levels_db {
            assert_eq!(row.len(), 19);
            assert!(
                (row[0] - axial[band_index]).abs() < 0.05,
                "front balloon sample must equal the axial spectrum"
            );
        }
    }
    let ratio_250 = hemisphere_energy_ratio_db(&parsed.bands[0].levels_db, 19);
    let ratio_1000 = hemisphere_energy_ratio_db(&parsed.bands[2].levels_db, 19);
    assert!(
        ratio_1000 > 1.0,
        "1000 Hz band must radiate forward, front/rear ratio {ratio_1000:.2} dB"
    );
    assert!(
        ratio_1000 > ratio_250,
        "directivity must increase with frequency: 250 Hz {ratio_250:.2} dB, \
         1000 Hz {ratio_1000:.2} dB"
    );

    let manifest: ClfArtifactManifest =
        serde_json::from_str(&fs::read_to_string(&paths.manifest).expect("read manifest"))
            .expect("manifest parses");
    assert_eq!(manifest.model_fidelity, "solved");
    assert_eq!(manifest.bands_hz, band_freqs);
    assert!(
        manifest
            .band_simulation_frequencies_hz
            .iter()
            .all(|freqs| !freqs.is_empty())
    );
    assert!((manifest.measurement_distance_m - 1.0).abs() < 1.0e-9);
}

#[test]
fn step_enclosure_to_clf_end_to_end() {
    use sonium_sim_speaker::stl_enclosure::speaker_mesh_from_cad;

    let model = fixture_model();
    let bytes = include_bytes!("fixtures/enclosure_box.stp");

    // 1. Import: analytic STEP box -> repaired, re-meshed, tagged mesh.
    // The fixture faces are unsubdivided planes, so the re-mesh target
    // is what makes the surface BEM-usable; 0.055 m keeps the smoke
    // solve in the direct-solver size range while still refining
    // every face. (The tighter area-ratio contract is unit-tested at
    // a finer target in stl_enclosure; assembly cost grows quadratically
    // with DOFs, so the smoke target stays coarse.)
    let options = StlEnclosureOptions {
        unit_scale_m: 0.001,
        remesh_max_edge_m: Some(0.055),
        min_aperture_triangles: 3,
        ..StlEnclosureOptions::default()
    };
    let imported = speaker_mesh_from_cad(bytes, &model, &options).expect("STEP enclosure imports");
    assert!((imported.baffle_z_m - 0.14).abs() < 1.0e-9);
    let remesh = imported.remesh.expect("analytic faces were re-meshed");
    assert!(remesh.splits > 0);
    assert!(remesh.max_edge_after_m <= 0.055 * (1.0 + 1.0e-9));
    assert!(imported.disk_boundary_points > 0);
    assert!(imported.apertures.iter().all(|tag| tag.triangles >= 3));
    for tagging in &imported.apertures {
        let ratio = tagging.tagged_area_m2 / tagging.disk_area_m2;
        assert!(
            (0.65..=1.5).contains(&ratio),
            "driver {} tagged/disk area ratio {ratio:.3}",
            tagging.driver
        );
    }

    // 2. Solve on the imported STEP surface and export CLF1.
    let origin = imported.baffle_center();
    let horizontal: Vec<f64> = (0..36).map(|i| i as f64 * 10.0).collect();
    let vertical: Vec<f64> = (0..19).map(|i| i as f64 * 10.0).collect();
    let points = spherical_eval_points(origin, 1.0, &horizontal, &vertical);
    let solver_config = SolverConfig {
        parallel_frequency_sweep: false,
        ..SolverConfig::default()
    };
    let result = run_simulation_with_mesh(&model, &imported.mesh, &points, &solver_config)
        .expect("BEM solve on imported STEP enclosure");

    let clf_options = ClfExportOptions {
        clf_type: ClfType::Clf1,
        band_range_hz: Some((250.0, 1000.0)),
        metadata: ClfMetadata {
            model_name: "Imported STEP Two-Way (C3 smoke)".to_owned(),
            manufacturer: Some("Sonium".to_owned()),
            description: Some("BEM solve on a STEP-imported enclosure".to_owned()),
            website: None,
            weight_kg: None,
            measurement_contact: None,
            measurement_date: Some("2026-OCT-31".to_owned()),
            measurement_note: None,
            measurement_environment: Some("simulated free field".to_owned()),
            speaker_type: ClfSpeakerType::Passive,
            nominal_impedance_ohm: None,
        },
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let paths = write_clf_artifact(
        dir.path(),
        "imported-step-two-way",
        &result,
        &points,
        origin,
        &clf_options,
    )
    .expect("CLF artifact writes");
    let text = fs::read_to_string(&paths.clf).expect("read CLF text");
    let parsed = parse_clf_text(&text).expect("CLF text parses");
    let band_freqs: Vec<f64> = parsed.bands.iter().map(|band| band.frequency_hz).collect();
    assert_eq!(band_freqs, vec![250.0, 500.0, 1000.0]);
    let ratio_1000 = hemisphere_energy_ratio_db(&parsed.bands[2].levels_db, 19);
    assert!(
        ratio_1000 > 1.0,
        "1000 Hz band must radiate forward, front/rear ratio {ratio_1000:.2} dB"
    );
}
