//! Actual 3D diaphragm velocities coupled into the product exterior TBEM.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_sim_speaker::{
    composite::{CompositeDriverPatch, CompositeSpeakerStudy},
    mesh_gen::{MeshRegion, SpeakerMesh},
};
use sonium_sim_speaker_modeling::{
    BaffledApertureConfig, build_baffled_aperture_mesh,
    composite_diaphragm::{CompositeDiaphragmConfig, DiaphragmPly},
};

fn fixture(region: MeshRegion, radius: f64, depth: f64) -> (SpeakerMesh, CompositeDiaphragmConfig) {
    let (bem, aperture) = build_baffled_aperture_mesh(
        radius,
        BaffledApertureConfig {
            baffle_radius_factor: 2.0,
            sectors: 8,
            aperture_rings: 2,
            baffle_rings: 1,
            dome_rings: 2,
        },
    )
    .unwrap();
    let mut mesh = SpeakerMesh {
        nodes: bem.nodes,
        triangles: bem
            .elements
            .iter()
            .map(|e| [e.connectivity[0], e.connectivity[1], e.connectivity[2]])
            .collect(),
        region: vec![MeshRegion::CabinetWall; bem.elements.len()],
        node_normals: Vec::new(),
    };
    for i in aperture {
        mesh.region[i] = region;
    }
    let patch = CompositeDriverPatch::extract(&mesh, region).unwrap();
    for &i in &patch.product_node_indices {
        let r = mesh.nodes[i][0].hypot(mesh.nodes[i][1]);
        mesh.nodes[i][2] = depth * (1.0 - r / radius).max(0.0);
    }
    mesh.node_normals = vec![[0.0; 3]; mesh.nodes.len()];
    let patch = CompositeDriverPatch::extract(&mesh, region).unwrap();
    let active: Vec<_> = patch
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0].hypot(p[1]) < 0.8 * radius).then_some(i))
        .collect();
    let mut force = vec![[0.0; 3]; patch.nodes.len()];
    for &i in &active {
        force[i][2] = 4.0 / active.len() as f64;
    }
    let cfg = CompositeDiaphragmConfig {
        plies: vec![DiaphragmPly {
            e1_pa: 135e9,
            e2_pa: 9e9,
            g12_pa: 5e9,
            nu12: 0.28,
            thickness_m: 0.0001,
            angle_rad: 0.3,
            density_kg_m3: 1600.0,
        }],
        reference_direction: [1.0, 0.0, 0.0],
        loss_factor: 0.04,
        fixed_dofs: patch.clamped_rim_dofs,
        force_per_ampere: force,
        coil_resistance_ohm: 6.0,
        coil_inductance_h: 0.00005,
    };
    (mesh, cfg)
}

#[test]
fn woofer_and_tweeter_composite_patches_radiate_and_close_coupled_power() {
    for (region, radius, depth, freq) in [
        (MeshRegion::WooferAperture, 0.06, -0.012, 2000.0),
        (MeshRegion::TweeterAperture, 0.014, 0.004, 8000.0),
    ] {
        let (mesh, cfg) = fixture(region, radius, depth);
        let study = CompositeSpeakerStudy::new(&mesh, region, cfg, 343.0, 1.204).unwrap();
        let result = study
            .solve_frequency(
                freq,
                Complex64::new(1.0, 0.0),
                &[[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]],
            )
            .unwrap();
        assert_eq!(result.pressure_rms_pa.len(), 2);
        assert!(
            result
                .pressure_rms_pa
                .iter()
                .all(|p| p.is_finite() && p.norm() > 0.0)
        );
        assert!(result.driver.radiation_power_w > 0.0);
        assert!(result.driver.relative_power_defect < 1e-8);
        assert!(result.exterior_relative_residual < 1e-10);
        assert!(result.exterior_trace_relative_error < 1e-10);
        assert!((result.pressure_rms_pa[0] - result.pressure_rms_pa[1]).norm() > 1e-8);
    }
}

#[test]
fn invalid_product_regions_and_medium_fail_closed() {
    let (mesh, cfg) = fixture(MeshRegion::WooferAperture, 0.06, -0.01);
    assert!(CompositeDriverPatch::extract(&mesh, MeshRegion::CabinetWall).is_err());
    assert!(CompositeDriverPatch::extract(&mesh, MeshRegion::TweeterAperture).is_err());
    assert!(
        CompositeSpeakerStudy::new(&mesh, MeshRegion::WooferAperture, cfg, 0.0, 1.204).is_err()
    );
}

#[test]
fn acoustic_normal_seams_are_welded_without_clamping_internal_junctions() {
    let mesh = SpeakerMesh {
        nodes: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ],
        triangles: vec![[0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 0, 5]],
        region: vec![MeshRegion::WooferAperture; 4],
        node_normals: vec![[0.0; 3]; 6],
    };
    let patch = CompositeDriverPatch::extract(&mesh, MeshRegion::WooferAperture).unwrap();
    assert_eq!(patch.nodes.len(), 5);
    assert_eq!(patch.product_node_groups[4], vec![4, 5]);
    assert_eq!(patch.clamped_rim_dofs.len(), 24);
    assert!(patch.clamped_rim_dofs.iter().all(|&i| i < 24));
}
