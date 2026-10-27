//! Run a bounded layup search for illustrative carbon woofer/tweeter diaphragms.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_sim_speaker::{
    composite::{CompositeDriverPatch, CompositeSpeakerStudy},
    mesh_gen::{MeshRegion, SpeakerMesh},
};
use sonium_sim_speaker_modeling::{
    BaffledApertureConfig, build_baffled_aperture_mesh,
    composite_diaphragm::{CompositeDiaphragmConfig, DiaphragmPly},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for (name, region, radius, depth, frequencies) in [
        (
            "woofer",
            MeshRegion::WooferAperture,
            0.06,
            -0.012,
            [1000.0, 2000.0, 4000.0],
        ),
        (
            "tweeter",
            MeshRegion::TweeterAperture,
            0.014,
            0.004,
            [4000.0, 8000.0, 12000.0],
        ),
    ] {
        let (bem, aperture) = build_baffled_aperture_mesh(
            radius,
            BaffledApertureConfig {
                baffle_radius_factor: 2.0,
                sectors: 8,
                aperture_rings: 2,
                baffle_rings: 1,
                dome_rings: 2,
            },
        )?;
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
        let patch = CompositeDriverPatch::extract(&mesh, region)?;
        for &i in &patch.product_node_indices {
            let r = mesh.nodes[i][0].hypot(mesh.nodes[i][1]);
            mesh.nodes[i][2] = depth * (1.0 - r / radius).max(0.0);
        }
        mesh.node_normals = vec![[0.0; 3]; mesh.nodes.len()];
        let patch = CompositeDriverPatch::extract(&mesh, region)?;
        // Distributed illustrative force, not a calibrated commercial motor.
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
        let mut candidates = Vec::new();
        for angle_deg in [0.0_f64, 30.0, 60.0, 90.0] {
            let angle = angle_deg.to_radians();
            let plies = [angle, -angle, -angle, angle].map(|angle_rad| DiaphragmPly {
                e1_pa: 135e9,
                e2_pa: 9e9,
                g12_pa: 5e9,
                nu12: 0.28,
                thickness_m: 0.000025,
                angle_rad,
                density_kg_m3: 1600.0,
            });
            let config = CompositeDiaphragmConfig {
                plies: plies.to_vec(),
                reference_direction: [1.0, 0.0, 0.0],
                loss_factor: 0.04,
                fixed_dofs: patch.clamped_rim_dofs.clone(),
                force_per_ampere: force.clone(),
                coil_resistance_ohm: 6.0,
                coil_inductance_h: 0.00005,
            };
            let study = CompositeSpeakerStudy::new(&mesh, region, config.clone(), 343.0, 1.204)?;
            let mut samples = Vec::new();
            let mut objective = 0.0;
            for frequency in frequencies {
                let response = study.solve_frequency(
                    frequency,
                    Complex64::new(1.0, 0.0),
                    &[[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.0, 0.5, 1.0]],
                )?;
                let spl: Vec<_> = response
                    .pressure_rms_pa
                    .iter()
                    .map(|p| 20.0 * (p.norm() / 20e-6).log10())
                    .collect();
                // Illustrative fixed sensitivity target plus off-axis consistency.
                // The target prevents the optimizer from preferring silent designs.
                objective += (spl[0] - 75.0).powi(2) + 0.25 * (spl[1] - spl[2]).powi(2);
                samples.push(
                    json!({"frequency_hz":frequency,"spl_db":spl,"response":response.driver,
                    "exterior_relative_residual":response.exterior_relative_residual}),
                );
            }
            candidates.push(json!({"angle_deg":angle_deg,"objective":objective/3.0,"config":config,"samples":samples}));
        }
        let best = candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a["objective"]
                    .as_f64()
                    .unwrap()
                    .total_cmp(&b["objective"].as_f64().unwrap())
            })
            .unwrap()
            .0;
        cases.push(json!({"driver":name,"radius_m":radius,"depth_m":depth,"best_candidate_index":best,"candidates":candidates}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema_version":1,"fidelity":"bounded linear 3D composite shell + exterior TBEM",
        "material_provenance":"illustrative carbon/epoxy constants; not measured",
        "objective":"mean squared on-axis SPL error to 75 dB at 1 V RMS and azimuthal mismatch penalty",
        "limitations":["coarse demonstration mesh","clamped rim","one active driver","rigid remaining surface","no rear cavity or suspension/motor nonlinearities"],"cases":cases})
        )?
    );
    Ok(())
}
