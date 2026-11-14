//! Export named-patch FEM cavity loading and all unit-flow pressure fields.
//!
//! Uses existing ProductDesign JSON and its Cartesian product interior mesh.
//! The demo is an explicitly assumed two-driver sealed box, not the L150.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_sim_speaker::interior_load::{InteriorAcousticOperator, InteriorFlowSource};
use sonium_sim_speaker_modeling::{
    AcousticMedium, CrossoverBranch, CrossoverNetwork, ProductDesign, ProductDriver,
    ProductInteriorMeshConfig, ProductInteriorPatchKind, build_ported_product_interior_mesh,
    build_sealed_product_interior_mesh, cabinet_design::CabinetDesign,
};

fn pair(z: Complex64) -> [f64; 2] {
    [z.re, z.im]
}

fn demo() -> ProductDesign {
    ProductDesign {
        cabinet: CabinetDesign {
            box_width_m: 0.2,
            box_height_m: 0.3,
            box_depth_m: 0.3,
            port: None,
            ..CabinetDesign::default()
        },
        drivers: [-0.075, 0.075]
            .into_iter()
            .enumerate()
            .map(|(i, y)| ProductDriver {
                id: format!("assumed-driver-{i}"),
                radius_m: 0.04,
                position_m: [0.0, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                force_factor_tm: 6.0,
                coil_resistance_ohm: 6.0,
                coil_reactance_ohm: 0.2,
                mechanical_resistance_n_s_per_m: 1.0,
                mechanical_reactance_n_s_per_m: 0.1,
                crossover_branch: i,
            })
            .collect(),
        crossover: CrossoverNetwork {
            branches: vec![CrossoverBranch::default(); 2],
        },
        waveguide: None,
        structural_acoustic: None,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: interior_load_reference DESIGN_JSON_OR_--demo MAX_ELEMENT_SIZE_M FREQUENCY_HZ...".into());
    }
    let design: ProductDesign = if args[0] == "--demo" {
        demo()
    } else {
        serde_json::from_slice(&std::fs::read(&args[0])?)?
    };
    design.validate()?;
    if design.structural_acoustic.is_some() {
        return Err("rigid interior reference cannot consume structural feedback".into());
    }
    if design.waveguide.is_some() {
        return Err("Cartesian interior example cannot represent a body-fitted waveguide".into());
    }
    let config = ProductInteriorMeshConfig {
        max_element_size_m: args[1].parse()?,
        min_cells_per_axis: 2,
        max_cells_per_axis: 16,
        ..ProductInteriorMeshConfig::default()
    };
    // Bound mesh allocation before invoking the existing builder. Its own
    // feature-resolution/solid-connectivity checks remain authoritative.
    let predicted_nodes = [
        design.cabinet.box_width_m,
        design.cabinet.box_height_m,
        design.cabinet.box_depth_m,
    ]
    .into_iter()
    .map(|length| ((length / config.max_element_size_m).ceil().max(2.0) as usize).saturating_add(1))
    .fold(1usize, usize::saturating_mul);
    if predicted_nodes > 512 {
        return Err("requested background grid exceeds 512-node dense reference bound".into());
    }
    let interior = if design.cabinet.port.is_some() {
        build_ported_product_interior_mesh(&design, config)?
    } else {
        build_sealed_product_interior_mesh(&design, config)?
    };
    let sources: Vec<_> = interior
        .patches
        .iter()
        .filter_map(|p| match p.kind {
            ProductInteriorPatchKind::DriverRear { driver_index } => Some(InteriorFlowSource {
                id: design.drivers[driver_index].id.clone(),
                patch: p.kind,
            }),
            ProductInteriorPatchKind::PortMouth => Some(InteriorFlowSource {
                id: "resolved-port-mouth".into(),
                patch: p.kind,
            }),
            _ => None,
        })
        .collect();
    let medium = AcousticMedium::standard_air();
    let mut points = Vec::new();
    for raw_f in &args[2..] {
        let f = raw_f.parse()?;
        let operator = InteriorAcousticOperator::build(
            &interior,
            &sources,
            f,
            medium.density_kg_per_m3,
            medium.sound_speed_m_per_s,
        )?;
        let mut fields = Vec::new();
        for column in 0..sources.len() {
            let mut q = vec![Complex64::default(); sources.len()];
            q[column] = Complex64::new(1.0, 0.0);
            fields.push(
                operator
                    .pressure(&q)?
                    .into_iter()
                    .map(pair)
                    .collect::<Vec<_>>(),
            );
        }
        points.push(json!({"frequency_hz":f,"impedance_pa_s_per_m3":operator.impedance().iter().map(|row|row.iter().copied().map(pair).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "areas_m2":operator.areas_m2(),"unit_inward_flow_nodal_pressure_pa":fields,"diagnostics":operator.diagnostics()}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version":1,"design":design,"mesh_config":config,"geometry_fingerprint":interior.geometry_fingerprint,
            "medium":{"density_kg_per_m3":medium.density_kg_per_m3,"sound_speed_m_per_s":medium.sound_speed_m_per_s},
            "nodes_m":interior.mesh.nodes.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>(),
            "tetrahedra":interior.mesh.elements.iter().map(|e|&e.nodes).collect::<Vec<_>>(),
            "boundary_faces":interior.mesh.boundaries.iter().map(|b|json!({"nodes":b.nodes,"marker":b.marker})).collect::<Vec<_>>(),
            "patches":interior.patches,"mesh_diagnostics":interior.diagnostics,"sources":sources,"points":points,
            "convention":"RMS exp(+i omega t); positive Qin enters the cavity; p=Z Qin; unit source=1 m3/s RMS",
            "scope":"Rigid lossless connected single-cavity FEM reference. No canonical three-chamber adapter, loaded circuit, exterior or native UI integration. Demo geometry and driver values are assumed. No L150 or full-band qualification."
        }))?
    );
    Ok(())
}
