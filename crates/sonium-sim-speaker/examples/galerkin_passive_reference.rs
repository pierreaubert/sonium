//! Diagnose five-source Galerkin loading through the actual passive-network gate.
//!
//! Explicit inner-port corrections are required; total legacy corrections are
//! never split automatically or added again to a resolved exterior load.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_bem::core::assembly::galerkin::{
    RadiationConsistentQuadrature, RadiationReferenceLimits, SeparatedPairQuadrature,
};
use sonium_speaker_contract::coherent_pressure::sum_coherent_pressures;

use sha2::{Digest, Sha256};
use sonium_sim_speaker::{
    galerkin_exterior::{GalerkinExteriorOperator, GalerkinExteriorReferenceConfig},
    mesh_gen::{MeshRegion, SpeakerMesh, conform_planar_surface_mesh, refine_planar_surface_mesh},
    passive_radiation::preview_passive_radiation,
};
use sonium_sim_speaker_modeling::{
    AcousticMedium, passive_system::evaluate_passive_system_with_exterior_load,
};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    passive_result::ExteriorAcousticLoadSweep,
};

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PairPolicy {
    far_order: usize,
    minimum_separation_ratio: f64,
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceLimitsInput {
    max_trace_dofs: usize,
    max_panels: usize,
    max_dense_storage_bytes: usize,
}

impl From<ReferenceLimitsInput> for RadiationReferenceLimits {
    fn from(input: ReferenceLimitsInput) -> Self {
        Self {
            max_trace_dofs: input.max_trace_dofs,
            max_panels: input.max_panels,
            max_dense_storage_bytes: input.max_dense_storage_bytes,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=9).contains(&args.len()) {
        return Err("usage: galerkin_passive_reference PROJECT_JSON INNER_PORT_CORRECTIONS_JSON [quadrature_order [planar_level_0_or_1 [radiation_angular_order [graded_policy_json_or_dash [pressure_degree_1_or_2 [separated_pair_policy_json_or_dash [reference_limits_json]]]]]]]".into());
    }
    let raw = std::fs::read(&args[0])?;
    let document = ProjectDocument::decode(std::str::from_utf8(&raw)?)?;
    let corrections: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let port_internal_end_correction_m =
        serde_json::from_value(corrections["corrections_m"].clone())?;
    let order = args
        .get(2)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(7);
    let level = args
        .get(3)
        .map(|s| s.parse::<u8>())
        .transpose()?
        .unwrap_or(0);
    let angular_order = args.get(4).map(|s| s.parse::<usize>()).transpose()?;
    let pressure_degree = args
        .get(6)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    let separated_pairs = args
        .get(7)
        .filter(|s| s.as_str() != "-")
        .map(|path| -> Result<_, Box<dyn std::error::Error>> {
            let policy: PairPolicy = serde_json::from_slice(&std::fs::read(path)?)?;
            Ok(SeparatedPairQuadrature {
                far_order: policy.far_order,
                minimum_separation_ratio: policy.minimum_separation_ratio,
            })
        })
        .transpose()?;
    let reference_limits = args
        .get(8)
        .map(|path| -> Result<_, Box<dyn std::error::Error>> {
            let limits: ReferenceLimitsInput = serde_json::from_slice(&std::fs::read(path)?)?;
            Ok(limits.into())
        })
        .transpose()?;
    if reference_limits.is_some() && angular_order.is_none() {
        return Err("explicit reference limits require shared radiation quadrature".into());
    }
    if separated_pairs.is_some() && angular_order.is_none() {
        return Err("separated pair policy requires shared radiation quadrature".into());
    }
    if !(1..=2).contains(&pressure_degree) || (pressure_degree == 2 && angular_order.is_none()) {
        return Err(
            "pressure degree must be 1 or 2; quadratic traces require shared radiation quadrature"
                .into(),
        );
    }
    if level > 1 {
        return Err("bounded planar level must be 0 or 1".into());
    }
    let (radiation_id, system_id, observation_distance_m, reported_distance_m, axis_height_m) =
        document
            .studies
            .iter()
            .find_map(|s| match &s.inputs {
                Some(StudyInputs::PassiveRadiation {
                    system_study_id,
                    observation_distance_m,
                    reported_distance_m,
                    axis_height_m,
                    ..
                }) => Some((
                    s.study.id.clone(),
                    system_study_id.clone(),
                    *observation_distance_m,
                    *reported_distance_m,
                    *axis_height_m,
                )),
                _ => None,
            })
            .ok_or("project requires a canonical passive radiation study")?;
    let preview = preview_passive_radiation(&document, &radiation_id)?;
    let geometry = preview.geometry;
    let mesh = SpeakerMesh {
        node_normals: vec![[0.; 3]; geometry.nodes_m.len()],
        nodes: geometry.nodes_m,
        triangles: geometry.triangles,
        region: geometry
            .source_index
            .into_iter()
            .map(|s| s.map_or(MeshRegion::CabinetWall, MeshRegion::DriverAperture))
            .collect(),
    };
    let (base, conformity) = conform_planar_surface_mesh(&mesh)?;
    let mesh = refine_planar_surface_mesh(&base, level, 1024)?;
    let (mesh, graded_report) = if let Some(path) = args.get(5).filter(|s| s.as_str() != "-") {
        let config = serde_json::from_slice(&std::fs::read(path)?)?;
        let (mesh, report) =
            sonium_sim_speaker::exterior_refinement::refine_graded_exterior_mesh(&mesh, &config)?;
        (mesh, Some(report))
    } else {
        (mesh, None)
    };
    let system = document
        .studies
        .iter()
        .find(|s| s.study.id == system_id)
        .ok_or("loaded study")?;
    let Some(StudyInputs::PassiveSystem {
        drive,
        frequency_spacing,
        ..
    }) = &system.inputs
    else {
        return Err("invalid loaded study".into());
    };
    let medium = AcousticMedium::standard_air();
    let source_ids: Vec<_> = document
        .product
        .drivers
        .iter()
        .map(|d| d.id.clone())
        .chain(document.product.ports.iter().map(|p| p.id.clone()))
        .collect();
    let mut load = ExteriorAcousticLoadSweep {
        air_density_kg_per_m3: medium.density_kg_per_m3,
        sound_speed_m_per_s: medium.sound_speed_m_per_s,
        source_ids,
        port_internal_end_correction_m,
        points: Vec::new(),
    };
    let cabinet = document
        .product
        .cabinet
        .as_ref()
        .ok_or("receiver grid requires cabinet geometry")?;
    let axis_origin_m = [
        0.,
        axis_height_m - cabinet.outer_size_m[1] / 2.,
        cabinet.outer_size_m[2] / 2.,
    ];
    let observation_positions_m: Vec<_> = (0..72)
        .map(|i| {
            let angle = (i % 36) as f64 * std::f64::consts::TAU / 36.;
            if i < 36 {
                [
                    observation_distance_m * angle.sin(),
                    axis_origin_m[1],
                    axis_origin_m[2] + observation_distance_m * angle.cos(),
                ]
            } else {
                [
                    0.,
                    axis_origin_m[1] + observation_distance_m * angle.sin(),
                    axis_origin_m[2] + observation_distance_m * angle.cos(),
                ]
            }
        })
        .collect();
    let mut receiver_transfers = Vec::new();
    let mut receiver_direct_checks = Vec::new();
    let mut diagnostics = Vec::new();
    let mut outgoing_reference = Vec::new();
    let mut trace_discretization = None;
    let mut trace_fields = Vec::new();
    let mut build_error = None;
    for frequency in frequency_spacing.frequencies(drive)? {
        let result = match angular_order {
            Some(a) if reference_limits.is_some() => {
                GalerkinExteriorOperator::build_radiation_consistent_reference(
                    &mesh,
                    load.source_ids.len(),
                    frequency,
                    medium.density_kg_per_m3,
                    medium.sound_speed_m_per_s,
                    GalerkinExteriorReferenceConfig {
                        pressure_degree,
                        quadrature: RadiationConsistentQuadrature {
                            triangle_order: order,
                            angular_order: a,
                            separated_pairs,
                        },
                        limits: reference_limits.expect("guarded explicit limits"),
                    },
                )
            }
            Some(a) if separated_pairs.is_some() => {
                GalerkinExteriorOperator::build_radiation_consistent_with_pair_quadrature(
                    &mesh,
                    load.source_ids.len(),
                    frequency,
                    medium.density_kg_per_m3,
                    medium.sound_speed_m_per_s,
                    pressure_degree,
                    RadiationConsistentQuadrature {
                        triangle_order: order,
                        angular_order: a,
                        separated_pairs,
                    },
                )
            }
            Some(a) if pressure_degree == 2 => {
                GalerkinExteriorOperator::build_radiation_consistent_quadratic(
                    &mesh,
                    load.source_ids.len(),
                    frequency,
                    medium.density_kg_per_m3,
                    medium.sound_speed_m_per_s,
                    order,
                    a,
                )
            }
            Some(a) => GalerkinExteriorOperator::build_radiation_consistent(
                &mesh,
                load.source_ids.len(),
                frequency,
                medium.density_kg_per_m3,
                medium.sound_speed_m_per_s,
                order,
                a,
            ),
            None => GalerkinExteriorOperator::build(
                &mesh,
                load.source_ids.len(),
                frequency,
                medium.density_kg_per_m3,
                medium.sound_speed_m_per_s,
                order,
            ),
        };
        let operator = match result {
            Ok(operator) => operator,
            Err(reason) => {
                build_error = Some(reason);
                break;
            }
        };
        diagnostics.push(operator.diagnostics().clone());
        if pressure_degree == 2 {
            trace_discretization.get_or_insert_with(||json!({"degree":2,"nodes_m":operator.trace_nodes_m(),"element_dofs":operator.trace_element_dofs().collect::<Vec<_>>()}));
            trace_fields.push(json!({"frequency_hz":frequency,"unit_boundary_pressure_rms_pa":operator.unit_boundary_pressure_rms_pa()}));
        }
        let transfer = operator.receiver_transfer(&load.source_ids, &observation_positions_m)?;
        let reference_flows: Vec<_> = (0..load.source_ids.len())
            .map(|i| {
                [
                    1e-5 * if i % 2 == 0 { 1. } else { -0.6 },
                    1e-6 * (i + 1) as f64,
                ]
            })
            .collect();
        let direct = operator.response(
            &reference_flows
                .iter()
                .map(|p| Complex64::new(p[0], p[1]))
                .collect::<Vec<_>>(),
            &observation_positions_m,
        )?;
        let composed = transfer.compose(&load.source_ids, &reference_flows)?;
        let mut maximum_scaled_error = 0_f64;
        for (actual, expected) in composed.iter().zip(&direct.receiver_pressure_rms_pa) {
            let error = (Complex64::new(actual.pressure_rms_pa[0], actual.pressure_rms_pa[1])
                - expected)
                .norm();
            if error > 1e-20 + 1e-12 * actual.source_magnitude_sum_pa {
                return Err(
                    "receiver basis fails independent direct coherent reconstruction".into(),
                );
            }
            maximum_scaled_error =
                maximum_scaled_error.max(error / actual.source_magnitude_sum_pa.max(1e-30));
        }
        receiver_direct_checks.push(json!({"frequency_hz":frequency,"reference_volume_flows_rms_m3_per_s":reference_flows,
            "direct_receiver_pressure_rms_pa":direct.receiver_pressure_rms_pa.iter().map(|p|[p.re,p.im]).collect::<Vec<_>>(),"maximum_error_relative_to_source_scale":maximum_scaled_error}));
        receiver_transfers.push(transfer);
        if angular_order.is_some() {
            let mut spheres = Vec::new();
            for radius in [200., 400.] {
                let positions: Vec<_> = (0..512)
                    .map(|i| {
                        let z = 1. - 2. * (i as f64 + 0.5) / 512.;
                        let phi = i as f64 * std::f64::consts::PI * (3. - 5_f64.sqrt());
                        [
                            radius * (1. - z * z).sqrt() * phi.cos(),
                            radius * (1. - z * z).sqrt() * phi.sin(),
                            radius * z,
                        ]
                    })
                    .collect();
                let unit_transfer = operator.receiver_transfer(&load.source_ids, &positions)?;
                let unit_fields = unit_transfer.pressure_per_volume_flow_pa_s_per_m3;
                spheres.push(json!({"radius_m":radius,"positions_m":positions,"unit_receiver_pressure_rms_pa_per_m3_s":unit_fields}));
            }
            outgoing_reference.push(json!({"frequency_hz":frequency,"spheres":spheres}));
        }
        load.points.push(operator.load().clone());
    }
    let mut states = Vec::new();
    for settings in document
        .product
        .passive_circuit
        .as_ref()
        .ok_or("passive circuit")?
        .switch_combinations()?
    {
        let mut variant = document.clone();
        let study = variant
            .studies
            .iter_mut()
            .find(|s| s.study.id == system_id)
            .ok_or("loaded study")?;
        if let Some(StudyInputs::PassiveSystem { switch_states, .. }) = &mut study.inputs {
            *switch_states = settings.clone();
        }
        let outcome = match build_error.as_ref().map_or_else(
            || evaluate_passive_system_with_exterior_load(&variant, &system_id, &load),
            |reason| Err(reason.clone()),
        ) {
            Ok(result) => {
                let mut receiver_fields = Vec::new();
                let mut aperture_fields = Vec::new();
                for (i, point) in result.points.iter().enumerate() {
                    let flows: Vec<_> = point
                        .drivers
                        .iter()
                        .zip(&document.product.drivers)
                        .map(|(p, d)| {
                            [
                                p.velocity_rms_m_per_s[0] * d.lumped.sd_m2,
                                p.velocity_rms_m_per_s[1] * d.lumped.sd_m2,
                            ]
                        })
                        .chain(point.ports.iter().map(|p| p.volume_flow_rms_m3_per_s))
                        .collect();
                    let receivers = receiver_transfers[i].compose(&load.source_ids, &flows)?;
                    let z = &load.points[i].impedance_pa_s_per_m3;
                    let aperture_sums = z
                        .iter()
                        .map(|row| {
                            let terms: Vec<_> = row
                                .iter()
                                .zip(&flows)
                                .map(|(h, q)| {
                                    let value =
                                        Complex64::new(h[0], h[1]) * Complex64::new(q[0], q[1]);
                                    [value.re, value.im]
                                })
                                .collect();
                            sum_coherent_pressures(&terms)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    receiver_fields
                        .push(json!({"frequency_hz":point.frequency_hz,"receivers":receivers}));
                    aperture_fields.push(json!({"frequency_hz":point.frequency_hz,"source_ids":load.source_ids,"apertures":aperture_sums}));
                }
                json!({"status":"completed","network":result,"receiver_fields":receiver_fields,"aperture_pressure_diagnostics":aperture_fields})
            }
            Err(reason) => json!({"status":"rejected","reason":reason}),
        };
        states.push(json!({"settings":settings,"outcome":outcome}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version":1,"source_project_sha256":format!("{:x}",Sha256::digest(raw)),"source_project":document,
            "inner_correction_source":corrections,"boundary_condition":"Rigid exterior walls; existing lumped rear chambers and port inertances; no panel, cavity-mode, guide or nonlinear physics",
            "geometry":{"nodes_m":mesh.nodes,"triangles":mesh.triangles,"source_index":mesh.region.iter().map(|r|if let MeshRegion::DriverAperture(i)=r {Some(*i)} else {None}).collect::<Vec<_>>()},"exterior_build_error":build_error,
        "planar_conformity":conformity,"planar_subdivision_level":level,"graded_refinement":graded_report,"load":load,"diagnostics":diagnostics,"states":states,"outgoing_reference":outgoing_reference,
        "receiver_transfers":receiver_transfers,"receiver_direct_checks":receiver_direct_checks,
        "observation_axis_origin_m":axis_origin_m,"observation_distance_m":observation_distance_m,"reported_distance_m":reported_distance_m,
        "receiver_angle_order":"horizontal 0..350 then vertical 0..350 degrees, step 10; pressures at physical observation distance","trace_discretization":trace_discretization,"trace_fields":trace_fields,
            "scope":"Bounded numerical exterior/network coupling diagnostic. Strict reciprocity/passivity/residual/power gates are unchanged. No mesh/angle, full-band, native or measured-speaker qualification."
        }))?
    );
    Ok(())
}
