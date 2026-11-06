//! Finite-cabinet BEM from every loaded driver and physical port aperture.
//!
//! Network loads remain the explicit lumped self-radiation approximation.
//! This is a one-way field solve, not exterior feedback into the circuit.

// Rust guideline compliant 2026-02-21

use crate::cea2034_output::{
    compute_spinorama_curves, compute_spinorama_metrics, generate_eval_points,
};
use crate::mesh_gen::{
    MeshRegion, SpeakerMesh, refine_planar_surface_mesh, try_generate_loudspeaker_mesh_with_faces,
};
use crate::model::{
    ApertureFace, CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig,
    SimulationConfig, SpeakerMaterial, SpeakerMaterialAssignment, TransferPoint,
};
use crate::simulation::{
    SimulationControl, SimulationResult, SolverConfig,
    run_simulation_with_mesh_frequencies_and_control,
};
use num_complex::Complex64;
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::passive_system::evaluate_passive_system;
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::radiation_result::{
    PassiveRadiationResult, RadiationGeometry, RadiationSource,
};

// Dense bass group-delay and full-band phase grids need more than the earlier
// 128-point demonstration bound. Existing mesh, lane-memory and job-control
// budgets remain in force; bound retained frequency/result arrays separately.
const MAX_RADIATION_FREQUENCIES: usize = 512;

fn complex(pair: [f64; 2]) -> Complex64 {
    Complex64::new(pair[0], pair[1])
}
fn source_index(region: MeshRegion) -> Option<usize> {
    match region {
        MeshRegion::WooferAperture => Some(0),
        MeshRegion::TweeterAperture => Some(1),
        MeshRegion::DriverAperture(index) => Some(index),
        _ => None,
    }
}
fn aperture_areas(mesh: &SpeakerMesh, count: usize) -> Result<Vec<f64>, String> {
    let mut areas = vec![0.0; count];
    for (triangle, region) in mesh.triangles.iter().zip(&mesh.region) {
        if let Some(index) = source_index(*region) {
            if index >= count {
                return Err("mesh contains an unidentified source aperture".into());
            }
            let [a, b, c] = triangle.map(|i| mesh.nodes[i]);
            let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
            let v: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
            areas[index] += 0.5
                * ((u[1] * v[2] - u[2] * v[1]).powi(2)
                    + (u[2] * v[0] - u[0] * v[2]).powi(2)
                    + (u[0] * v[1] - u[1] * v[0]).powi(2))
                .sqrt();
        }
    }
    if areas.iter().any(|a| !a.is_finite() || *a <= 0.0) {
        return Err("physical source has no positive-area mesh aperture".into());
    }
    Ok(areas)
}
fn corrected_pressure(result: &SimulationResult, scale: f64) -> Vec<Vec<[f64; 2]>> {
    (0..result.frequencies.len())
        .map(|f| {
            (0..result.complex_pressure.ncols())
                .map(|p| {
                    let value =
                        result.complex_pressure[[f, p]].conj() * (scale / std::f64::consts::SQRT_2);
                    [value.re, value.im]
                })
                .collect()
        })
        .collect()
}
fn main_lobe_width(spl: &[f64]) -> Option<f64> {
    if spl.len() != 36 || spl.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let threshold = spl[0] - 6.0;
    let crossing = |sign: i32| -> Option<f64> {
        for step in 1..=18 {
            let index = ((sign * step).rem_euclid(36)) as usize;
            let previous = ((sign * (step - 1)).rem_euclid(36)) as usize;
            if spl[index] <= threshold {
                let fraction = (spl[previous] - threshold) / (spl[previous] - spl[index]);
                return Some(((step - 1) as f64 + fraction) * 10.0);
            }
        }
        None
    };
    match (crossing(1), crossing(-1)) {
        (Some(a), Some(b)) => Some(a + b),
        (None, None) => Some(360.0),
        _ => None,
    }
}

/// Solves finite-cabinet radiation with exact per-aperture volume-flow handoff.
///
/// # Errors
/// Rejects missing geometry, unsupported mounts, exceeded mesh budgets,
/// excessive port Mach, failed BEM gates, or inconsistent source flow/superposition.
pub fn evaluate_passive_radiation(
    document: &ProjectDocument,
    study_id: &str,
) -> Result<PassiveRadiationResult, String> {
    evaluate_passive_radiation_with_control(document, study_id, None)
}

/// Runs canonical radiation with caller-owned cancellation and aggregate progress.
///
/// The control's work total is frequencies times one total-field solve plus
/// each requested isolated-source solve. Existing completed units are retained.
///
/// # Errors
/// Returns the same input/solver gates as [`evaluate_passive_radiation`], or cancellation.
pub fn evaluate_passive_radiation_with_control(
    document: &ProjectDocument,
    study_id: &str,
    control: Option<&SimulationControl>,
) -> Result<PassiveRadiationResult, String> {
    match evaluate_prepared(document, study_id, control, false, None)? {
        PreparedOutput::Radiation(result) => Ok(*result),
        PreparedOutput::Preview(_) => {
            Err("Unexpected preview response for a radiation solve".into())
        }
    }
}

/// Runs a campaign with durable search history and cumulative work reservations.
///
/// Each attempt independently prepares its acoustic operator; saved fields and
/// finalist acceptance are never reused. The caller must own the job directory.
///
/// # Errors
/// Rejects mismatched/corrupt checkpoints, exhausted budgets or ordinary solve gates.
pub fn evaluate_passive_radiation_with_checkpoint(
    document: &ProjectDocument,
    study_id: &str,
    control: Option<&SimulationControl>,
    checkpoint: &crate::campaign_checkpoint::CampaignCheckpointFile,
) -> Result<PassiveRadiationResult, String> {
    checkpoint.begin(document, study_id)?;
    match evaluate_prepared(document, study_id, control, false, Some(checkpoint))? {
        PreparedOutput::Radiation(result) => Ok(*result),
        PreparedOutput::Preview(_) => Err("unexpected preview for campaign".into()),
    }
}

enum PreparedOutput {
    Radiation(Box<PassiveRadiationResult>),
    Preview(Box<sonium_speaker_contract::geometry_preview::GeometryPreview>),
}

/// Prepares exactly the radiation surface mesh without assembling/solving BEM.
///
/// # Errors
/// Returns the same input, linear-network and geometry admission failures as a
/// radiation run. Mesh inspection alone is not mesh convergence qualification.
pub fn preview_passive_radiation(
    document: &ProjectDocument,
    study_id: &str,
) -> Result<sonium_speaker_contract::geometry_preview::GeometryPreview, String> {
    match evaluate_prepared(document, study_id, None, true, None)? {
        PreparedOutput::Preview(preview) => Ok(*preview),
        PreparedOutput::Radiation(_) => {
            Err("Unexpected solved field response for a preview".into())
        }
    }
}

fn evaluate_prepared(
    document: &ProjectDocument,
    study_id: &str,
    control: Option<&SimulationControl>,
    preview_only: bool,
    checkpoint: Option<&crate::campaign_checkpoint::CampaignCheckpointFile>,
) -> Result<PreparedOutput, String> {
    if control.is_some_and(SimulationControl::is_cancelled) {
        return Err("speaker simulation cancelled".into());
    }
    document.validate().map_err(|e| e.to_string())?;
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .ok_or("unknown radiation study")?;
    if !study.study.enabled
        || study.study.fidelity != sonium_speaker_contract::FidelityLabel::Distributed
    {
        return Err("passive radiation requires an enabled distributed study".into());
    }
    let Some(StudyInputs::PassiveRadiation {
        crossover_campaign,
        all_switch_states,
        decay,
        system_study_id,
        observation_distance_m,
        reported_distance_m,
        axis_height_m,
        cabinet_specific_impedance_pa_s_per_m,
        mesh_frequency_hz,
        mesh_subdivision_levels,
        max_triangles,
        source_contributions,
    }) = &study.inputs
    else {
        return Err("study requires typed passive radiation settings".into());
    };
    let network = evaluate_passive_system(document, system_study_id)?;
    let count = document.product.drivers.len() + document.product.ports.len();
    if document.product.drivers.len() < 2 || network.points.len() > MAX_RADIATION_FREQUENCIES {
        return Err("current exterior adapter requires at least two actual drivers and at most 512 frequencies".into());
    }
    if network
        .points
        .iter()
        .flat_map(|p| &p.ports)
        .any(|p| p.outlet_mean_peak_mach > 0.05)
    {
        return Err(
            "port peak outlet-average Mach exceeds the 0.05 linear radiation envelope".into(),
        );
    }
    let cabinet = document
        .product
        .cabinet
        .as_ref()
        .ok_or("missing exterior cabinet")?;
    let [width, height, depth] = cabinet.outer_size_m;
    let frequencies: Vec<_> = network.points.iter().map(|p| p.frequency_hz).collect();
    let maximum = *frequencies.last().ok_or("empty network sweep")?;
    let mesh_frequency = mesh_frequency_hz.unwrap_or(maximum);
    let edge = network.sound_speed_m_per_s / (8.0 * mesh_frequency);
    // Conservative admission before meshing; actual triangles are checked too.
    let estimated = 6.0 * 2.0 * (width * height + width * depth + height * depth) / edge.powi(2)
        + 128.0 * count as f64;
    if estimated > *max_triangles as f64 {
        return Err(format!(
            "exterior mesh estimate {estimated:.0} exceeds max_triangles {max_triangles}; use a bounded band or a qualified higher-budget model"
        ));
    }
    let mut sources = Vec::new();
    let mut configurations = Vec::new();
    let mut flows = Vec::new();
    // Placement faces aligned with configurations[2..] (the mesh model's
    // additional drivers). Drivers stay front-facing; ports may sit on
    // the front baffle or the back panel.
    let mut additional_faces: Vec<ApertureFace> = Vec::new();
    for (index, driver) in document.product.drivers.iter().enumerate() {
        let position = driver
            .position_m
            .ok_or_else(|| format!("driver {} has no physical position", driver.id))?;
        if position[2].abs() > 1e-12 || driver.normal != [0.0, 0.0, 1.0] {
            return Err(
                "current cabinet radiation adapter supports front-facing baffle sources only"
                    .into(),
            );
        }
        let area = driver.lumped.sd_m2;
        sources.push(RadiationSource {
            source_id: driver.id.clone(),
            source_kind: "driver".into(),
            mesh_source_index: index,
            nominal_area_m2: area,
            mesh_area_m2: 0.0,
        });
        configurations.push(DriverConfig {
            radius: (area / std::f64::consts::PI).sqrt(),
            x_offset: position[0],
            y_offset: position[1] - height / 2.0,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        });
        if index >= 2 {
            additional_faces.push(ApertureFace::Front);
        }
        flows.push(
            network
                .points
                .iter()
                .map(|p| complex(p.drivers[index].velocity_rms_m_per_s) * area)
                .collect::<Vec<_>>(),
        );
    }
    for (index, port) in document.product.ports.iter().enumerate() {
        let position = port
            .position_m
            .ok_or_else(|| format!("port {} has no physical mouth position", port.id))?;
        // Product frame: front baffle at z=0, cabinet extends to -depth.
        let face = if position[2].abs() <= 1e-9 {
            ApertureFace::Front
        } else if (position[2] + depth).abs() <= 1e-9 {
            ApertureFace::Back
        } else {
            return Err(format!(
                "port {} mouth must lie on the front baffle (z=0) or back panel (z=-depth)",
                port.id
            ));
        };
        additional_faces.push(face);
        let area = std::f64::consts::PI * port.radius_m.powi(2);
        sources.push(RadiationSource {
            source_id: port.id.clone(),
            source_kind: "port".into(),
            mesh_source_index: configurations.len(),
            nominal_area_m2: area,
            mesh_area_m2: 0.0,
        });
        configurations.push(DriverConfig {
            radius: port.radius_m,
            x_offset: position[0],
            y_offset: position[1] - height / 2.0,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        });
        flows.push(
            network
                .points
                .iter()
                .map(|p| complex(p.ports[index].volume_flow_rms_m3_per_s))
                .collect::<Vec<_>>(),
        );
    }
    // Legacy separator admission only: no interior plate is included in BEM.
    let lower = configurations[0].y_offset + configurations[0].radius;
    let upper = configurations[1].y_offset - configurations[1].radius;
    if upper <= lower {
        return Err(
            "exterior adapter currently requires the first two drivers to be vertically separated"
                .into(),
        );
    }
    let mut model = LoudspeakerModel {
        cabinet: CabinetDimensions {
            width,
            height,
            depth,
        },
        woofer: configurations[0].clone(),
        tweeter: configurations[1].clone(),
        additional_drivers: configurations[2..].to_vec(),
        product_design: None,
        separator: SeparatorConfig {
            y_position: (upper + lower) / 2.0,
            thickness: (upper - lower) / 2.0,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment {
            cabinet: SpeakerMaterial::ConstantImpedance {
                specific_impedance: *cabinet_specific_impedance_pa_s_per_m,
            },
            ..SpeakerMaterialAssignment::default()
        },
        simulation: SimulationConfig {
            freq_start: frequencies[0],
            freq_end: maximum,
            freq_points: frequencies.len(),
            speed_of_sound: network.sound_speed_m_per_s,
            air_density: network.air_density_kg_per_m3,
            max_mesh_frequency: Some(mesh_frequency),
        },
    };
    model.validate_with_faces(&additional_faces)?;
    let mesh = try_generate_loudspeaker_mesh_with_faces(&model, &additional_faces)?;
    if mesh.triangles.len() > *max_triangles {
        return Err(format!(
            "actual exterior mesh {} exceeds max_triangles {max_triangles}",
            mesh.triangles.len()
        ));
    }
    let mesh = refine_planar_surface_mesh(&mesh, *mesh_subdivision_levels, *max_triangles)?;
    let areas = aperture_areas(&mesh, count)?;
    for (i, area) in areas.iter().enumerate() {
        sources[i].mesh_area_m2 = *area;
        let transfer = frequencies
            .iter()
            .zip(&flows[i])
            .map(|(&freq, &flow)| {
                let velocity = flow.conj() * (std::f64::consts::SQRT_2 / area);
                TransferPoint {
                    freq,
                    magnitude: velocity.norm(),
                    phase_deg: velocity.arg().to_degrees(),
                }
            })
            .collect();
        if i == 0 {
            model.woofer.transfer_function = Some(transfer);
        } else if i == 1 {
            model.tweeter.transfer_function = Some(transfer);
        } else {
            model.additional_drivers[i - 2].transfer_function = Some(transfer);
        }
    }
    let origin = [0.0, *axis_height_m - height / 2.0, depth / 2.0];
    let points: Vec<_> = generate_eval_points([0.0; 3])
        .into_iter()
        .map(|unit| std::array::from_fn(|i| origin[i] + unit[i] * observation_distance_m))
        .collect();
    // Every observation point must remain outside the cabinet volume.
    if points.iter().any(|p| {
        p[0].abs() <= width / 2.0 && p[1].abs() <= height / 2.0 && p[2].abs() <= depth / 2.0
    }) {
        return Err("receiver sphere intersects the cabinet; increase observation radius".into());
    }
    if preview_only {
        use sonium_speaker_contract::geometry_preview::{GeometryPreview, PreviewPart};
        let mut parts = vec![PreviewPart {
            id: "cabinet".into(),
            label: "Cabinet walls".into(),
            kind: "cabinet".into(),
        }];
        parts.extend(sources.iter().map(|s| PreviewPart {
            id: format!("{}/{}", s.source_kind, s.source_id),
            label: s.source_id.clone(),
            kind: s.source_kind.clone(),
        }));
        let preview=GeometryPreview {interior_fluid:false,schema_version:1,input_hash:format!("{:x}",Sha256::digest(serde_json::to_vec_pretty(document).map_err(|e|e.to_string())?)),model:"one-way finite-cabinet exterior surface mesh".into(),
            requested_study_id:study_id.into(),prepared_study_id:study_id.into(),
            geometry:RadiationGeometry {nodes_m:mesh.nodes.clone(),triangles:mesh.triangles.clone(),source_index:mesh.region.iter().map(|r|source_index(*r)).collect()},
            part_index:mesh.region.iter().map(|r|source_index(*r).map_or(0,|i|i+1)).collect(),parts,
            product_from_mesh_offset_m:Some([0.,height/2.,-depth/2.]),mesh_frequency_hz:Some(mesh_frequency),
            assumptions:vec!["Exact surface mesh prepared by the same path as the one-way radiation solve; no BEM pressure field is computed".into(),
                "Preparation includes the loaded-network/linear-envelope and receiver admission checks".into(),
                "Rigid front/back apertures and cabinet exterior only; no internal panels, lining, bracing, cone breakup, phase plug or resolved port geometry".into(),
                "Triangle inspection is not mesh, angular or physical-speaker qualification".into()]};
        preview.inspect()?;
        return Ok(PreparedOutput::Preview(Box::new(preview)));
    }
    let config = SolverConfig {
        restart: 200,
        recycle_subspace_size: 50,
        // Canonical scientific results check the uncompressed operator at
        // every H-matrix solve, not just the compressed iteration residual.
        verify_exact_hmatrix_residual: true,
        ..SolverConfig::default()
    };
    let mut result = run_simulation_with_mesh_frequencies_and_control(
        &model,
        &mesh,
        &points,
        &config,
        &frequencies,
        control,
    )
    .map_err(|e| e.to_string())?;
    let mut flow_error = 0.0_f64;
    for (f, actual) in result.driver_velocities_bem.iter().enumerate() {
        if actual.len() != count {
            return Err("BEM did not retain every physical source velocity".into());
        }
        for i in 0..count {
            let recovered = actual[i].conj() * (areas[i] / std::f64::consts::SQRT_2);
            let difference = (recovered - flows[i][f]).norm();
            flow_error = flow_error.max(difference / flows[i][f].norm().max(1e-14));
            if difference > 1e-14 + 1e-8 * flows[i][f].norm() {
                return Err("physical source flow was not conserved by mesh handoff".into());
            }
        }
    }
    let correction = observation_distance_m / reported_distance_m;
    let pressure = corrected_pressure(&result, correction);
    let mut contributions = None;
    let mut superposition_error = None;
    let mut unit_fields = Vec::new();
    let mut unit_provenance = Vec::new();
    let mut unit_exact_residuals = 0;
    if *source_contributions || *all_switch_states {
        let mut fields = Vec::new();
        for (source, source_flows) in flows.iter().enumerate().take(count) {
            let mut isolated = model.clone();
            for (i, area) in areas.iter().enumerate().take(count) {
                let driver = if i == 0 {
                    &mut isolated.woofer
                } else if i == 1 {
                    &mut isolated.tweeter
                } else {
                    &mut isolated.additional_drivers[i - 2]
                };
                for value in driver
                    .transfer_function
                    .as_mut()
                    .ok_or("missing source transfer")?
                {
                    if *all_switch_states {
                        // Unit outward RMS volume flow, not a physical operating point.
                        // BEM uses peak exp(-iωt) and the actual polygon aperture area.
                        value.magnitude = if i == source {
                            std::f64::consts::SQRT_2 / area
                        } else {
                            0.0
                        };
                        value.phase_deg = 0.0;
                    } else if i != source {
                        value.magnitude = 0.0;
                    }
                }
            }
            let field = run_simulation_with_mesh_frequencies_and_control(
                &isolated,
                &mesh,
                &points,
                &config,
                &frequencies,
                control,
            )
            .map_err(|e| e.to_string())?;
            let response = corrected_pressure(&field, correction);
            if *all_switch_states {
                for actual in &field.driver_velocities_bem {
                    for (i, velocity) in actual.iter().enumerate() {
                        let recovered = velocity.conj() * (areas[i] / std::f64::consts::SQRT_2);
                        let expected = if i == source { 1.0 } else { 0.0 };
                        if (recovered - Complex64::new(expected, 0.0)).norm() > 1e-10 {
                            return Err("unit-flow basis aperture normalization failed".into());
                        }
                    }
                }
                fields.push(
                    response
                        .iter()
                        .enumerate()
                        .map(|(f, row)| {
                            row.iter()
                                .map(|v| {
                                    let pressure = complex(*v) * source_flows[f];
                                    [pressure.re, pressure.im]
                                })
                                .collect()
                        })
                        .collect(),
                );
                unit_fields.push(response);
                unit_provenance
                    .push(serde_json::to_value(&field.provenance).map_err(|e| e.to_string())?);
                unit_exact_residuals += field.exact_residual_evaluations;
            } else {
                fields.push(response);
            }
        }
        let mut error = 0.0_f64;
        for (f, row) in pressure.iter().enumerate() {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for (p, &expected) in row.iter().enumerate() {
                let sum: Complex64 = fields.iter().map(|s| complex(s[f][p])).sum();
                numerator += (sum - complex(expected)).norm_sqr();
                denominator += complex(expected).norm_sqr();
            }
            error = error.max(numerator.sqrt() / denominator.sqrt().max(1e-14));
        }
        if error > 1e-8 {
            return Err(format!(
                "physical source pressure superposition gate failed: {error}"
            ));
        }
        if *source_contributions {
            contributions = Some(fields);
        }
        superposition_error = Some(error);
    }
    let switch_sweep = if *all_switch_states {
        // The basis lives only within this immutable job. The identity also
        // records every exterior input for future persistent-cache consumers.
        let mut exterior_model = model.clone();
        exterior_model.woofer.transfer_function = None;
        exterior_model.tweeter.transfer_function = None;
        for driver in &mut exterior_model.additional_drivers {
            driver.transfer_function = None;
        }
        let key = serde_json::json!({
            "schema":1,"model":exterior_model,"nodes":mesh.nodes,"triangles":mesh.triangles,
            "regions":mesh.region.iter().map(|r| source_index(*r)).collect::<Vec<_>>(),
            "sources":sources,"frequencies_hz":frequencies,"receivers_m":points,
            "reporting_correction":correction,"solver":config,
            "product_version":env!("CARGO_PKG_VERSION"),
            "adapter_source_sha256":format!("{:x}",Sha256::digest(include_str!("passive_radiation.rs"))),
            "simulation_source_sha256":format!("{:x}",Sha256::digest(include_str!("simulation.rs")))
        });
        let identity = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&key).map_err(|e| e.to_string())?)
        );
        let basis = sonium_speaker_contract::switch_result::PassiveSwitchSweep {
            schema_version:1, operator_identity:identity,
            source_ids:sources.iter().map(|s|s.source_id.clone()).collect(),
            basis_frequency_evaluations:count*frequencies.len(),
            basis_exact_residual_evaluations:unit_exact_residuals,
            pressure_per_volume_flow_pa_s_per_m3:unit_fields,
            source_solver_provenance:unit_provenance,
            reference_superposition_relative_error:superposition_error.ok_or("missing reference superposition check")?,
            states:Vec::new(),
            assumptions:vec!["One immutable exterior geometry, medium, boundary, receiver and frequency grid for every switch state; each loaded network is recomputed".into(),
                "Unit source fields are pressure per outward RMS volume flow, not physically admissible operating levels".into(),
                "One-way self-loaded network; no mutual exterior feedback, panel/cavity/breakup/flow/nonlinear/thermal physics is added".into(),
                "Failed states are retained without curves. Completed means network/linear-envelope checks passed, not physical or mesh qualification".into(),
                "Basis reused within this job only; no persistent or cross-project cache is admitted".into()]
        };
        let mut basis = basis;
        basis.states =
            evaluate_switch_states(document, system_study_id, &frequencies, &basis, control)?;
        Some(basis)
    } else {
        None
    };
    let widths = (0..result.frequencies.len())
        .map(|f| main_lobe_width(&(0..36).map(|p| result.spl[[f, p]]).collect::<Vec<_>>()))
        .collect();
    // SPL receives only the declared reporting correction; the BEM stays at
    // the physical observation radius, preserving near/crossover interference.
    let correction_db = 20.0 * correction.log10();
    for row in 0..result.spl.nrows() {
        for col in 0..result.spl.ncols() {
            result.spl[[row, col]] += correction_db;
        }
    }
    let spinorama = compute_spinorama_curves(&result)?;
    let (score, reason) = match compute_spinorama_metrics(&result) {
        Ok(metrics) => (Some(metrics.preference_score), None),
        Err(error) => (None, Some(error)),
    };
    let on_axis: Vec<_> = pressure.iter().map(|row| row[0]).collect();
    let on_axis_phase = crate::phase_analysis::analyze_phase(
        &result.frequencies,
        &on_axis,
        observation_distance_m / network.sound_speed_m_per_s,
        "Nominal flight time from the front-baffle acoustic-axis point to the physical on-axis receiver; reporting-distance amplitude correction does not change flight time",
        sonium_speaker_contract::phase_result::PhaseSamplingPolicy::default(),
    )?;
    let on_axis_decay = if let Some(config) = decay {
        let dependency = document
            .studies
            .iter()
            .find(|s| s.study.id == *system_study_id)
            .ok_or("missing loaded dependency")?;
        let Some(StudyInputs::PassiveSystem { drive, .. }) = &dependency.inputs else {
            return Err("missing loaded-system drive".into());
        };
        Some(crate::decay_analysis::analyze_decay_with_control(
            &result.frequencies,
            &on_axis,
            drive.voltage_vrms,
            config,
            control,
        )?)
    } else {
        None
    };
    let mut report = PassiveRadiationResult {
        canonical_document_sha256:Some(format!("{:x}",Sha256::digest(serde_json::to_vec(document).map_err(|e|e.to_string())?))),crossover_campaign:None,switch_sweep,schema_version:1,model:"one-way loaded passive network to finite-cabinet multi-aperture BEM".into(),network,
        observation_distance_m:*observation_distance_m,reported_distance_m:*reported_distance_m,axis_height_m:*axis_height_m,
        frequencies_hz:result.frequencies.clone(),mesh_frequency_hz:mesh_frequency,mesh_subdivision_levels:*mesh_subdivision_levels,angle_step_degrees:10,pressure_rms_pa:pressure,source_pressure_rms_pa:contributions,on_axis_phase:Some(on_axis_phase),on_axis_decay,spinorama,
        preference_score:score,preference_unavailable_reason:reason,horizontal_beamwidth_degrees:widths,sources,
        geometry:RadiationGeometry{nodes_m:mesh.nodes,triangles:mesh.triangles,source_index:mesh.region.into_iter().map(source_index).collect()},
        maximum_volume_flow_relative_error:flow_error,maximum_superposition_relative_error:superposition_error,
        solver_provenance:serde_json::to_value(&result.provenance).map_err(|e|e.to_string())?,exact_residual_evaluations:result.exact_residual_evaluations,
        assumptions:vec!["Network uses independent baffled-piston self loads; exterior pressure is not fed back into the passive network".into(),"Rigid piston/port apertures on the front baffle or back panel; no dome breakup, phase plug, grille, internal modes, panel motion, or resolved port flow".into(),"Network frequencies outside its declared lumped geometry bounds require resolved qualification".into(),"Complex pressure is RMS exp(+i omega t); BEM peak exp(-i omega t) is conjugated and divided by sqrt(2)".into(),"10-degree beamwidth is an estimate pending angular and mesh convergence; preference score, if available, covers only the saved frequency band".into()],
    };
    if let Some(sweep) = &report.switch_sweep {
        sweep.validate(&report)?;
    }
    if let Some(plan) = crossover_campaign {
        report.crossover_campaign = Some(crate::crossover_campaign::run_campaign(
            document, study_id, plan, &report, control, checkpoint,
        )?);
    }
    if let (Some(result), Some(plan)) = (&report.crossover_campaign, crossover_campaign) {
        result.validate(plan, document, study_id)?;
    }
    Ok(PreparedOutput::Radiation(Box::new(report)))
}

pub(crate) fn evaluate_switch_states(
    document: &ProjectDocument,
    system_study_id: &str,
    frequencies: &[f64],
    basis: &sonium_speaker_contract::switch_result::PassiveSwitchSweep,
    control: Option<&SimulationControl>,
) -> Result<Vec<sonium_speaker_contract::switch_result::PassiveSwitchState>, String> {
    let mut states = Vec::new();
    use sonium_speaker_contract::switch_result::{PassiveSwitchOutcome, PassiveSwitchState};
    let circuit = document
        .product
        .passive_circuit
        .as_ref()
        .ok_or("missing passive circuit")?;
    for settings in circuit.switch_combinations().map_err(|e| e.to_string())? {
        if control.is_some_and(SimulationControl::is_cancelled) {
            return Err("speaker simulation cancelled".into());
        }
        let mut candidate = document.clone();
        let study = candidate
            .studies
            .iter_mut()
            .find(|s| s.study.id == system_study_id)
            .ok_or("missing loaded dependency")?;
        let Some(StudyInputs::PassiveSystem { switch_states, .. }) = &mut study.inputs else {
            return Err("invalid loaded dependency".into());
        };
        *switch_states = settings.clone();
        let outcome = match evaluate_passive_system(&candidate, system_study_id) {
            Err(reason) => PassiveSwitchOutcome::Failed { reason },
            Ok(network) => {
                if network
                    .points
                    .iter()
                    .flat_map(|p| &p.ports)
                    .any(|p| p.outlet_mean_peak_mach > 0.05)
                {
                    PassiveSwitchOutcome::Failed {reason:"port peak outlet-average Mach exceeds the 0.05 linear radiation envelope".into()}
                } else {
                    let mut fields = vec![vec![[0.0; 2]; 72]; frequencies.len()];
                    for (f, point) in network.points.iter().enumerate() {
                        let flows: Vec<_> = point
                            .drivers
                            .iter()
                            .zip(&document.product.drivers)
                            .map(|(motion, driver)| {
                                complex(motion.velocity_rms_m_per_s) * driver.lumped.sd_m2
                            })
                            .chain(
                                point
                                    .ports
                                    .iter()
                                    .map(|port| complex(port.volume_flow_rms_m3_per_s)),
                            )
                            .collect();
                        for (receiver, value) in fields[f].iter_mut().enumerate() {
                            let pressure: Complex64 = flows
                                .iter()
                                .enumerate()
                                .map(|(source, flow)| {
                                    complex(
                                        basis.pressure_per_volume_flow_pa_s_per_m3[source][f]
                                            [receiver],
                                    ) * flow
                                })
                                .sum();
                            if !pressure.re.is_finite() || !pressure.im.is_finite() {
                                return Err(
                                    "nonfinite pressure in switch response composition".into()
                                );
                            }
                            *value = [pressure.re, pressure.im];
                        }
                    }
                    let spinorama =
                        crate::cea2034_output::compute_spinorama_curves_from_rms_pressure(
                            frequencies,
                            &fields,
                        )?;
                    let widths = fields
                        .iter()
                        .map(|row| {
                            main_lobe_width(
                                &row[..36]
                                    .iter()
                                    .map(|p| 20. * (p[0].hypot(p[1]) / 2e-5).max(1e-30).log10())
                                    .collect::<Vec<_>>(),
                            )
                        })
                        .collect();
                    PassiveSwitchOutcome::Completed {
                        network: Box::new(network),
                        pressure_rms_pa: fields,
                        spinorama,
                        horizontal_beamwidth_degrees: widths,
                    }
                }
            }
        };
        states.push(PassiveSwitchState { settings, outcome });
    }
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn beamwidth_retains_full_coverage_and_interpolates_first_crossings() {
        assert_eq!(main_lobe_width(&[0.0; 36]), Some(360.0));
        let values: Vec<_> = (0..36)
            .map(|i| {
                let angle = (i as f64 * 10.0).min((36 - i) as f64 * 10.0);
                -angle / 10.0
            })
            .collect();
        assert_eq!(main_lobe_width(&values), Some(120.0));
        assert!(main_lobe_width(&[0.0; 35]).is_none());
    }
    #[test]
    fn mesh_area_recovery_uses_each_separate_source_region() {
        let mesh = SpeakerMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 3.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 1, 3]],
            region: vec![MeshRegion::WooferAperture, MeshRegion::DriverAperture(2)],
            node_normals: Vec::new(),
        };
        assert!(
            aperture_areas(&mesh, 3).is_err(),
            "missing physical aperture cannot disappear"
        );
        let mut mesh = mesh;
        mesh.triangles.push([0, 1, 2]);
        mesh.region.push(MeshRegion::TweeterAperture);
        assert_eq!(
            aperture_areas(&mesh, 3).expect("three apertures"),
            vec![1.0, 1.0, 3.0]
        );
    }

    fn rear_port_document(port_z: f64) -> ProjectDocument {
        ProjectDocument::decode(
            &serde_json::json!({"schema_version":2,"name":"rear port preview test","imports":[],
            "product":{"cabinet":{"outer_size_m":[0.22,0.40,0.28],"wall_thickness_m":0.018},
                "drivers":[
                    {"id":"woofer","position_m":[0.,0.12,0.],"normal":[0.,0.,1.],"rear_chamber_id":"box",
                     "lumped":{"re_ohm":6.,"le_h":0.0003,"bl_t_m":5.,"mms_kg":0.01,"cms_m_per_n":0.001,"rms_n_s_per_m":1.,"sd_m2":0.0133,"xmax_m":0.003}},
                    {"id":"tweeter","position_m":[0.,0.30,0.],"normal":[0.,0.,1.],"rear_chamber_id":"box",
                     "lumped":{"re_ohm":6.,"le_h":0.00005,"bl_t_m":2.,"mms_kg":0.0004,"cms_m_per_n":0.0002,"rms_n_s_per_m":0.3,"sd_m2":0.00053,"xmax_m":0.0003}}],
                "chambers":[{"id":"box","volume_m3":0.008}],
                "ports":[{"id":"rear-port","chamber_id":"box","position_m":[0.,0.06,port_z],"radius_m":0.02,"length_m":0.15,"end_correction_m":0.03}],
                "passive_circuit":{"source_nodes":[1,0],"elements":[],"drivers":[{"driver_id":"woofer","nodes":[1,0]},{"driver_id":"tweeter","nodes":[1,0]}],"controls":[]}},
            "studies":[{"study":{"id":"circuit","kind":"enclosure_system","fidelity":"lumped","enabled":true},"inputs":{"type":"passive_system","drive":{"voltage_vrms":1.,"start_hz":30.,"end_hz":60.,"points":3},"switch_states":[]}},
                {"study":{"id":"radiation","kind":"product_radiation","fidelity":"distributed","enabled":true},"inputs":{"type":"passive_radiation","system_study_id":"circuit","observation_distance_m":1.,"reported_distance_m":1.,"axis_height_m":0.30,"cabinet_specific_impedance_pa_s_per_m":3200000.,"mesh_frequency_hz":60.,"max_triangles":20000,"source_contributions":false}}]
            })
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn preview_accepts_rear_port_and_rejects_mid_depth_port() {
        let preview = preview_passive_radiation(&rear_port_document(-0.28), "radiation")
            .expect("rear port preview");
        let mut checked = 0_usize;
        for (triangle, source) in preview
            .geometry
            .triangles
            .iter()
            .zip(&preview.geometry.source_index)
        {
            if *source == Some(2) {
                checked += 1;
                for &node in triangle {
                    assert!(
                        (preview.geometry.nodes_m[node][2] + 0.14).abs() < 1e-12,
                        "port node off back plane"
                    );
                }
            }
        }
        assert!(checked > 0, "rear port aperture missing from preview mesh");
        let err = preview_passive_radiation(&rear_port_document(-0.14), "radiation")
            .expect_err("mid-depth port must fail");
        assert!(err.contains("back"), "expected face error, got: {err}");
    }
}
