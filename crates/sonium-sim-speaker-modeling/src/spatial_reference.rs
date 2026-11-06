//! Whole-speaker companion execution and original spatial reference field exports.

// Rust guideline compliant 2026-10-09

use crate::{
    axisymmetric_linear::AxisymmetricLinearModel,
    conventions::StudyMetadata,
    field_export::{SpeakerFieldBundle, SpeakerFieldExporter, SpeakerPvdCollection, field_names},
    resolved_acoustics::ResolvedAcousticModel,
    spatial_coupling::{Motion, System, source::Source},
};
use num_complex::Complex64 as C;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_fem::{
    basis::PolynomialDegree,
    spaces::{FunctionSpace, H1Space},
};
use sonium_speaker_contract::spatial_source::Policy;
use sonium_speaker_contract::{spatial_reference as wire, studio_whole::RadiationDiagnostic};
use std::{
    error::Error,
    path::{Path, PathBuf},
};

fn pair(z: C) -> [f64; 2] {
    [z.re, z.im]
}
fn map(m: &crate::spatial_coupling::trace::Mortar) -> serde_json::Value {
    json!({"source_nodes":m.source().nodes(),"source_radii_m":m.source().radii_m(),
        "source_axial_m":m.source().axial_position_m(),"target_nodes":m.target().nodes(),
        "target_radii_m":m.target().radii_m(),"target_axial_m":m.target().axial_position_m(),
        "entries":m.entries(),"area_m2":m.mapped_area_m2()})
}
/// Solve both coupling models on the original whole-speaker source and resolved mesh.
///
/// Runs sequentially under the owning worker's resource policy. Saves original
/// equations/fields and distinct field collections; no scalar fixed-point state
/// is substituted for a spatial state. Failed radiation observations are retained.
///
/// # Errors
/// Rejects unsupported traces, failed strict solves, artifact I/O failures or
/// invalid observations. The existing total coupled direct-node cap is preserved.
pub fn export(
    source: &AxisymmetricLinearModel,
    fluid: &ResolvedAcousticModel,
    frequencies: &[f64],
    voltage: f64,
    output: &Path,
    progress: impl FnMut(usize, usize, f64),
) -> Result<(wire::Report, Vec<PathBuf>), Box<dyn Error>> {
    export_with_source(
        source,
        fluid,
        frequencies,
        voltage,
        output,
        Policy::LegacyP1,
        progress,
    )
}

/// Execute the explicit interpolation/force policy with complete original fields.
///
/// Consistent P1 and P2 share marked-coil force density and order-five operators.
/// Legacy execution keeps its original assembly/export arithmetic and file schema.
///
/// # Errors
/// Rejects unsupported sources, strict solve failures, invalid bounds and artifact I/O.
pub fn export_with_source(
    source: &AxisymmetricLinearModel,
    fluid: &ResolvedAcousticModel,
    frequencies: &[f64],
    voltage: f64,
    output: &Path,
    policy: Policy,
    mut progress: impl FnMut(usize, usize, f64),
) -> Result<(wire::Report, Vec<PathBuf>), Box<dyn Error>> {
    if source
        .structural_mesh
        .elements
        .iter()
        .any(|cell| !crate::axisymmetric_linear::MOVING_ASSEMBLY_MARKERS.contains(&cell.marker))
    {
        return Err(
            "Spatial operating metrics require the existing all-moving structural template".into(),
        );
    }
    let mut report = wire::Report {
        schema_version: if policy.is_legacy() { 3 } else { 4 },
        source: None,
        voltage_rms_v: voltage,
        qualification: "unqualified".into(),
        acoustic_mesh_sha256: fluid.mesh_fingerprint(),
        source_config: format!("{:?}", source.config),
        acoustic_config: format!("{:?}", fluid.config),
        points: Vec::new(),
    };
    let mut files = Vec::new();
    let degree = if policy.degree() == 2 {
        PolynomialDegree::P2
    } else {
        PolynomialDegree::P1
    };
    let consistent = if policy.is_legacy() {
        None
    } else {
        Some(Source::new(source, degree)?)
    };
    let coordinates = consistent.as_ref().map_or_else(
        || {
            source
                .structural_mesh
                .nodes
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect::<Vec<_>>()
        },
        |s| s.coordinates().to_vec(),
    );
    let cells = H1Space::new(degree).local_to_global_all(&source.structural_mesh);
    if let Some(original) = &consistent {
        let triplet = |a: &sonium_fem::assembly::TripletMatrix<f64>| json!({"rows":a.num_rows,"cols":a.num_cols,"row_indices":a.rows,"col_indices":a.cols,"values":a.values});
        let raw = serde_json::to_vec(
            &json!({"schema_version":1,"degree":policy.degree(),"policy":policy,"quadrature_order":5,
            "motor_force":"uniform marked-coil volume density, consistent full-2pi-r integration","bias_bl_tm":source.magnetic_bias.distributed_bl_tm,
            "mesh":{"nodes":source.structural_mesh.nodes.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>(),
                "elements":source.structural_mesh.elements.iter().map(|e|json!({"nodes":e.nodes,"marker":e.marker})).collect::<Vec<_>>()},
            "dof_coordinates":coordinates,"interpolation_cells":cells,"constraints":original.constraints(),
            "mass":triplet(original.mass()),"motor":triplet(original.motor()),
            "regions":original.regions().iter().map(|(marker,k)|json!({"marker":marker,"stiffness":triplet(k)})).collect::<Vec<_>>()}),
        )?;
        let source_file = "spatial-source.json";
        let path = output.join(source_file);
        std::fs::write(&path, &raw)?;
        files.push(path);
        report.source = Some(sonium_speaker_contract::spatial_source::Source {
            policy,
            degree: policy.degree(),
            geometry_nodes: source.structural_mesh.num_nodes(),
            geometry_sha256: crate::whole_speaker::structural_discretization(source).mesh_sha256,
            interpolation_nodes: coordinates.len(),
            cells: cells.len(),
            source_file: source_file.into(),
            source_sha256: format!("{:x}", Sha256::digest(&raw)),
        });
    }
    let distributed = if policy.degree() == 2 {
        wire::Motion::DistributedP2
    } else {
        wire::Motion::DistributedP1
    };
    let mut collections = Vec::new();
    for motion in [distributed, wire::Motion::FaceAverage] {
        for domain in ["solid", "acoustic"] {
            let path = output.join(format!("{}-{domain}.pvd", motion.stem()));
            collections.push(SpeakerPvdCollection::new(&path)?);
            files.push(path);
        }
    }
    for (index, &frequency) in frequencies.iter().enumerate() {
        for (m, motion) in [distributed, wire::Motion::FaceAverage]
            .into_iter()
            .enumerate()
        {
            let model = match motion {
                wire::Motion::DistributedP1 => Motion::DistributedP1,
                wire::Motion::DistributedP2 => Motion::DistributedP2,
                wire::Motion::FaceAverage => Motion::FaceAverage,
            };
            let system = if let Some(source) = &consistent {
                System::assemble_source(source, fluid, frequency, C::new(voltage, 0.), model)?
            } else {
                System::assemble(source, fluid, frequency, C::new(voltage, 0.), model)?
            };
            let solution = system.solve()?;
            let acoustic = system.acoustics(fluid, &solution)?;
            let omega = std::f64::consts::TAU * frequency;
            let radiation = RadiationDiagnostic::evaluate(
                10_f64.max(20. * fluid.config.fluid.speed_of_sound / omega),
                acoustic.sphere_power_32_w,
                acoustic.sphere_power_64_w,
                acoustic.normal_work_w,
                [
                    solution.acoustic_input_power_w,
                    acoustic.port_loss_w,
                    acoustic.cavity_loss_w,
                    acoustic.reaction_power_w,
                ],
            )?;
            let equations_file = format!("{}-equations-{index:04}.json", motion.stem());
            let mut x = solution.pressure_rms_pa.clone();
            x.extend(solution.displacement_rz_m.iter().flatten().copied());
            x.push(solution.current_rms_a);
            let a = system.matrix();
            let path = output.join(&equations_file);
            let mut equations = json!({"schema_version":1,"frequency_hz":frequency,
                "motion":motion,"voltage_rms_v":[voltage,0.],"density_kg_per_m3":fluid.config.fluid.density,
                "fluid_dofs":system.fluid_dofs(),"solid_dofs":system.solid_dofs(),
                "acoustic_mesh_sha256":report.acoustic_mesh_sha256,
                "matrix":{"rows":a.num_rows,"row_ptrs":a.row_ptrs,"col_indices":a.col_indices,"values":a.values.iter().map(|v|pair(*v)).collect::<Vec<_>>()},
                "rhs":system.rhs().iter().map(|v|pair(*v)).collect::<Vec<_>>(),"x":x.iter().map(|v|pair(*v)).collect::<Vec<_>>(),
                "front":map(system.front()),"rear":map(system.rear())});
            if consistent.is_some() {
                equations["summary"] = json!({"degree":policy.degree(),"frequency_hz":frequency,"motion":motion,"fluid_dofs":system.fluid_dofs(),"solid_dofs":system.solid_dofs(),"current_rms_a":pair(solution.current_rms_a)});
            }
            std::fs::write(&path, serde_json::to_vec(&equations)?)?;
            files.push(path);
            let mut solid_fields = SpeakerFieldBundle::new();
            solid_fields.add_point_complex_vector(
                field_names::DISPLACEMENT,
                solution
                    .displacement_rz_m
                    .iter()
                    .map(|v| [v[0], C::default(), v[1]])
                    .collect(),
            )?;
            solid_fields.add_point_complex_vector(
                field_names::VELOCITY,
                solution
                    .velocity_rz_m_per_s
                    .iter()
                    .map(|v| [v[0], C::default(), v[1]])
                    .collect(),
            )?;
            let mut acoustic_fields = SpeakerFieldBundle::new();
            acoustic_fields.add_point_complex_scalar(
                field_names::ACOUSTIC_PRESSURE,
                solution.pressure_rms_pa.clone(),
            )?;
            for (d, (mesh, fields)) in [
                (&source.structural_mesh, &solid_fields),
                (&fluid.mesh, &acoustic_fields),
            ]
            .into_iter()
            .enumerate()
            {
                let mut metadata = StudyMetadata::new(
                    "unqualified axisymmetric two-face spatial coupling reference",
                );
                metadata.frequency_hz = Some(frequency);
                metadata.drive_voltage_rms_v = Some(voltage);
                metadata.reference_case = Some(format!(
                    "{}; original whole-speaker source and resolved mesh; no convergence certificate",
                    motion.stem()
                ));
                let mut exporter = SpeakerFieldExporter::new(mesh, metadata, fields)
                    .with_coordinate_system(
                        sonium_speaker_contract::studio_field::CoordinateSystem::AxisymmetricRz,
                    );
                if consistent.is_some() {
                    exporter = exporter.with_f64_fields();
                    if d == 0 && policy.degree() == 2 {
                        exporter = exporter.with_quadratic_interpolation(&coordinates, &cells);
                    }
                }
                let snapshot = collections[2 * m + d].push(&exporter)?;
                files.extend([snapshot.vtu_path, snapshot.metadata_path]);
            }
            report.points.push(wire::Point {
                continuous_peak: if consistent.is_some() {
                    Some(sonium_speaker_contract::field_peak::bound(
                        policy.degree(),
                        &cells,
                        &coordinates,
                        &solution
                            .displacement_rz_m
                            .iter()
                            .map(|u| pair(u[1]))
                            .collect::<Vec<_>>(),
                        Default::default(),
                    )?)
                } else {
                    None
                },
                frequency_hz: frequency,
                motion,
                fluid_dofs: system.fluid_dofs(),
                solid_dofs: system.solid_dofs(),
                current_rms_a: pair(solution.current_rms_a),
                original_block_residuals: [
                    solution.residuals.fluid,
                    solution.residuals.solid,
                    solution.residuals.electrical,
                ],
                structural_work_w: solution.interface_work.structural_complex_w,
                acoustic_work_w: solution.interface_work.acoustic_complex_w,
                electrical_input_w: solution.electrical_input_power_w,
                electrical_loss_w: solution.electrical_loss_w,
                solid_loss_w: solution.solid_loss_w,
                acoustic_input_w: solution.acoustic_input_power_w,
                weak_input_w: acoustic.weak_input_power_w,
                port_loss_w: acoustic.port_loss_w,
                cavity_loss_w: acoustic.cavity_loss_w,
                far_field_pressure_rms_pa: acoustic.far_field_pressure_rms_pa,
                radiation,
                equations_file,
                operating: Some(
                    sonium_speaker_contract::spatial_operating::Operating::from_state(
                        voltage,
                        pair(solution.current_rms_a),
                        &solution
                            .displacement_rz_m
                            .iter()
                            .map(|u| pair(u[1]))
                            .collect::<Vec<_>>(),
                    )?,
                ),
            });
            progress(report.points.len(), 2 * frequencies.len(), frequency);
        }
    }
    for collection in collections {
        collection.finish()?;
    }
    Ok((report, files))
}
