//! Canonical product motor studies executed with the shared field solver.
//!
//! Every wire input is explicitly lowered; the app never links FEM or supplies
//! substituted defaults. Original fields remain exact, including fresh coarse
//! initialization. Reported algebraic checks do not imply independent spatial,
//! domain, material or hardware qualification.

// Rust guideline compliant 2026-10-09
use crate::dual_coil::Polarity;
use crate::dual_gap_motor::{self as field, nonlinear};
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::motor_field as wire;

#[path = "motor_field_job.rs"]
mod job;
#[doc(inline)]
pub use job::execute_staged;

#[path = "motor_field_output.rs"]
mod output;
#[doc(inline)]
pub use output::{PreparedOutput, prepare_output};

fn bounds(b: wire::Bounds) -> field::Bounds {
    let wire::Bounds { radius_m, axial_m } = b;
    field::Bounds { radius_m, axial_m }
}
fn region(r: &wire::Region) -> field::Region {
    let wire::Region {
        name,
        bounds: b,
        relative_permeability,
        remanence_rz_t,
    } = r;
    field::Region {
        name: name.clone(),
        bounds: bounds(*b),
        relative_permeability: *relative_permeability,
        remanence_rz_t: *remanence_rz_t,
    }
}
fn winding(w: &wire::Winding) -> field::Winding {
    let wire::Winding {
        bounds: b,
        turns,
        orientation,
    } = w;
    field::Winding {
        bounds: bounds(*b),
        turns: *turns,
        orientation: match orientation {
            wire::WindingDirection::Forward => Polarity::Forward,
            wire::WindingDirection::Reversed => Polarity::Reversed,
        },
    }
}
/// Resolve and execute a typed product-owned motor study with no legacy lowering.
///
/// Domain and mesh admission, fresh coarse initialization, fine Newton and both
/// incremental systems use the same APIs as the headless qualification path.
/// Constant-permeability selection explicitly leaves retained B–H tables inactive.
///
/// # Errors
/// Rejects invalid/disabled/wrong-family studies, source mismatches, failed FEM
/// admission/solves/closure or serialization failures. No result is fabricated.
pub fn execute(document: &ProjectDocument, study_id: &str) -> Result<wire::ResultData, String> {
    let mut bytes = Vec::new();
    let artifact = execute_to_writer(document, study_id, &mut bytes)?;
    let field_json = String::from_utf8(bytes).map_err(|e| e.to_string())?;
    wire::ResultData::from_original(artifact.metadata, field_json).map_err(|e| e.to_string())
}

/// Stream complete original fields to caller-owned storage without an inline string.
///
/// The scientific extraction and display samples are identical to `execute`.
/// The returned manifest retains every metadata field, exact original digest and
/// byte count. Callers must validate stored bytes before publishing a reference;
/// failed writes must never become completed results. Existing payload caps stay
/// unchanged; this API uses the separate bounded scientific-field artifact.
///
/// # Errors
/// Returns ordinary motor execution/admission failures, bounded-output errors or
/// storage/serialization failures. No original state is downsampled or omitted.
pub fn execute_to_writer(
    document: &ProjectDocument,
    study_id: &str,
    writer: &mut impl std::io::Write,
) -> Result<sonium_speaker_contract::motor_field_artifact::Artifact, String> {
    let started = std::time::Instant::now();
    document.validate().map_err(|e| e.to_string())?;
    let entry = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("enabled motor study not found")?;
    let Some(StudyInputs::MotorField { study }) = &entry.inputs else {
        return Err("study is not a canonical motor field".into());
    };
    let motor = document
        .product
        .motors
        .iter()
        .find(|m| m.id == study.motor_id)
        .ok_or("physical motor not found")?;
    let wire::Definition {
        id: _,
        driver_id: _,
        provenance: _,
        geometry,
        materials,
    } = motor;
    let wire::Geometry { regions, windings } = geometry;
    let [first, second] = windings.as_slice() else {
        return Err(
            "static field executor requires exactly two windings; no source is truncated".into(),
        );
    };
    let wire::Study {
        motor_id: _,
        material_model,
        bias_current_a,
        domain,
        resolution,
        config,
    } = study;
    let wire::Domain {
        outer_radius_m,
        axial_domain_m,
    } = *domain;
    let geometry = field::Geometry {
        outer_radius_m,
        axial_domain_m,
        regions: regions.iter().map(region).collect(),
        windings: [winding(first), winding(second)],
    };
    let wire::Resolution {
        maximum_cell_size_m,
        subdivisions_per_strip,
        maximum_nodes,
        quadrature_order,
        maximum_quadrature_states,
    } = *resolution;
    let resolution = field::Resolution {
        maximum_cell_size_m,
        subdivisions_per_strip,
        maximum_nodes,
        quadrature_order,
        maximum_quadrature_states,
    };
    let wire::SolverConfig {
        continuation_steps,
        maximum_iterations,
        maximum_backtracks,
        exterior_grading_length_m,
        bias_initialization_subdivisions,
    } = *config;
    let config = nonlinear::Config {
        continuation_steps,
        maximum_iterations,
        maximum_backtracks,
        exterior_grading_length_m,
        bias_initialization_subdivisions,
    };
    let active_materials = match material_model {
        wire::MaterialModel::RegionPermeability => Vec::new(),
        wire::MaterialModel::DeclaredBhCurves => materials
            .iter()
            .map(|m| {
                let wire::Material {
                    region,
                    bh_points_t_a_per_m,
                    provenance,
                    assumed_extension_from_b_t: _,
                } = m;
                nonlinear::Material {
                    region: region.clone(),
                    bh_points_t_a_per_m: bh_points_t_a_per_m.clone(),
                    provenance: provenance.clone(),
                }
            })
            .collect(),
    };
    let extracted = nonlinear::extract(
        &geometry,
        resolution,
        &active_materials,
        *bias_current_a,
        config,
    )
    .map_err(|e| e.to_string())?;
    let parameters = wire::Parameters {
        lorentz_force_factor_tm: extracted.lorentz_force_factor_tm,
        bias_flux_linkage_wb: extracted.bias_flux_linkage_wb,
        differential_inductance_h: extracted.differential_inductance_h,
    };
    let algebraic_checks = wire::AlgebraicChecks {
        true_relative_residuals: [
            extracted.bias.true_relative_residual,
            extracted.unit_current[0].true_relative_residual,
            extracted.unit_current[1].true_relative_residual,
        ],
        bias_work_relative_defect: extracted.bias.work_relative_defect,
        incremental_energy_relative_defects: std::array::from_fn(|i| {
            extracted.unit_current[i].energy_relative_defect
        }),
        reciprocity_relative_defect: extracted.reciprocity_relative_defect,
    };
    let mut output = sonium_speaker_contract::motor_field_artifact::FieldWriter::new(writer);
    serde_json::to_writer(&mut output, &extracted).map_err(|e| e.to_string())?;
    let (_, field_sha256, field_bytes) = output.finish().map_err(|e| e.to_string())?;
    let sampled = sonium_speaker_contract::motor_field_view::from_fields(
        motor,
        study,
        &field_sha256,
        &extracted.positions_rz_m,
        &extracted.triangles,
        &extracted.element_markers,
        [
            &extracted.bias.potential_atheta_tm,
            &extracted.unit_current[0].potential_atheta_tm_per_a,
            &extracted.unit_current[1].potential_atheta_tm_per_a,
        ],
    );
    let (field_view, field_view_error) = match sampled {
        Ok(view) => (Some(view), None),
        Err(error) => (None, Some(error.chars().take(4096).collect())),
    };
    let metadata = wire::Metadata {
        field_view,
        field_view_error,
        format: wire::RESULT_FORMAT.into(),
        schema_version: 1,
        actual_backend: "cpu".into(),
        precision: "f64".into(),
        elapsed_s: started.elapsed().as_secs_f64(),
        motor: motor.clone(),
        study: study.clone(),
        source_sha256: wire::source_sha256(motor, study).map_err(|e| e.to_string())?,
        field_sha256,
        mesh_nodes: extracted.positions_rz_m.len(),
        mesh_triangles: extracted.triangles.len(),
        parameters,
        algebraic_checks,
    };
    sonium_speaker_contract::motor_field_artifact::Artifact::new(metadata, field_bytes)
}
