//! Execute explicit resolved-template refinement cases and retain failed criteria.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::resolved_radiation::diagnose;
use sonium_sim_speaker_modeling::{
    ResolvedAcousticConfig, ResolvedAcousticModel, ResolvedPhysicalMeshSpacing,
};
use sonium_solvers::direct::SparseLuFactorization;
use sonium_speaker_contract::resolved_convergence::{
    self, Case, PhysicalMeshSpacing, Point, SolveInitialization, Specification,
};
use std::io::{Read, Write};

fn emit(value: serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", serde_json::to_string(&value)?);
    std::io::stdout().flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut executable = std::fs::File::open(std::env::current_exe()?)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        let count = executable.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let producer_sha256 = format!("{:x}", hasher.finalize());
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: resolved_pml_convergence SPEC.json")?;
    // A bounded diagnostic specification, not a general model/project reader.
    if std::fs::metadata(&path)?.len() > 1024 * 1024 {
        return Err("Specification exceeds 1 MiB".into());
    }
    let source = std::fs::read_to_string(path)?;
    let spec: Specification = serde_json::from_str(&source)?;
    spec.validate()?;
    let base = ResolvedAcousticConfig {
        physical_mesh_spacing: match spec.physical_mesh_spacing {
            PhysicalMeshSpacing::Uniform => ResolvedPhysicalMeshSpacing::Uniform,
            PhysicalMeshSpacing::Cosine => ResolvedPhysicalMeshSpacing::Cosine,
            PhysicalMeshSpacing::CosineExterior => ResolvedPhysicalMeshSpacing::CosineExterior,
        },
        ..Default::default()
    };
    let source_snapshot = json!({
        "specification_source_json":source,
        "native_template":"ResolvedAcousticConfig::default",
        "operator":"cylindrical_stretched_radius_v1",
        "native_configuration_debug":format!("{base:?}"),
        "crate_version":env!("CARGO_PKG_VERSION"),
        "scope":"Version-pinned synthetic template diagnostic; not an editable product model or hardware qualification.",
    });
    let source_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&source_snapshot)?)
    );
    emit(
        json!({"type":"source","sha256":source_sha256,"producer_sha256":producer_sha256,"source":source_snapshot}),
    )?;
    let velocity = Complex64::new(
        spec.drive_velocity_rms_m_per_s[0],
        spec.drive_velocity_rms_m_per_s[1],
    );
    if velocity.norm() == 0.
        || !velocity.norm().is_finite()
        || !velocity.re.is_finite()
        || !velocity.im.is_finite()
    {
        return Err("Drive must be finite and nonzero".into());
    }
    let mut completed = Vec::new();
    let mut failed = false;
    for controls in spec.cases {
        emit(json!({"type":"case-start","controls":controls}))?;
        let started = std::time::Instant::now();
        let result = (|| -> Result<Case, Box<dyn std::error::Error>> {
            let mut config = ResolvedAcousticConfig {
                cells_per_physical_interval: controls.physical_cells_per_interval,
                pml_cells: controls.pml_cells,
                radial_pml_start_m: controls.pml_start_m,
                upper_pml_start_m: controls.pml_start_m,
                lower_pml_start_m: -controls.pml_start_m,
                radial_pml_thickness_m: controls.pml_thickness_m,
                upper_pml_thickness_m: controls.pml_thickness_m,
                lower_pml_thickness_m: controls.pml_thickness_m,
                ..base.clone()
            };
            config.configure_pml_for_sweep(spec.frequencies_hz[0], controls.target_reflection)?;
            let model = ResolvedAcousticModel::build(config)?;
            let mut points = Vec::new();
            for frequency in &spec.frequencies_hz {
                eprintln!(
                    "{}: {frequency} Hz, {} nodes",
                    controls.id,
                    model.mesh.num_nodes()
                );
                let state = match spec.solve_initialization {
                    SolveInitialization::Native => model.solve_frequency(*frequency, velocity)?,
                    SolveInitialization::SparseLuJacobi => {
                        let system = model.assemble_frequency_system(*frequency, velocity)?;
                        let initial = system.jacobi_sparse_lu_initial_guess()?;
                        model.solve_assembled_with_external_guess(&system, Some(&initial))?
                    }
                    SolveInitialization::SparseLu | SolveInitialization::SparseLuEquilibrated => {
                        let system = model.assemble_frequency_system(*frequency, velocity)?;
                        // Keep strict partial pivoting (threshold 1). Native
                        // preprocessing rescales the same equations; it does
                        // not repair tiny pivots or relax the residual gate.
                        let factor = SparseLuFactorization::factorize_with_preprocessing(
                            &system.matrix,
                            1.,
                            spec.solve_initialization == SolveInitialization::SparseLuEquilibrated,
                        )?;
                        let initial = factor.solve(&system.rhs)?;
                        // The public native entry point checks the exact same
                        // matrix, then retains its original numerical gates.
                        model.solve_assembled_with_external_guess(&system, Some(&initial))?
                    }
                };
                eprintln!(
                    "{}: native residual {:.6e}, iterations {}, selected guess {:?}, direct fallback {}",
                    controls.id,
                    state.solve_diagnostics.relative_residual,
                    state.solve_diagnostics.iterations,
                    state.solve_diagnostics.selected_guess_kind,
                    state.solve_diagnostics.direct_fallback_used
                );
                let load = model.piston_load_impedance(&state);
                let point = Point {
                    frequency_hz: *frequency,
                    load_n_s_per_m: [load.re, load.im],
                    far_field_pressure_rms_pa: [
                        state.far_field_pressure_rms_pa.re,
                        state.far_field_pressure_rms_pa.im,
                    ],
                    input_power_w: state.driver_input_power_w,
                    port_loss_w: state.port_thermal_loss_w,
                    cavity_loss_w: state.cavity_wall_loss_w,
                    linear_relative_residual: state.solve_diagnostics.relative_residual,
                    resolved_power_residual_w: state.power_balance_residual_w,
                    radiation: diagnose(&model, &state)?,
                };
                emit(json!({"type":"point","case_id":controls.id,"point":point}))?;
                points.push(point);
            }
            let case = Case {
                controls: controls.clone(),
                source_sha256: source_sha256.clone(),
                producer_sha256: producer_sha256.clone(),
                mesh_sha256: model.mesh_fingerprint(),
                nodes: model.mesh.num_nodes(),
                drive_velocity_rms_m_per_s: spec.drive_velocity_rms_m_per_s,
                points,
            };
            case.validate()?;
            Ok(case)
        })();
        match result {
            Ok(case) => {
                emit(
                    json!({"type":"case-completed","seconds":started.elapsed().as_secs_f64(),"case":case}),
                )?;
                completed.push(case);
            }
            Err(error) => {
                failed = true;
                emit(
                    json!({"type":"case-failed","case_id":controls.id,"error":error.to_string()}),
                )?;
            }
        }
    }
    for ladder in spec.ladders {
        let cases = ladder
            .case_ids
            .iter()
            .map(|id| {
                completed
                    .iter()
                    .find(|case| case.controls.id == *id)
                    .cloned()
                    .ok_or("Missing completed ladder case")
            })
            .collect::<Result<Vec<_>, _>>();
        let assessment = cases.map_err(String::from).and_then(|cases| {
            resolved_convergence::assess(ladder.axis, &cases, spec.criteria.clone())
        });
        match assessment {
            Ok(value) => {
                emit(json!({"type":"assessment","ladder_id":ladder.id,"assessment":value}))?
            }
            Err(error) => {
                failed = true;
                emit(json!({"type":"assessment-failed","ladder_id":ladder.id,"error":error}))?;
            }
        }
    }
    if failed {
        return Err(
            "One or more convergence cases/assessments failed; original events retained".into(),
        );
    }
    Ok(())
}
