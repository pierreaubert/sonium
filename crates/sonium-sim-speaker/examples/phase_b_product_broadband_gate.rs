//! Run the retained Phase B6 broadband mesh gate on a saved product candidate.
//!
//! Usage: `cargo run --release -p sonium-sim-speaker --example
//! phase_b_product_broadband_gate -- MODEL.json OUTPUT_DIR [coarse,medium,fine]
//! [--diagnostic-frequency HZ]`.
//! The default mesh sizes are 0.018,0.0179,0.0178 metres with 0,1,2 volume
//! refinement passes. This probe records a
//! gate verdict; it does not promote an optimization candidate. The optional
//! single-frequency run diagnoses a failing solve and cannot pass the gate.

// Rust guideline compliant 2026-10-09

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_sim_speaker::model::LoudspeakerModel;
use sonium_sim_speaker_modeling::{
    BROADBAND_GATE_FREQUENCIES_HZ, BROADBAND_GATE_MAX_ADJACENT_ERROR, MonolithicEvidenceGate,
    ProductBodyFittedMeshLevel, ProductDesignError, ProductInteriorMeshConfig,
    build_body_fitted_sealed_product_interior_mesh_refined,
};

fn mesh_levels(specification: &str) -> Result<Vec<ProductBodyFittedMeshLevel>, Box<dyn Error>> {
    let sizes = specification
        .split(',')
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    if sizes.len() < 3
        || sizes.iter().any(|size| !size.is_finite() || *size <= 0.0)
        || sizes.windows(2).any(|pair| pair[1] >= pair[0])
    {
        return Err(
            "mesh sizes must be at least three positive, strictly decreasing values".into(),
        );
    }
    Ok(sizes
        .into_iter()
        .enumerate()
        .map(|(index, max_element_size_m)| ProductBodyFittedMeshLevel {
            label: format!("mesh-{}", index + 1),
            mesh_config: ProductInteriorMeshConfig {
                max_element_size_m,
                ..ProductInteriorMeshConfig::default()
            },
            volume_refinement_passes: index,
        })
        .collect())
}

fn process_peak_rss_kib() -> Option<usize> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

fn git_output(arguments: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let model_path = PathBuf::from(arguments.next().ok_or("expected MODEL.json OUTPUT_DIR")?);
    let output_dir = PathBuf::from(arguments.next().ok_or("expected MODEL.json OUTPUT_DIR")?);
    let sizes = arguments
        .next()
        .unwrap_or_else(|| "0.018,0.0179,0.0178".to_owned());
    let diagnostic_frequency_hz = match arguments.next().as_deref() {
        Some("--diagnostic-frequency") => Some(
            arguments
                .next()
                .ok_or("expected a frequency after --diagnostic-frequency")?
                .parse::<f64>()?,
        ),
        Some(_) => return Err("unexpected argument; expected --diagnostic-frequency HZ".into()),
        None => None,
    };
    if arguments.next().is_some() || output_dir.exists() {
        return Err("unexpected argument or output directory already exists".into());
    }
    if diagnostic_frequency_hz.is_some_and(|frequency| !frequency.is_finite() || frequency <= 0.0) {
        return Err("diagnostic frequency must be finite and positive".into());
    }
    let frequencies_hz = diagnostic_frequency_hz.map_or_else(
        || BROADBAND_GATE_FREQUENCIES_HZ.to_vec(),
        |frequency| vec![frequency],
    );
    let levels = mesh_levels(&sizes)?;
    let model_bytes = std::fs::read(&model_path)?;
    let model_sha256 = format!("{:x}", Sha256::digest(&model_bytes));
    let model: LoudspeakerModel = serde_json::from_slice(&model_bytes)?;
    let product = model
        .product_design
        .as_ref()
        .ok_or("model has no product design")?;
    std::fs::create_dir_all(&output_dir)?;

    let resolved_meshes = levels
        .iter()
        .map(|level| {
            build_body_fitted_sealed_product_interior_mesh_refined(
                product,
                level.mesh_config,
                level.volume_refinement_passes,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let resolved_mesh_levels = levels
        .iter()
        .zip(&resolved_meshes)
        .map(|(level, mesh)| {
            json!({
                "label": level.label,
                "requested_max_element_size_m": level.mesh_config.max_element_size_m,
                "volume_refinement_passes": level.volume_refinement_passes,
                "maximum_tetrahedron_edge_m": mesh.maximum_tetrahedron_edge_m(),
                "geometry_fingerprint": mesh.geometry_fingerprint,
                "diagnostics": mesh.diagnostics,
            })
        })
        .collect::<Vec<_>>();
    let strictly_refined = resolved_meshes.windows(2).all(|pair| {
        pair[0].geometry_fingerprint != pair[1].geometry_fingerprint
            && pair[0].diagnostics.node_count < pair[1].diagnostics.node_count
            && pair[0].diagnostics.tetrahedron_count < pair[1].diagnostics.tetrahedron_count
            && pair[0].maximum_tetrahedron_edge_m() > pair[1].maximum_tetrahedron_edge_m()
    });

    let started = Instant::now();
    let sweep = if strictly_refined {
        product.solve_body_fitted_monolithic_mesh_convergence_sweep(
            &levels,
            model.simulation.speed_of_sound,
            model.simulation.air_density,
            &frequencies_hz,
            Complex64::new(1.0, 0.0),
        )
    } else {
        Err(ProductDesignError::InvalidReferenceEvidence(
            "resolved body-fitted meshes are not strictly refined".to_owned(),
        ))
    };
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let (passed, failure, maximum_adjacent_errors, far_field_last_step_errors) = match sweep {
        Ok(sweep) => {
            std::fs::write(
                output_dir.join("broadband_mesh_reference.json"),
                serde_json::to_vec_pretty(&sweep)?,
            )?;
            let errors = sweep
                .mesh_convergence
                .iter()
                .map(|ladder| {
                    (
                        ladder.frequency_hz,
                        ladder.maximum_adjacent_observable_error,
                    )
                })
                .collect::<Vec<_>>();
            let far_field_errors = sweep
                .mesh_convergence
                .iter()
                .filter_map(|ladder| {
                    ladder
                        .last_step_far_field_error()
                        .ok()
                        .map(|error| (ladder.frequency_hz, error))
                })
                .collect::<Vec<_>>();
            if diagnostic_frequency_hz.is_some() {
                (
                    false,
                    Some("single-frequency diagnostic cannot pass the broadband gate".to_owned()),
                    errors,
                    far_field_errors,
                )
            } else {
                match sweep.validate_monolithic_product_evidence(
                    MonolithicEvidenceGate::strict_broadband_product(),
                ) {
                    Ok(()) => (true, None, errors, far_field_errors),
                    Err(error) => (false, Some(error.to_string()), errors, far_field_errors),
                }
            }
        }
        Err(error) => (
            false,
            Some(format!("broadband product mesh solve failed: {error}")),
            Vec::new(),
            Vec::new(),
        ),
    };
    let report = json!({
        "kind": "phase_b_product_broadband_gate_probe",
        "schema_version": 1,
        "source_model": model_path,
        "source_model_sha256": model_sha256,
        "mesh_levels": levels,
        "resolved_mesh_levels": resolved_mesh_levels,
        "frequencies_hz": frequencies_hz,
        "diagnostic_only": diagnostic_frequency_hz.is_some(),
        "maximum_adjacent_error_limit": BROADBAND_GATE_MAX_ADJACENT_ERROR,
        "maximum_adjacent_errors": maximum_adjacent_errors,
        "far_field_last_step_errors": far_field_last_step_errors,
        "passed": passed,
        "failure": failure,
        "elapsed_seconds": elapsed_seconds,
        "peak_rss_kib": process_peak_rss_kib(),
        "worktree_revision": git_output(&["rev-parse", "HEAD"]),
        "worktree_clean": git_output(&["status", "--porcelain"]).is_some_and(|status| status.is_empty()),
        "standalone_gate_only": true,
        "candidate_promoted": false,
    });
    std::fs::write(
        output_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !passed {
        return Err("broadband product mesh gate did not pass; see gate_report.json".into());
    }
    Ok(())
}
