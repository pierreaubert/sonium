//! Run the retained Phase B6 broadband mesh gate on a saved product candidate.
//!
//! Usage: `cargo run --release -p sonium-sim-speaker --example
//! phase_b_product_broadband_gate -- MODEL.json OUTPUT_DIR [coarse,medium,fine]
//! [--volume-targets coarse,medium,fine] [--diagnostic-frequency HZ]
//! [--gmsh-meshes coarse.msh,medium.msh,fine.msh] [--diagnostic-mesh INDEX]
//! [--fem-degree p1|p2|p3]`.
//! The default mesh sizes are 0.030,0.025,0.020 metres with 0,1,2 volume
//! refinement passes. This probe records a
//! gate verdict; it does not promote an optimization candidate. The optional
//! single-frequency or single-mesh run diagnoses a failing solve and cannot
//! pass the gate.

// Rust guideline compliant 2026-10-09

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_fem::basis::PolynomialDegree;
use sonium_sim_speaker::model::LoudspeakerModel;
#[cfg(feature = "gmsh")]
use sonium_sim_speaker_modeling::load_body_fitted_sealed_product_interior_gmsh;
use sonium_sim_speaker_modeling::{
    BROADBAND_GATE_FREQUENCIES_HZ, BROADBAND_GATE_MAX_ADJACENT_ERROR, MonolithicEvidenceGate,
    ProductBodyFittedMeshLevel, ProductDesignError, ProductInteriorMeshConfig,
    build_body_fitted_sealed_product_interior_mesh_refined,
};

fn mesh_levels(
    specification: &str,
    volume_targets: Option<&str>,
) -> Result<Vec<ProductBodyFittedMeshLevel>, Box<dyn Error>> {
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
    let targets = volume_targets
        .map(|specification| {
            specification
                .split(',')
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    if targets.as_ref().is_some_and(|targets| {
        targets.len() != sizes.len()
            || targets.iter().any(|edge| !edge.is_finite() || *edge <= 0.0)
            || targets.windows(2).any(|pair| pair[1] >= pair[0])
    }) {
        return Err("volume targets must match mesh sizes and strictly decrease".into());
    }
    Ok(sizes
        .into_iter()
        .enumerate()
        .map(|(index, max_element_size_m)| ProductBodyFittedMeshLevel {
            label: format!("mesh-{}", index + 1),
            mesh_config: ProductInteriorMeshConfig {
                max_element_size_m,
                volume_target_edge_m: targets.as_ref().map(|values| values[index]),
                ..ProductInteriorMeshConfig::default()
            },
            volume_refinement_passes: if targets.is_some() { 0 } else { index },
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
    let mut arguments = std::env::args().skip(1).peekable();
    let model_path = PathBuf::from(arguments.next().ok_or("expected MODEL.json OUTPUT_DIR")?);
    let output_dir = PathBuf::from(arguments.next().ok_or("expected MODEL.json OUTPUT_DIR")?);
    let sizes = arguments
        .next_if(|argument| !argument.starts_with("--"))
        .unwrap_or_else(|| "0.030,0.025,0.020".to_owned());
    let mut diagnostic_frequency_hz = None;
    let mut diagnostic_mesh = None;
    let mut volume_targets = None;
    let mut gmsh_meshes = None;
    let mut fem_degree = None;
    while let Some(flag) = arguments.next() {
        match flag.as_str() {
            "--diagnostic-frequency" if diagnostic_frequency_hz.is_none() => {
                diagnostic_frequency_hz = Some(
                    arguments
                        .next()
                        .ok_or("expected a frequency after --diagnostic-frequency")?
                        .parse::<f64>()?,
                );
            }
            "--diagnostic-mesh" if diagnostic_mesh.is_none() => {
                diagnostic_mesh = Some(
                    arguments
                        .next()
                        .ok_or("expected a one-based mesh index after --diagnostic-mesh")?
                        .parse::<usize>()?,
                );
            }
            "--volume-targets" if volume_targets.is_none() => {
                volume_targets = Some(
                    arguments
                        .next()
                        .ok_or("expected comma-separated edges after --volume-targets")?,
                );
            }
            "--gmsh-meshes" if gmsh_meshes.is_none() => {
                gmsh_meshes = Some(
                    arguments
                        .next()
                        .ok_or("expected comma-separated paths after --gmsh-meshes")?
                        .split(',')
                        .map(PathBuf::from)
                        .collect::<Vec<_>>(),
                );
            }
            "--fem-degree" if fem_degree.is_none() => {
                fem_degree = Some(match arguments.next().as_deref() {
                    Some("p1") => PolynomialDegree::P1,
                    Some("p2") => PolynomialDegree::P2,
                    Some("p3") => PolynomialDegree::P3,
                    _ => return Err("expected p1, p2 or p3 after --fem-degree".into()),
                });
            }
            _ => return Err(format!("unexpected or duplicate argument: {flag}").into()),
        }
    }
    if output_dir.exists() {
        return Err("output directory already exists".into());
    }
    if diagnostic_frequency_hz.is_some_and(|frequency| !frequency.is_finite() || frequency <= 0.0) {
        return Err("diagnostic frequency must be finite and positive".into());
    }
    let frequencies_hz = diagnostic_frequency_hz.map_or_else(
        || BROADBAND_GATE_FREQUENCIES_HZ.to_vec(),
        |frequency| vec![frequency],
    );
    if gmsh_meshes.is_some() && volume_targets.is_some() {
        return Err("--volume-targets cannot be combined with --gmsh-meshes".into());
    }
    let fem_degree = fem_degree.unwrap_or(PolynomialDegree::P1);
    if fem_degree != PolynomialDegree::P1 && gmsh_meshes.is_none() {
        return Err("higher-order interior requires supplied Gmsh meshes".into());
    }
    let mut levels = mesh_levels(&sizes, volume_targets.as_deref())?;
    if gmsh_meshes.is_some() {
        for level in &mut levels {
            level.volume_refinement_passes = 0;
        }
    }
    let model_bytes = std::fs::read(&model_path)?;
    let model_sha256 = format!("{:x}", Sha256::digest(&model_bytes));
    let model: LoudspeakerModel = serde_json::from_slice(&model_bytes)?;
    let product = model
        .product_design
        .as_ref()
        .ok_or("model has no product design")?;
    std::fs::create_dir_all(&output_dir)?;

    let resolved_meshes = if let Some(ref paths) = gmsh_meshes {
        #[cfg(feature = "gmsh")]
        {
            if paths.len() != levels.len() {
                return Err("Gmsh mesh count must match mesh levels".into());
            }
            paths
                .iter()
                .zip(&levels)
                .map(|(path, level)| {
                    let manifest: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
                    let mesh_sha256 = format!("{:x}", Sha256::digest(std::fs::read(path)?));
                    if manifest["kind"] != "phase_b_gmsh_sealed_cavity"
                        || manifest["model_sha256"].as_str() != Some(model_sha256.as_str())
                        || manifest["mesh_sha256"].as_str() != Some(mesh_sha256.as_str())
                        || manifest["requested_edge_m"].as_f64().is_none_or(|edge| {
                            (edge - level.mesh_config.max_element_size_m).abs() > 1.0e-12
                        })
                    {
                        return Err(format!(
                            "Gmsh manifest does not match model, mesh, or level: {}",
                            path.display()
                        )
                        .into());
                    }
                    let mesh = load_body_fitted_sealed_product_interior_gmsh(product, path)?;
                    if manifest["nodes"].as_u64() != Some(mesh.diagnostics.node_count as u64)
                        || manifest["tetrahedra"].as_u64()
                            != Some(mesh.diagnostics.tetrahedron_count as u64)
                        || manifest["maximum_tetrahedron_edge_m"]
                            .as_f64()
                            .is_none_or(|edge| {
                                (edge - mesh.maximum_tetrahedron_edge_m()).abs() > 1.0e-10
                            })
                    {
                        return Err(format!(
                            "Gmsh manifest diagnostics differ from imported mesh: {}",
                            path.display()
                        )
                        .into());
                    }
                    Ok(mesh)
                })
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?
        }
        #[cfg(not(feature = "gmsh"))]
        {
            let _ = paths;
            return Err("--gmsh-meshes requires --features gmsh".into());
        }
    } else {
        levels
            .iter()
            .map(|level| {
                build_body_fitted_sealed_product_interior_mesh_refined(
                    product,
                    level.mesh_config,
                    level.volume_refinement_passes,
                )
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let exteriors = levels
        .iter()
        .map(|level| {
            sonium_sim_speaker::simulation::sealed_product_exterior(
                &model,
                level.mesh_config.max_element_size_m,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let resolved_mesh_levels = levels
        .iter()
        .zip(&resolved_meshes)
        .zip(&exteriors)
        .map(|((level, mesh), exterior)| {
            use sonium_fem::spaces::{FunctionSpace, H1Space};
            let cubic_dofs = (fem_degree == PolynomialDegree::P3)
                .then(|| H1Space::new(fem_degree).num_global_dofs(&mesh.mesh));
            json!({
                "cubic_pressure_dofs": cubic_dofs,
                "label": level.label,
                "requested_max_element_size_m": level.mesh_config.max_element_size_m,
                "requested_volume_target_edge_m": level.mesh_config.volume_target_edge_m,
                "volume_refinement_passes": level.volume_refinement_passes,
                "maximum_tetrahedron_edge_m": mesh.maximum_tetrahedron_edge_m(),
                "geometry_fingerprint": mesh.geometry_fingerprint,
                "exterior_surface_sha256": exterior.fingerprint(),
                "exterior_panel_count": exterior.panel_count(),
                "diagnostics": mesh.diagnostics,
            })
        })
        .collect::<Vec<_>>();
    let strictly_refined = exteriors.windows(2).all(|pair| {
        pair[0].panel_count() < pair[1].panel_count()
            && pair[0].fingerprint() != pair[1].fingerprint()
    }) && resolved_meshes.windows(2).all(|pair| {
        pair[0].geometry_fingerprint != pair[1].geometry_fingerprint
            && pair[0].diagnostics.node_count < pair[1].diagnostics.node_count
            && pair[0].diagnostics.tetrahedron_count < pair[1].diagnostics.tetrahedron_count
            && pair[0].maximum_tetrahedron_edge_m() > pair[1].maximum_tetrahedron_edge_m()
    });

    if let Some(mesh_index) = diagnostic_mesh {
        if !strictly_refined {
            return Err("resolved body-fitted meshes are not strictly refined".into());
        }
        let selected = mesh_index
            .checked_sub(1)
            .filter(|&index| index < resolved_meshes.len())
            .ok_or("diagnostic mesh index is outside the resolved ladder")?;
        let started = Instant::now();
        let sweep = product.solve_body_fitted_monolithic_reference_sweep_on_surfaces(
            resolved_meshes[selected].clone(),
            Some(exteriors[selected].clone()),
            model.simulation.speed_of_sound,
            model.simulation.air_density,
            &frequencies_hz,
            Complex64::new(1.0, 0.0),
            fem_degree,
        )?;
        let report = json!({
            "schema_version": 2,
            "kind": "phase_b_product_single_mesh_diagnostic",
            "diagnostic_only": true,
            "passed": false,
            "frequency_hz": frequencies_hz,
            "fem_degree": format!("{fem_degree:?}"),
            "mesh": resolved_mesh_levels[selected].clone(),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "maximum_relative_residual": sweep.maximum_relative_residual(),
            "source_model_sha256": model_sha256,
            "worktree_revision": git_output(&["rev-parse", "HEAD"]),
            "worktree_clean": git_output(&["status", "--porcelain"]).as_deref() == Some(""),
        });
        std::fs::write(
            output_dir.join("single_mesh_reference.json"),
            serde_json::to_vec_pretty(&sweep)?,
        )?;
        std::fs::write(
            output_dir.join("gate_report.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let started = Instant::now();
    let sweep = if strictly_refined {
        product.solve_body_fitted_monolithic_mesh_convergence_on_surfaces(
            &levels,
            &resolved_meshes,
            Some(&exteriors),
            model.simulation.speed_of_sound,
            model.simulation.air_density,
            &frequencies_hz,
            Complex64::new(1.0, 0.0),
            fem_degree,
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
        "schema_version": 2,
        "source_model": model_path,
        "source_model_sha256": model_sha256,
        "mesh_levels": levels,
        "gmsh_meshes": gmsh_meshes,
        "resolved_mesh_levels": resolved_mesh_levels,
        "frequencies_hz": frequencies_hz,
        "fem_degree": format!("{fem_degree:?}"),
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
