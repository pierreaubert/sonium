//! Phase B probe for twenty staged product-design search iterations.
//!
//! The fixture matches the coupled product model used by the simulation
//! regression test. The preview evaluates two frequencies on a 2 kHz mesh;
//! it does not claim broadband acceptance.
//!
//! Run: `cargo run --release -p sonium-sim-speaker --example phase_b_product_optimization`
//! The second and third positional arguments set fallback iterations and
//! elements per wavelength for a smaller functional smoke run.
//! Pass `--resume` as the fourth argument with the same inputs to time a
//! ranking replay from the saved candidate evidence.

// Rust guideline compliant 2026-10-09

use std::error::Error;
use std::path::PathBuf;

use serde_json::{Value, json};
use sonium_sim_speaker::mesh_gen::generate_loudspeaker_mesh;
use sonium_sim_speaker::mlg_loader::load_model;
use sonium_sim_speaker::optimization::{OptimizationPlanV1, optimize_with_plan};
use sonium_sim_speaker_modeling::{
    CabinetDesign, CrossoverBranch, CrossoverNetwork, ProductDesign, ProductDriver,
    StructuralAcousticFeedback, StructuralAcousticMode,
};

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

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args().nth(1).map_or_else(
        || PathBuf::from("target/phase-b-product-optimization"),
        PathBuf::from,
    );
    let iterations = std::env::args()
        .nth(2)
        .map_or(Ok(20), |value| value.parse::<usize>())?;
    if !(1..=20).contains(&iterations) {
        return Err("fallback iterations must be between 1 and 20".into());
    }
    let elements_per_wavelength = std::env::args()
        .nth(3)
        .map_or(Ok(16), |value| value.parse::<usize>())?;
    if !(8..=16).contains(&elements_per_wavelength) {
        return Err(
            "elements per wavelength must be between 8 and 16 for a mesh covering 1 kHz".into(),
        );
    }
    let resume = match std::env::args().nth(4).as_deref() {
        None => false,
        Some("--resume") => true,
        Some(_) => return Err("expected --resume as the fourth argument".into()),
    };
    if output.exists() && !resume {
        return Err(format!("output already exists: {}", output.display()).into());
    }

    let mut model = load_model(include_str!("two_way_speaker.mlg"), "two_way_speaker.mlg")?;
    model.waveguide = None;
    model.simulation.freq_start = 500.0;
    model.simulation.freq_end = 1_000.0;
    model.simulation.freq_points = 2;
    model.simulation.max_mesh_frequency = Some(1_000.0 * elements_per_wavelength as f64 / 8.0);
    let mut cabinet = CabinetDesign::default();
    cabinet.port = None;
    model.product_design = Some(ProductDesign {
        cabinet,
        drivers: vec![
            ProductDriver {
                id: "woofer".into(),
                radius_m: model.woofer.radius,
                position_m: [model.woofer.x_offset, model.woofer.y_offset, 0.0],
                normal: [0.0, 0.0, 1.0],
                force_factor_tm: 5.0,
                coil_resistance_ohm: 5.0,
                coil_reactance_ohm: 1.0,
                mechanical_resistance_n_s_per_m: 0.5,
                mechanical_reactance_n_s_per_m: 2.0,
                crossover_branch: 0,
            },
            ProductDriver {
                id: "tweeter".into(),
                radius_m: model.tweeter.radius,
                position_m: [model.tweeter.x_offset, model.tweeter.y_offset, 0.0],
                normal: [0.0, 0.0, 1.0],
                force_factor_tm: 2.0,
                coil_resistance_ohm: 4.0,
                coil_reactance_ohm: 0.5,
                mechanical_resistance_n_s_per_m: 0.3,
                mechanical_reactance_n_s_per_m: 1.0,
                crossover_branch: 1,
            },
        ],
        crossover: CrossoverNetwork {
            branches: vec![CrossoverBranch::default(), CrossoverBranch::default()],
        },
        waveguide: None,
        structural_acoustic: Some(StructuralAcousticFeedback {
            area_m2: 0.10,
            modes: vec![StructuralAcousticMode {
                natural_frequency_hz: 10_000.0,
                effective_mass_kg: 10.0,
                damping_ratio: 0.08,
                pressure_participation: 1.0,
                stress_per_displacement_pa_per_m: 1.0e6,
            }],
            max_iterations: 6,
            velocity_tolerance: 1.0e-4,
            under_relaxation: 0.5,
        }),
    });
    let panels = generate_loudspeaker_mesh(&model).triangles.len();
    let mut plan = OptimizationPlanV1::product_preview();
    plan.coarse.resolution.frequency_start_hz = 500.0;
    plan.coarse.resolution.frequency_end_hz = 1_000.0;
    plan.coarse.resolution.frequency_points = 2;
    plan.coarse.resolution.elements_per_wavelength = elements_per_wavelength;
    // The staged search evaluates one initial point, four seeds, and one
    // deterministic fallback point per iteration for product designs.
    plan.coarse.max_iterations = iterations;

    let history_path = output.join("optimization_history.jsonl");
    let previous_history_len = if resume && history_path.exists() {
        std::fs::read_to_string(&history_path)?.lines().count()
    } else {
        0
    };
    let result = optimize_with_plan(&model, &plan, &output, resume)?;
    let history = std::fs::read_to_string(history_path)?;
    let mut seconds = Vec::new();
    for line in history.lines() {
        let record: Value = serde_json::from_str(line)?;
        if record["stage"] == "coarse" {
            seconds.push(
                record["elapsed_seconds"]
                    .as_f64()
                    .ok_or("candidate elapsed_seconds missing")?,
            );
        }
    }
    seconds.sort_by(f64::total_cmp);
    let count = seconds.len();
    let operator_build_seconds = result.summary.telemetry.operator_build_seconds;
    let preconditioner_build_seconds = result
        .summary
        .telemetry
        .hmatrix_preconditioner_build_seconds;
    let dense_factor_build_seconds = result.summary.telemetry.dense_factor_build_seconds;
    let dense_ilu_preconditioner_build_seconds = result
        .summary
        .telemetry
        .dense_ilu_preconditioner_build_seconds;
    let setup_build_share_upper_bound = (operator_build_seconds + preconditioner_build_seconds)
        / result.summary.elapsed_seconds.max(f64::MIN_POSITIVE);
    let factor_preconditioner_setup_share_upper_bound = (preconditioner_build_seconds
        + dense_factor_build_seconds
        + dense_ilu_preconditioner_build_seconds)
        / result.summary.elapsed_seconds.max(f64::MIN_POSITIVE);
    let report = json!({
        "kind": "phase_b_product_optimization_probe",
        "schema_version": 1,
        "baseline_panels": panels,
        "elements_per_wavelength": elements_per_wavelength,
        "frequency_hz": [500.0, 1000.0],
        "candidate_count": count,
        "new_candidate_records": count.saturating_sub(previous_history_len),
        "resumed": resume,
        "search_iterations": iterations,
        "expected_candidate_count": 5 + iterations,
        "failed_evaluations": result.summary.telemetry.failed_evaluations,
        "exact_residual_evaluations": result.summary.telemetry.exact_residual_evaluations,
        "candidate_seconds_min": seconds.first(),
        "candidate_seconds_median": seconds.get(count / 2),
        "candidate_seconds_max": seconds.last(),
        "total_seconds": result.summary.elapsed_seconds,
        "operator_build_seconds": operator_build_seconds,
        "hmatrix_preconditioner_build_seconds": preconditioner_build_seconds,
        "dense_factor_build_seconds": dense_factor_build_seconds,
        "dense_ilu_preconditioner_build_seconds": dense_ilu_preconditioner_build_seconds,
        "setup_build_share_upper_bound": setup_build_share_upper_bound,
        "factor_preconditioner_setup_share_upper_bound": factor_preconditioner_setup_share_upper_bound,
        "setup_note": "parallel frequency-lane setup durations are summed, so the share is a conservative upper bound",
        "rayon_threads": rayon::current_num_threads(),
        "worktree_revision": std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok().map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string()),
        "worktree_clean": std::process::Command::new("git").args(["status", "--porcelain"]).output().ok().is_some_and(|output| output.status.success() && output.stdout.is_empty()),
        "peak_rss_kib": process_peak_rss_kib(),
        "preview_only": result.summary.preview_only,
        "diagnostic_ranking": result.summary.diagnostic_ranking,
        "port_present": model.product_design.as_ref().is_some_and(|design| design.cabinet.port.is_some()),
        "best_parameters": result.summary.best_normalized_parameters,
        "scored_frequencies_hz": result.summary.best_metrics.scored_frequencies_hz,
        "assembly_by_frequency": result.summary.best_metrics.assembly_by_frequency,
        "preparation_rejection": result.summary.best_metrics.preparation_rejection,
        "broadband_gate": result.summary.product_broadband_mesh_gate,
    });
    std::fs::write(
        output.join(if resume {
            "phase_b_cached_probe.json"
        } else {
            "phase_b_probe.json"
        }),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if count != 5 + iterations || result.summary.telemetry.failed_evaluations != 0 {
        return Err("product optimization did not complete all candidates".into());
    }
    Ok(())
}
