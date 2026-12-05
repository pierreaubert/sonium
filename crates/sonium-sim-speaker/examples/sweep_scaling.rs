//! Measure actual BEM sweeps with accepted-error CPU and GPU comparisons.
//!
//! `--phase-b-operator-probe` runs one certified compressed speaker sweep
//! and records setup share without the dense comparison or scaling repeats.
//! `--speaker-cuda-hmatrix` selects the resident CUDA H-matrix for Phase B
//! probes, including the driver unit loads and final coupled surface solve.
//! With the CPU operator probe, `--frequency-moments` reuses integrated panel
//! moments and records the number of frequencies served by the prepared operator.

// Rust guideline compliant 2026-02-21
use serde_json::json;
use sonium_sim_speaker::mesh_gen::generate_loudspeaker_mesh;
use sonium_sim_speaker::mlg_loader::load_model;
use sonium_sim_speaker::simulation::try_run_simulation_with_config;
use sonium_sim_speaker::{SimulationResult, SolverConfig};
use std::error::Error;
use std::time::Instant;

fn relative_field_error(result: &SimulationResult, reference: &SimulationResult) -> f64 {
    let scale = reference
        .complex_pressure
        .as_slice()
        .iter()
        .map(|p| p.norm())
        .fold(0.0_f64, f64::max);
    result
        .complex_pressure
        .as_slice()
        .iter()
        .zip(reference.complex_pressure.as_slice())
        .map(|(p, r)| (p - r).norm() / r.norm().max(scale * 1e-6).max(1e-30))
        .fold(0.0, f64::max)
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

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        args.windows(2)
            .find(|a| a[0] == name)
            .map(|a| a[1].as_str())
    };
    let thread_counts = option("--threads")
        .unwrap_or("1,2,4")
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    let count: usize = option("--frequencies").unwrap_or("12").parse()?;
    let maximum: f64 = option("--max-frequency").unwrap_or("800").parse()?;
    let mesh_frequency: f64 = option("--mesh-frequency")
        .unwrap_or(option("--max-frequency").unwrap_or("800"))
        .parse()?;
    let repeats: usize = option("--repeats").unwrap_or("3").parse()?;
    let aca_tolerance = option("--aca-tolerance")
        .map(str::parse::<f64>)
        .transpose()?
        .unwrap_or(SolverConfig::default().hmatrix_aca_tolerance);
    let coarse_only = args
        .iter()
        .any(|argument| argument == "--phase-b-coarse-only");
    let speaker_cuda_hmatrix = args
        .iter()
        .any(|argument| argument == "--speaker-cuda-hmatrix");
    let frequency_moments = args.iter().any(|arg| arg == "--frequency-moments");
    let hierarchical_targets = args
        .iter()
        .any(|argument| argument == "--hierarchical-targets");
    let phase_b_acceptance = args
        .iter()
        .any(|argument| argument == "--phase-b-acceptance");
    let operator_probe = args
        .iter()
        .any(|argument| argument == "--phase-b-operator-probe");
    if count == 0
        || (frequency_moments && (speaker_cuda_hmatrix || !operator_probe))
        || (count < 2 && !operator_probe)
        || repeats == 0
        || thread_counts.is_empty()
        || thread_counts.contains(&0)
        || !maximum.is_finite()
        || maximum < 200.0
        || !mesh_frequency.is_finite()
        || mesh_frequency < maximum
        || !aca_tolerance.is_finite()
        || aca_tolerance <= 0.0
        || aca_tolerance > SolverConfig::default().tolerance
        || (coarse_only && !phase_b_acceptance)
        || (speaker_cuda_hmatrix && !phase_b_acceptance && !operator_probe)
        || (hierarchical_targets && speaker_cuda_hmatrix)
        || (hierarchical_targets && !phase_b_acceptance && !operator_probe)
    {
        return Err(
            "positive threads/repeats, >=2 frequencies except a single-frequency operator probe, max-frequency >=200, valid ACA tolerance, --phase-b-acceptance for --phase-b-coarse-only, a Phase B probe for --speaker-cuda-hmatrix, and a CPU Phase B probe for --hierarchical-targets required".into(),
        );
    }
    let mut model = load_model(include_str!("two_way_speaker.mlg"), "two_way_speaker.mlg")?;
    model.simulation.freq_start = 200.0;
    model.simulation.freq_end = maximum;
    model.simulation.freq_points = count;
    model.simulation.max_mesh_frequency = Some(mesh_frequency);
    let mesh_start = Instant::now();
    let mesh = generate_loudspeaker_mesh(&model);
    let mesh_seconds = mesh_start.elapsed().as_secs_f64();
    if args.iter().any(|argument| argument == "--mesh-only") {
        println!(
            "max_frequency_hz={maximum} mesh_frequency_hz={mesh_frequency} mesh_triangles={} mesh_seconds={mesh_seconds:.3}",
            mesh.triangles.len()
        );
        return Ok(());
    }
    let front = model.baffle_center()[2];
    let points: Vec<_> = (-9..=9)
        .map(|angle| {
            let angle = (angle as f64 * 10.0).to_radians();
            [angle.sin(), 0.0, front + angle.cos()]
        })
        .collect();
    if operator_probe {
        if !(20_000..=22_000).contains(&mesh.triangles.len()) {
            return Err("Phase B operator probe requires 20k–22k speaker panels".into());
        }
        let config = SolverConfig {
            direct_threshold: 0,
            hmatrix_threshold: 1,
            hmatrix_aca_tolerance: aca_tolerance,
            speaker_hmatrix_cuda: speaker_cuda_hmatrix,
            speaker_hmatrix_frequency_moments: frequency_moments,
            verify_exact_hmatrix_endpoints: true,
            speaker_hmatrix_hierarchical_targets: hierarchical_targets,
            parallel_frequency_sweep: false,
            max_frequency_lanes: Some(1),
            ..SolverConfig::default()
        };
        let started = Instant::now();
        let result = try_run_simulation_with_config(&model, &points, &config)?;
        let sweep_seconds = started.elapsed().as_secs_f64();
        let exact_residuals = &result.provenance.exact_hmatrix_residual_by_frequency;
        if exact_residuals.first().copied().flatten().is_none()
            || exact_residuals.last().copied().flatten().is_none()
        {
            return Err(
                "operator probe requires exact H-matrix residuals at both endpoints".into(),
            );
        }
        let timings = result
            .provenance
            .timings
            .ok_or("certified speaker sweep returned no setup timings")?;
        let output = option("--output").unwrap_or("target/phase-b-speaker-operator-probe.json");
        let report = json!({
            "schema_version": 1,
            "kind": "phase_b_speaker_operator_probe",
            "diagnostic_only": true,
            "accepted": false,
            "mesh_panels": mesh.triangles.len(),
            "mesh_seconds": mesh_seconds,
            "hmatrix_aca_tolerance": aca_tolerance,
            "speaker_cuda_hmatrix": speaker_cuda_hmatrix,
            "frequency_moments_requested": frequency_moments,
            "frequency_moments_applied": timings.hmatrix_moment_frequencies,
            "assembly_by_frequency": result.provenance.assembly_by_frequency,
            "preparation_rejection": result.provenance.preparation_rejection,
            "exact_hmatrix_residual_by_frequency": exact_residuals,
            "hierarchical_targets": hierarchical_targets,
            "frequency_count": result.frequencies.len(),
            "frequencies_hz": result.frequencies,
            "receivers": points.len(),
            "receiver_pressure": result.complex_pressure.as_slice(),
            "sweep_seconds": sweep_seconds,
            "operator_build_seconds": timings.operator_build_seconds,
            "hmatrix_preconditioner_build_seconds": timings.hmatrix_preconditioner_build_seconds,
            "hmatrix_peak_bytes": timings.hmatrix_peak_bytes,
            "hmatrix_peak_dense_bytes": timings.hmatrix_peak_dense_bytes,
            "hmatrix_min_compression_ratio": timings.hmatrix_min_compression_ratio,
            "hmatrix_max_saturated_blocks": timings.hmatrix_max_saturated_blocks,
            "hmatrix_near_field_worker_seconds": timings.hmatrix_near_field_worker_seconds,
            "hmatrix_far_field_worker_seconds": timings.hmatrix_far_field_worker_seconds,
            "hmatrix_max_aca_dense_fallback_blocks": timings.hmatrix_max_aca_dense_fallback_blocks,
            "hmatrix_far_field_min_dimension_bins": timings.hmatrix_far_field_min_dimension_bins,
            "hmatrix_aca_dense_fallback_min_dimension_bins": timings.hmatrix_aca_dense_fallback_min_dimension_bins,
            "setup_build_share_lower_bound": (timings.operator_build_seconds
                + timings.hmatrix_preconditioner_build_seconds) / sweep_seconds,
            // Charge all time outside the measured core sweep to setup. This
            // includes mesh conversion, cluster construction, and provenance.
            "setup_build_share_upper_bound": (timings.operator_build_seconds
                + timings.hmatrix_preconditioner_build_seconds
                + (sweep_seconds - timings.core_sweep_seconds).max(0.0)) / sweep_seconds,
            "process_peak_rss_kib": process_peak_rss_kib(),
            "provenance": result.provenance,
            "cuda_transfers": result.provenance.transfers,
            "cuda_memory": result.provenance.gpu_memory,
            "rayon_threads": rayon::current_num_threads(),
            "worktree_revision": std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok().map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned()),
            "worktree_clean": std::process::Command::new("git").args(["status", "--porcelain"]).output().ok().is_some_and(|output| output.status.success() && output.stdout.is_empty()),
        });
        std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
        println!("Wrote {output}");
        return Ok(());
    }
    if phase_b_acceptance {
        if count != 24 || maximum > 1_750.0 || !(20_000..=22_000).contains(&mesh.triangles.len()) {
            return Err("Phase B acceptance requires 24 frequencies ending at or below 1,750 Hz and 20k–22k speaker panels".into());
        }
        let mut coarse_model = model.clone();
        coarse_model.simulation.max_mesh_frequency = Some(1_750.0);
        coarse_model.simulation.freq_points = 3;
        let coarse_mesh = generate_loudspeaker_mesh(&coarse_model);
        if !(1_900..=2_100).contains(&coarse_mesh.triangles.len()) {
            return Err("Phase B dense comparison requires approximately 2k speaker panels".into());
        }

        let dense_config = SolverConfig {
            direct_threshold: 2_500,
            parallel_frequency_sweep: false,
            max_frequency_lanes: Some(1),
            ..SolverConfig::default()
        };
        let started = Instant::now();
        let dense = try_run_simulation_with_config(&coarse_model, &points, &dense_config)?;
        let dense_seconds = started.elapsed().as_secs_f64();
        let dense_peak_rss_kib = process_peak_rss_kib();

        let compressed_config = SolverConfig {
            direct_threshold: 0,
            hmatrix_threshold: 1,
            hmatrix_aca_tolerance: aca_tolerance,
            speaker_hmatrix_cuda: speaker_cuda_hmatrix,
            speaker_hmatrix_hierarchical_targets: hierarchical_targets,
            parallel_frequency_sweep: false,
            max_frequency_lanes: Some(1),
            ..SolverConfig::default()
        };
        let started = Instant::now();
        let compressed =
            try_run_simulation_with_config(&coarse_model, &points, &compressed_config)?;
        let compressed_seconds = started.elapsed().as_secs_f64();
        let compressed_peak_rss_kib = process_peak_rss_kib();
        if dense.frequencies != compressed.frequencies {
            return Err("dense and compressed frequency grids differ".into());
        }
        let coarse_error = relative_field_error(&compressed, &dense);
        let output = option("--output").unwrap_or("target/phase-b-speaker-sweep.json");
        let mut artifact = json!({
            "schema_version": 1,
            "kind": "phase_b_speaker_sweep_acceptance",
            "status": "coarse_parity_complete",
            "accepted": false,
            "frequency_count": count,
            "coarse_frequency_count": dense.frequencies.len(),
            "coarse_frequencies_hz": &dense.frequencies,
            "frequency_start_hz": model.simulation.freq_start,
            "frequency_end_hz": maximum,
            "mesh_frequency_hz": mesh_frequency,
            "full_panels": mesh.triangles.len(),
            "coarse_panels": coarse_mesh.triangles.len(),
            "receivers": points.len(),
            "mesh_seconds": mesh_seconds,
            "hmatrix_aca_tolerance": aca_tolerance,
            "speaker_cuda_hmatrix": speaker_cuda_hmatrix,
            "hierarchical_targets": hierarchical_targets,
            "coarse_dense_seconds": dense_seconds,
            "coarse_compressed_seconds": compressed_seconds,
            "coarse_dense_operator_build_seconds": dense.provenance.timings.map(|timings| timings.operator_build_seconds),
            "coarse_compressed_operator_build_seconds": compressed.provenance.timings.map(|timings| timings.operator_build_seconds),
            "coarse_compressed_hmatrix_preconditioner_build_seconds": compressed.provenance.timings.map(|timings| timings.hmatrix_preconditioner_build_seconds),
            "coarse_max_relative_field_error": coarse_error,
            "coarse_error_limit": 1.0e-6,
            "rayon_threads": rayon::current_num_threads(),
            "dense_peak_rss_kib": dense_peak_rss_kib,
            "compressed_peak_rss_kib": compressed_peak_rss_kib,
            "dense_provenance": &dense.provenance,
            "compressed_provenance": &compressed.provenance,
            "compressed_cuda_transfers": &compressed.provenance.transfers,
            "compressed_cuda_memory": &compressed.provenance.gpu_memory,
            "memory_note": "VmHWM is the cumulative process high-water mark, not per-leg allocation",
            "worktree_revision": std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok().map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string()),
            "worktree_clean": std::process::Command::new("git").args(["status", "--porcelain"]).output().ok().is_some_and(|output| output.status.success() && output.stdout.is_empty()),
            "toolchain": std::process::Command::new("rustc").arg("--version").output().ok().map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string()),
        });
        std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
        if coarse_only {
            println!("2k-panel dense/compressed parity diagnostic: {coarse_error:.3e}");
        } else {
            println!(
                "2k-panel dense/compressed parity: {coarse_error:.3e}; starting 20k-panel × 24-frequency sweep"
            );
        }
        if !coarse_error.is_finite() || coarse_error > 1.0e-6 {
            return Err("2k-panel compressed/dense field parity exceeded 1e-6".into());
        }
        if coarse_only {
            artifact["status"] = json!("coarse_parity_only");
            artifact["diagnostic_only"] = json!(true);
            std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
            println!("Wrote {output}");
            return Ok(());
        }

        let full_config = SolverConfig {
            hmatrix_aca_tolerance: aca_tolerance,
            speaker_hmatrix_cuda: speaker_cuda_hmatrix,
            speaker_hmatrix_hierarchical_targets: hierarchical_targets,
            parallel_frequency_sweep: false,
            max_frequency_lanes: Some(1),
            ..SolverConfig::default()
        };
        let started = Instant::now();
        match try_run_simulation_with_config(&model, &points, &full_config) {
            Ok(full) => {
                let full_seconds = started.elapsed().as_secs_f64();
                artifact["full_sweep_seconds"] = json!(full_seconds);
                artifact["full_operator_build_seconds"] = json!(
                    full.provenance
                        .timings
                        .map(|timings| timings.operator_build_seconds)
                );
                artifact["full_hmatrix_preconditioner_build_seconds"] = json!(
                    full.provenance
                        .timings
                        .map(|timings| timings.hmatrix_preconditioner_build_seconds)
                );
                artifact["full_setup_build_share_lower_bound"] =
                    json!(full.provenance.timings.map(|timings| {
                        (timings.operator_build_seconds
                            + timings.hmatrix_preconditioner_build_seconds)
                            / full_seconds
                    }));
                artifact["full_peak_rss_kib"] = json!(process_peak_rss_kib());
                artifact["full_provenance"] = json!(full.provenance);
                artifact["full_cuda_transfers"] = json!(full.provenance.transfers);
                artifact["full_cuda_memory"] = json!(full.provenance.gpu_memory);
                artifact["accepted"] = json!(full.frequencies.len() == 24);
                if full.frequencies.len() != 24 {
                    artifact["status"] = json!("full_sweep_incomplete");
                    artifact["failure"] = json!("full sweep returned an incomplete frequency grid");
                    std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
                    return Err("full sweep returned an incomplete frequency grid".into());
                }
                artifact["status"] = json!("complete");
            }
            Err(error) => {
                artifact["status"] = json!("full_sweep_failed");
                artifact["full_sweep_seconds"] = json!(started.elapsed().as_secs_f64());
                artifact["full_peak_rss_kib"] = json!(process_peak_rss_kib());
                artifact["failure"] = json!(error.to_string());
                std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
                return Err(error.into());
            }
        }
        std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
        println!("Wrote {output}");
        return Ok(());
    }
    let reference_pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let reference = reference_pool.install(|| {
        try_run_simulation_with_config(
            &model,
            &points,
            &SolverConfig {
                hmatrix_aca_tolerance: aca_tolerance,
                parallel_frequency_sweep: false,
                ..Default::default()
            },
        )
    })?;
    let mut rows = Vec::new();
    #[cfg(feature = "cuda")]
    let mut accepted = true;
    #[cfg(not(feature = "cuda"))]
    let accepted = true;
    for threads in thread_counts {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        for repeat in 0..repeats {
            let start = Instant::now();
            let result = pool.install(|| {
                try_run_simulation_with_config(
                    &model,
                    &points,
                    &SolverConfig {
                        hmatrix_aca_tolerance: aca_tolerance,
                        max_frequency_lanes: Some(threads),
                        ..Default::default()
                    },
                )
            })?;
            let seconds = start.elapsed().as_secs_f64();
            let error = relative_field_error(&result, &reference);
            if !error.is_finite() || error > 1e-6 {
                return Err("CPU sweep parity gate failed".into());
            }
            rows.push(json!({ "backend":"cpu", "threads":threads, "repeat":repeat,
                "solve_and_field_seconds":seconds, "max_relative_field_error":error,
                "process_peak_rss_kib":process_peak_rss_kib(), "provenance":result.provenance }));
        }
    }
    if args.iter().any(|a| a == "--cuda") {
        #[cfg(feature = "cuda")]
        {
            use sonium_sim_speaker::{GpuValidationPolicy, run_simulation_cuda_with_report};
            // Qualification must pass before timing the periodic production policy.
            for policy in [
                GpuValidationPolicy::Qualification,
                GpuValidationPolicy::production(),
            ] {
                let start = Instant::now();
                let outcome = run_simulation_cuda_with_report(
                    &model,
                    &points,
                    &SolverConfig {
                        hmatrix_aca_tolerance: aca_tolerance,
                        gpu_validation: policy,
                        ..Default::default()
                    },
                );
                let (result, report) = match outcome {
                    Ok(value) => value,
                    Err(error) => {
                        rows.push(json!({"backend":"cuda", "policy":policy, "accepted":false, "error":error.to_string()}));
                        accepted = false;
                        break;
                    }
                };
                let seconds = start.elapsed().as_secs_f64();
                let error = relative_field_error(&result, &reference);
                let passed = error.is_finite() && error <= 1e-3;
                rows.push(json!({ "backend":"cuda", "policy":policy,
                    "solve_and_field_seconds":seconds, "max_relative_field_error":error,
                    "process_peak_rss_kib":process_peak_rss_kib(), "gpu_report":report,
                    "accepted":passed, "cpu_pressure":reference.complex_pressure.as_slice(),
                    "gpu_pressure":result.complex_pressure.as_slice() }));
                if !passed {
                    accepted = false;
                    break;
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        return Err("--cuda requires --features cuda".into());
    }
    let artifact = json!({ "schema_version":1, "kind":"bem_sweep_scaling", "accepted":accepted,
        "toolchain":std::process::Command::new("rustc").arg("--version").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()),
        "available_threads":std::thread::available_parallelism().map(usize::from).unwrap_or(1),
        "mesh_triangles":mesh.triangles.len(), "mesh_seconds":mesh_seconds,
        "hmatrix_aca_tolerance":aca_tolerance,
        "frequencies_hz":reference.frequencies, "receivers":points.len(),
        "memory_note":"VmHWM is the cumulative process high-water mark, not per-run allocation", "rows":rows });
    let output = option("--output").unwrap_or("speaker-sweep-scaling.json");
    std::fs::write(output, serde_json::to_vec_pretty(&artifact)?)?;
    println!("Wrote {output}");
    if !accepted {
        return Err(
            "GPU qualification failed; failed evidence saved and production timing skipped".into(),
        );
    }
    Ok(())
}
