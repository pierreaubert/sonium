use super::fixture::*;
use num_complex::Complex64;
use sonium_coupling::acoustic_rom::{AcousticRom, AcousticRomConfig};
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::mesh::tetrahedralize_box;
use std::{collections::HashMap, time::Instant};
/// Gate 1: sealed-box ROM convergence vs mode count, with static correction.
pub(crate) fn gate_sealed_rom_convergence() -> Result<RomQaMetrics, String> {
    let mesh = tetrahedralize_box(0.0, 0.34, 0.0, 0.22, 0.0, 0.18, 12);
    let pattern = drive_pattern(&mesh, 6);
    let frequencies = [150.0, 300.0, 470.0, 620.0, 760.0, 900.0, 1050.0];

    // Full-order reference.
    let mut full = Vec::new();
    for &f in &frequencies {
        let omega = std::f64::consts::TAU * f;
        let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
        let rhs: Vec<Complex64> = pattern.iter().map(|&p| scale * p).collect();
        full.push(full_solve(
            &mesh,
            &[],
            Complex64::new(omega / C0, 0.0),
            &HashMap::new(),
            &rhs,
        )?);
    }

    println!("sealed ROM convergence (res-12 box, smooth piston, static correction):");
    let mut band_error = 0.0;
    for &m in &[4_usize, 8, 12, 17] {
        // Pin the mode count; the small band keeps the band-coverage check
        // satisfied at every m (the ROM is still *evaluated* up to 1050 Hz).
        let config = AcousticRomConfig {
            min_modes: m,
            max_modes: m,
            ..AcousticRomConfig::for_sweep(C0, 100.0)
        };
        let rom = AcousticRom::build(&mesh, PolynomialDegree::P1, &[], &config)
            .map_err(|e| format!("basis build (m={m}): {e}"))?;
        let correction = rom
            .static_correction(&pattern, &solver_config())
            .map_err(|e| format!("static correction (m={m}): {e}"))?;
        let mut max_err = 0.0_f64;
        for (i, &f) in frequencies.iter().enumerate() {
            let omega = std::f64::consts::TAU * f;
            let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
            let solution = rom
                .solve_frequency_static(f, &HashMap::new(), &correction, scale, false)
                .map_err(|e| format!("ROM solve at {f} Hz (m={m}): {e}"))?;
            max_err = max_err.max(relative_error(&solution.pressure, &full[i]));
        }
        println!("  m = {:2}: max rel err {:.3e}", rom.num_modes(), max_err);
        band_error = max_err;
    }

    // Default (band-adaptive) ROM: the deliverable configuration.
    let rom = AcousticRom::build(
        &mesh,
        PolynomialDegree::P1,
        &[],
        &AcousticRomConfig::for_sweep(C0, 1100.0),
    )
    .map_err(|e| format!("basis build (adaptive): {e}"))?;
    let correction = rom
        .static_correction(&pattern, &solver_config())
        .map_err(|e| format!("static correction (adaptive): {e}"))?;
    let mut adaptive_error = 0.0_f64;
    for (i, &f) in frequencies.iter().enumerate() {
        let omega = std::f64::consts::TAU * f;
        let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
        let solution = rom
            .solve_frequency_static(f, &HashMap::new(), &correction, scale, false)
            .map_err(|e| format!("ROM solve at {f} Hz (adaptive): {e}"))?;
        adaptive_error = adaptive_error.max(relative_error(&solution.pressure, &full[i]));
    }
    println!(
        "  adaptive ({} modes, band {:.0} Hz): max rel err {adaptive_error:.3e}",
        rom.num_modes(),
        rom.band_hz()
    );
    // Calibrated: ~6e-3 on the res-12 box; gate at 2 %.
    if band_error > 2.0e-2 || adaptive_error > 2.0e-2 {
        return Err(format!(
            "sealed ROM error {band_error:.3e} (m=17) / {adaptive_error:.3e} (adaptive) exceeds 2 %"
        ));
    }

    // Zero-mode quasi-static compliance at 20 Hz vs the full solve.
    let f = 20.0;
    let omega = std::f64::consts::TAU * f;
    let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
    let rhs: Vec<Complex64> = pattern.iter().map(|&p| scale * p).collect();
    let full_qs = full_solve(
        &mesh,
        &[],
        Complex64::new(omega / C0, 0.0),
        &HashMap::new(),
        &rhs,
    )?;
    let rom_qs = rom
        .solve_frequency_static(f, &HashMap::new(), &correction, scale, false)
        .map_err(|e| format!("quasi-static ROM solve: {e}"))?;
    let qs_err = relative_error(&rom_qs.pressure, &full_qs);
    // Analytic reference (informational): |p̄| = ρc²|Q|/(ωV),
    // Q = v · S_face · mean(shape), mean = 0.6·0.6.
    let driven_area = 0.34 * 0.22 * 0.36;
    let volume = 0.34 * 0.22 * 0.18;
    let analytic = RHO * C0 * C0 * DRIVE_VELOCITY * driven_area / (omega * volume);
    let mean = rom_qs.pressure.iter().sum::<Complex64>() / rom_qs.pressure.len() as f64;
    let analytic_rel = (mean.norm() - analytic).abs() / analytic;
    println!(
        "quasi-static 20 Hz: ROM-vs-full {qs_err:.3e}, |p̄| = {:.4} vs analytic {analytic:.4} (rel {analytic_rel:.3e})",
        mean.norm()
    );
    if qs_err > 1.0e-3 {
        return Err(format!("quasi-static ROM error {qs_err:.3e} exceeds 1e-3"));
    }
    Ok(RomQaMetrics {
        sealed_band_max_error: band_error,
        sealed_adaptive_max_error: adaptive_error,
        quasi_static_error: qs_err,
        quasi_static_analytic_error: analytic_rel,
        ..RomQaMetrics::default()
    })
}

/// Gate 3: damped-wall sealed box, ROM + (undamped) static correction vs
/// full solves.
pub(crate) fn gate_damped_wall_rom() -> Result<RomQaMetrics, String> {
    let wall_marker: i32 = 5;
    let mesh = tetrahedralize_box(0.0, 0.34, 0.0, 0.22, 0.0, 0.18, 12);
    let boundary_tags = [wall_marker];
    let rom = AcousticRom::build(
        &mesh,
        PolynomialDegree::P1,
        &boundary_tags,
        &AcousticRomConfig::for_sweep(C0, 1100.0),
    )
    .map_err(|e| format!("basis build (damped): {e}"))?;
    let pattern = drive_pattern(&mesh, 6);
    let correction = rom
        .static_correction(&pattern, &solver_config())
        .map_err(|e| format!("static correction (damped): {e}"))?;

    let z_ratio = Complex64::new(4.0, 2.0);
    let frequencies = [300.0, 504.4, 760.0, 1000.0];
    let mut max_err = 0.0_f64;
    for &f in &frequencies {
        let omega = std::f64::consts::TAU * f;
        let k = omega / C0;
        let alpha = Complex64::new(0.0, -k) / z_ratio;
        let mut coeffs = HashMap::new();
        coeffs.insert(wall_marker as usize, alpha);
        let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
        let rhs: Vec<Complex64> = pattern.iter().map(|&p| scale * p).collect();
        let full = full_solve(&mesh, &boundary_tags, Complex64::new(k, 0.0), &coeffs, &rhs)?;
        let solution = rom
            .solve_frequency_static(f, &coeffs, &correction, scale, false)
            .map_err(|e| format!("damped ROM solve at {f} Hz: {e}"))?;
        let err = relative_error(&solution.pressure, &full);
        max_err = max_err.max(err);
        println!("damped ROM at {f:.1} Hz: rel err {err:.3e}");
    }
    // Calibrated: ~1.2e-1 at the band edge (the undamped correction misses
    // the damped wall's boundary-layer tail — documented limitation).
    if max_err > 1.5e-1 {
        return Err(format!("damped ROM error {max_err:.3e} exceeds 15 %"));
    }
    Ok(RomQaMetrics {
        damped_max_error: max_err,
        ..RomQaMetrics::default()
    })
}

/// Benchmark (not gated): full 41-frequency sweep vs ROM build + sweep on
/// the sealed res-12 box.
pub(crate) fn benchmark_sealed_sweep() -> Result<RomQaMetrics, String> {
    let mesh = tetrahedralize_box(0.0, 0.34, 0.0, 0.22, 0.0, 0.18, 12);
    let pattern = drive_pattern(&mesh, 6);
    let sweep: Vec<f64> = (0..41).map(|i| 50.0 + 25.0 * i as f64).collect();

    let t_full = Instant::now();
    for &f in &sweep {
        let omega = std::f64::consts::TAU * f;
        let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
        let rhs: Vec<Complex64> = pattern.iter().map(|&p| scale * p).collect();
        full_solve(
            &mesh,
            &[],
            Complex64::new(omega / C0, 0.0),
            &HashMap::new(),
            &rhs,
        )?;
    }
    let full_time = t_full.elapsed();

    let t_build = Instant::now();
    let rom = AcousticRom::build(
        &mesh,
        PolynomialDegree::P1,
        &[],
        &AcousticRomConfig::for_sweep(C0, 1100.0),
    )
    .map_err(|e| format!("basis build (bench): {e}"))?;
    let correction = rom
        .static_correction(&pattern, &solver_config())
        .map_err(|e| format!("static correction (bench): {e}"))?;
    let build_time = t_build.elapsed();

    let t_rom = Instant::now();
    let mut max_residual = 0.0_f64;
    for (i, &f) in sweep.iter().enumerate() {
        let omega = std::f64::consts::TAU * f;
        let scale = Complex64::new(0.0, omega * RHO * DRIVE_VELOCITY);
        // Exact residual spot-check every 5th frequency (per-frequency
        // assembly would skew the sweep timing).
        let solution = rom
            .solve_frequency_static(f, &HashMap::new(), &correction, scale, i % 5 == 0)
            .map_err(|e| format!("bench ROM solve at {f} Hz: {e}"))?;
        if let Some(residual) = solution.relative_residual {
            max_residual = max_residual.max(residual);
        }
    }
    let rom_time = t_rom.elapsed();

    println!(
        "benchmark (sealed res-12 box, {} DOFs, {} modes, 41 freqs):",
        rom.num_dofs(),
        rom.num_modes()
    );
    println!("  full GMRES sweep:      {full_time:.2?}");
    println!("  ROM basis build:       {build_time:.2?}  (eigensolve + 2 static solves)");
    println!(
        "  ROM sweep:             {rom_time:.2?}  (incl. exact residual check every 5th freq)"
    );
    let speedup = full_time.as_secs_f64() / rom_time.as_secs_f64();
    println!(
        "  break-even / speedup:  {:.1} freqs, {:.1}x on this sweep",
        build_time.as_secs_f64() / (full_time.as_secs_f64() / 41.0 - rom_time.as_secs_f64() / 41.0),
        speedup
    );
    println!("  max full residual over ROM sweep: {max_residual:.3e}");
    Ok(RomQaMetrics {
        benchmark_max_residual: max_residual,
        benchmark_speedup: speedup,
        ..RomQaMetrics::default()
    })
}
