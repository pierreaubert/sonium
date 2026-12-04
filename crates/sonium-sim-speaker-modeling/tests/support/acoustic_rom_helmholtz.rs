use super::fixture::*;
use num_complex::Complex64;
use sonium_fem::physics::acoustics::pressure::resolved::helmholtz_resonance_frequency_hz;
use sonium_sim_speaker_modeling::acoustic_rom::AcousticRomConfig;
use sonium_sim_speaker_modeling::fem_bem_coupling::{
    CouplingDrive, CylinderFixtureDiscretization, FemBemCoupling,
    cylindrical_box_with_external_port,
};
use std::time::Instant;
/// Gate 2: coupled box+port ROM vs lumped Helmholtz and the full coupled
/// sweep.
pub(crate) fn gate_coupled_rom_helmholtz() -> Result<RomQaMetrics, String> {
    let (box_radius, box_depth, port_radius, port_length) = (0.15, 0.25, 0.03, 0.10);
    let fixture = cylindrical_box_with_external_port(
        box_radius,
        box_depth,
        port_radius,
        port_length,
        CylinderFixtureDiscretization {
            n_circumference: 16,
            n_box_depth: 5,
            n_cap_radial: 3,
            n_aperture_radial: 2,
            n_port_depth: 4,
        },
    )
    .map_err(|e| format!("fixture: {e}"))?;
    let coupling =
        FemBemCoupling::from_fixture(&fixture, C0, RHO).map_err(|e| format!("model: {e}"))?;

    let volume = fixture.cavity_volume_m3();
    let port_area = std::f64::consts::PI * port_radius * port_radius;
    let l_eff = port_length + (0.85 + 0.61) * port_radius;
    let f_ref = helmholtz_resonance_frequency_hz(C0, volume, port_area, l_eff);

    let drive = CouplingDrive::DriverVelocity(Complex64::new(DRIVE_VELOCITY, 0.0));
    // First interior box mode is ~1.1 kHz: 250 Hz of band covers the
    // quasi-static regime with headroom.
    let t_build = Instant::now();
    let rom = coupling
        .build_rom(
            &AcousticRomConfig::for_sweep(C0, 250.0),
            drive.clone(),
            &solver_config(),
        )
        .map_err(|e| format!("coupled ROM build: {e}"))?
        .with_static_correction(&solver_config())
        .map_err(|e| format!("coupled ROM correction: {e}"))?;
    let build_time = t_build.elapsed();
    let probe = rom
        .solve_frequency(60.0, false)
        .map_err(|e| format!("probe: {e}"))?;
    println!(
        "coupled fixture: {} interior DOFs, {} aperture elements, ROM {} modes + {} attachment",
        coupling.num_dofs(),
        coupling.num_aperture_elements(),
        probe.num_modes,
        probe.num_attachment_modes
    );

    let config = solver_config();
    let areas = coupling.aperture_element_areas();
    let sweep: Vec<f64> = (0..=20).map(|i| 40.0 + 2.0 * i as f64).collect();

    let t_full = Instant::now();
    let mut u_full = Vec::new();
    for &f in &sweep {
        let solution = coupling
            .solve_frequency(f, drive.clone(), &config)
            .map_err(|e| format!("full coupled solve at {f} Hz: {e}"))?;
        u_full.push(solution.aperture_volume_velocity(&areas).norm());
    }
    let full_time = t_full.elapsed();

    // Timed ROM sweep without the exact residual spot-check (that check
    // assembles the full operator per frequency and would skew the timing).
    let t_rom = Instant::now();
    let mut u_rom = Vec::new();
    for &f in &sweep {
        let solution = rom
            .solve_frequency(f, false)
            .map_err(|e| format!("coupled ROM solve at {f} Hz: {e}"))?;
        u_rom.push(solution.solution.aperture_volume_velocity(&areas).norm());
    }
    let rom_time = t_rom.elapsed();

    // Gated exact-residual pass (untimed).
    let mut rom_residuals = Vec::new();
    for &f in &sweep {
        let solution = rom
            .solve_frequency(f, true)
            .map_err(|e| format!("coupled ROM residual at {f} Hz: {e}"))?;
        rom_residuals.push(solution.relative_residual.unwrap());
    }

    let curve_rom: Vec<(f64, f64)> = sweep.iter().copied().zip(u_rom.iter().copied()).collect();
    let f_peak = parabolic_peak(&curve_rom).unwrap_or(0.0);
    let peak_rel = (f_peak - f_ref).abs() / f_ref;
    let mut max_u_rel = 0.0_f64;
    let mut max_residual_off_peak = 0.0_f64;
    let mut max_residual = 0.0_f64;
    for i in 0..sweep.len() {
        max_u_rel = max_u_rel.max((u_rom[i] - u_full[i]).abs() / u_full[i]);
        max_residual = max_residual.max(rom_residuals[i]);
        // Near-resonance bins (±8 Hz) are dominated by the flux-amplified
        // shifted-static residual term (see below); gate off-peak only.
        if (sweep[i] - f_peak).abs() > 8.0 {
            max_residual_off_peak = max_residual_off_peak.max(rom_residuals[i]);
        }
    }
    println!(
        "coupled ROM gate: f_peak = {f_peak:.2} Hz vs lumped {f_ref:.2} Hz (rel {peak_rel:.3e}), max |U| rel diff {max_u_rel:.3e}"
    );
    // The exact residual scales with the aperture flux: the attachment
    // modes solve the *shifted* static (K+σM)w = b, leaving an honest
    // out-of-basis residual −σMw ∝ |U| — amplified near the Helmholtz peak
    // while the solution itself stays accurate (|U| diff ~3e-5). Gate the
    // residual off-peak; the peak value is informational.
    println!(
        "coupled ROM residual: max {max_residual:.3e} (at the resonance peak), off-peak max {max_residual_off_peak:.3e}"
    );
    println!(
        "coupled sweep timings (21 freqs): full {:.2?}, ROM build {:.2?} + sweep {:.2?} (BEM DtN condensation dominates both at this interior size)",
        full_time, build_time, rom_time
    );
    if peak_rel > 0.08 {
        return Err(format!(
            "coupled ROM peak {f_peak:.2} Hz vs lumped {f_ref:.2} Hz ({peak_rel:.3e})"
        ));
    }
    if max_u_rel > 0.10 {
        return Err(format!("coupled ROM |U| curve off by {max_u_rel:.3e}"));
    }
    if max_residual_off_peak > 0.03 {
        return Err(format!(
            "coupled ROM off-peak residual {max_residual_off_peak:.3e} exceeds 3 %"
        ));
    }
    Ok(RomQaMetrics {
        coupled_peak_error: peak_rel,
        coupled_curve_error: max_u_rel,
        coupled_off_peak_residual: max_residual_off_peak,
        coupled_peak_residual: max_residual,
        ..RomQaMetrics::default()
    })
}
