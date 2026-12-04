//! QA: modal-basis ROM for fixed-topology acoustic FEM sweeps and the
//! coupled FEM–BEM path (review item C5).
//!
//! Gates:
//!
//! 1. **Sealed-box ROM convergence.** Res-12 rectangular box driven by a
//!    smooth piston: ROM + two-term static correction vs full GMRES solves,
//!    error vs retained mode count m; gated at <2 % for the full-band ROM.
//!    Zero-mode quasi-static compliance at 20 Hz gated at <1e-3 vs the full
//!    solve (the analytic value is printed for reference).
//! 2. **Coupled Helmholtz resonator.** Box + external port fixture (same
//!    geometry as `qa-speaker-fem-bem-coupling` gate 2): ROM aperture volume
//!    velocity resonance within 8 % of the lumped prediction AND the ROM
//!    |U| curve within 10 % of the full coupled curve across 40–80 Hz.
//! 3. **Damped-wall ROM.** Sealed box with a Z = ρc(4+2i) wall: ROM +
//!    (undamped) static correction vs full solves, gated at <15 % — the
//!    correction captures the rigid-wall tail only, so damped-wall accuracy
//!    degrades toward the band edge (documented limitation).
//!
//! Timings for the full vs ROM sweeps are printed (not gated).

#[path = "../../sonium-sim-speaker-modeling/tests/support/acoustic_rom_helmholtz.rs"]
mod coupled;
#[path = "../../sonium-coupling/tests/support/acoustic_rom_fixture.rs"]
mod fixture;
#[path = "../../sonium-coupling/tests/support/acoustic_rom_gates.rs"]
mod sealed;
use coupled::gate_coupled_rom_helmholtz;
use fixture::RomQaMetrics;
use sealed::{benchmark_sealed_sweep, gate_damped_wall_rom, gate_sealed_rom_convergence};
use sonium_qa::QaResult;
use std::time::Instant;
const CASE_ID: &str = "speaker.fem-bem-rom.v1";
fn main() {
    let started = Instant::now();
    let result = std::panic::catch_unwind(|| -> Result<RomQaMetrics, String> {
        let sealed = gate_sealed_rom_convergence()?;
        let coupled = gate_coupled_rom_helmholtz()?;
        let damped = gate_damped_wall_rom()?;
        let benchmark = benchmark_sealed_sweep()?;
        Ok(RomQaMetrics {
            sealed_band_max_error: sealed.sealed_band_max_error,
            sealed_adaptive_max_error: sealed.sealed_adaptive_max_error,
            quasi_static_error: sealed.quasi_static_error,
            quasi_static_analytic_error: sealed.quasi_static_analytic_error,
            coupled_peak_error: coupled.coupled_peak_error,
            coupled_curve_error: coupled.coupled_curve_error,
            coupled_off_peak_residual: coupled.coupled_off_peak_residual,
            coupled_peak_residual: coupled.coupled_peak_residual,
            damped_max_error: damped.damped_max_error,
            benchmark_max_residual: benchmark.benchmark_max_residual,
            benchmark_speedup: benchmark.benchmark_speedup,
        })
    });
    match result {
        Ok(Ok(metrics)) => {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            let record = QaResult::passed(CASE_ID)
                .requested_backend("cpu")
                .actual_backend("cpu")
                .metric("sealed_band_max_error", metrics.sealed_band_max_error)
                .metric("sealed_adaptive_max_error", metrics.sealed_adaptive_max_error)
                .metric("quasi_static_error", metrics.quasi_static_error)
                .metric(
                    "quasi_static_analytic_error",
                    metrics.quasi_static_analytic_error,
                )
                .metric("coupled_peak_error", metrics.coupled_peak_error)
                .metric("coupled_curve_error", metrics.coupled_curve_error)
                .metric(
                    "coupled_off_peak_residual",
                    metrics.coupled_off_peak_residual,
                )
                .metric("coupled_peak_residual", metrics.coupled_peak_residual)
                .metric("damped_max_error", metrics.damped_max_error)
                .metric("benchmark_max_residual", metrics.benchmark_max_residual)
                .metric("benchmark_speedup", metrics.benchmark_speedup)
                .metric("gated_contract_count", 4.0)
                .maximum("sealed_band_max_error", 2.0e-2)
                .maximum("sealed_adaptive_max_error", 2.0e-2)
                .maximum("quasi_static_error", 1.0e-3)
                .maximum("coupled_peak_error", 8.0e-2)
                .maximum("coupled_curve_error", 1.0e-1)
                .maximum("coupled_off_peak_residual", 3.0e-2)
                .maximum("damped_max_error", 1.5e-1)
                .minimum("gated_contract_count", 4.0)
                .input_checksum("analytic/deterministic-fixture:speaker-fem-bem-rom-v1")
                .reference("full-order FEM/BEM solves, lumped Helmholtz resonance, and quasi-static compliance")
                .reference_checksum("analytic/deterministic-fixture")
                .dimension("sealed 3D box, coupled cylindrical box+port, and 41-frequency sweep")
                .formulation("production FEM acoustic ROM with coupled FEM-BEM port path")
                .tolerance("sealed <=2e-2; quasi-static <=1e-3; coupled peak <=8e-2; curve <=1e-1; off-peak residual <=3e-2; damped <=1.5e-1")
                .seed("speaker-fem-bem-rom:sealed-coupled-damped-v1")
                .timing_ms("suite", elapsed_ms)
                .elapsed_ms(elapsed_ms);
            println!(
                "QA_RESULT: {}",
                record
                    .to_json_line()
                    .expect("speaker FEM-BEM ROM result must serialize")
            );
            println!("SUCCESS");
        }
        Ok(Err(e)) => {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            println!(
                "QA_RESULT: {}",
                QaResult::failed(CASE_ID, e.clone())
                    .requested_backend("cpu")
                    .actual_backend("cpu")
                    .elapsed_ms(elapsed_ms)
                    .to_json_line()
                    .expect("speaker FEM-BEM ROM failure must serialize")
            );
            println!("FAILED: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            println!(
                "QA_RESULT: {}",
                QaResult::failed(CASE_ID, "speaker FEM-BEM ROM gate panicked")
                    .requested_backend("cpu")
                    .actual_backend("cpu")
                    .elapsed_ms(elapsed_ms)
                    .to_json_line()
                    .expect("speaker FEM-BEM ROM panic result must serialize")
            );
            println!("FAILED");
            std::process::exit(1);
        }
    }
}
