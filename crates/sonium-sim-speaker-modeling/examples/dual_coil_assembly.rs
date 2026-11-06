//! Export an assumed two-coil demonstrator, including wiring and heating failure cases.

// Rust guideline compliant 2026-10-09
use num_complex::Complex64;
use sonium_sim_speaker_modeling::dual_coil::{Coil, Connection, DualCoilAssembly, Polarity};
use sonium_sim_speaker_modeling::{
    AcousticMedium, MovingSystemSpec, baffled_piston_mechanical_radiation_impedance,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // All values are assumed demonstrator parameters, not identified JBL data.
    let coil = Coil {
        resistance_20c_ohm: 3.0,
        resistance_temperature_coefficient_per_k: 0.00393,
        temperature_c: 20.0,
        inductance_h: 0.0003,
        active_wire_length_m: 7.0,
        gap_flux_density_t: 1.0,
        winding: Polarity::Forward,
    };
    let mut second = coil.clone();
    second.gap_flux_density_t = -1.0;
    second.winding = Polarity::Reversed;
    let baseline = DualCoilAssembly {
        coils: [coil, second],
        mutual_inductance_h: -0.0001,
        moving_system: MovingSystemSpec {
            moving_mass_kg: 0.1,
            mechanical_resistance_kg_per_s: 2.5,
            stiffness_n_per_m: 5000.0,
            xmax_m: Some(0.008),
        },
    };
    let mut cases = Vec::new();
    for (name, connection, second_temperature) in [
        (
            "series_forces_add",
            Connection::Series(Polarity::Forward),
            20.0,
        ),
        (
            "series_wrong_wiring",
            Connection::Series(Polarity::Reversed),
            20.0,
        ),
        (
            "parallel_forces_add",
            Connection::Parallel(Polarity::Forward),
            20.0,
        ),
        (
            "parallel_wrong_wiring",
            Connection::Parallel(Polarity::Reversed),
            20.0,
        ),
        (
            "series_unequal_temperature",
            Connection::Series(Polarity::Forward),
            160.0,
        ),
        (
            "parallel_unequal_temperature",
            Connection::Parallel(Polarity::Forward),
            160.0,
        ),
    ] {
        let mut assembly = baseline.clone();
        assembly.coils[1].temperature_c = second_temperature;
        let mut samples = Vec::new();
        for frequency_hz in [20.0, 31.5, 50.0, 100.0, 300.0, 1100.0] {
            let external_load = baffled_piston_mechanical_radiation_impedance(
                0.165,
                frequency_hz,
                AcousticMedium::standard_air(),
            )?;
            let response = assembly.solve(
                frequency_hz,
                Complex64::new(2.83, 0.0),
                external_load,
                connection,
            )?;
            samples.push(
                serde_json::json!({"external_mechanical_impedance": external_load,
                "response": response}),
            );
        }
        cases.push(serde_json::json!({"name": name, "assembly": assembly,
            "connection": connection, "samples": samples}));
    }
    let report = serde_json::json!({
        "schema": 1,
        "scope": "Assumed rigid two-coil assembly; fixed temperatures; infinite-baffle piston load. No L150 identification, dual-gap FEM, thermal transient, distributed breakup or dual-spider geometry.",
        "piston_radius_m": 0.165,
        "cases": cases
    });
    serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
    Ok(())
}
