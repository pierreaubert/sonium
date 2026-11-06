//! Complete selected AIRBAGA1 A-phase controlled history validation.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "The configuration surface identifier is used by the coupled mesh driver."
)]
#[path = "../bin/support/leak_airbag_thermo.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Step {
    time: f64,
    dt: f64,
    volume: f64,
    area: f64,
    out_mass_rate: [f64; 6],
    out_energy_rate: [f64; 6],
    response: [f64; 21],
}
#[derive(Deserialize)]
struct History {
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    updates: usize,
    initial_volume: f64,
    initial_area: f64,
    surface_mass_density: f64,
    timestep_factor: f64,
    histories: Vec<History>,
}
fn config() -> Result<native::config::Configuration, String> {
    let deck = RadDeck::parse_file(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
    )
    .map_err(|e| e.to_string())?;
    native::config::Configuration::from_deck(&deck)
}
#[cfg(test)]
fn initial() -> Result<native::Thermodynamics, String> {
    native::Thermodynamics::new(
        config()?,
        298999.9998906,
        230028.89863522613,
        2.4e-7,
        0.9_f32 as f64,
    )
}
fn values(r: native::Response) -> Vec<f64> {
    let s = r.state;
    [
        s.pressure,
        s.temperature,
        s.mass,
        s.gamma,
        s.rnm,
        s.viscous_pressure,
        s.initial_mass,
        s.reported_work,
        s.pressure_work,
        s.injection_enthalpy,
        r.timestep,
    ]
    .into_iter()
    .chain(s.stored)
    .chain(s.law_levels)
    .collect()
}
fn validate() -> Result<serde_json::Value, String> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/thermo_source.json.gz");
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(file).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.updates != 1328
        || f.histories.len() != 8
        || f.timestep_factor != 0.9_f32 as f64
    {
        return Err("gas thermodynamic fixture provenance/scope".into());
    }
    let mut worst = [0_f64; 21];
    let mut count = 0;
    for (hi, h) in f.histories.iter().enumerate() {
        let mut gas = native::Thermodynamics::new(
            config()?,
            f.initial_volume,
            f.initial_area,
            f.surface_mass_density,
            f.timestep_factor,
        )?;
        for (si, s) in h.steps.iter().enumerate() {
            let r = gas.advance(native::Step {
                time: s.time,
                dt: s.dt,
                volume: s.volume,
                area: s.area,
                out_mass_rate: s.out_mass_rate,
                out_energy_rate: s.out_energy_rate,
            })?;
            count += 1;
            for (k, (a, b)) in values(r).into_iter().zip(s.response).enumerate() {
                let error = (a - b).abs() / b.abs().max(1.);
                if !error.is_finite() || error > 1e-12 {
                    return Err(format!(
                        "gas history{hi} step{si} field{k}: {a} != {b}, error{error}"
                    ));
                }
                worst[k] = worst[k].max(error);
            }
            let s = gas.state;
            let closure = (s.mass - s.initial_mass - s.stored.iter().sum::<f64>()).abs();
            if closure > 1e-14 {
                return Err("gas species mass closure".into());
            }
        }
    }
    if count != f.updates {
        return Err("incomplete gas thermodynamic histories".into());
    }
    Ok(
        serde_json::json!({"updates":count,"histories":8,"worst_scaled_error":worst.into_iter().fold(0_f64,f64::max),"field_errors":worst,"full_case_qualified":false,"physical_work_certified":false,"scope":"Complete selected active AIRBAGA1 A-phase on controlled geometry and lagged species loss inputs;not an original coupled gas/contact trajectory"}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: 1328 original AIRBAGA1 gas updates across8 histories;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn step() -> native::Step {
        native::Step {
            time: 0.,
            dt: 0.,
            volume: 298999.9998906,
            area: 230028.89863522613,
            out_mass_rate: [0.; 6],
            out_energy_rate: [0.; 6],
        }
    }
    #[test]
    fn all_compiled_gas_histories_match() {
        validate().unwrap();
    }
    #[test]
    fn compression_viscosity_is_positive_and_expansion_viscosity_is_zero() {
        let mut a = initial().unwrap();
        let mut b = a.clone();
        let compressed = a
            .advance(native::Step {
                time: 0.1,
                dt: 0.1,
                volume: 0.99 * step().volume,
                ..step()
            })
            .unwrap();
        let expanded = b
            .advance(native::Step {
                time: 0.1,
                dt: 0.1,
                volume: 1.01 * step().volume,
                ..step()
            })
            .unwrap();
        assert!(compressed.state.viscous_pressure > 0.);
        assert_eq!(expanded.state.viscous_pressure, 0.);
        assert!(compressed.timestep > 0. && expanded.timestep > 0.);
    }
    #[test]
    fn invalid_and_overdrawn_loss_updates_preserve_all_histories() {
        let mut gas = initial().unwrap();
        gas.advance(step()).unwrap();
        let before = format!("{gas:?}");
        assert!(
            gas.advance(native::Step {
                time: 1.,
                dt: 1.,
                out_mass_rate: [1.; 6],
                ..step()
            })
            .is_err()
        );
        assert_eq!(format!("{gas:?}"), before);
        assert!(
            gas.advance(native::Step {
                time: 1.,
                dt: 1.,
                out_energy_rate: [1e300; 6],
                ..step()
            })
            .is_err()
        );
        assert_eq!(format!("{gas:?}"), before);
        assert!(
            gas.advance(native::Step {
                volume: 0.,
                ..step()
            })
            .is_err()
        );
        assert!(
            gas.advance(native::Step {
                dt: f64::NAN,
                ..step()
            })
            .is_err()
        );
        assert_eq!(format!("{gas:?}"), before);
    }
    #[test]
    fn fixed_geometry_injection_increases_mass_and_reconciles_species() {
        let mut gas = initial().unwrap();
        let mass = gas.state.mass;
        gas.advance(step()).unwrap();
        for time in [0.01, 0.02, 0.03] {
            gas.advance(native::Step {
                time,
                dt: 0.01,
                ..step()
            })
            .unwrap();
        }
        assert!(gas.state.mass > mass);
        assert!(gas.state.injection_enthalpy > 0.);
        assert_eq!(gas.state.reported_work, 0.);
        assert!(
            (gas.state.mass - gas.state.initial_mass - gas.state.stored.iter().sum::<f64>()).abs()
                < 1e-17
        );
    }
}
