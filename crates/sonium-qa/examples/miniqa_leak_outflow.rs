//! Selected AIRBAGB1 common cap and six-bucket mass/enthalpy loss controls.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/leak_airbag_outflow.rs"]
mod native;
#[expect(
    dead_code,
    reason = "The full thermodynamic state also serves the independent A-phase diagnostic."
)]
#[path = "../bin/support/leak_airbag_thermo.rs"]
mod thermo;
use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    pressure: f64,
    temperature: f64,
    mass: f64,
    gamma: f64,
    rnm: f64,
    initial_mass: f64,
    stored: [f64; 5],
    volume: f64,
    open_area: f64,
    dt: f64,
    response: [f64; 20],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn config() -> Result<thermo::config::Configuration, String> {
    let deck = RadDeck::parse_file(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
    )
    .map_err(|e| e.to_string())?;
    thermo::config::Configuration::from_deck(&deck)
}
fn state(c: &Control) -> thermo::State {
    thermo::State {
        pressure: c.pressure,
        temperature: c.temperature,
        mass: c.mass,
        gamma: c.gamma,
        rnm: c.rnm,
        initial_mass: c.initial_mass,
        stored: c.stored,
        viscous_pressure: 0.,
        law_levels: [0.; 5],
        reported_work: 0.,
        pressure_work: 0.,
        injection_enthalpy: 0.,
    }
}
fn validate() -> Result<f64, String> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/outflow_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(file).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.controls.len() != 432
    {
        return Err("outflow fixture provenance/scope".into());
    }
    let config = config()?;
    let mut worst: f64 = 0.;
    for (id, c) in fixture.controls.iter().enumerate() {
        let f = native::evaluate(&config, state(c), c.volume, c.open_area, c.dt)?;
        let actual = [
            f.specific_enthalpy,
            f.critical_pressure,
            f.velocity_cap,
            f.exit_density,
            f.velocity,
            f.volume_rate,
            f.mass_rate,
            f.nominal_energy_rate,
        ]
        .into_iter()
        .chain(f.mass_by_species)
        .chain(f.energy_by_species);
        for (a, b) in actual.zip(c.response) {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("outflow control{id}: {a} != {b}"));
            }
            worst = worst.max(error);
        }
        if (c.pressure <= config.external_pressure || c.open_area == 0.) && f.mass_rate != 0. {
            return Err("closed/subambient outlet leaked".into());
        }
        if (f.mass_by_species.iter().sum::<f64>() - f.mass_rate).abs()
            > 1e-12 * f.mass_rate.abs().max(1.)
        {
            return Err("outgoing species mass split mismatch".into());
        }
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!("worst scaled AIRBAGB1 error: {}", validate()?);
    println!(
        "SUCCESS: 432 original isentropic flow and species loss controls;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn initial() -> (thermo::config::Configuration, thermo::State) {
        let c = config().unwrap();
        let gas = thermo::Thermodynamics::new(
            c.clone(),
            298999.9998906,
            230028.89863522613,
            2.4e-7,
            0.9_f32 as f64,
        )
        .unwrap();
        (c, gas.state)
    }
    #[test]
    fn all_original_flow_and_species_controls_match() {
        validate().unwrap();
    }
    #[test]
    fn shared_cap_reduces_exit_speed_and_prevents_subambient_outflow() {
        let (c, mut s) = initial();
        s.pressure *= 2.;
        let a = native::evaluate(&c, s, 299000., 1., 1e-4).unwrap();
        let b = native::evaluate(&c, s, 299000., 1e12, 1.).unwrap();
        assert!(b.velocity < a.velocity);
        assert!(b.velocity <= b.velocity_cap);
        s.pressure = c.external_pressure * 0.5;
        assert_eq!(
            native::evaluate(&c, s, 299000., 1., 1.).unwrap().mass_rate,
            0.
        );
    }
    #[test]
    fn mixed_species_outflow_uses_mole_weights_and_retains_distinct_enthalpy_observations() {
        let (c, mut s) = initial();
        s.stored = [1e-5; 5];
        s.mass = s.initial_mass + s.stored.iter().sum::<f64>();
        s.rnm = s.initial_mass * c.initial_gas.constant();
        for (mass, g) in s.stored.iter().zip(c.injector.gases) {
            s.rnm += mass * g.constant();
        }
        s.pressure *= 2.;
        let f = native::evaluate(&c, s, 299000., 10., 0.01).unwrap();
        assert!(f.mass_by_species[5] > f.mass_by_species[3]);
        assert!((f.energy_by_species.iter().sum::<f64>() - f.nominal_energy_rate).abs() > 1e-10);
    }
    #[test]
    fn invalid_outflow_inputs_are_rejected() {
        let (c, s) = initial();
        assert!(native::evaluate(&c, s, 0., 1., 1.).is_err());
        assert!(native::evaluate(&c, s, 1., -1., 1.).is_err());
        assert!(native::evaluate(&c, s, 1., 1., f64::NAN).is_err());
        let bad = thermo::State { gamma: 1., ..s };
        assert!(native::evaluate(&c, bad, 1., 1., 1.).is_err());
    }
}
