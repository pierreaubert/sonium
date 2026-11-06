//! Original five-gas INJECT2 and AIRBAG1 initialization source controls.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/leak_airbag_inject2.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

fn path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad")
}
fn config() -> Result<native::Configuration, String> {
    native::Configuration::from_deck(&RadDeck::parse_file(path()).map_err(|e| e.to_string())?)
}
#[derive(Deserialize)]
struct Control {
    time: f64,
    dt: f64,
    response: [f64; 11],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    gas_parameters: Vec<[f64; 8]>,
    initial_volume: f64,
    initial_area: f64,
    initial_veps: f64,
    initial_values: [f64; 4],
    controls: Vec<Control>,
}
fn validate() -> Result<serde_json::Value, String> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/inject2_source.json.gz");
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(file).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.gas_parameters.len() != 5
        || f.controls.len() != 832
    {
        return Err("INJECT2 fixture provenance/scope changed".into());
    }
    let c = config()?;
    let initial = c.initial(f.initial_volume, f.initial_area)?;
    let mut worst: f64 = 0.;
    let mut compare = |a: f64, b: f64| -> Result<(), String> {
        let e = (a - b).abs() / b.abs().max(1.);
        if !e.is_finite() || e > 1e-12 {
            return Err(format!("original gas/injector control {a} != {b}"));
        }
        worst = worst.max(e);
        Ok(())
    };
    for (gas, expected) in c.injector.gases.iter().zip(&f.gas_parameters) {
        for (a, b) in [gas.molecular_mass]
            .into_iter()
            .chain(gas.cp)
            .chain([gas.universal])
            .zip(expected)
        {
            compare(a, *b)?;
        }
    }
    for (a, b) in [
        initial.gamma,
        initial.constant,
        initial.mass,
        initial.enthalpy,
    ]
    .into_iter()
    .zip(f.initial_values)
    {
        compare(a, b)?;
    }
    compare(initial.volume_allowance, f.initial_veps)?;
    for control in f.controls {
        let r = c.injector.sample(control.time, control.dt)?;
        for (a, b) in [r.mixture_molecular_mass]
            .into_iter()
            .chain(r.mass_levels)
            .chain(r.enthalpies)
            .zip(control.response)
        {
            compare(a, b)?;
        }
    }
    if c.surface != 4
        || c.viscosity != 0.1
        || c.injector.start != 0.
        || (initial.mass - 0.0003577971).abs() > 5e-11
    {
        return Err("original AIRBAG1 configuration differs".into());
    }
    Ok(
        serde_json::json!({"species":5,"point_controls":832,"worst_scaled_error":worst,"initial_mass":initial.mass,"initial_gamma":initial.gamma,"initial_temperature":c.temperature,"initial_enthalpy":initial.enthalpy,"full_case_qualified":false,"scope":"Physical deck gas/injector configuration,source initial state and cumulative mass/enthalpy point controls;thermodynamic A/B evolution and full native case remain incomplete"}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: original five-species INJECT2 and AIRBAG1 initial gas controls;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use sonium_qa::rad_parse::CardKind;
    #[test]
    fn compiled_gas_initialization_and_injector_points_match() {
        validate().unwrap();
    }
    #[test]
    fn molar_fractions_convert_to_mass_fractions_and_first_interval_uses_current_curve() {
        let c = config().unwrap();
        let sample = c.injector.sample(0.01, 0.01).unwrap();
        let level = c.injector.mass_scale * c.injector.mass_law.evaluate(0.01).unwrap();
        assert!((sample.mass_levels.iter().sum::<f64>() - level).abs() < 1e-20);
        assert!(sample.mass_levels[4] / level < c.injector.molar_fractions[4]);
        let averaged = c.injector.sample(0.02, 0.01).unwrap();
        let current = c.injector.sample(0.02, 0.).unwrap();
        assert!(averaged.mass_levels.iter().sum::<f64>() < current.mass_levels.iter().sum::<f64>());
        let before = c.injector.sample(-0.01, 0.01).unwrap();
        assert_eq!(before.mass_levels, [0.; 5]);
        assert_eq!(before.enthalpies, [0.; 5]);
    }
    #[test]
    fn wrong_units_species_and_variable_molar_fractions_are_rejected() {
        let deck = RadDeck::parse_file(path()).unwrap();
        let mut bad = deck.clone();
        bad.cards
            .retain(|c| !(c.kind == CardKind::MatGasPredef && c.id == Some(5)));
        assert!(native::Configuration::from_deck(&bad).is_err());
        let mut bad = deck.clone();
        let property = bad
            .cards
            .iter_mut()
            .find(|c| c.kind == CardKind::PropInject2)
            .unwrap();
        property.fields[2][2] = "1".into();
        assert!(native::Configuration::from_deck(&bad).is_err());
        let mut bad = deck;
        for c in &mut bad.cards {
            if let Some(sonium_qa::rad_parse::TypedCard::Begin(b)) = &mut c.typed {
                b.work.as_mut().unwrap()[1] = "m".into();
            }
        }
        assert!(native::Configuration::from_deck(&bad).is_err());
        assert!(native::Gas::predefined("UNKNOWN").is_err());
    }
    #[test]
    fn invalid_geometry_scales_curves_and_time_are_rejected() {
        let c = config().unwrap();
        assert!(c.initial(0., 1.).is_err());
        assert!(c.initial(1., f64::NAN).is_err());
        assert!(native::Curve::new(vec![]).is_err());
        assert!(native::Curve::new(vec![[0., 0.], [0., 1.]]).is_err());
        assert!(c.injector.sample(0., -1.).is_err());
        assert!(c.injector.sample(f64::NAN, 1.).is_err());
        let mut bad = c.injector.clone();
        bad.time_scale = 0.;
        assert!(bad.sample(1., 0.1).is_err());
        bad.time_scale = 1.;
        bad.molar_fractions = [0.; 5];
        assert!(bad.sample(1., 0.1).is_err());
    }
}
