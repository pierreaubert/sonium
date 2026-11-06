//! Replay prescribed inlet increments without advancing gas or structural state.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "This diagnostic uses only the original injector configuration."
)]
#[path = "../bin/support/leak_airbag_inject2.rs"]
mod config;
use sonium_qa::rad_parse::RadDeck;
use std::path::Path;

fn addition(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let z = sum - a;
    (sum, -((a - (sum - z)) + (b - z)))
}

#[derive(Debug, Default)]
struct Sum {
    high: f64,
    low: f64,
}
impl Sum {
    fn add(&mut self, value: f64) {
        let next = self.high + value;
        self.low += if self.high.abs() >= value.abs() {
            (self.high - next) + value
        } else {
            (value - next) + self.high
        };
        self.high = next;
    }
    fn value(&self) -> f64 {
        self.high + self.low
    }
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("expected STRUCTURAL_DT_MS GAS_DT_MS END_MS".into());
    }
    let parse = |i: usize| args[i].parse::<f64>().map_err(|e| e.to_string());
    let h = parse(0)?;
    let mu = parse(1)?;
    let end = parse(2)?;
    if [h, mu, end].iter().any(|v| !v.is_finite() || *v <= 0.) || end > 40. || mu > h {
        return Err("finite positive intervals through originalEND40 required".into());
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
    let deck = RadDeck::parse_file(&path).map_err(|e| e.to_string())?;
    let cfg = config::Configuration::from_deck(&deck)?;
    let mut levels = cfg.injector.sample(0., 0.)?.mass_levels;
    if levels != [0.; 5] {
        return Err("this original inlet replay requires zero initial injection levels".into());
    }
    let mut reported = 0.;
    let mut rounding = Sum::default();
    let mut actual = Sum::default();
    let mut time = 0.;
    let mut macrosteps = 0_u64;
    let mut microsteps = 0_u64;
    // Representative actual additions, including large counters at late times.
    let targets = [0., 0.001, 0.1, 1., 5., 10., 20., 30., 39., 40.];
    let mut target = 0;
    let mut examples = Vec::with_capacity(targets.len() * 5);
    while time < end {
        let endpoint = (((macrosteps + 1) as f64) * h).min(end);
        let dt = endpoint - time;
        let count = (dt / mu).ceil().max(1.) as usize;
        let gas_dt = dt / count as f64;
        for index in 0..count {
            let next_time = time + ((index + 1) as f64 / count as f64) * dt;
            let sample = cfg.injector.sample(next_time, gas_dt)?;
            let capture = target < targets.len() && next_time >= targets[target];
            for (i, level) in levels.iter_mut().enumerate() {
                let increment = (sample.mass_levels[i] - *level).max(0.) * sample.enthalpies[i];
                let (next, error) = addition(reported, increment);
                if capture {
                    examples.push(serde_json::json!({"time":next_time,"dt":gas_dt,
                        "species":i,"old_counter":reported,"increment":increment,
                        "new_counter":next,"roundoff":error}));
                }
                rounding.add(error);
                actual.add(increment);
                reported = next;
                *level = sample.mass_levels[i];
            }
            if capture {
                target += 1;
            }
        }
        microsteps += count as u64;
        macrosteps += 1;
        time = endpoint;
    }
    println!(
        "{}",
        serde_json::json!({"end":end,"structural_dt":h,"gas_dt":mu,
        "macrosteps":macrosteps,"microsteps":microsteps,"reported_inlet":reported,
        "actual_increment_sum":actual.value(),"independent_addition_roundoff":rounding.value(),
        "roundoff_identity":reported-actual.value()-rounding.value(),"examples":examples,
        "gas_or_mechanical_response_used":false,"full_case_qualified":false,"physical_work_certified":false})
    );
    Ok(())
}

#[test]
fn lost_positive_increments_are_retained_without_changing_the_reported_sum() {
    let mut reported = 1.;
    let mut actual = Sum { high: 1., low: 0. };
    let mut errors = Sum::default();
    let tiny = 2_f64.powi(-54);
    for _ in 0..16 {
        let (next, error) = addition(reported, tiny);
        reported = next;
        errors.add(error);
        actual.add(tiny);
    }
    assert_eq!(
        reported, 1.,
        "original accumulation must retain its rounding"
    );
    assert_eq!(
        actual.value(),
        1. + 16. * tiny,
        "physical increments must not disappear"
    );
    assert_eq!(
        errors.value(),
        -16. * tiny,
        "independent addition errors must have the correct sign"
    );
}
