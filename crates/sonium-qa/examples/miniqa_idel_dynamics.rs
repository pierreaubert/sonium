//! Coupled original IDEL impact diagnostic; original numerical controls remain pending.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
use clap::Parser;
#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value_t = 0.05)]
    end: f64,
    #[arg(long, default_value_t = 0.0001)]
    maximum_dt: f64,
    #[arg(long, default_value_t = 200000)]
    maximum_cycles: usize,
}
fn row(s: &native::State, r: &native::Step) -> serde_json::Value {
    let master = s.plate.master;
    serde_json::json!({"cycle":s.cycle,"time":s.time,"dt":r.dt,"active_pairs":r.contact.pairs.len(),"kinetic_energy":r.kinetic_energy,"internal_energy":r.shells.internal_energy,"hourglass_energy":r.shells.hourglass_energy,"contact_elastic_energy":r.contact.elastic_energy,"normal_dissipation":r.contact.normal_dissipation,"friction_work":r.contact.friction_work,"master_position":s.position[&master],"master_velocity":s.velocity[&master],"full_case_qualified":false,"physical_work_certified":false,"controller":"stability-only diagnostic; original CST/DEL not yet wired"})
}
fn main() -> Result<(), String> {
    let a = Args::parse();
    let mut s = native::State::original()?;
    if !a.end.is_finite()
        || a.end <= 0.
        || a.end > s.shells.model.end
        || !a.maximum_dt.is_finite()
        || a.maximum_dt <= 0.
    {
        return Err("invalid IDEL diagnostic interval/step".into());
    }
    while s.time < a.end {
        if s.cycle >= a.maximum_cycles {
            return Err(format!("IDEL cycle limit at time{}", s.time));
        }
        let r = s
            .evaluate(a.maximum_dt.min(a.end - s.time))
            .map_err(|e| format!("IDEL cycle{},time{}:{e}", s.cycle, s.time))?;
        println!("{}", row(&s, &r));
        s.commit(r);
    }
    let r = s.evaluate(a.maximum_dt)?;
    println!("{}", row(&s, &r));
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn coupled_original_free_flight_reaches_the_observed_first_contact() {
        let mut s = super::native::State::original().unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/contact_controls_source.json.gz");
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(path).unwrap(),
        ))
        .unwrap();
        let observed_dt = source["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r[0] == 0. && r[1] == 8.)
            .unwrap()[4]
            .as_f64()
            .unwrap();
        let mut first = None;
        for _ in 0..12 {
            let r = s.evaluate(1e-4).unwrap();
            assert!((r.dt - observed_dt).abs() < 3e-15 * observed_dt);
            if !r.contact.pairs.is_empty() {
                first = Some((s.cycle, r.contact.pairs.len()));
                break;
            }
            s.commit(r);
        }
        assert_eq!(first, Some((8, 4)));
    }
    #[test]
    fn rejected_candidate_preserves_all_coupled_state() {
        let s = super::native::State::original().unwrap();
        let saved = s.plate.rotor;
        assert!(s.evaluate(f64::NAN).is_err());
        assert_eq!(s.time, 0.);
        assert_eq!(s.cycle, 0);
        assert_eq!(s.plate.rotor, saved);
        assert!(s.contact.inactive.is_empty());
    }
    #[test]
    fn post_contact_nodal_clock_matches_actual_source_epochs() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/contact_controls_source.json.gz");
        let data: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(path).unwrap(),
        ))
        .unwrap();
        let rows = data["records"].as_array().unwrap();
        let mut state = super::native::State::original().unwrap();
        let mut previous_kick = 0.;
        for cycle in 0..=12 {
            for row in rows.iter().filter(|r| r[0] == 0. && r[1] == cycle as f64) {
                let drift = row[4].as_f64().unwrap();
                let kick = row[6].as_f64().unwrap();
                assert!((state.previous_dt - drift).abs() < 3e-14 * drift);
                assert!((previous_kick - kick).abs() < 3e-14 * kick);
            }
            let step = state.evaluate(1e-4).unwrap();
            previous_kick = 0.5 * (state.previous_dt + step.dt);
            state.commit(step);
        }
    }
}
