//! Checks independent contact-work rates against every captured original BOXBEAM pair.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Other examples consume the remaining native model diagnostics."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
#[path = "../bin/support/boxbeam_contact_work.rs"]
mod work;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Epoch {
    cycle: usize,
    dt: f64,
    positions: BTreeMap<i64, [f64; 3]>,
    velocity: BTreeMap<i64, [f64; 6]>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    epochs: Vec<Epoch>,
}

fn validate() -> Result<serde_json::Value, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/contact_runtime_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.source_history_values_unchanged != 30438
        || fixture.epochs.iter().map(|e| e.cycle).collect::<Vec<_>>() != [0, 1, 2, 100, 1000, 4000]
    {
        return Err("original full BOXBEAM contact-work scope changed".into());
    }
    let mut state = native::State::original()?;
    let mut count = 0;
    let mut self_count = 0;
    let mut force = 0_f64;
    let mut power = 0_f64;
    let mut geometric = 0_f64;
    let mut interpolation = 0_f64;
    let mut potential_difference = 0_f64;
    for e in fixture.epochs {
        state.position = e.positions;
        state.velocity = e.velocity;
        state.previous_dt = e.dt;
        let contact = state.contact.evaluate(
            &state.shells.model,
            &state.position,
            &state.velocity,
            e.dt,
            0.0015,
            0.67,
        )?;
        let rates = work::at_epoch(&state, &contact)?;
        count += contact.pairs.len();
        self_count += contact.pairs.iter().filter(|p| p.interface == 2).count();
        force = force.max(rates.force_error);
        let scale = rates.potential_rate.abs()
            + rates.nodal_power.abs()
            + rates.damping.abs()
            + rates.geometric.abs()
            + rates.interpolation.abs();
        power = power.max(rates.power_identity_error.abs() / scale.max(1.));
        geometric = geometric.max(rates.geometric.abs());
        interpolation = interpolation.max(rates.interpolation.abs());
        potential_difference = potential_difference.max(rates.source_potential_difference.abs());
    }
    if count != 92 || self_count != 26 {
        return Err(format!(
            "original contact-work pair coverage changed:{count}/{self_count}"
        ));
    }
    Ok(
        serde_json::json!({"pairs":count,"self_contact_pairs":self_count,"worst_scaled_force_error":force,
        "worst_relative_power_identity_error":power,"maximum_absolute_geometric_power":geometric,
        "maximum_absolute_interpolation_power":interpolation,"maximum_absolute_reported_potential_difference":potential_difference,
        "source_history_values_unchanged":30438,"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Independent nearest-fan potential derivative,positive damping and signed geometric/interpolation power defects over all92 original pair controls. Actual native forces checked independently. Full temporal contact-work,material/hourglass and case qualification remain required."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: independent BOXBEAM contact-power controls;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use native::contact::pair::{self, Input};

    fn flat() -> Input {
        Input {
            master: [[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]],
            master_velocity: [[0.; 3]; 4],
            secondary: [0., 0., 0.7],
            secondary_velocity: [0., 0., -0.5],
            secondary_mass: 2.,
            pair_stiffness: 1000.,
            gap: 1.,
            dt: 0.001,
            triangle: false,
        }
    }
    fn rates(input: Input) -> work::Rates {
        work::evaluate(input, &pair::evaluate(input).unwrap().unwrap()).unwrap()
    }

    #[test]
    fn all_original_contact_pairs_retain_separate_spatial_defects() {
        let report = validate().unwrap();
        assert!(
            report["worst_scaled_force_error"].as_f64().unwrap() < 1e-10,
            "{report}"
        );
        assert!(
            report["worst_relative_power_identity_error"]
                .as_f64()
                .unwrap()
                < 1e-12,
            "{report}"
        );
        assert!(report["maximum_absolute_geometric_power"].as_f64().unwrap() > 0.);
        assert!(
            report["maximum_absolute_interpolation_power"]
                .as_f64()
                .unwrap()
                > 0.
        );
    }
    #[test]
    fn centered_plane_matches_analytic_potential_and_compression_rate() {
        let r = rates(flat());
        assert!((r.potential - 500. * (0.7_f64 - 1. - 0.7_f64.ln())).abs() < 1e-12);
        assert!((r.potential_rate - 750. / 7.).abs() < 1e-12);
        assert!(r.damping > 0.);
        assert!(r.geometric.abs() < 1e-12);
        assert!(r.interpolation.abs() < 1e-12);
    }
    #[test]
    fn moving_warped_face_rate_matches_independent_potential_difference() {
        let input = Input {
            master: [
                [-1., -1., 0.],
                [1., -1., 0.5],
                [1., 1., 0.],
                [-1., 1., -0.3],
            ],
            master_velocity: [
                [0.1, 0., 0.2],
                [-0.2, 0.1, 0.],
                [0., 0.2, -0.1],
                [0.1, -0.1, 0.],
            ],
            secondary: [0.2, -0.1, 0.6],
            secondary_velocity: [0.1, 0.2, -0.4],
            ..flat()
        };
        let advance = |h: f64| Input {
            master: std::array::from_fn(|i| {
                std::array::from_fn(|d| input.master[i][d] + h * input.master_velocity[i][d])
            }),
            secondary: std::array::from_fn(|d| {
                input.secondary[d] + h * input.secondary_velocity[d]
            }),
            ..input
        };
        let finite_difference =
            (rates(advance(1e-6)).potential - rates(advance(-1e-6)).potential) / 2e-6;
        let rate = rates(input).potential_rate;
        assert!(
            (finite_difference - rate).abs() / rate.abs().max(1.) < 1e-7,
            "{finite_difference}/{rate}"
        );
    }
    #[test]
    fn altered_actual_force_and_nonfinite_geometry_are_rejected() {
        let input = flat();
        let mut original = pair::evaluate(input).unwrap().unwrap();
        original.secondary_force[0] += 1.;
        assert!(work::evaluate(input, &original).is_err());
        let mut invalid = input;
        invalid.master[0][0] = f64::NAN;
        assert!(work::evaluate(invalid, &pair::evaluate(input).unwrap().unwrap()).is_err());
    }

    #[test]
    fn captured_weak_contact_retains_roundoff_and_rejects_force_corruption() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/AMS/boxbeam/contact_work_roundoff_fixture.json");
        let fixture: serde_json::Value =
            serde_json::from_reader(File::open(path).unwrap()).unwrap();
        let input: Input = serde_json::from_value(fixture["input"].clone()).unwrap();
        let mut original = pair::evaluate(input).unwrap().unwrap();
        let rates = work::evaluate(input, &original).unwrap();
        assert!(rates.force_error > 1e-10, "{rates:?}");
        assert!(rates.force_roundoff_ratio < 1., "{rates:?}");
        assert_ne!(rates.arithmetic_power, 0., "{rates:?}");
        assert!(rates.power_identity_error.abs() < 1e-12, "{rates:?}");
        original.secondary_force[2] += 1e-4;
        assert!(work::evaluate(input, &original).is_err());
    }
}
