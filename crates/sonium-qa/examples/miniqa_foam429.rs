//! Full FOAM429 transient diagnostic; the dedicated parity binary enforces all gates.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/foam429_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/foam429.rs"]
mod native;
#[path = "../bin/support/foam429_observation.rs"]
mod observation;

fn compare(
    samples: &[dynamics::Sample],
    model: &native::Model,
    reference: &str,
) -> Result<serde_json::Value, String> {
    let g: sonium_qa::rad::oc_golden::Golden =
        serde_json::from_str(reference).map_err(|e| e.to_string())?;
    if g.case != "LOIS/FOAM/FOAM429/input_100/isolid_101"
        || !g.meta.normal_termination
        || g.time.len() < 2
        || g.time[0] != 0.
        || !g.time.windows(2).all(|p| p[1] > p[0])
        || g.time.last().copied().unwrap_or(0.) > native::END
    {
        return Err("invalid FOAM429 observation reference".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    let mut native_histories = std::collections::BTreeMap::new();
    for (name, c) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        if c.values.len() != g.time.len() || !c.values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid {name}"));
        }
        let values = samples
            .iter()
            .map(|s| observation::channel(s, model, name).ok_or_else(|| format!("unmapped {name}")))
            .collect::<Result<Vec<_>, _>>()?;
        if !values.iter().all(|x| x.is_finite()) {
            return Err(format!("nonfinite native {name}"));
        }
        let (mut error, mut norm) = (0., 0.);
        for (i, &t) in g.time.iter().enumerate() {
            let hi = samples
                .partition_point(|s| s.time < t)
                .min(samples.len() - 1);
            let value = if hi == 0 {
                values[0]
            } else {
                let lo = hi - 1;
                let f = (t - samples[lo].time) / (samples[hi].time - samples[lo].time);
                values[lo] + f * (values[hi] - values[lo])
            };
            let w = 0.5
                * (g.time.get(i + 1).copied().unwrap_or(t)
                    - if i == 0 { t } else { g.time[i - 1] });
            error += w * (value - c.values[i]).powi(2);
            norm += w * c.values[i].powi(2);
        }
        let duration = g.time[g.time.len() - 1];
        budgets.insert(
            name,
            (error / duration).sqrt() / (0.01 * (norm / duration).sqrt() + 1e-8),
        );
        native_histories.insert(name, values);
    }
    let scale = samples
        .iter()
        .map(|s| {
            s.external_work.abs().max(
                s.internal.abs() + s.kinetic + s.hourglass + s.contact_elastic + s.contact_damping,
            )
        })
        .fold(0., f64::max);
    Ok(
        serde_json::json!({"budgets":budgets, "native_histories":native_histories,
        "mapped":budgets.len(),"passed":budgets.values().filter(|&&v|v<=1.).count(),
        "max_relative_raw_work_residual":samples.iter().map(|s|s.balance.abs()).fold(0.,f64::max)/scale.max(f64::MIN_POSITIVE)}),
    )
}

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let dt = dt.parse::<f64>().map_err(|e| e.to_string())?;
        let destination = std::env::args()
            .nth(2)
            .ok_or("usage: miniqa_foam429 [DT OUTPUT_JSON]")?;
        let samples = dynamics::solve(&model, dt, 0.001)?;
        // External responses are loaded only after the entire native trajectory.
        let reference = if let Some(path) = std::env::args().nth(3) {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            if path.ends_with(".gz") {
                use std::io::Read;
                let mut text = String::new();
                flate2::read::GzDecoder::new(bytes.as_slice())
                    .read_to_string(&mut text)
                    .map_err(|e| e.to_string())?;
                text
            } else {
                String::from_utf8(bytes).map_err(|e| e.to_string())?
            }
        } else {
            include_str!("../goldens/miniqa/LOIS/FOAM/FOAM429/input_100/isolid_101.json").into()
        };
        let comparison = compare(&samples, &model, &reference)?;
        let result = serde_json::json!({"case":"LOIS/FOAM/FOAM429/input_100/isolid_101",
            "verified":false, "stage":"full_transient_diagnostic", "dt":dt,
            "nodes":model.nodes.len(), "bricks":model.bricks.len(), "samples":samples,
            "comparison":comparison});
        std::fs::write(
            destination,
            serde_json::to_vec(&result).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    println!(
        "{}",
        serde_json::json!({
            "case":"LOIS/FOAM/FOAM429/input_100/isolid_101", "verified":false,
            "stage":"model_admission_only", "nodes":model.nodes.len(),
            "bricks":model.bricks.len(), "collapsed_bricks":model.collapsed_bricks(),
            "initial_mass":model.initial_mass(), "original_end_time":native::END,
            "platens":model.platens, "deleted_shells":model.deleted_shells,
            "velocity_nodes":model.velocity_nodes,
            "fixed_nodes":model.fixed.len(), "gravity_nodes":model.gravity_nodes.len()
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_sample() -> dynamics::Sample {
        dynamics::Sample {
            time: 0.,
            displacement: vec![[0.; 3]; 1341],
            velocity: vec![[0.; 3]; 1341],
            stress: vec![[0.; 6]; 1000],
            density: vec![4.33e-7; 1000],
            element_internal: vec![0.; 1000],
            internal: 0.,
            hourglass: 0.,
            kinetic: 0.,
            foam_kinetic: 0.,
            momentum: [0.; 3],
            foam_momentum: [0.; 3],
            external_work: 0.,
            contact_elastic: 0.,
            contact_damping: 0.,
            balance: 0.,
            rigid_body_history: [[0.; 9]; 2],
        }
    }

    #[test]
    fn every_original_history_has_an_explicit_native_observation() {
        let model = native::Model::original().unwrap();
        let g: sonium_qa::rad::oc_golden::Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/LOIS/FOAM/FOAM429/input_100/isolid_101.json"
        ))
        .unwrap();
        let sample = zero_sample();
        assert_eq!(g.channels.len(), 429);
        for name in g.channels.keys().filter(|s| s.as_str() != "TIME STEP") {
            assert!(
                observation::channel(&sample, &model, name).is_some(),
                "{name}"
            );
        }
        for name in [
            "unknown",
            "PRESS UNKNOWN",
            "FOAM LAW 33 UNKNOWN",
            "FOAM429D00_th_nodes 1342 ~1",
            "Rigid bodies 1332 FOAM2D00_rbody_2 ~10",
        ] {
            assert!(
                observation::channel(&sample, &model, name).is_none(),
                "{name}"
            );
        }
    }

    #[test]
    fn source_energy_observation_does_not_replace_physical_work_balance() {
        let model = native::Model::original().unwrap();
        let mut sample = zero_sample();
        sample.contact_damping = 0.25;
        sample.balance = 0.125;
        assert_eq!(
            observation::channel(&sample, &model, "NO NAME"),
            Some(-0.125)
        );
        assert_eq!(
            observation::channel(&sample, &model, "DAMPING CONTACT ENERGY"),
            Some(0.)
        );
        assert_eq!(sample.balance, 0.125);
        sample.rigid_body_history[1][3] = 17.;
        assert_eq!(
            observation::channel(&sample, &model, "Rigid bodies 1332 FOAM2D00_rbody_2 ~4"),
            Some(17.)
        );
    }

    #[test]
    fn full_mesh_constraints_and_contact_membership() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.nodes.len(), 1341);
        assert_eq!(m.bricks.len(), 1000);
        assert_eq!(m.collapsed_bricks(), 10);
        assert_eq!(m.platens[0].secondary_nodes.len(), 121);
        assert_eq!(m.platens[1].secondary_nodes.len(), 120);
        assert_eq!(m.fixed[&1332], [true, true, false, true, true, true]);
        assert_eq!(m.fixed[&1341], [true; 6]);
        assert_eq!(m.velocity_nodes, [1332]);
        assert_eq!(m.deleted_shells, [1001, 1002]);
        assert_eq!(m.velocity_curve.first(), Some(&[0., 0.]));
        assert_eq!(m.velocity_curve.last(), Some(&[1., 0.]));
        assert!(m.gravity_curve.iter().all(|p| p[1] == -0.00981));
        // The smaller part mass retains more decimal places in the history.
        // Add the original rigid-platen mass analytically: deleted shells no
        // longer contribute PRESS MASS, but their rigid inertia is retained.
        let platen_mass: f64 = m.platens.iter().map(|p| p.initial_mass).sum();
        assert!((m.initial_mass() - platen_mass - 0.008242235).abs() < 5e-10);
        assert!(m.bricks.iter().all(|b| b.volume > 0.));
    }

    #[test]
    fn physical_edits_and_duration_truncation_fail_closed() {
        assert!(
            native::Model::from_decks(&native::STARTER.replace(".35", ".36"), native::ENGINE)
                .is_err()
        );
        assert!(
            native::Model::from_decks(
                native::STARTER,
                &native::ENGINE.replace(".6100E+00", ".1000E+00")
            )
            .is_err()
        );
        assert!(
            native::Model::from_decks(
                native::STARTER,
                &native::ENGINE.replace("1001 1002", "1001 1001")
            )
            .is_err()
        );
    }
}
