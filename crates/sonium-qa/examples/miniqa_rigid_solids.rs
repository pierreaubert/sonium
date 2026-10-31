//! Full original LAW13 transient diagnostic; numerical parity remains unverified.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/rigid_solids_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/rigid_solids.rs"]
mod native;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let dt = dt.parse::<f64>().map_err(|e| e.to_string())?;
        let destination = std::env::args()
            .nth(2)
            .ok_or("usage: miniqa_rigid_solids DT OUTPUT_JSON REFERENCE_JSON_GZ")?;
        let samples = dynamics::solve(&model, dt, 0.001)?;
        // No external response is available to the native trajectory solver.
        let path = std::env::args().nth(3).ok_or("reference path required")?;
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let mut source = String::new();
        use std::io::Read;
        flate2::read::GzDecoder::new(bytes.as_slice())
            .read_to_string(&mut source)
            .map_err(|e| e.to_string())?;
        let g: sonium_qa::rad::oc_golden::Golden =
            serde_json::from_str(&source).map_err(|e| e.to_string())?;
        if g.case != "LOIS/LOI13/solide"
            || !g.meta.normal_termination
            || g.time.len() < 2
            || g.time[0] != 0.
            || !g.time.windows(2).all(|w| w[1] > w[0])
            || *g.time.last().unwrap() > native::END
        {
            return Err("invalid original LAW13 reference".into());
        }
        let mut budgets = std::collections::BTreeMap::new();
        let mut histories = std::collections::BTreeMap::new();
        for (name, c) in &g.channels {
            if name == "TIME STEP" {
                continue;
            }
            if c.values.len() != g.time.len() || !c.values.iter().all(|v| v.is_finite()) {
                return Err(format!("invalid reference channel {name}"));
            }
            let values = samples
                .iter()
                .map(|s| {
                    s.channel(name)
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| format!("unmapped or nonfinite {name}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (mut error, mut norm) = (0., 0.);
            for (i, &t) in g.time.iter().enumerate() {
                let hi = samples
                    .partition_point(|s| s.time < t)
                    .min(samples.len() - 1);
                let lo = hi.saturating_sub(1);
                let w = if hi == lo {
                    0.
                } else {
                    (t - samples[lo].time) / (samples[hi].time - samples[lo].time)
                };
                let actual = (1. - w) * values[lo] + w * values[hi];
                let width = 0.5
                    * (g.time.get(i + 1).copied().unwrap_or(t)
                        - if i == 0 { t } else { g.time[i - 1] });
                error += width * (actual - c.values[i]).powi(2);
                norm += width * c.values[i].powi(2);
            }
            budgets.insert(
                name,
                error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * g.time.last().unwrap().sqrt()),
            );
            histories.insert(name, values);
        }
        let scale = samples.iter().map(|s| s.external.abs()).fold(0., f64::max);
        let result = serde_json::json!({"case":g.case,"verified":false,"stage":"full_transient_diagnostic","dt":dt,"native_histories":histories,"budgets":budgets,"mapped":budgets.len(),"passed":budgets.values().filter(|&&v|v<=1.).count(),"max_relative_raw_work_residual":samples.iter().map(|s|s.balance.abs()).fold(0.,f64::max)/scale,"max_rigid_error":samples.iter().map(|s|s.rigid_error).fold(0.,f64::max),"samples":samples});
        std::fs::write(
            destination,
            serde_json::to_vec(&result).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    println!(
        "{}",
        serde_json::json!({"case":"LOIS/LOI13/solide", "verified":false,
        "stage":"model_admission_only", "end_time":native::END, "model":model})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_mesh_and_generated_rigid_inertia_match_starter() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.nodes.len(), 735);
        assert_eq!(m.bricks.len(), 512);
        assert!((m.mass.iter().sum::<f64>() - 21060.).abs() < 1e-8);
        let expected = [
            (
                40,
                1110.5859375,
                [13.125, 2.5, 21.666666666666668],
                [30463.98925781, 46515.42663574, 22992.59948730],
            ),
            (
                60,
                1665.87890625,
                [13.125, 27.5, 8.333333333333334],
                [45695.98388672, 108817.1768188, 73532.93609619],
            ),
            (
                50,
                1542.48046875,
                [15., 15., 2.5],
                [48202.51464844, 48202.51464844, 86764.52636719],
            ),
        ];
        for (i, (body, (count, mass, center, diagonal))) in
            m.bodies.iter().zip(expected).enumerate()
        {
            assert_eq!(body.main, 732 + i);
            assert_eq!(body.secondary.len(), count);
            assert!((body.mass - mass).abs() < 1e-8);
            for d in 0..3 {
                assert!((body.center[d] - center[d]).abs() < 1e-10);
                assert!((body.inertia[d][d] - diagonal[d]).abs() < 1e-6);
            }
        }
        assert_eq!(m.prescribed.iter().filter(|p| p[2] == Some(1.)).count(), 44);
        assert_eq!(
            m.prescribed.iter().filter(|p| **p == [Some(0.); 3]).count(),
            73
        );
        assert_eq!(&m.mass[729..], &[0.; 6]);
    }

    #[test]
    fn centered_damping_preserves_full_duration_work_and_rigid_geometry() {
        let model = native::Model::original().unwrap();
        let samples = dynamics::solve(&model, 0.001, native::END / 4.).unwrap();
        assert_eq!(samples.first().unwrap().time, 0.);
        assert!((samples.last().unwrap().time - native::END).abs() < 1e-12);
        let scale = samples.iter().map(|s| s.external.abs()).fold(0., f64::max);
        assert!(scale > 300_000.);
        for sample in &samples {
            assert_eq!(sample.displacement.len(), 735);
            assert!(sample.rigid_error < 1e-12);
            assert!(sample.work_audit.damping_defect <= 1e-12);
            // The old half-step damping evaluation leaves a first-order
            // residual above 1e-6 on this same complete mesh and time interval.
            assert!(sample.balance.abs() / scale < 1e-7);
            assert!(sample.work_audit.balance.abs() / scale < 1e-7);
        }
        assert!(samples.last().unwrap().hourglass > 5_000.);
    }

    #[test]
    fn altered_physics_and_truncated_engine_fail_closed() {
        assert!(
            native::Model::from_decks(&native::STARTER.replace("210000", "200000"), native::ENGINE)
                .is_err()
        );
        assert!(
            native::Model::from_decks(native::STARTER, &native::ENGINE.replace("8.01", "4.01"))
                .is_err()
        );
    }
}
