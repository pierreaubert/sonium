//! Full original LAW42 transient diagnostic; numerical parity remains unverified.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/reference_ogden_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/reference_ogden.rs"]
mod native;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let dt = dt.parse::<f64>().map_err(|e| e.to_string())?;
        let destination = std::env::args()
            .nth(2)
            .ok_or("usage: miniqa_reference_ogden DT OUTPUT_JSON REFERENCE_JSON_GZ")?;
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
        if g.case != "REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42"
            || !g.meta.normal_termination
            || g.time.len() < 2
            || g.time[0] != 0.
            || !g.time.windows(2).all(|w| w[1] > w[0])
            || *g.time.last().unwrap() > native::END
        {
            return Err("invalid original LAW42 reference".into());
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
        let initial = samples[0].internal;
        let scale = initial
            .abs()
            .max(samples.iter().map(|s| s.external.abs()).fold(0., f64::max));
        let result = serde_json::json!({"case":g.case,"verified":false,"stage":"full_transient_diagnostic","dt":dt,"native_histories":histories,"budgets":budgets,"mapped":budgets.len(),"passed":budgets.values().filter(|&&v|v<=1.).count(),"max_relative_raw_work_residual":samples.iter().map(|s|(s.balance-initial).abs()).fold(0.,f64::max)/scale,"samples":samples});
        std::fs::write(
            destination,
            serde_json::to_vec(&result).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    println!(
        "{}",
        serde_json::json!({"case":"REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42", "verified":false,
        "stage":"model_admission_only", "end_time": native::END, "model":model})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_mesh_reference_mass_and_constraints_match_starter() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.nodes.len(), 1331);
        assert_eq!(m.reference_nodes.len(), 1331);
        assert_eq!(m.bricks.len(), 1000);
        assert!((m.mass.iter().sum::<f64>() - 940000.).abs() < 1e-7);
        let center: [f64; 3] = std::array::from_fn(|d| {
            m.nodes
                .iter()
                .zip(&m.mass)
                .map(|(x, w)| x[d] * w)
                .sum::<f64>()
                / 940000.
        });
        assert!(center[0].abs() < 1e-10 && center[1].abs() < 1e-10);
        assert!((center[2] - 3.499503361188).abs() < 1e-10);
        assert_eq!(m.fixed.iter().filter(|x| x[2]).count(), 121);
        assert!(m.fixed.iter().all(|x| !x[0] && !x[1]));
        assert_eq!(m.ogden_terms, [[827.6, 2.], [55., -2.]]);
        assert_eq!(m.reference_iterations, 1000);
        assert_eq!(m.incremental_strain_formulation, 4);
        assert_eq!(m.hourglass_viscosity, 0.1);
        assert!(m.kinetic_relaxation);
        assert!(
            m.nodes
                .iter()
                .zip(&m.reference_nodes)
                .any(|(x, r)| (x[2] - r[2]).abs() > 3.)
        );
    }

    #[test]
    fn altered_reference_geometry_and_truncated_duration_are_rejected() {
        let starter = native::STARTER.replacen("      1000", "       100", 1);
        assert!(native::Model::from_decks(&starter, native::ENGINE).is_err());
        let engine = native::ENGINE.replace(" 1.01", " 0.01");
        assert!(native::Model::from_decks(native::STARTER, &engine).is_err());
    }
}
