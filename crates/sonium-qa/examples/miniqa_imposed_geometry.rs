//! Original final-geometry model admission; full native transient parity remains pending.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/imposed_geometry_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/imposed_geometry.rs"]
mod native;

fn main() -> Result<(), String> {
    let model = native::Model::original()?;
    if let Some(dt) = std::env::args().nth(1) {
        let dt = dt.parse::<f64>().map_err(|e| e.to_string())?;
        let output = std::env::args()
            .nth(2)
            .ok_or("usage: miniqa_imposed_geometry DT OUTPUT_JSON")?;
        let result = dynamics::solve(&model, dt, 0.001)?;
        let mut names = vec![
            "INTERNAL ENERGY".to_owned(),
            "NO NAME".to_owned(),
            "HOURGLASS ENERGY".to_owned(),
            "KINETIC ENERGY".to_owned(),
            "ROTATION ENERGY".to_owned(),
            "EXTERNAL WORK".to_owned(),
            "MASS".to_owned(),
            "ADDED MASS".to_owned(),
            "PERCENTAGE ADDED MASS".to_owned(),
            "X-MOMENTUM".to_owned(),
            "Y-MOMENTUM".to_owned(),
            "Z-MOMENTUM".to_owned(),
        ];
        names.extend(
            [
                "PLASTIC WORK",
                "SPRING ENERGY",
                "CONTACT ENERGY",
                "DAMPING CONTACT ENERGY",
                "ELASTIC CONTACT ENERGY",
                "FRICTIONAL CONTACT ENERGY",
                "INLET ENERGY",
                "INLET MASS",
                "OUTLET ENERGY",
                "OUTLET MASS",
            ]
            .map(str::to_owned),
        );
        for id in &model.observed_nodes {
            for slot in 1..=6 {
                names.push(format!("NULL {id} ~{slot}"));
            }
        }
        let histories = names
            .iter()
            .map(|name| {
                Ok((
                    name.clone(),
                    result
                        .samples
                        .iter()
                        .map(|s| {
                            s.channel(name)
                                .filter(|v| v.is_finite())
                                .ok_or_else(|| format!("invalid observation {name}"))
                        })
                        .collect::<Result<Vec<_>, String>>()?,
                ))
            })
            .collect::<Result<std::collections::BTreeMap<_, _>, String>>()?;
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({
                "case":"IMPOSED/IMPDISP_FGEO","verified":false,
            "stage":"full_transient_diagnostic","dt":dt,"solution":result,"histories":histories
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    let inertia = dynamics::initial_inertia(&model)?;
    let samples = [0., 10., 20., native::END]
        .into_iter()
        .map(|time| {
            Ok(serde_json::json!({"time":time,"motion":model.motion(time)?,
            "node_1":model.prescribed(1,time)?}))
        })
        .collect::<Result<Vec<_>, String>>()?;
    println!(
        "{}",
        serde_json::json!({"case":"IMPOSED/IMPDISP_FGEO","verified":false,
        "stage":"model_admission_only","end":native::END,
        "young":native::YOUNG,"poisson":native::POISSON,
        "physical_mass":model.physical_mass.values().sum::<f64>(),
        "prescribed_samples":samples,"model":model,"inertia":inertia})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn initial_scaled_mass_matches_independent_external_starter() {
        let model = native::Model::original().unwrap();
        let inertia = dynamics::initial_inertia(&model).unwrap();
        let added: f64 = inertia
            .scaled
            .iter()
            .zip(&inertia.physical)
            .map(|(m, p)| m[0] - p[0])
            .sum();
        // The independent external T01 stores seven significant decimal digits.
        assert!((added - 0.5427099).abs() < 1e-7);
        for (m, p) in inertia.scaled.iter().zip(&inertia.physical) {
            assert!(m[0] >= p[0] && m[1] >= p[1]);
            assert!(m.iter().all(|v| v.is_finite() && *v > 0.));
        }
    }

    #[test]
    fn original_meshes_targets_and_mass_match_starter() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.nodes.len(), 8428);
        assert_eq!(m.shells.len(), 8200);
        assert_eq!(m.target.len(), 4214);
        assert_eq!(m.observed_nodes, [1, 194, 4000]);
        assert!((m.physical_mass.values().sum::<f64>() - 20.87022228355).abs() < 1e-10);
        let mut sets = Vec::new();
        for part in [1, 2] {
            let elements: Vec<_> = m.shells.iter().filter(|s| s.part == part).collect();
            assert_eq!(elements.len(), 4100);
            sets.push(
                elements
                    .iter()
                    .flat_map(|s| s.nodes)
                    .collect::<BTreeSet<_>>(),
            );
        }
        assert!(sets[0].is_disjoint(&sets[1]));
        assert_eq!(sets[0], m.target.keys().copied().collect());
        assert_eq!(sets[0].len() + sets[1].len(), m.nodes.len());
        assert!(m.physical_mass.values().all(|m| *m > 0.));
    }

    #[test]
    fn twenty_second_motion_preserves_all_final_coordinates() {
        let m = native::Model::original().unwrap();
        assert_eq!(m.curve[0], [0., 0.]);
        assert_eq!(m.motion(20.).unwrap(), [1., 0.]);
        assert_eq!(m.motion(25.).unwrap(), [1., 0.]);
        for (&n, target) in &m.target {
            assert_eq!(m.prescribed(n, 0.).unwrap()[0], m.nodes[&n]);
            let final_state = m.prescribed(n, 25.).unwrap();
            for d in 0..3 {
                assert!((final_state[0][d] - target[d]).abs() < 5e-13);
            }
            assert_eq!(final_state[1], [0.; 3]);
        }
        assert!(m.motion(f64::NAN).is_err());
        assert!(m.motion(25.1).is_err());
        assert!(m.prescribed(8543, 10.).is_err());
    }

    #[test]
    fn changed_material_or_duration_is_rejected() {
        assert!(
            native::Model::from_sources(&native::STARTER.replace("210.0", "200.0"), native::ENGINE)
                .is_err()
        );
        assert!(
            native::Model::from_sources(
                native::STARTER,
                &native::ENGINE.replace("25.000", "24.000")
            )
            .is_err()
        );
    }
}
