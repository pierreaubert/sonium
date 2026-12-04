//! Admission for the separate original short TYPE7 timestep-deletion impact.

// Rust guideline compliant 2026-02-21

use super::{Case, Interface, Model, Shell, checksum, numbers};
use std::collections::BTreeMap;

const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/original_starter.rad"
);
const SHA: &str = "fc0c7bfcaa911c523e5d50f6c4f60e9afb9575cc6fc8b01eb74cc2de7ee927a4";

fn rows(card: &str) -> Result<Vec<&str>, String> {
    let marker = format!("{card}\n");
    Ok(STARTER
        .split_once(&marker)
        .ok_or("missing original card")?
        .1
        .lines()
        .take_while(|line| !line.starts_with('/'))
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect())
}

pub(super) fn model() -> Result<Model, String> {
    if checksum(STARTER) != SHA {
        return Err("dtmin_02 original starter identity changed".into());
    }
    let mut node_ids = Vec::new();
    let mut reference = Vec::new();
    let mut index = BTreeMap::new();
    for row in rows("/NODE")? {
        let values: Vec<_> = row.split_whitespace().collect();
        if values.len() != 4 {
            return Err("invalid original dtmin node".into());
        }
        let id = values[0].parse::<usize>().map_err(|e| e.to_string())?;
        let xyz = std::array::from_fn(|d| values[d + 1].parse::<f64>().unwrap_or(f64::NAN));
        if xyz.iter().any(|v| !v.is_finite()) || index.insert(id, node_ids.len()).is_some() {
            return Err("nonfinite or duplicate original dtmin node".into());
        }
        node_ids.push(id);
        reference.push(xyz);
    }
    let lookup = |id: usize| {
        index
            .get(&id)
            .copied()
            .ok_or_else(|| format!("unknown node {id}"))
    };
    let mut shells = Vec::new();
    for part in 0..2 {
        for row in rows(&format!("/SHELL/{}", part + 1))? {
            let values = numbers::<usize>(row);
            if values.len() != 6 || values[5] != 0 {
                return Err("unsupported original dtmin shell".into());
            }
            let mut nodes = [0; 4];
            for d in 0..4 {
                nodes[d] = lookup(values[d + 1])?;
            }
            shells.push(Shell {
                id: values[0],
                nodes,
                part,
            });
        }
    }
    let group = |id: usize| -> Result<Vec<usize>, String> {
        rows(&format!("/GRNOD/NODE/{id}"))?
            .iter()
            .skip(1)
            .flat_map(|row| numbers::<usize>(row))
            .map(lookup)
            .collect()
    };
    let fixed = group(2)?;
    let selected: Vec<_> = rows("/GRSHEL/SHEL/1")?
        .iter()
        .skip(1)
        .flat_map(|row| numbers::<usize>(row))
        .map(|id| {
            shells
                .iter()
                .position(|shell| shell.id == id && shell.part == 1)
                .ok_or_else(|| format!("unknown master shell {id}"))
        })
        .collect::<Result<_, _>>()?;
    if node_ids.len() != 109 || shells.len() != 72 || fixed.len() != 60 || selected.len() != 25 {
        return Err("original dtmin topology changed".into());
    }
    let first = rows("/INTER/TYPE7/1")?;
    let second = rows("/INTER/TYPE7/2")?;
    if numbers::<usize>(first[1]) != [3, 10, 5, 0, 12, 0, 0, 0]
        || numbers::<f64>(first[4]) != [0., 0., 0.1, 0., 0.]
        || numbers::<f64>(second[3]) != [0., 0., 0.0002]
        || numbers::<f64>(rows("/INIVEL/TRA/1")?[1]) != [1000., 0., 0., 14., 0.]
    {
        return Err("original dtmin contact or loading controls changed".into());
    }
    let interfaces = [
        Interface {
            secondary: group(3)?,
            master_part: 1,
            stiffness_formulation: 5,
            gap_scale: None,
            minimum_gap: Some(0.1),
            master_shells: Some(selected.clone()),
            // Original engine /DT/INTER/DEL:0.67 0.006E-2; the scale
            // affects integration, not the unscaled I7FOR3 deletion test.
            deletion_dt: Some(0.00006),
        },
        Interface {
            secondary: group(5)?,
            master_part: 0,
            stiffness_formulation: 0,
            gap_scale: None,
            minimum_gap: None,
            master_shells: None,
            deletion_dt: Some(0.0002),
        },
    ];
    if interfaces
        .iter()
        .any(|interface| interface.secondary.len() != 40)
    {
        return Err("original dtmin secondary coverage changed".into());
    }
    // TYPE19/3 uses GRNOD10={1147,1148} against SURF10, the selected
    // fixed rear quads. Both secondaries are stationary and disconnected
    // from all material elements. Prove this interface stays separated;
    // do not substitute a general TYPE19 implementation or drop a live pair.
    if numbers::<usize>(rows("/INTER/TYPE19/3")?[1]) != [10, 10, 0, 0, 0, 0, 0, 0]
        || numbers::<usize>(rows("/GRNOD/GRNOD/10")?[1]) != [8, 9]
        || group(8)? != [lookup(1147)?, lookup(1148)?]
        || group(9)? != [lookup(1148)?]
    {
        return Err("original TYPE19 boundary membership changed".into());
    }
    let wall_nodes = [lookup(1147)?, lookup(1148)?];
    let damping = sonium_fem::physics::solid::contact::gap_penalty::GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: 0.,
        friction: 0.,
    };
    for &si in &selected {
        let shell = &shells[si];
        if shell.nodes.iter().any(|node| !fixed.contains(node)) {
            return Err("TYPE19 master is not permanently fixed".into());
        }
        for &node in &wall_nodes {
            if shells.iter().any(|shell| shell.nodes.contains(&node)) {
                return Err("TYPE19 secondary has material coupling".into());
            }
            let response = sonium_fem::physics::solid::contact::quad_gap::quad_gap_response(
                shell.nodes.map(|n| reference[n]),
                [[0.; 3]; 4],
                reference[node],
                [0.; 3],
                1e-10,
                super::YOUNG,
                0.5,
                damping,
            )?;
            if response.is_some() {
                return Err("TYPE19 has a live original pair".into());
            }
        }
    }
    Ok(Model {
        case: Case::Dtmin,
        node_ids,
        reference,
        shells,
        fixed,
        interfaces,
        wall_master: lookup(1148)?,
        wall_point: [1., 1., 0.],
        wall_secondary: group(7)?,
        wall_velocity: [0.; 3],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closing_time_and_removal_boundary_match_compiled_original_source() {
        use sonium_fem::physics::solid::contact::{
            gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
        };
        let fixture:serde_json::Value=serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/type7_timestep_reference.json")).unwrap();
        let controls = fixture["controls"].as_array().unwrap();
        assert_eq!(controls.len(), 75);
        for control in controls {
            let value = |key: &str| control[key].as_f64().unwrap();
            let gap = value("gap");
            let response = quad_gap_response(
                [
                    [-10., -10., 0.],
                    [10., -10., 0.],
                    [10., 10., 0.],
                    [-10., 10., 0.],
                ],
                [[0.; 3]; 4],
                [0., 0., gap - value("overlap")],
                [0., 0., value("normal_velocity")],
                1.,
                100.,
                gap,
                GapContactDamping {
                    normal_ratio: 0.05,
                    quadratic_ratio: 0.4,
                    tangential_ratio: 0.,
                    friction: 0.,
                },
            )
            .unwrap()
            .unwrap();
            let expected = value("time_step");
            assert!(
                (response.kinematic_time_step - expected).abs() <= 2e-15 * expected.abs(),
                "{control}"
            );
            let minimum = if value("interface_minimum") > 0. {
                value("interface_minimum")
            } else {
                value("global_minimum")
            };
            assert_eq!(
                response.kinematic_time_step <= minimum,
                control["remove"].as_bool().unwrap(),
                "{control}"
            );
        }
    }

    #[test]
    fn distinct_original_mesh_loading_and_deletion_controls_are_retained() {
        let model = model().unwrap();
        assert_eq!((model.node_ids.len(), model.shells.len()), (109, 72));
        assert_eq!(
            model.interfaces[0].master_shells.as_ref().unwrap().len(),
            25
        );
        assert_eq!(model.interfaces[0].minimum_gap, Some(0.1));
        assert_eq!(model.interfaces[0].deletion_dt, Some(0.00006));
        assert_eq!(model.interfaces[1].deletion_dt, Some(0.0002));
        assert_eq!(model.wall_velocity, [0.; 3]);
        assert_eq!(model.case.end(), 0.0025);
    }

    #[test]
    fn full_duration_keeps_initial_momentum_and_maps_every_original_history() {
        let model = model().unwrap();
        let samples = super::super::solve_case(Case::Dtmin, 1e-6, 1e-5).unwrap();
        assert_eq!(samples.last().unwrap().time, Case::Dtmin.end());
        let mass = super::super::part_mass(&model, 0);
        assert!((samples[0].momentum[0][0] - 1000. * mass).abs() < 1e-12);
        assert!((samples[0].kinetic[0] - 0.5e6 * mass).abs() < 1e-9);
        assert!(samples.last().unwrap().deactivated_count[0] > 0);
        // The ball opens away from the plane even while initially behind
        // it. RGWALL must never catch it or book artificial external work.
        for sample in &samples {
            assert_eq!(sample.wall_impulse, [0.; 3]);
            assert_eq!(sample.reported_wall_external_work, 0.);
        }
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02.json"
        ))
        .unwrap();
        for name in golden["channels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
        {
            for sample in &samples {
                assert!(sample.channel(name, &model).unwrap().is_finite(), "{name}");
            }
        }
    }

    #[test]
    fn every_history_matches_original_source_at_the_same_timestep() {
        let model = model().unwrap();
        let samples = super::super::solve_case(Case::Dtmin, 1e-6, 1e-6).unwrap();
        let compressed = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/coarse_reference.json.gz"
        );
        let reference: serde_json::Value =
            serde_json::from_reader(flate2::read::GzDecoder::new(&compressed[..])).unwrap();
        let times = reference["time"].as_array().unwrap();
        assert_eq!(times.len(), samples.len());
        assert_eq!(reference["meta"]["normal_termination"], true);
        assert_eq!(reference["meta"]["deck_sha256"]["starter"], SHA);
        assert_eq!(
            reference["meta"]["exe_sha256"]["engine"],
            "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
        );
        let source_times: Vec<_> = times.iter().map(|t| t.as_f64().unwrap()).collect();
        let native_times: Vec<_> = samples.iter().map(|sample| sample.time).collect();
        // The original single-precision T01 rounds a few time knots. Keep
        // both grids and integrate their exact piecewise-linear union.
        let mut knots = source_times.clone();
        knots.extend_from_slice(&native_times);
        knots.sort_by(f64::total_cmp);
        knots.dedup();
        let interpolate = |time: &[f64], values: &[f64], t: f64| {
            let hi = time.partition_point(|x| *x < t).min(time.len() - 1);
            let lo = hi.saturating_sub(1);
            if t == time[hi] || hi == lo {
                values[hi]
            } else {
                let ratio = (t - time[lo]) / (time[hi] - time[lo]);
                values[lo] + ratio * (values[hi] - values[lo])
            }
        };
        let mut checked = 0;
        for (name, channel) in reference["channels"].as_object().unwrap() {
            if name == "TIME STEP" {
                continue;
            }
            let values = channel["values"].as_array().unwrap();
            assert_eq!(values.len(), samples.len());
            let source_values: Vec<_> = values.iter().map(|x| x.as_f64().unwrap()).collect();
            let native_values: Vec<_> = samples
                .iter()
                .map(|sample| sample.channel(name, &model).unwrap())
                .collect();
            let mut error = 0.;
            let mut norm = 0.;
            for window in knots.windows(2) {
                let a = interpolate(&source_times, &source_values, window[0]);
                let b = interpolate(&source_times, &source_values, window[1]);
                let e0 = interpolate(&native_times, &native_values, window[0]) - a;
                let e1 = interpolate(&native_times, &native_values, window[1]) - b;
                let width = window[1] - window[0];
                error += width * (e0 * e0 + e0 * e1 + e1 * e1) / 3.;
                norm += width * (a * a + a * b + b * b) / 3.;
            }
            let budget = (error / Case::Dtmin.end()).sqrt()
                / (0.01 * (norm / Case::Dtmin.end()).sqrt() + 1e-8);
            assert!(budget <= 1., "{name}: {budget}");
            checked += 1;
        }
        assert_eq!(checked, 70);
        // This regression establishes a discrete implementation match only.
        // Source/native convergence is independently audited and remains failed.
    }
}
