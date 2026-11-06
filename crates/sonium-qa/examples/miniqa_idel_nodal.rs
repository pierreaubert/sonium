//! Diagnose native forces using observed original source motion at consecutive epochs.
//!
//! This replay deliberately consumes source motion and cannot qualify a native run.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/idel_dynamics.rs"]
mod native;
use std::collections::BTreeMap;
use std::io::BufRead;

fn replay(path: &std::path::Path) -> Result<serde_json::Value, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for line in std::io::BufReader::new(file).lines() {
        let row = line
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .map(|x| x.parse::<f64>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        rows.push(row);
    }
    replay_rows(rows)
}
fn replay_rows(rows: Vec<Vec<f64>>) -> Result<serde_json::Value, String> {
    let mut state = native::State::original()?;
    let mut epochs: BTreeMap<usize, BTreeMap<usize, Vec<f64>>> = BTreeMap::new();
    for row in rows {
        // Observer columns: clock5, physical ID, mass/inertia2, X/V/VR/A/AR15.
        if row.len() != 23
            || row.iter().any(|x| !x.is_finite())
            || row[0] < 0.
            || row[0].fract() != 0.
            || row[5] <= 0.
            || row[5].fract() != 0.
        {
            return Err("invalid source nodal observation".into());
        }
        if epochs
            .entry(row[0] as usize)
            .or_default()
            .insert(row[5] as usize, row)
            .is_some()
        {
            return Err("duplicate source nodal epoch".into());
        }
    }
    if epochs.len() != 101 || epochs.keys().copied().ne(0..=100) {
        return Err("all consecutive source epochs0..100 required".into());
    }
    let mut result = Vec::new();
    let mut final_sections = BTreeMap::new();
    for (cycle, rows) in epochs {
        if rows.keys().ne(state.position.keys()) {
            return Err("incomplete original source node coverage".into());
        }
        let dt = rows.values().next().ok_or("empty source epoch")?[2];
        let mut worst_mass = 0_f64;
        let mut worst_inertia = 0_f64;
        for (&id, row) in &rows {
            if row[2] != dt {
                return Err("inconsistent source clock".into());
            }
            state
                .position
                .insert(id, std::array::from_fn(|i| row[8 + i]));
            state
                .velocity
                .insert(id, std::array::from_fn(|i| row[11 + i]));
            if !state.plate.members.contains(&id) && id != state.plate.master {
                let node = &state.shells.model.nodes[&id];
                worst_mass = worst_mass.max((node.mass - row[6]).abs() / node.mass);
                worst_inertia = worst_inertia.max((node.inertia - row[7]).abs() / node.inertia);
            }
        }
        let shells = state
            .shells
            .evaluate(&state.position, &state.velocity, dt, 0.9)?;
        let contact = state
            .contact
            .evaluate(&state.position, &state.velocity, dt)?;
        let mut worst = [0_f64; 2];
        let mut location = [(0, 0); 2];
        let mut values = [[0.; 2]; 2];
        let mut error_squared = [0.; 2];
        let mut reference_squared = [0.; 2];
        for (&id, row) in &rows {
            if state.plate.members.contains(&id) || id == state.plate.master {
                continue;
            }
            for axis in 0..6 {
                let observed = contact.force[&id][axis] - shells.force[&id][axis];
                let expected = row[17 + axis];
                let kind = usize::from(axis >= 3);
                let error = (observed - expected).abs();
                error_squared[kind] += error * error;
                reference_squared[kind] += expected * expected;
                if error > worst[kind] {
                    worst[kind] = error;
                    location[kind] = (id, axis);
                    values[kind] = [observed, expected];
                }
            }
        }
        result.push(serde_json::json!({"cycle":cycle,"time":rows.values().next().ok_or("empty epoch")?[1],
            "mass_relative_error":worst_mass,"inertia_relative_error":worst_inertia,
            "force_max_absolute_error":worst,"locations":location,"native_source_values":values,
            "force_relative_l2_error":std::array::from_fn::<_,2,_>(|i|(error_squared[i]/reference_squared[i].max(1e-60)).sqrt()),
            "active_native_pairs":contact.pairs.len()}));
        if cycle == 100 {
            for (&id, e) in &shells.elements {
                final_sections.insert(id, serde_json::json!({"strain":e.strain,
                    "drilling_stress":e.drilling.stress,
                    "force":e.material.force,"moment":e.material.moment,
                    "points":e.material.points.iter().map(|p|serde_json::json!({"stress":p.stress,"plastic":p.plastic})).collect::<Vec<_>>() }));
            }
        }
        state.shells.elements = shells.elements;
        state.contact.inactive = contact.inactive;
    }
    Ok(
        serde_json::json!({"full_case_qualified":false,"source_response_drives_motion":true,
        "scope":"Diagnostic replay of source motion through native shell/contact kernels; excludes rigid-member force reduction. Cannot qualify independent native dynamics.","epochs":result,"final_sections":final_sections}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[derive(serde::Deserialize)]
    struct Fixture {
        commit: String,
        source_history_values_unchanged: usize,
        full_case_qualified: bool,
        rows: Vec<Vec<f64>>,
    }
    fn fixture() -> Fixture {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/nodal_runtime_source.json.gz");
        serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(path).unwrap(),
        ))
        .unwrap()
    }
    #[test]
    fn every_original_deformable_force_matches_at_101_consecutive_source_epochs() {
        let fixture = fixture();
        assert_eq!(fixture.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(fixture.source_history_values_unchanged, 92726);
        assert!(!fixture.full_case_qualified);
        let result = replay_rows(fixture.rows).unwrap();
        assert_eq!(result["source_response_drives_motion"], true);
        assert_eq!(result["full_case_qualified"], false);
        for epoch in result["epochs"].as_array().unwrap() {
            assert!(epoch["mass_relative_error"].as_f64().unwrap() < 2e-14);
            assert!(epoch["inertia_relative_error"].as_f64().unwrap() < 2e-14);
            for error in epoch["force_relative_l2_error"].as_array().unwrap() {
                assert!(error.as_f64().unwrap() < 5e-12, "{epoch}");
            }
        }
    }
    #[test]
    fn incomplete_source_motion_cannot_be_replayed() {
        let mut fixture = fixture();
        fixture.rows.pop();
        assert!(replay_rows(fixture.rows).is_err());
    }
    #[test]
    fn element_reporting_weights_match_original_part_kinetics() {
        let fixture = fixture();
        let state = native::State::original().unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/dense_original_reference.json.gz");
        let source: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(path).unwrap(),
        ))
        .unwrap();
        assert_eq!(source["case"], "INTERF/INT_7/idel7=2");
        assert_eq!(source["meta"]["normal_termination"], true);
        for cycle in [10, 100] {
            let rows: Vec<_> = fixture
                .rows
                .iter()
                .filter(|r| r[0] == cycle as f64)
                .collect();
            let time = rows[0][1];
            let sample = source["time"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (a.as_f64().unwrap() - time)
                        .abs()
                        .total_cmp(&(b.as_f64().unwrap() - time).abs())
                })
                .unwrap()
                .0;
            assert!((source["time"][sample].as_f64().unwrap() - time).abs() < 1e-9);
            let mut kinetic = 0.;
            let mut momentum = [0.; 3];
            let mut mass = 0.;
            for row in rows {
                let node = &state.shells.model.nodes[&(row[5] as usize)];
                mass += node.reporting_mass;
                for i in 0..3 {
                    kinetic += 0.5 * node.reporting_mass * row[11 + i] * row[11 + i];
                    momentum[i] += node.reporting_mass * row[11 + i];
                }
            }
            for (name, observed) in [
                ("KE", kinetic),
                ("XMOM", momentum[0]),
                ("YMOM", momentum[1]),
                ("ZMOM", momentum[2]),
                ("MASS", mass),
            ] {
                let expected = source["channels"][format!("Part_2 {name}")]["values"][sample]
                    .as_f64()
                    .unwrap();
                // Original time-history values contain seven decimal digits.
                assert!(
                    (observed - expected).abs() < 1e-6 * expected.abs() + 1e-12,
                    "cycle{cycle} {name}: {observed} != {expected}"
                );
            }
        }
    }
}
fn main() -> Result<(), String> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("source nodal trace path required")?;
    println!(
        "{}",
        serde_json::to_string_pretty(&replay(std::path::Path::new(&path))?)
            .map_err(|e| e.to_string())?
    );
    Ok(())
}
