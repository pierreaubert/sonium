//! Original LAW19 full-mesh shell assembly diagnostic; no transient qualification.

#![expect(
    clippy::duplicate_mod,
    reason = "The independent quad and triangle diagnostics each own the same stateless viscosity helper."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared shell diagnostics expose additional independently tested fields."
)]
#[path = "../bin/support/leak_shell_assembly.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

fn mesh() -> Result<native::initial::InitialState, String> {
    native::initial::initialize(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
    )
}
fn motion(state: &native::initial::InitialState) -> BTreeMap<i64, native::Motion> {
    state
        .nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                native::Motion {
                    position: n.folded,
                    velocity: [0.; 3],
                    angular: [0.; 3],
                },
            )
        })
        .collect()
}
#[derive(Deserialize)]
struct Observed {
    full_case_qualified: bool,
    columns: Vec<String>,
    records: Vec<Vec<f64>>,
}
fn validate() -> Result<serde_json::Value, String> {
    let state = mesh()?;
    let mut assembly = native::ShellAssembly::new(&state)?;
    let response = assembly.advance(&motion(&state), 0., 0., 0.)?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/quad_startup/cdt_controls.json.gz");
    let obs: Observed = serde_json::from_reader(GzDecoder::new(
        File::open(fixture).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if obs.full_case_qualified
        || obs.records.len() != 3528
        || obs.columns.get(22).map(String::as_str) != Some("dt")
    {
        return Err("CDT observation scope/columns changed".into());
    }
    let mut worst: f64 = 0.;
    let mut seen = std::collections::BTreeSet::new();
    for row in &obs.records {
        if row.len() != 23 {
            return Err("CDT record arity".into());
        }
        if row[0] != 1. || row[2] != 0. {
            continue;
        }
        let id = row[1] as i64;
        if !seen.insert(id) {
            return Err("duplicate startup CDT record".into());
        }
        let l = response
            .limits
            .get(&id)
            .ok_or("missing actual ordinary quad")?;
        for (a, b) in [
            (l.dt, row[22]),
            (l.translation_stiffness, row[20]),
            (l.rotation_stiffness, row[21]),
        ] {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!("fullmesh initial limit mismatch{id}: {a} != {b}"));
            }
            worst = worst.max(error);
        }
    }
    if seen.len() != 588
        || response.nodes.len() != 602
        || response.limits.len() != 612
        || response.nodes.values().any(|n| {
            n.force != [0.; 6] || n.translation_stiffness <= 0. || n.rotation_stiffness != 0.
        })
        || response.material_caller_work != 0.
        || response.hourglass_work != 0.
        || (assembly.initial_energy - 4.470748992290622).abs() > 1e-12
    {
        return Err("original fullmesh shell startup mismatch".into());
    }
    Ok(
        serde_json::json!({"nodes":602,"shells":612,"ordinary_quads":588,"tr3_triangles":24,"actual_original_startup_limits_checked":seen.len(),"worst_scaled_limit_error":worst,"initial_shell_energy":assembly.initial_energy,"minimum_shell_dt":response.minimum_dt,"full_case_qualified":false,"scope":"Independent shell histories and nodal force/stiffness assembly; no nodal transient,gas or contact qualification"}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: all original LAW19 shells initialize and assemble;no full-case qualification"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn loaded(state: &native::initial::InitialState) -> BTreeMap<i64, native::Motion> {
        motion(state)
            .into_iter()
            .map(|(id, mut m)| {
                if !state.nodes[&id].translation_fixed {
                    let [x, y, z] = m.position;
                    let velocity = [
                        0.0003 * y,
                        -0.0002 * x,
                        0.001 * (x * 0.02).sin() + 0.0005 * z,
                    ];
                    m.velocity = velocity;
                    m.position = std::array::from_fn(|a| m.position[a] + 0.01 * velocity[a]);
                }
                (id, m)
            })
            .collect()
    }
    #[test]
    fn all_original_shells_reset_and_match_actual_engine_quad_limits() {
        validate().unwrap();
    }
    #[test]
    fn shared_nodes_preserve_internal_force_balance_and_constrained_reactions() {
        let state = mesh().unwrap();
        let mut a = native::ShellAssembly::new(&state).unwrap();
        a.advance(&motion(&state), 0., 0., 0.).unwrap();
        let r = a.advance(&loaded(&state), 0.01, 0.01, 0.).unwrap();
        let mut sum = [0.; 3];
        let mut norm = 0.;
        for n in r.nodes.values() {
            for k in 0..3 {
                sum[k] += n.force[k];
                norm += n.force[k].abs();
            }
        }
        assert!(norm > 1e-8);
        assert!(sum.iter().all(|v| v.abs() < 1e-12 * norm.max(1.)));
        assert!(
            state
                .nodes
                .iter()
                .filter(|(_, n)| n.translation_fixed)
                .any(|(id, _)| r.nodes[id].force.iter().any(|f| *f != 0.))
        );
        assert!(r.material_caller_work.is_finite() && r.hourglass_work.is_finite());
        assert_eq!(
            r.minimum_dt,
            r.limits
                .values()
                .map(|l| l.dt)
                .fold(f64::INFINITY, f64::min)
        );
    }
    #[test]
    fn failed_element_preserves_every_committed_shell_history() {
        let state = mesh().unwrap();
        let mut a = native::ShellAssembly::new(&state).unwrap();
        a.advance(&motion(&state), 0., 0., 0.).unwrap();
        let good = loaded(&state);
        let before = format!("{a:?}");
        let mut clean = a.clone();
        let mut bad = good.clone();
        // Collapse the last element after preceding elements have trial updates.
        for id in &state.elements.last_key_value().unwrap().1.nodes {
            bad.get_mut(id).unwrap().position = [0.; 3];
        }
        assert!(a.advance(&bad, 0.01, 0.01, 0.).is_err());
        assert_eq!(format!("{a:?}"), before);
        let r = a.advance(&good, 0.01, 0.01, 0.).unwrap();
        let expected = clean.advance(&good, 0.01, 0.01, 0.).unwrap();
        assert_eq!(format!("{r:?}"), format!("{expected:?}"));
    }
    #[test]
    fn incomplete_and_nonfinite_motion_and_missing_startup_are_rejected() {
        let state = mesh().unwrap();
        let mut a = native::ShellAssembly::new(&state).unwrap();
        let good = motion(&state);
        let before = format!("{a:?}");
        let mut bad = good.clone();
        bad.pop_last();
        assert!(a.advance(&bad, 0., 0., 0.).is_err());
        let mut bad = good.clone();
        bad.insert(-1, *good.first_key_value().unwrap().1);
        assert!(a.advance(&bad, 0., 0., 0.).is_err());
        let mut bad = good.clone();
        bad.first_entry().unwrap().get_mut().velocity[0] = f64::NAN;
        assert!(a.advance(&bad, 0., 0., 0.).is_err());
        assert!(a.advance(&good, 0.01, 0.01, 0.).is_err());
        assert_eq!(format!("{a:?}"), before);
    }
}
