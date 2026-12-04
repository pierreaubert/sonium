//! Original bag geometry and pressure-driven fullmesh mechanics diagnostic.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell kernels share the stateless viscosity helper."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared shell diagnostics validate the remaining response fields independently."
)]
#[path = "../bin/support/leak_shell_dynamics.rs"]
mod dynamics;
#[expect(
    dead_code,
    reason = "The coupled drivers consume the slot-order surface API."
)]
#[path = "../bin/support/leak_airbag_surface.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
};

fn deck_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad")
}
#[derive(Deserialize)]
struct Control {
    corners: Vec<[f64; 3]>,
    pressure: f64,
    viscous_pressure: f64,
    external_pressure: f64,
    aggregate: bool,
    response: Vec<f64>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
    original_area: f64,
    original_volume: f64,
}
fn controls() -> Result<(f64, [f64; 2]), String> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/LOIS/LEAK_MAT/airbag_surface_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(file).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.controls.len() != 7416
    {
        return Err("airbag surface fixture scope/provenance".into());
    }
    let mut area = native::SixFloat::default();
    let mut volume = native::SixFloat::default();
    let mut worst: f64 = 0.;
    let mut count = 0;
    for (id, c) in fixture.controls.iter().enumerate() {
        let r = native::face(
            &c.corners,
            c.pressure,
            c.viscous_pressure,
            c.external_pressure,
        )?;
        if c.aggregate {
            area.push(r.area)?;
            volume.push(r.volume)?;
            count += 1;
        }
        let actual: Vec<_> = r
            .normal
            .into_iter()
            .chain([r.area, r.volume])
            .chain(r.force.into_iter().flatten())
            .chain(area.bins)
            .chain(volume.bins)
            .collect();
        if c.response.len() != 29 {
            return Err("airbag surface control layout".into());
        }
        for (a, b) in actual.into_iter().zip(&c.response) {
            let error = (a - b).abs() / b.abs().max(1.);
            if !error.is_finite() || error > 1e-12 {
                return Err(format!(
                    "airbag surface control{id}: {a} != {b},error{error}"
                ));
            }
            worst = worst.max(error);
        }
    }
    if count != 612
        || area.total() != fixture.original_area
        || volume.total() != fixture.original_volume
    {
        return Err("original airbag source aggregate mismatch".into());
    }
    Ok((worst, [fixture.original_area, fixture.original_volume]))
}
fn surface() -> Result<native::Surface, String> {
    native::Surface::from_part_surface(
        &RadDeck::parse_file(deck_path()).map_err(|e| e.to_string())?,
        4,
    )
}
fn positions(d: &dynamics::Dynamics) -> BTreeMap<i64, [f64; 3]> {
    d.nodes
        .iter()
        .map(|(&id, n)| (id, n.state.position))
        .collect()
}
fn coupled() -> Result<serde_json::Value, String> {
    let initial = dynamics::assembly::initial::initialize(&deck_path())?;
    let mut state = dynamics::Dynamics::new(&initial)?;
    let surface = surface()?;
    let start = surface.evaluate(&positions(&state), 0.00010135, 0., 0.00010135)?;
    if start.faces.len() != 612
        || start.forces.len() != 602
        || start.forces.values().any(|f| *f != [0.; 6])
    {
        return Err("original bag startup surface mismatch".into());
    }
    let expected = controls()?.1;
    for (a, b) in [(start.area, expected[0]), (start.volume, expected[1])] {
        if (a - b).abs() / b.abs() > 1e-14 {
            return Err("physical deck differs from compiled original surface".into());
        }
    }
    let mut impulse = [0.; 3];
    let mut worst: f64 = 0.;
    for _ in 0..80 {
        // Diagnostic uniform pressure; original thermodynamic pressure is connected later.
        let current = surface.evaluate(&positions(&state), 0.00010145, 0., 0.00010135)?;
        let r = state.advance(&current.forces, 0.0001)?;
        for (id, node) in &r.nodes {
            for (axis, sum) in impulse.iter_mut().enumerate() {
                *sum += r.velocity_dt * (current.forces[id][axis] + node.reaction[axis]);
            }
        }
        let momentum: [f64; 3] = std::array::from_fn(|axis| {
            state
                .nodes
                .values()
                .map(|n| n.parameters.mass * n.state.velocity[axis])
                .sum()
        });
        for (a, b) in momentum.into_iter().zip(impulse) {
            worst = worst.max((a - b).abs());
        }
        if worst > 1e-12 || !worst.is_finite() {
            return Err("pressure mechanics momentum mismatch".into());
        }
        for (&id, n) in &state.nodes {
            if n.parameters.translation_fixed && n.state.position != initial.nodes[&id].folded {
                return Err("pressure support drift".into());
            }
        }
    }
    let final_surface = surface.evaluate(&positions(&state), 0.00010145, 0., 0.00010135)?;
    if final_surface.volume <= start.volume {
        return Err("positive pressure did not expand original bag".into());
    }
    Ok(
        serde_json::json!({"nodes":602,"shells":612,"initial_area":start.area,"initial_volume":start.volume,"diagnostic_final_volume":final_surface.volume,"steps":80,"end":state.time,"worst_absolute_momentum_defect":worst,"full_case_qualified":false,"physical_work_certified":false,"scope":"Original current surface geometry and uniform pressure coupled to independently integrated612-shell mechanics;prescribed diagnostic pressure,not original gas/contact trajectory"}),
    )
}
fn main() -> Result<(), String> {
    println!("worst scaled compiled surface error: {}", controls()?.0);
    println!(
        "{}",
        serde_json::to_string_pretty(&coupled()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: 7416 compiled surface controls and original pressure-driven mechanics;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn active_pressure_normals_match_all_original_runtime_faces() {
        let pressure: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/pressure_runtime_source_v1.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let nodes: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/nodal_startup_source_v1.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        assert_eq!(pressure["parith_mode"].as_u64(), Some(1));
        let surface = super::native::Surface::from_part_surface(
            &super::RadDeck::parse_file(super::deck_path()).unwrap(),
            4,
        )
        .unwrap();
        for cycle in 0..=2 {
            let epoch = &pressure["epochs"][cycle];
            let positions: super::BTreeMap<i64, [f64; 3]> = nodes["epochs"][cycle]["nodes"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(id, node)| {
                    (
                        id.parse().unwrap(),
                        std::array::from_fn(|axis| node["position"][axis].as_f64().unwrap()),
                    )
                })
                .collect();
            let response = surface
                .evaluate(
                    &positions,
                    epoch["pressure"].as_f64().unwrap(),
                    epoch["viscous_pressure"].as_f64().unwrap(),
                    epoch["external_pressure"].as_f64().unwrap(),
                )
                .unwrap();
            let faces = epoch["faces"].as_array().unwrap();
            assert_eq!(faces.len(), 612);
            for face in faces {
                let id = face["element"].as_i64().unwrap();
                for axis in 0..3 {
                    assert_eq!(
                        response.faces[&id].normal[axis],
                        face["normal"][axis].as_f64().unwrap(),
                        "cycle {cycle}, face {id}, normal {axis}"
                    );
                }
            }
        }
    }

    use super::*;
    #[test]
    fn all_compiled_geometry_pressure_and_six_bin_controls_match() {
        controls().unwrap();
    }
    #[test]
    fn original_closed_surface_pressure_advances_fullmesh_mechanics() {
        coupled().unwrap();
    }
    #[test]
    fn surface_admission_rejects_open_or_reversed_faces() {
        let s = surface().unwrap();
        let mut open = s.faces.clone();
        open.pop_last();
        assert!(native::Surface::new(open).is_err());
        let mut reversed = s.faces.clone();
        reversed.first_entry().unwrap().get_mut().reverse();
        assert!(native::Surface::new(reversed).is_err());
        let mut repeated = s.faces.clone();
        let first = repeated.first_entry().unwrap().into_mut();
        first[1] = first[0];
        assert!(native::Surface::new(repeated).is_err());
    }
    #[test]
    fn uniform_closed_surface_load_balances_and_volume_ignores_translation() {
        let initial = dynamics::assembly::initial::initialize(&deck_path()).unwrap();
        let d = dynamics::Dynamics::new(&initial).unwrap();
        let s = surface().unwrap();
        let pos = positions(&d);
        let r = s.evaluate(&pos, 0.0002, 0., 0.0001).unwrap();
        let force: [f64; 3] = std::array::from_fn(|axis| r.forces.values().map(|f| f[axis]).sum());
        assert!(force.iter().all(|f| f.abs() < 1e-12));
        let shifted = pos
            .into_iter()
            .map(|(id, p)| (id, [p[0] + 100., p[1] - 70., p[2] + 30.]))
            .collect();
        let t = s.evaluate(&shifted, 0.0002, 0., 0.0001).unwrap();
        assert!((t.volume - r.volume).abs() < 1e-8);
        assert!((t.area - r.area).abs() < 1e-8);
    }
    #[test]
    fn invalid_geometry_pressure_and_sum_updates_are_rejected() {
        assert!(native::face(&[[0.; 3]; 4], 1., 0., 0.).is_err());
        assert!(
            native::face(
                &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                f64::NAN,
                0.,
                0.
            )
            .is_err()
        );
        let mut sum = native::SixFloat::default();
        sum.push(1.).unwrap();
        let before = sum.bins;
        assert!(sum.push(f64::INFINITY).is_err());
        assert_eq!(sum.bins, before);
        let s = surface().unwrap();
        assert!(s.evaluate(&BTreeMap::new(), 1., 0., 0.).is_err());
    }
}
