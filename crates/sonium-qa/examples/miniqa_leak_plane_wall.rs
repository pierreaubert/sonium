//! Pinned RGWALL controls and original fixed-plane candidate admission.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent shell diagnostics share a stateless viscosity helper."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared mechanics exposes independent shell diagnostics."
)]
#[path = "../bin/support/leak_shell_dynamics.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_qa::rad_parse::RadDeck;
use std::{collections::BTreeSet, fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    node: i64,
    mode: usize,
    position: [f64; 3],
    velocity: [f64; 3],
    acceleration: [f64; 3],
    mass: f64,
    previous_dt: f64,
    dt: f64,
    predicted_penetration: i32,
    projected: i32,
    response: [f64; 16],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    controls: Vec<Control>,
}
fn validate() -> Result<serde_json::Value, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = root.join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
    let deck = RadDeck::parse_file(&path).map_err(|e| e.to_string())?;
    let initial = native::assembly::initial::initialize(&path)?;
    let mut dynamics = native::Dynamics::new(&initial)?;
    dynamics.enable_original_wall(&deck)?;
    let wall = dynamics.wall.as_ref().ok_or("missing original wall")?;
    if wall.candidates.len() != 584
        || wall.point != [100., 100., -1.5]
        || wall.normal != [0., 0., 1.]
    {
        return Err("original plane wall geometry or candidate count differs from starter".into());
    }
    let fixture: Fixture = serde_json::from_reader(GzDecoder::new(
        File::open(root.join("goldens/miniqa-refined/LOIS/LEAK_MAT/plane_wall_source.json.gz"))
            .map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.controls.len() != 8760
    {
        return Err("invalid pinned wall control scope".into());
    }
    let mut seen = BTreeSet::new();
    let mut worst: f64 = 0.;
    for c in &fixture.controls {
        // Elemental source/native masses already agree within rounding; assembly
        // can preserve their last-bit differences across shared nodes.
        if !wall.candidates.contains(&c.node)
            || (c.mass - initial.nodes[&c.node].mass).abs() > 2e-15 * c.mass
        {
            return Err("wall source control candidate/mass differs from original mesh".into());
        }
        seen.insert((c.node, c.mode, c.previous_dt.to_bits(), c.dt.to_bits()));
        let mut v = c.velocity;
        let mut a = [
            c.acceleration[0],
            c.acceleration[1],
            c.acceleration[2],
            0.,
            0.,
            0.,
        ];
        let r = wall.project(c.position, &mut v, &mut a, c.mass, c.previous_dt, c.dt);
        if i32::from(r.predicted_penetration) != c.predicted_penetration
            || i32::from(r.projected) != c.projected
        {
            return Err("RGWALL prediction/projection flag mismatch".into());
        }
        let state = native::nodal::State {
            position: c.position,
            displacement: [0.; 3],
            velocity: c.velocity,
            angular: [0.; 3],
        };
        let update = state.advance_with_wall(
            native::nodal::Parameters {
                mass: c.mass,
                inertia: 1.,
                translation_fixed: false,
            },
            native::nodal::Step {
                force: [
                    c.acceleration[0] * c.mass,
                    c.acceleration[1] * c.mass,
                    c.acceleration[2] * c.mass,
                    0.,
                    0.,
                    0.,
                ],
                previous_dt: c.previous_dt,
                dt: c.dt,
            },
            Some(wall),
        )?;
        let actual: Vec<_> = v
            .into_iter()
            .chain(a[..3].iter().copied())
            .chain(r.node_impulse.map(|x| -x))
            .chain([r.reported_work])
            .chain(update.state.velocity)
            .chain(update.state.position)
            .collect();
        for (got, expected) in actual.into_iter().zip(c.response) {
            if !got.is_finite() {
                return Err("nonfinite native wall observation".into());
            }
            worst = worst.max((got - expected).abs() / expected.abs().max(1.));
        }
    }
    if worst > 1e-12 || seen.len() != fixture.controls.len() {
        return Err(format!(
            "RGWALL controls failed: scaled error {worst},{} unique controls",
            seen.len()
        ));
    }
    Ok(
        serde_json::json!({"commit":fixture.commit,"source_controls":fixture.controls.len(),"wall_candidates":584,"fixed_nodes_excluded":18,"worst_scaled_component_error":worst,"full_case_qualified":false,"physical_work_certified":false,"scope":"Original fixed infinite frictionless plane,explicit IFQ0/ITIED0 search/projection and separate source work;8760 compiled-source controls plus native kick/drift on all584 candidate masses. TYPE7/11 forces and full END40 qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original fixed plane and pinned RGWALL controls;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_wall_candidates_and_all_compiled_source_branches_match() {
        validate().unwrap();
    }
    #[test]
    fn mechanical_driver_projects_before_drift_and_accumulates_wall_observations() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
        let deck = RadDeck::parse_file(&path).unwrap();
        let initial = native::assembly::initial::initialize(&path).unwrap();
        let mut state = native::Dynamics::new(&initial).unwrap();
        state.enable_original_wall(&deck).unwrap();
        let id = *state.wall.as_ref().unwrap().candidates.first().unwrap();
        let mass = state.nodes[&id].parameters.mass;
        let mut expected_work = 0.;
        for previous_dt in [0., 0.0001] {
            let node = state.nodes.get_mut(&id).unwrap();
            node.state.position[2] = -1.5001;
            node.state.velocity = [0., 0., -1.];
            // Cancel shell resistance to isolate the wall in the full driver.
            let external = state
                .shell_loads
                .nodes
                .iter()
                .map(|(&id, n)| (id, n.force))
                .collect();
            let r = state.advance(&external, 0.0001).unwrap();
            let projected = &r.nodes[&id];
            assert!(projected.wall.projected);
            assert_eq!(projected.state.position[2], -1.5001);
            assert_eq!(projected.state.velocity[2], 0.);
            assert_eq!(projected.wall.node_impulse, [0., 0., mass]);
            expected_work -= 0.5 * previous_dt / r.velocity_dt * mass;
        }
        assert_eq!(state.wall_impulse, [0., 0., 2. * mass]);
        assert!((state.wall_kinetic_loss - mass).abs() < 1e-18);
        assert!((state.wall_reported_work - expected_work).abs() < 1e-18);
    }
    #[test]
    fn invalid_wall_admission_preserves_existing_dynamics() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
        let initial = native::assembly::initial::initialize(&path).unwrap();
        let mut state = native::Dynamics::new(&initial).unwrap();
        let mut deck = RadDeck::parse_file(&path).unwrap();
        state.enable_original_wall(&deck).unwrap();
        let before = format!("{state:?}");
        let wall = deck
            .cards
            .iter_mut()
            .find(|c| matches!(c.typed, Some(sonium_qa::rad_parse::TypedCard::Rwall(_))))
            .unwrap();
        wall.fields[1][1] = "0.1".into();
        assert!(state.enable_original_wall(&deck).is_err());
        assert_eq!(format!("{state:?}"), before);
    }
}
