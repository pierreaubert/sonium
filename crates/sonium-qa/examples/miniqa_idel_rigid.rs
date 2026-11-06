//! Original IDEL free rigid-plate compiled-source controls.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The rigid diagnostic consumes only physical plate initialization."
)]
#[path = "../bin/support/idel_model.rs"]
mod model;
#[path = "../bin/support/idel_rigid.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};
#[derive(Deserialize)]
struct Initial {
    tensor: [[f64; 3]; 3],
    rotor: native::Rotor,
}
#[derive(Deserialize)]
struct Rotation {
    old: native::Rotor,
    omega: [f64; 3],
    torque: [f64; 3],
    dt: f64,
    new: native::Rotor,
    acceleration: [f64; 3],
    inertia: [[f64; 3]; 3],
}
#[derive(Deserialize)]
struct Member {
    node: usize,
    offset: [f64; 3],
    velocity: [f64; 6],
    master_velocity: [f64; 6],
    master_acceleration: [f64; 6],
    dt12: f64,
    dt2: f64,
    acceleration: [f64; 6],
}
#[derive(Deserialize)]
struct Loads {
    master: native::Load,
    members: Vec<native::Load>,
    force: [f64; 6],
    stiffness: [f64; 2],
}
#[derive(Deserialize)]
struct Original {
    moments: [f64; 3],
    source_engine_sha256: String,
    starter_sha256: String,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    initial: Vec<Initial>,
    rotations: Vec<Rotation>,
    members: Vec<Member>,
    loads: Vec<Loads>,
    actual_original_initialization: Original,
}
fn fixture() -> Result<Fixture, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/INTERF/INT_7/idel7=2/rigid_source.json.gz");
    serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
        .map_err(|e| e.to_string())
}
fn compare(
    a: impl IntoIterator<Item = f64>,
    b: impl IntoIterator<Item = f64>,
) -> Result<f64, String> {
    let mut worst = 0_f64;
    for (a, b) in a.into_iter().zip(b) {
        let error = (a - b).abs() / b.abs().max(1.);
        worst = worst.max(error);
        if !error.is_finite() || error > 3e-14 {
            return Err(format!("rigid control native{a},source{b},error{error}"));
        }
    }
    Ok(worst)
}
fn rotor(r: native::Rotor) -> Vec<f64> {
    r.axes.into_iter().flatten().chain(r.moments).collect()
}
fn validate() -> Result<serde_json::Value, String> {
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.initial.len() != 4
        || f.rotations.len() != 128
        || f.members.len() != 1120
        || f.loads.len() != 16
    {
        return Err("rigid source control scope changed".into());
    }
    if f.actual_original_initialization.source_engine_sha256
        != "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
        || f.actual_original_initialization.starter_sha256
            != "09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48"
    {
        return Err("changed original source initialization identity".into());
    }
    let physical = model::Model::original()?;
    compare(
        native::principal(physical.plate.inertia)?.moments,
        f.actual_original_initialization.moments,
    )?;
    let mut worst = [0_f64; 5];
    for i in &f.initial {
        worst[0] = worst[0].max(compare(
            rotor(native::principal(i.tensor)?),
            rotor(i.rotor),
        )?);
    }
    let mut current = native::principal(f.initial[0].tensor)?;
    for (i, c) in f.rotations.iter().enumerate() {
        if i % 32 == 0 {
            current = native::principal(f.initial[i / 32].tensor)?;
        }
        let old = current;
        compare(rotor(old), rotor(c.old))?;
        let r = native::rotate(old, c.omega, c.torque, c.dt)?;
        current = r.rotor;
        worst[1] = worst[1].max(compare(rotor(r.rotor), rotor(c.new))?);
        worst[2] = worst[2].max(compare(
            r.acceleration
                .into_iter()
                .chain(r.inertia.into_iter().flatten()),
            c.acceleration
                .into_iter()
                .chain(c.inertia.into_iter().flatten()),
        )?);
    }
    for (i, c) in f.members.iter().enumerate() {
        if c.node != i % 70 + 1 {
            return Err("original rigid member coverage changed".into());
        }
        worst[3] = worst[3].max(compare(
            native::member(
                c.offset,
                c.velocity,
                c.master_velocity,
                c.master_acceleration,
                c.dt12,
                c.dt2,
            )?,
            c.acceleration,
        )?);
    }
    for c in &f.loads {
        if c.members.len() != 70 {
            return Err("incomplete rigid load coverage".into());
        }
        let r = native::condense(c.master, &c.members)?;
        worst[4] = worst[4].max(compare(
            r.force.into_iter().chain(r.stiffness),
            c.force.into_iter().chain(c.stiffness),
        )?);
    }
    Ok(
        serde_json::json!({"initializations":4,"rotation_epochs":128,"member_controls":1120,"load_controls":16,"original_rigid_members":70,"worst_scaled_errors":worst,"full_case_qualified":false,"physical_work_certified":false}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_free_rigid_rotation_and_all_original_members_match() {
        validate().unwrap();
    }
    #[test]
    fn original_plate_free_translation_and_failed_updates_are_atomic() {
        let m = model::Model::original().unwrap();
        let mut plate = native::Plate::new(
            m.plate.master,
            m.plate.secondary.clone(),
            m.plate.mass,
            m.plate.inertia,
        )
        .unwrap();
        let mut positions = m
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut velocities = m
            .nodes
            .iter()
            .map(|(&id, n)| {
                (
                    id,
                    [n.velocity[0], n.velocity[1], n.velocity[2], 0., 0., 0.],
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let forces = m
            .nodes
            .keys()
            .map(|&id| (id, [0.; 6]))
            .collect::<std::collections::BTreeMap<_, _>>();
        let stiffness = m.nodes.keys().map(|&id| (id, [0.; 2])).collect();
        let mut old_dt = 0.;
        let mut time = 0.;
        for k in 0..128 {
            let dt = 1e-5 * (1. + 0.1 * (k % 3) as f64);
            let r = plate
                .evaluate(&positions, &velocities, &forces, &stiffness, old_dt, dt)
                .unwrap();
            assert_eq!(r.acceleration.len(), 71);
            assert_eq!(r.force, [0.; 6]);
            assert_eq!(r.stiffness, [0.; 2]);
            for (&id, a) in &r.acceleration {
                assert_eq!(*a, [0.; 6]);
                let v = velocities.get_mut(&id).unwrap();
                for i in 0..6 {
                    v[i] += 0.5 * (old_dt + dt) * a[i];
                }
                let p = positions.get_mut(&id).unwrap();
                for i in 0..3 {
                    p[i] += dt * v[i];
                }
            }
            plate.rotor = r.rotor;
            old_dt = dt;
            time += dt;
        }
        for id in plate.members.iter().chain(std::iter::once(&plate.master)) {
            assert!((positions[id][0] - m.nodes[id].position[0] - 1000. * time).abs() < 2e-11);
            assert_eq!(velocities[id], [1000., 0., 0., 0., 0., 0.]);
        }
        let saved = plate.rotor;
        let mut incomplete = forces;
        incomplete.remove(&13);
        assert!(
            plate
                .evaluate(
                    &positions,
                    &velocities,
                    &incomplete,
                    &stiffness,
                    old_dt,
                    1e-5
                )
                .is_err()
        );
        assert_eq!(plate.rotor, saved);
    }
    #[test]
    fn invalid_inertia_and_motion_are_rejected_atomically() {
        assert!(native::principal([[0.; 3]; 3]).is_err());
        let c = fixture().unwrap().initial.remove(0);
        let old = c.rotor;
        assert!(native::rotate(old, [f64::NAN; 3], [0.; 3], 0.).is_err());
        assert_eq!(c.rotor, old);
        assert!(native::member([0.; 3], [0.; 6], [0.; 6], [0.; 6], 0., 0.).is_err());
    }
}
