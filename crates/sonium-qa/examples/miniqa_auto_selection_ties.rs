//! Checks original TYPE2 transfer checkpoints and independent mechanical identities.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_model.rs"]
mod model;
#[path = "../bin/support/auto_selection_tie_transfer.rs"]
mod native;
#[path = "../bin/support/auto_selection_ties.rs"]
mod ties;
use serde::Deserialize;
#[derive(Deserialize)]
struct Control {
    cycle: usize,
    base: usize,
    slot: usize,
    secondary: native::Node,
    main: [native::Node; 4],
    matrix: [f64; 7],
    expected: [native::Contribution; 4],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn fixture() -> Result<Fixture, String> {
    serde_json::from_reader(flate2::read::GzDecoder::new(include_bytes!(
        "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/tie_transfer_runtime_source.json.gz"
    ).as_slice())).map_err(|e| e.to_string())
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn validate() -> Result<serde_json::Value, String> {
    let f = fixture()?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 26400
        || f.controls.len() != 126
    {
        return Err("changed original TYPE2 transfer validation scope".into());
    }
    let model = model::Model::original()?;
    let system = ties::System::original(&model)?;
    let positions = system
        .node_ids
        .iter()
        .map(|id| model.nodes[id].position)
        .collect::<Vec<_>>();
    let mass = system
        .node_ids
        .iter()
        .map(|id| model.nodes[id].mass)
        .collect::<Vec<_>>();
    let inertia = system
        .node_ids
        .iter()
        .map(|id| model.nodes[id].inertia)
        .collect::<Vec<_>>();
    let zero_force = vec![[0.; 6]; 786];
    let stiffness = vec![[0.; 2]; 786];
    let initial = system.assemble(ties::Input {
        positions: &positions,
        force: &zero_force,
        mass: &mass,
        inertia: &inertia,
        stiffness: &stiffness,
    })?;
    let motion = system.project(&positions, &initial.matrices, &zero_force, &zero_force)?;
    if initial
        .force
        .iter()
        .flatten()
        .chain(motion.velocity.iter().flatten())
        .chain(motion.acceleration.iter().flatten())
        .any(|v| *v != 0.)
        || system.connections.len() != 14
        || initial.force.len() != 786
        || (initial.mass.iter().sum::<f64>() - mass.iter().sum::<f64>()).abs() > 1e-16
        || system
            .connections
            .iter()
            .any(|c| initial.mass[c.secondary] != 0. || initial.inertia[c.secondary] != 0.)
    {
        return Err("changed complete virgin TYPE2 assembly".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut worst = [0_f64; 3];
    let mut mechanical = [0_f64; 3];
    for c in f.controls {
        if c.cycle == 0 {
            let connection = system
                .connections
                .iter()
                .find(|n| positions[n.secondary] == c.secondary.position)
                .ok_or("source secondary missing from native physical tie initialization")?;
            let expected = c.main.map(|n| n.position);
            if connection.interface != if c.base == 0 { 6 } else { 7 }
                || connection
                    .main
                    .iter()
                    .any(|i| !expected.contains(&positions[*i]))
            {
                return Err(
                    "native TYPE2 initialization chose a different source main face".into(),
                );
            }
        }
        if ![0, 1, 2, 100, 1000, 4000, 10000, 30000, 49000].contains(&c.cycle)
            || ![0, 7].contains(&c.base)
            || !(1..=7).contains(&c.slot)
            || !seen.insert((c.cycle, c.base, c.slot))
        {
            return Err("missing or repeated original tie transfer".into());
        }
        let a = native::transfer(c.secondary, c.main)?;
        let actual = [
            a.matrix.to_vec(),
            a.main.into_iter().flat_map(|n| n.force).collect(),
            a.main
                .into_iter()
                .flat_map(|n| [n.mass, n.inertia, n.stiffness])
                .collect(),
        ];
        let expected = [
            c.matrix.to_vec(),
            c.expected.into_iter().flat_map(|n| n.force).collect(),
            c.expected
                .into_iter()
                .flat_map(|n| [n.mass, n.inertia, n.stiffness])
                .collect(),
        ];
        for (group, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            for (a, b) in a.into_iter().zip(b) {
                let e = (a - b).abs() / (1. + a.abs().max(b.abs()));
                worst[group] = worst[group].max(e);
                if !e.is_finite() || e > 2e-12 {
                    return Err(format!(
                        "TYPE2 transfer cycle{} base{} slot{} group{group}: {a} != {b}",
                        c.cycle, c.base, c.slot
                    ));
                }
            }
        }
        let force =
            std::array::from_fn::<_, 3, _>(|d| a.main.iter().map(|n| n.force[d]).sum::<f64>());
        let moment = std::array::from_fn::<_, 3, _>(|d| {
            c.main
                .iter()
                .zip(a.main)
                .map(|(n, f)| cross(n.position, f.force)[d])
                .sum::<f64>()
        });
        let arm = cross(c.secondary.position, c.secondary.force);
        for d in 0..3 {
            let e = (force[d] - c.secondary.force[d]).abs()
                / (1. + a.main.iter().map(|n| n.force[d].abs()).sum::<f64>());
            mechanical[0] = mechanical[0].max(e);
            let e = (moment[d] - arm[d] - c.secondary.moment[d]).abs()
                / (1. + moment[d].abs() + arm[d].abs() + c.secondary.moment[d].abs());
            mechanical[1] = mechanical[1].max(e);
        }
        let motion = std::array::from_fn(|i| {
            std::array::from_fn(|d| ((i + 1) as f64 * (d + 1) as f64 * 0.17).sin())
        });
        let projected = native::project(
            c.secondary.position,
            c.main.map(|n| n.position),
            motion,
            a.matrix,
        )?;
        let work_main: f64 = a
            .main
            .into_iter()
            .zip(motion)
            .map(|(n, v)| dot(n.force, v))
            .sum();
        let work_secondary = dot(
            c.secondary.force,
            [projected[0], projected[1], projected[2]],
        ) + dot(
            c.secondary.moment,
            [projected[3], projected[4], projected[5]],
        );
        let e = (work_main - work_secondary).abs() / (1. + work_main.abs() + work_secondary.abs());
        mechanical[2] = mechanical[2].max(e);
    }
    if mechanical.iter().any(|e| *e > 2e-12) {
        return Err(format!("TYPE2 mechanical balance: {mechanical:?}"));
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","controls":126,"maximum_scaled_errors":worst,
        "force_torque_virtual_power_errors":mechanical,"source_values_preserved":26400,
        "full_case_qualified":false,"physical_work_certified":false,
        "declared_nodes_retained":initial.force.len(),"native_tied_secondaries":system.connections.len(),
        "scope":"Original I2FOR28P_CIN force/mass/inertia transfer, native fourteen-secondary main-face initialization and complete nodal assembly/projection. Original runtime motion checkpoints and coupled transient dynamics remain separate."}),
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
    fn all_original_force_mass_transfers_and_mechanical_identities_pass() {
        validate().unwrap();
    }
    #[test]
    fn motion_projection_preserves_rigid_body_translation_and_rotation() {
        let c = fixture().unwrap().controls.remove(125);
        let transfer = native::transfer(c.secondary, c.main).unwrap();
        let omega = [0.3, -0.5, 0.7];
        let translation = [1., 2., 3.];
        let motion = c.main.map(|n| {
            let spin = cross(omega, n.position);
            std::array::from_fn(|d| translation[d] + spin[d])
        });
        let result = native::project(
            c.secondary.position,
            c.main.map(|n| n.position),
            motion,
            transfer.matrix,
        )
        .unwrap();
        let spin = cross(omega, c.secondary.position);
        for d in 0..3 {
            assert!((result[d] - translation[d] - spin[d]).abs() < 2e-12);
            assert!((result[d + 3] - omega[d]).abs() < 2e-12);
        }
    }
    #[test]
    fn degenerate_or_nonfinite_faces_cannot_transfer_mass() {
        let mut c = fixture().unwrap().controls.remove(0);
        c.main = c.main.map(|mut n| {
            n.position = [1.; 3];
            n
        });
        assert!(native::transfer(c.secondary, c.main).is_err());
        c.main[0].position[0] = f64::NAN;
        assert!(native::transfer(c.secondary, c.main).is_err());
    }
    #[test]
    fn complete_tie_assembly_preserves_mass_and_global_virtual_power() {
        let m = model::Model::original().unwrap();
        let system = ties::System::original(&m).unwrap();
        let positions = system
            .node_ids
            .iter()
            .map(|id| m.nodes[id].position)
            .collect::<Vec<_>>();
        let mass = system
            .node_ids
            .iter()
            .map(|id| m.nodes[id].mass)
            .collect::<Vec<_>>();
        let inertia = system
            .node_ids
            .iter()
            .map(|id| m.nodes[id].inertia)
            .collect::<Vec<_>>();
        let force = system
            .node_ids
            .iter()
            .map(|id| std::array::from_fn(|d| ((*id as f64) * (d + 1) as f64 * 0.013).sin()))
            .collect::<Vec<[f64; 6]>>();
        let velocity = system
            .node_ids
            .iter()
            .map(|id| std::array::from_fn(|d| ((*id as f64) * (d + 1) as f64 * 0.017).cos()))
            .collect::<Vec<[f64; 6]>>();
        let a = system
            .assemble(ties::Input {
                positions: &positions,
                force: &force,
                mass: &mass,
                inertia: &inertia,
                stiffness: &vec![[1.; 2]; 786],
            })
            .unwrap();
        let projected = system
            .project(&positions, &a.matrices, &velocity, &vec![[0.; 6]; 786])
            .unwrap();
        let original_power: f64 = force
            .iter()
            .flatten()
            .zip(projected.velocity.iter().flatten())
            .map(|(f, v)| f * v)
            .sum();
        let assembled_power: f64 = a
            .force
            .iter()
            .flatten()
            .zip(velocity.iter().flatten())
            .map(|(f, v)| f * v)
            .sum();
        let absolute_work: f64 = force
            .iter()
            .flatten()
            .zip(projected.velocity.iter().flatten())
            .map(|(f, v)| (f * v).abs())
            .sum();
        assert!((original_power - assembled_power).abs() / (1. + absolute_work) < 2e-12);
        assert!((mass.iter().sum::<f64>() - a.mass.iter().sum::<f64>()).abs() < 1e-16);
    }
}
