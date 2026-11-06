//! Validates complete BOXBEAM contact search, force scatter, and AMS inertia.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "The full transient driver also uses the solver and product helpers."
)]
#[path = "../bin/support/ams_mass.rs"]
mod mass;
#[expect(
    dead_code,
    reason = "Captured states validate assembled outputs rather than every shell intermediate."
)]
#[path = "../bin/support/boxbeam_shells.rs"]
mod shells;
use shells::model;
#[path = "../bin/support/boxbeam_contact.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Surface {
    masters: Vec<[i64; 4]>,
    secondaries: Vec<i64>,
    gap: f64,
    stiffness: Vec<f64>,
}
#[derive(Deserialize)]
struct Pair {
    interface: i64,
    secondary: i64,
    masters: [i64; 4],
    overlap: f64,
    tangent: f64,
    force: [[f64; 3]; 5],
    weights: [f64; 4],
    normal: [f64; 3],
    secondary_mass: f64,
    coefficients: [f64; 3],
}
#[derive(Deserialize)]
struct Epoch {
    cycle: usize,
    dt: f64,
    positions: BTreeMap<i64, [f64; 3]>,
    velocity: BTreeMap<i64, [f64; 6]>,
    pairs: Vec<Pair>,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    surfaces: BTreeMap<i64, Surface>,
    epochs: Vec<Epoch>,
}
#[derive(Deserialize)]
struct MatrixEpoch {
    rows: BTreeMap<i64, BTreeMap<i64, f64>>,
}
#[derive(Deserialize)]
struct Matrices {
    commit: String,
    full_case_qualified: bool,
    source_history_values_unchanged: usize,
    epochs: Vec<MatrixEpoch>,
}

fn validate() -> Result<serde_json::Value, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("goldens/miniqa-refined/AMS/boxbeam");
    let fixture: Fixture = serde_json::from_reader(GzDecoder::new(
        File::open(root.join("contact_runtime_source.json.gz")).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.source_history_values_unchanged != 30438
        || fixture.epochs.iter().map(|e| e.cycle).collect::<Vec<_>>() != [0, 1, 2, 100, 1000, 4000]
    {
        return Err("original full BOXBEAM contact scope changed".into());
    }
    let model = model::Model::original()?;
    let contact = native::Contact::from_model(&model)?;
    let mut state = shells::State::original()?;
    let matrices: Matrices = serde_json::from_reader(GzDecoder::new(
        File::open(root.join("ams_runtime_source.json.gz")).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if matrices.commit != fixture.commit
        || matrices.full_case_qualified
        || matrices.source_history_values_unchanged != 30438
        || matrices.epochs.len() != 3
    {
        return Err("original complete coupled AMS matrix scope changed".into());
    }
    let mut matrix_error = 0_f64;
    for (&id, surface) in &contact.surfaces {
        let expected = &fixture.surfaces[&id];
        if surface.gap != expected.gap
            || surface.secondaries.iter().copied().collect::<Vec<_>>() != expected.secondaries
            || surface
                .masters
                .iter()
                .map(|(nodes, _)| *nodes)
                .collect::<Vec<_>>()
                != expected.masters
            || surface.masters.iter().map(|(_, k)| *k).collect::<Vec<_>>() != expected.stiffness
        {
            return Err(format!(
                "original BOXBEAM physical topology/defaults differ:{id}"
            ));
        }
    }
    let mut worst = [0_f64; 6];
    let mut pairs = 0;
    let mut self_contact = 0;
    let mut force_controls = 0;
    for epoch in fixture.epochs {
        let actual = contact.evaluate(
            &model,
            &epoch.positions,
            &epoch.velocity,
            epoch.dt,
            0.0015,
            0.67,
        )?;
        if epoch.cycle <= 2 {
            // Advance our own material/hourglass/mass history from virgin state.
            // Only nodal kinematics are controlled source inputs in this check.
            let assembled = state.evaluate(
                &epoch.positions,
                &epoch.velocity,
                shells::Controls {
                    dt: epoch.dt,
                    target: 0.0015,
                    factor: 0.67,
                },
            )?;
            let quads: Vec<_> = model
                .quads
                .iter()
                .map(|(&id, q)| mass::Quad {
                    nodes: q.nodes,
                    increment: assembled.elements[&id].mass_increment,
                    enabled: true,
                })
                .collect();
            let couplings: Vec<_> = actual
                .couplings
                .iter()
                .map(|&(nodes, increment)| mass::Coupling { nodes, increment })
                .collect();
            let physical = model.nodes.iter().map(|(&id, n)| (id, n.mass)).collect();
            let selected = model.nodes.keys().map(|&id| (id, true)).collect();
            let operator =
                mass::Mass::from_quads_and_couplings(&physical, &selected, &quads, &couplings)?;
            let expected = &matrices.epochs[epoch.cycle].rows;
            if operator.rows().keys().ne(expected.keys()) {
                return Err("coupled native AMS row coverage differs".into());
            }
            for (&node, row) in operator.rows() {
                for key in row.keys().chain(expected[&node].keys()) {
                    let a = row.get(key).copied().unwrap_or(0.);
                    let b = expected[&node].get(key).copied().unwrap_or(0.);
                    matrix_error = matrix_error.max((a - b).abs() / b.abs().max(1.));
                }
            }
            state.elements = assembled.elements;
        }
        let expected: BTreeMap<_, _> = epoch
            .pairs
            .iter()
            .map(|p| ((p.interface, p.secondary, p.masters), p))
            .collect();
        if actual.pairs.len() != expected.len()
            || expected.len() != epoch.pairs.len()
            || actual.inactive != contact.inactive
        {
            return Err(format!(
                "original contact admission/history differs at{}",
                epoch.cycle
            ));
        }
        let mut expected_force: BTreeMap<_, _> =
            model.nodes.keys().map(|&id| (id, [0.; 3])).collect();
        let mut expected_stiffness: BTreeMap<_, _> =
            model.nodes.keys().map(|&id| (id, 0.)).collect();
        for p in &actual.pairs {
            let e = expected
                .get(&(p.interface, p.secondary, p.masters))
                .ok_or("unexpected native contact pair")?;
            let r = &p.response;
            let fields = [
                (vec![r.overlap], vec![e.overlap]),
                (r.weights.to_vec(), e.weights.to_vec()),
                (r.normal.to_vec(), e.normal.to_vec()),
                (vec![r.tangent], vec![e.tangent]),
                (p.coefficients.to_vec(), e.coefficients.to_vec()),
                (
                    std::iter::once(r.secondary_force)
                        .chain(r.master_forces)
                        .flatten()
                        .collect(),
                    e.force.into_iter().flatten().collect(),
                ),
            ];
            for (field, (a, b)) in fields.iter().enumerate() {
                for (a, b) in a.iter().zip(b) {
                    worst[field] = worst[field].max((a - b).abs() / b.abs().max(1.));
                }
            }
            if (model.nodes[&p.secondary].mass - e.secondary_mass).abs() > 2e-14 * e.secondary_mass
            {
                return Err("source secondary mass differs from physical native mass".into());
            }
            for (slot, node) in std::iter::once(p.secondary).chain(p.masters).enumerate() {
                for axis in 0..3 {
                    expected_force
                        .get_mut(&node)
                        .ok_or("missing expected contact node")?[axis] += e.force[slot][axis];
                }
                *expected_stiffness
                    .get_mut(&node)
                    .ok_or("missing expected contact stiffness")? += e.tangent
                    * if slot == 0 {
                        1.
                    } else {
                        e.weights[slot - 1].abs()
                    };
            }
            pairs += 1;
            self_contact += usize::from(p.interface == 2);
            force_controls += 15;
        }
        for (&node, force) in &actual.force {
            for (a, b) in force.iter().zip(expected_force[&node]) {
                worst[5] = worst[5].max((a - b).abs() / b.abs().max(1.));
            }
            worst[3] = worst[3].max(
                (actual.stiffness[&node] - expected_stiffness[&node]).abs()
                    / expected_stiffness[&node].abs().max(1.),
            );
        }
        if actual.timestep != Some(0.0015)
            || actual.couplings.is_empty()
            || actual.elastic_energy < 0.
            || actual.normal_dissipation < 0.
            || actual.kinematic_dt <= 0.
        {
            return Err("invalid original contact energy/inertia/stability outputs".into());
        }
    }
    if pairs != 92
        || self_contact != 26
        || worst.iter().any(|v| !v.is_finite() || *v > 2e-11)
        || !matrix_error.is_finite()
        || matrix_error > 2e-12
    {
        return Err(format!(
            "original BOXBEAM contact mismatch:{pairs}/{self_contact}/{worst:?}"
        ));
    }
    Ok(
        serde_json::json!({"contact_pairs":pairs,"self_contact_pairs":self_contact,"force_controls":force_controls,
        "nodes":979,"master_faces":869,"source_history_values_unchanged":30438,
        "error_fields":["overlap","weights","normal","tangent_and_nodal_stiffness","AMS_coefficients","pair_and_nodal_force"],
        "worst_scaled_errors":worst,"full_case_qualified":false,"physical_work_certified":false,
        "native_coupled_matrices":3,"worst_scaled_matrix_error":matrix_error,
        "scope":"Complete native both-group contact search,force/stiffness scatter,and evolving AMS coefficients against six controlled original nodal states. First three full979-node nonlocal mass matrices assemble native physical masses,native evolving shell histories and natively detected contact coefficients. No independent full-case trajectory/history/work qualification."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: full original BOXBEAM contact assembly;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_contacts_and_both_topologies_match() {
        validate().unwrap();
    }
    #[test]
    fn physical_startup_retains_all_five_initial_penetrations() {
        let model = model::Model::original().unwrap();
        let contact = native::Contact::from_model(&model).unwrap();
        let positions = model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        let velocity = model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let actual = contact
            .evaluate(&model, &positions, &velocity, 0., 0.0015, 0.67)
            .unwrap();
        let mut nodes: Vec<_> = actual.pairs.iter().map(|p| p.secondary).collect();
        nodes.sort_unstable();
        assert_eq!(nodes, [451, 453, 968, 971, 975]);
        assert_eq!(actual.couplings.len(), 20);
        let net: [f64; 3] = std::array::from_fn(|i| actual.force.values().map(|f| f[i]).sum());
        assert!(net.iter().all(|v| v.abs() < 1e-13));
        assert_eq!(actual.normal_dissipation, 0.);
    }
    #[test]
    fn late_invalid_state_preserves_contact_history() {
        let model = model::Model::original().unwrap();
        let contact = native::Contact::from_model(&model).unwrap();
        let mut positions: BTreeMap<_, _> = model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        let velocity = model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let before = contact.inactive.clone();
        positions.get_mut(&990).unwrap()[2] = f64::NAN;
        assert!(
            contact
                .evaluate(&model, &positions, &velocity, 0., 0.0015, 0.67)
                .is_err()
        );
        assert_eq!(contact.inactive, before);
    }
}
