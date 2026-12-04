//! Full original onefile crash geometry and native shell-state initialization.

// Rust guideline compliant 2026-02-21
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::plasticity::law_metals::{
    Law2, Law2Flow, Law2State, MaxRateEffect,
};
use sonium_fem::physics::solid::shell::crash::{LayerStates, Q4CrashGeom, ShellResultants};
use std::collections::{BTreeMap, BTreeSet};
#[path = "shell_law2.rs"]
mod shell_law2;
use shell_law2::ExplicitShellLaw2;
#[path = "onefile_nodes.rs"]
mod onefile_nodes;
use onefile_nodes::NodeFields;
#[path = "onefile_constraints.rs"]
mod onefile_constraints;
#[path = "onefile_moving_wall.rs"]
mod onefile_moving_wall;
#[path = "onefile_observe.rs"]
mod onefile_observe;
#[path = "onefile_section.rs"]
mod onefile_section;
#[path = "onefile_self_contact.rs"]
mod onefile_self_contact;
#[path = "onefile_shells.rs"]
mod onefile_shells;
#[path = "onefile_stationary_walls.rs"]
mod onefile_stationary_walls;
#[path = "onefile_step.rs"]
mod onefile_step;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Other shell drivers consume the shared force-only API."
    )
)]
#[path = "shell_hourglass.rs"]
mod shell_hourglass;

const MODEL: &str = include_str!("../../decks/onefile_crash_original/model.json");

#[derive(Debug, Deserialize)]
pub struct Quad {
    pub id: usize,
    pub part: usize,
    pub nodes: [usize; 4],
}

#[derive(Debug, Deserialize)]
pub struct Model {
    pub end: f64,
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub quads: Vec<Quad>,
    pub node_groups: BTreeMap<usize, Vec<usize>>,
    pub fixed_dofs: BTreeSet<(usize, usize)>,
    pub shell_nodal_mass: BTreeMap<usize, f64>,
    pub total_mass: f64,
    pub cards: BTreeMap<String, Vec<String>>,
    pub original_physical_channels: Vec<String>,
}

#[derive(Debug)]
pub struct State {
    pub model: Model,
    pub geometry: Vec<Q4CrashGeom>,
    pub layers: Vec<LayerStates<Law2State>>,
    pub acceleration_mass: NodeFields<6>,
    pub velocity: NodeFields<6>,
    pub independent_dofs: BTreeSet<(usize, usize)>,
    pub rigid_mass: f64,
    pub materials: Vec<ExplicitShellLaw2>,
    pub position: NodeFields<3>,
    pub internal_energy: Vec<f64>,
    pub bending_energy: Vec<f64>,
    pub plastic_work: Vec<f64>,
    pub hourglass_work: Vec<f64>,
    /// Trapezoidal modal elastic work plus positive quadratic dissipation.
    pub hourglass_physical_work: Vec<f64>,
    /// Development variant: use completed-drift midpoint geometry for material increments.
    pub midpoint_material: bool,
    /// Development variant: predict current-time velocity for contact damping.
    pub centered_contact_damping: bool,
    /// Development variant: predict current-time velocity for quadratic hourglass damping.
    pub centered_hourglass_damping: bool,
    /// Development variant: evaluate elastic incremental history at drift midpoint.
    pub midpoint_hourglass_history: bool,
    previous_acceleration: NodeFields<6>,
    contact_velocity_elapsed: f64,
    pub completed_steps: usize,
    pub wall_history: [[f64; 6]; 4],
    pub stationary_wall_reported_work: [f64; 3],
    pub stationary_wall_predicted_kinetic_loss: [f64; 3],
    /// Signed predictor-energy changes: delayed wall reaction, then rigid body projection.
    pub moving_wall_predicted_kinetic_work: [f64; 2],
    /// Signed predictor work of delayed reaction and all wall/rigid/BC corrections.
    /// Uses physical shell and wall masses; rigid-master mass is not counted twice.
    pub wall_constraint_predictor_work: f64,
    /// Reaction-force work over actual drifts plus instantaneous centered impulse work.
    pub constraint_physical_work: f64,
    previous_constraint_force: NodeFields<6>,
    pub moving_wall_reported_work: f64,
    pre_wall_parts: Option<[onefile_observe::Part; 3]>,
    pub section_history: [f64; 9],
    pub contact_work: onefile_self_contact::ContactWork,
    section_elements: BTreeSet<usize>,
    section_force: BTreeMap<usize, [f64; 6]>,
    moving_reaction: sonium_fem::physics::solid::contact::kinematic_wall::MovingWallReaction,
    previous: Vec<ShellResultants>,
    hourglass: Vec<shell_hourglass::Hourglass>,
}

impl State {
    /// Initializes the full hash-pinned mesh without reading reference histories.
    ///
    /// # Errors
    /// Rejects changed provenance, invalid geometry, mass disagreement or changed
    /// original constraints. This initializes state; it does not execute a solve.
    pub fn original() -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(MODEL.as_bytes()))
            != "1ec05067b07c6528b6634a711febe8f84580f426402c1e25174dff20088cc2d7"
        {
            return Err("onefile extraction checksum mismatch".into());
        }
        let model: Model = serde_json::from_str(MODEL).map_err(|e| e.to_string())?;
        if model.nodes.len() != 851
            || model.quads.len() != 768
            || model.end != 20.
            || model.original_physical_channels.len() != 111
            || model.fixed_dofs.len() != 287
        {
            return Err("original onefile scope changed".into());
        }
        let mut acceleration_mass =
            NodeFields::from_ordered(model.nodes.keys().map(|&n| (n, [0.; 6])))?;
        let mut geometry = Vec::new();
        let mut layers = Vec::new();
        let mut materials = Vec::new();
        for part in 1..=3 {
            let rows = &model.cards[&format!("/MAT/PLAS_JOHNS/{part}")];
            let numbers = |i: usize| -> Result<Vec<f64>, String> {
                rows[i]
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
                    .collect()
            };
            let elastic = numbers(2)?;
            let plastic = numbers(3)?;
            let rate = numbers(4)?;
            let thermal = numbers(5)?;
            if elastic != [199355., 0.3, 0.]
                || plastic != [185.4, 540., 0.32, 0., 336.6]
                || rate.iter().chain(&thermal).any(|v| *v != 0.)
            {
                return Err("unsupported original onefile LAW2 controls".into());
            }
            materials.push(ExplicitShellLaw2 {
                law: Law2::new(
                    elastic[0],
                    elastic[1],
                    Law2Flow::JohnsonCook {
                        a: plastic[0],
                        b: plastic[1],
                        n: plastic[2],
                        c: 0.,
                    },
                    // C=0 disables rate dependence; use a positive normalization.
                    1.,
                    0.,
                    0.,
                    0.,
                    0.,
                    plastic[4],
                    MaxRateEffect::Scaled,
                    1e30,
                    0.,
                    1e30,
                ),
                projection: true,
                shell_rate: None,
            });
        }
        let mut ids = BTreeSet::new();
        for q in &model.quads {
            if !ids.insert(q.id) {
                return Err("duplicate onefile shell".into());
            }
            let prop = &model.cards[&format!("/PROP/SHELL/{}", q.part)];
            let thickness: f64 = prop[3]
                .split_whitespace()
                .nth(2)
                .ok_or("shell thickness")?
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            let mat = &model.cards[&format!("/MAT/PLAS_JOHNS/{}", q.part)];
            let density: f64 = mat[1]
                .split_whitespace()
                .next()
                .ok_or("shell density")?
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            let g = Q4CrashGeom::from_corners(q.nodes.map(|n| model.nodes[&n]), thickness)
                .map_err(|e| e.to_string())?;
            let lumped = g.lumped_masses(density);
            for (slot, n) in q.nodes.iter().enumerate() {
                let mass = acceleration_mass.get_mut(n).ok_or("missing shell node")?;
                for d in 0..6 {
                    mass[d] += lumped[6 * slot + d];
                    if d >= 3 {
                        mass[d] += lumped[6 * slot] * g.area / 9.;
                    }
                }
            }
            // Original starter warning 1912 converts LAW2 NPT=0 to NPT=3.
            // Thermal coefficients and initial temperature are zero in this deck.
            let mut layer = LayerStates::new_piecewise_linear(Law2State::new(0.), 3, thickness)
                .map_err(|e| e.to_string())?;
            // Ordinary-shell NPT3 uses COQINI's legacy single-precision
            // .0833333 moment weights, not the generic exact 1/12 integral.
            let moment_weight = f64::from(0.083_333_3_f32) * thickness * thickness;
            layer.points[0].moment_weight = -moment_weight;
            layer.points[2].moment_weight = moment_weight;
            layers.push(layer);
            geometry.push(g);
        }
        for (&n, m) in acceleration_mass.iter() {
            if (m[0] - model.shell_nodal_mass[&n]).abs() > 1e-10 {
                return Err(format!("onefile shell mass disagreement at node {n}"));
            }
        }
        let raw_mass: f64 = acceleration_mass.values().map(|m| m[0]).sum();
        if (raw_mass + 500000. - model.total_mass).abs() > 1e-7 {
            return Err("onefile total mass mismatch".into());
        }
        // Keep slave masses for physical observation; their DOFs are dependent.
        // The master receives aggregate acceleration mass, not extra physical mass.
        let body: BTreeSet<_> = model.node_groups[&9].iter().copied().collect();
        let rigid_mass = body.iter().map(|n| acceleration_mass[n][0]).sum::<f64>();
        for d in 0..3 {
            acceleration_mass.get_mut(&850).unwrap()[d] = 500000.;
            acceleration_mass.get_mut(&851).unwrap()[d] = rigid_mass;
        }
        let mut velocity = NodeFields::from_ordered(model.nodes.keys().map(|&n| (n, [0.; 6])))?;
        velocity.get_mut(&850).unwrap()[0] = 10.;
        let independent_dofs = acceleration_mass
            .iter()
            .flat_map(|(&n, m)| {
                (0..6)
                    .filter_map(|d| {
                        (m[d] > 0. && !body.contains(&n) && !model.fixed_dofs.contains(&(n, d)))
                            .then_some((n, d))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(Self {
            section_history: [0.; 9],
            section_elements: model.cards["/GRSHEL/SHEL/11"]
                .iter()
                .skip(1)
                .flat_map(|row| row.split_whitespace())
                .map(|v| v.parse::<usize>().map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?,
            section_force: model.node_groups[&10]
                .iter()
                .map(|&n| (n, [0.; 6]))
                .collect(),
            position: NodeFields::from_ordered(model.nodes.iter().map(|(&n, &p)| (n, p)))?,
            completed_steps: 0,
            contact_work: Default::default(),
            wall_history: [[0.; 6]; 4],
            stationary_wall_reported_work: [0.; 3],
            stationary_wall_predicted_kinetic_loss: [0.; 3],
            moving_wall_predicted_kinetic_work: [0.; 2],
            wall_constraint_predictor_work: 0.,
            constraint_physical_work: 0.,
            previous_constraint_force: model.nodes.keys().map(|&n| (n, [0.; 6])).collect(),
            moving_wall_reported_work: 0.,
            pre_wall_parts: None,
            moving_reaction: Default::default(),
            internal_energy: vec![0.; model.quads.len()],
            bending_energy: vec![0.; model.quads.len()],
            plastic_work: vec![0.; model.quads.len()],
            midpoint_material: false,
            centered_contact_damping: false,
            centered_hourglass_damping: false,
            midpoint_hourglass_history: false,
            previous_acceleration: model.nodes.keys().map(|&n| (n, [0.; 6])).collect(),
            contact_velocity_elapsed: 0.,
            hourglass_work: vec![0.; model.quads.len()],
            hourglass_physical_work: vec![0.; model.quads.len()],
            previous: vec![ShellResultants::default(); model.quads.len()],
            hourglass: vec![shell_hourglass::Hourglass::default(); model.quads.len()],
            model,
            geometry,
            layers,
            acceleration_mass,
            velocity,
            independent_dofs,
            rigid_mass,
            materials,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::plasticity::update::StressUpdateModel;

    #[test]
    fn every_original_shell_uses_compiled_source_npt3_weights() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/onefile_rad/shell_quadrature_source_reference.json"
        ))
        .unwrap();
        let expected: Vec<[f64; 3]> =
            serde_json::from_value(reference["scaled_rule"].clone()).unwrap();
        let state = State::original().unwrap();
        assert_eq!(state.layers.len(), 768);
        for layer in &state.layers {
            let actual: Vec<_> = layer
                .points
                .iter()
                .map(|p| [p.z, p.weight, p.moment_weight])
                .collect();
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn original_materials_commit_plane_stress_yielding() {
        let s = State::original().unwrap();
        for material in &s.materials {
            let mut state = Law2State::new(0.);
            let update = material.update_with_rate(&state, &[0.002, 0., 0., 0., 0., 0.], 0.001);
            assert!(update.yielding);
            assert_eq!(update.stress[2], 0.);
            let q = (update.stress[0].powi(2) + update.stress[1].powi(2)
                - update.stress[0] * update.stress[1]
                + 3. * update.stress[3].powi(2))
            .sqrt();
            assert!((q - 185.4).abs() < 1e-10);
            material.commit(&mut state, &update);
            assert!(state.equiv_plastic_strain > 0.);
            assert_eq!(state.stress, update.stress);
        }
    }
    #[test]
    fn original_mesh_mass_and_constraints_initialize_without_reference_responses() {
        let s = State::original().unwrap();
        assert_eq!(s.geometry.len(), 768);
        assert_eq!(s.layers.len(), 768);
        // 833 shell nodes minus 17 shell-connected rigid slaves, six DOFs
        // each, minus 282 shell constraints; add one body and three wall DOFs.
        // The other 16 rigid slaves have no shell mass and no independent DOFs.
        assert_eq!(s.independent_dofs.len(), 4618);
        for node in (50..=800).step_by(50) {
            assert!(s.model.node_groups[&9].contains(&node));
            assert_eq!(s.acceleration_mass[&node], [0.; 6]);
            assert!((0..6).all(|d| !s.independent_dofs.contains(&(node, d))));
        }
        assert!(s.rigid_mass > 0.);
        assert_eq!(s.acceleration_mass[&850][0], 500000.);
        assert_eq!(s.acceleration_mass[&851][0], s.rigid_mass);
        assert!(!s.independent_dofs.contains(&(851, 1)));
        assert!(s.independent_dofs.contains(&(851, 0)));
        assert_eq!(s.velocity[&850], [10., 0., 0., 0., 0., 0.]);
        assert_eq!(
            0.5 * s.acceleration_mass[&850][0] * s.velocity[&850][0].powi(2),
            25000000.
        );
    }
}
