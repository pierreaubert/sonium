//! Original HA8 quadrilateral geometry and selected-owner contact force assembly.
//!
//! Search supplies owners and impact classification. Source boundary geometry
//! must be refreshed once before this immutable batch; cycle rollover and node
//! deletion/shooting exclusions belong to the caller's ownership state.

// Rust guideline compliant 2026-02-21
use super::contact::{Face, Geometry, Topology};
use sonium_fem::physics::solid::contact::{
    type25_normal::ImpactKind,
    type25_pair::{PairInput, PairResponse, SecondaryHistory},
    type25_quad_boundary::{QuadBoundaryInput, quadrilateral_contact},
    type25_quad_geometry::{QuadGeometry, QuadGeometryInput},
    type25_stiffness::harmonic_candidate_stiffness,
};
use std::collections::{BTreeMap, BTreeSet};

/// One search-selected secondary owner in the original single self-contact interface.
#[derive(Clone, Copy, Debug)]
pub struct Selected {
    pub secondary: usize,
    pub segment: usize,
    pub subtriangle: usize,
    pub coordinates: [f64; 2],
    pub maximum_gap: f64,
    pub impact: ImpactKind,
}

/// Source contact force and preceding velocity/displacement clocks.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub dt: f64,
    pub velocity_dt: f64,
    pub startup: bool,
}

/// Immutable nodal and topology state for one contact-force batch.
#[derive(Debug)]
pub struct Scene<'a> {
    pub topology: &'a Topology,
    pub geometry: &'a Geometry,
    pub positions: &'a BTreeMap<usize, [f64; 3]>,
    pub velocity: &'a BTreeMap<usize, [f64; 3]>,
    pub mass: &'a BTreeMap<usize, f64>,
    /// Node-ID to flat-slot table; empty disables flat accessors.
    pub slots: &'a [usize],
    /// Slot-aligned positions mirroring `positions` when populated.
    pub pos_flat: &'a [[f64; 3]],
    /// Slot-aligned velocities mirroring `velocity` when populated.
    pub vel_flat: &'a [[f64; 3]],
    /// Slot-aligned masses mirroring `mass` when populated.
    pub mass_flat: &'a [f64],
}

impl Scene<'_> {
    /// Position of `node`, via flat slots when populated.
    pub fn position_of(&self, node: usize) -> Option<[f64; 3]> {
        if self.pos_flat.is_empty() {
            return self.positions.get(&node).copied();
        }
        let slot = self.slots.get(node).copied().unwrap_or(usize::MAX);
        self.pos_flat.get(slot).copied()
    }

    /// Velocity of `node`, via flat slots when populated.
    pub fn velocity_of(&self, node: usize) -> Option<[f64; 3]> {
        if self.vel_flat.is_empty() {
            return self.velocity.get(&node).copied();
        }
        let slot = self.slots.get(node).copied().unwrap_or(usize::MAX);
        self.vel_flat.get(slot).copied()
    }

    /// Mass of `node`, via flat slots when populated.
    pub fn mass_of(&self, node: usize) -> Option<f64> {
        if self.mass_flat.is_empty() {
            return self.mass.get(&node).copied();
        }
        let slot = self.slots.get(node).copied().unwrap_or(usize::MAX);
        self.mass_flat.get(slot).copied()
    }
}

/// Physical nodal forces and separate source work observations.
#[derive(Debug, Default)]
pub struct Forces {
    pub nodal: BTreeMap<usize, [f64; 3]>,
    contributions: BTreeMap<usize, [Vec<f64>; 3]>,
    pub pairs: Vec<PairResponse>,
    pub elastic_energy: f64,
    pub normal_dissipation_rate: f64,
    pub normal_source_work: f64,
    pub friction_source_work: f64,
    /// Source FSAV(1:3), main-side normal force integrated over DT12.
    pub normal_impulse: [f64; 3],
    /// Source FSAV(4:6), main-side tangential force integrated over DT12.
    pub friction_impulse: [f64; 3],
}

impl Forces {
    fn finish_reduction(&mut self) -> Result<(), &'static str> {
        for components in self.contributions.values_mut() {
            for values in components {
                values.sort_unstable_by(|a, b| b.total_cmp(a));
            }
        }
        let mut nodal = BTreeMap::new();
        self.add_to(&mut nodal)?;
        self.nodal = nodal;
        Ok(())
    }

    /// Adds source-sorted contact components directly to existing material forces.
    ///
    /// Original PARITH/ON ASSPAR4 sorts each component in descending value order,
    /// then adds each contribution to the existing nodal force. Summing contact
    /// separately changes rounding when contact and material forces cancel.
    ///
    /// # Errors
    /// Nonfinite inputs or overflow leave the destination unchanged.
    pub fn add_to(&self, destination: &mut BTreeMap<usize, [f64; 3]>) -> Result<(), &'static str> {
        if destination.values().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 material force before contact assembly");
        }
        let mut updates = Vec::with_capacity(self.contributions.len());
        for (&node, components) in &self.contributions {
            let mut sum = destination.get(&node).copied().unwrap_or([0.; 3]);
            for d in 0..3 {
                for &value in &components[d] {
                    if !value.is_finite() {
                        return Err("nonfinite HA8 contact contribution");
                    }
                    sum[d] += value;
                }
            }
            if sum.iter().any(|v| !v.is_finite()) {
                return Err("HA8 combined force assembly overflow");
            }
            updates.push((node, sum));
        }
        destination.extend(updates);
        Ok(())
    }
}

impl Scene<'_> {
    /// Computes complete source force geometry for a selected solid or shell quad.
    ///
    /// # Errors
    /// Rejects inactive/self owners, unknown secondaries, stale topology geometry,
    /// invalid coordinates/gaps or nonfinite source geometry calculations.
    pub fn sample(&self, selected: Selected) -> Result<QuadGeometry, &'static str> {
        let index = selected
            .segment
            .checked_sub(1)
            .ok_or("invalid HA8 force segment")?;
        let segment = self
            .topology
            .segments
            .get(index)
            .ok_or("unknown HA8 force segment")?;
        if segment.stiffness <= 0.
            || segment.nodes.contains(&selected.secondary)
            || !self
                .topology
                .secondary_stiffness
                .contains_key(&selected.secondary)
        {
            return Err("invalid selected HA8 force owner");
        }
        let face = self
            .geometry
            .faces
            .get(index)
            .ok_or("missing HA8 force geometry")?;
        if face.nodes != segment.nodes || !face.active {
            return Err("stale HA8 force geometry");
        }
        let mut vertices = [[0.; 3]; 4];
        for (j, n) in segment.nodes.into_iter().enumerate() {
            vertices[j] = self.position_of(n).ok_or("missing HA8 force coordinate")?;
        }
        let mut corners = [None; 4];
        for (j, &v) in face.vertices.iter().enumerate() {
            if *self
                .geometry
                .boundary
                .counts
                .get(v)
                .ok_or("missing HA8 boundary count")?
                != 0
            {
                corners[j] = Some(
                    *self
                        .geometry
                        .boundary
                        .corners
                        .get(v)
                        .ok_or("missing HA8 boundary corner")?,
                );
            }
        }
        if selected.subtriangle >= 4 {
            return Err("invalid HA8 force subtriangle");
        }
        let edges = self
            .geometry
            .edge_normals
            .get(index)
            .ok_or("missing HA8 force edge normals")?;
        quadrilateral_contact(QuadBoundaryInput {
            geometry: QuadGeometryInput {
                vertices,
                secondary: self
                    .position_of(selected.secondary)
                    .ok_or("missing HA8 force secondary")?,
                subtriangle: selected.subtriangle,
                projected_coordinates: selected.coordinates,
                nodal_gaps: segment.gap.nodal,
                secondary_gap: *self
                    .topology
                    .secondary_gaps
                    .get(&selected.secondary)
                    .ok_or("missing HA8 secondary gap")?,
                maximum_gap: selected.maximum_gap,
                shell: matches!(segment.face, Face::Shell(_)),
                has_neighbor: self.topology.neighbors[index][selected.subtriangle].is_some(),
                edge_bisector: edges[selected.subtriangle].map(f64::from),
            },
            corners,
            shape: 1, // Original DEFINTER default ISHARP=1.
        })
    }

    /// Resolves interpolation, physical masses and original IGSTI5 stiffness.
    ///
    /// # Errors
    /// Rejects invalid clocks, force geometry or missing/invalid nodal input.
    pub fn pair_input(&self, selected: Selected, step: Step) -> Result<PairInput, &'static str> {
        if !step.dt.is_finite()
            || step.dt <= 0.
            || !step.velocity_dt.is_finite()
            || step.velocity_dt < 0.
        {
            return Err("invalid HA8 contact force clocks");
        }
        let contact = self.sample(selected)?.contact;
        let segment = &self.topology.segments[selected.segment - 1];
        let mut main_mass = [0.; 4];
        let mut main_velocity = [[0.; 3]; 4];
        for (j, n) in segment.nodes.into_iter().enumerate() {
            main_mass[j] = self.mass_of(n).ok_or("missing HA8 contact main mass")?;
            main_velocity[j] = self
                .velocity_of(n)
                .ok_or("missing HA8 contact main velocity")?;
        }
        Ok(PairInput {
            geometric_penetration: contact.penetration,
            normal: contact.normal,
            weights: contact.weights,
            main_mass,
            main_velocity,
            secondary_mass: self
                .mass_of(selected.secondary)
                .ok_or("missing HA8 contact secondary mass")?,
            secondary_velocity: self
                .velocity_of(selected.secondary)
                .ok_or("missing HA8 contact secondary velocity")?,
            candidate_stiffness: harmonic_candidate_stiffness(
                segment.stiffness,
                self.topology.secondary_stiffness[&selected.secondary],
            )?,
            normal_damping: 0.05,
            friction_coefficient: 0.2,
            dt: step.dt,
            velocity_dt: step.velocity_dt,
            startup: step.startup,
            impact: selected.impact,
            penetration_tolerance: 1e-10,
        })
    }

    /// Assembles all selected pairs and atomically commits their force histories.
    ///
    /// Reactions remain on fixed obstacle and rigid slave nodes. Later motion
    /// projection supplies their constraint impulses; this stage never removes
    /// those forces or fabricates a force on the massless rigid master.
    ///
    /// # Errors
    /// Duplicate secondaries, invalid pairs, deletion exclusions or overflow
    /// leave every secondary's normal/friction history unchanged.
    pub fn forces(
        &self,
        selected: &[Selected],
        step: Step,
        histories: &mut BTreeMap<usize, SecondaryHistory>,
    ) -> Result<Forces, &'static str> {
        if !step.dt.is_finite()
            || step.dt <= 0.
            || !step.velocity_dt.is_finite()
            || step.velocity_dt < 0.
        {
            return Err("invalid HA8 contact force clocks");
        }
        // Pair evaluations are independent per secondary; evaluate in
        // parallel and merge serially in selected order so every
        // floating-point accumulation keeps its source order. The
        // first error in selected order wins, as in the serial loop.
        let evaluated: Vec<Result<(PairInput, PairResponse, SecondaryHistory), &'static str>> = {
            use rayon::prelude::*;
            selected
                .par_iter()
                .with_min_len(16)
                .map(|&selected| {
                    let input = self.pair_input(selected, step)?;
                    let mut history = histories
                        .get(&selected.secondary)
                        .copied()
                        .unwrap_or_default();
                    let pair = history.evaluate(input)?;
                    Ok((input, pair, history))
                })
                .collect()
        };
        let mut next = histories.clone();
        let mut output = Forces::default();
        let mut seen = BTreeSet::new();
        for (&selected, item) in selected.iter().zip(evaluated) {
            if !seen.insert(selected.secondary) {
                return Err("duplicate selected HA8 secondary");
            }
            let (input, pair, history) = item?;
            next.insert(selected.secondary, history);
            let segment = &self.topology.segments[selected.segment - 1];
            for (n, force) in std::iter::once((selected.secondary, pair.secondary_force)).chain(
                segment
                    .nodes
                    .into_iter()
                    .zip(pair.main_force)
                    .zip(input.weights)
                    .filter(|(_, weight)| *weight != 0.)
                    .map(|(entry, _)| entry),
            ) {
                let components = output.contributions.entry(n).or_default();
                for d in 0..3 {
                    components[d].push(force[d]);
                }
            }
            let history = next[&selected.secondary].history();
            if input.geometric_penetration > history.normal.penetration_offset {
                for d in 0..3 {
                    // I25FOR3 reports main-side impulses; PairResponse scatters
                    // the opposite total force to the physical secondary.
                    let tangential = history.current_friction[d];
                    output.normal_impulse[d] +=
                        (-pair.secondary_force[d] - tangential) * step.velocity_dt;
                    output.friction_impulse[d] += tangential * step.velocity_dt;
                }
            }
            output.elastic_energy += pair.elastic_energy;
            output.normal_dissipation_rate += pair.normal_dissipation_rate;
            output.normal_source_work += pair.normal_source_work;
            output.friction_source_work += pair.friction_source_work;
            output.pairs.push(pair);
        }
        output.finish_reduction()?;
        if output
            .normal_impulse
            .iter()
            .chain(&output.friction_impulse)
            .any(|f| !f.is_finite())
            || output.nodal.values().flatten().any(|f| !f.is_finite())
            || [
                output.elastic_energy,
                output.normal_dissipation_rate,
                output.normal_source_work,
                output.friction_source_work,
            ]
            .into_iter()
            .any(|v| !v.is_finite())
        {
            return Err("HA8 contact force or work overflow");
        }
        *histories = next;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::contact::{
        type25_normal::{CandidateHistory, NormalHistory},
        type25_pair::{PairHistory, PreviousImpact},
    };

    #[test]
    fn source_sorted_component_addition_matches_compiled_parith_controls_exactly() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_force_reduction_reference.json"
        ))
        .unwrap();
        let mut aggregate_differences = 0;
        for record in fixture["records"].as_array().unwrap() {
            let initial = std::array::from_fn(|d| record["initial"][d].as_f64().unwrap());
            let mut contact = Forces::default();
            let components = contact.contributions.entry(13).or_default();
            for value in record["contributions"].as_array().unwrap() {
                for d in 0..3 {
                    components[d].push(value[d].as_f64().unwrap());
                }
            }
            contact.finish_reduction().unwrap();
            let mut forces = BTreeMap::from([(13, initial)]);
            contact.add_to(&mut forces).unwrap();
            for d in 0..3 {
                let expected = record["result"][d].as_f64().unwrap();
                assert_eq!(forces[&13][d], expected);
                if initial[d] + contact.nodal[&13][d] != expected {
                    aggregate_differences += 1;
                }
            }
        }
        assert!(
            aggregate_differences > 0,
            "must reject separately aggregated contact"
        );
    }

    #[test]
    fn combined_force_overflow_does_not_commit_earlier_node_updates() {
        let mut contact = Forces::default();
        contact.contributions.insert(13, [vec![1.], vec![], vec![]]);
        contact
            .contributions
            .insert(14, [vec![1e308], vec![], vec![]]);
        contact.finish_reduction().unwrap();
        let mut forces = BTreeMap::from([(13, [2., 0., 0.]), (14, [1e308, 0., 0.])]);
        let before = forces.clone();
        assert!(contact.add_to(&mut forces).is_err());
        assert_eq!(forces, before);
    }

    fn seed() -> SecondaryHistory {
        SecondaryHistory::new(PairHistory {
            normal: CandidateHistory {
                previous: NormalHistory {
                    penetration: 0.15,
                    stiffness: 100.,
                },
                current: NormalHistory {
                    penetration: 0.03,
                    stiffness: 50.,
                },
                penetration_offset: 0.02,
            },
            previous_friction: [0.002, -0.003, 0.001],
            current_friction: [0.01, -0.02, 0.03],
            half_damping_force: 0.003,
        })
    }

    fn selected(row: &serde_json::Value) -> Selected {
        Selected {
            secondary: row["secondary_node"].as_u64().unwrap() as usize,
            segment: row["segment"].as_u64().unwrap() as usize,
            subtriangle: row["subtriangle"].as_u64().unwrap() as usize,
            coordinates: serde_json::from_value(row["coordinates"].clone()).unwrap(),
            maximum_gap: 1e30,
            impact: if row["new_impact"].as_bool().unwrap() {
                ImpactKind::New
            } else {
                ImpactKind::Existing
            },
        }
    }

    #[test]
    fn original_selected_solid_shell_and_exposed_quad_forces_match_combined_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_selected_forces_reference.json"
        ))
        .unwrap();
        let model = super::super::model::original().unwrap();
        let check = |a: f64, b: f64, label: &str| {
            assert!(
                (a - b).abs() < 1e-13 * (1. + b.abs()),
                "{label}: {a} != {b}"
            )
        };
        let rows = fixture["records"].as_array().unwrap();
        assert_eq!(rows.len(), 20);
        for row in rows {
            let label = row["label"].as_str().unwrap();
            let mut topology = Topology::new(&model).unwrap();
            let erased: Vec<usize> = serde_json::from_value(row["erased"].clone()).unwrap();
            topology.erode(&erased, &model.positions).unwrap();
            let positions = serde_json::from_value(row["positions"].clone()).unwrap();
            let velocity = serde_json::from_value(row["velocity"].clone()).unwrap();
            let geometry = topology.refresh_geometry(&positions).unwrap();
            let scene = Scene {
                topology: &topology,
                geometry: &geometry,
                positions: &positions,
                velocity: &velocity,
                mass: &model.mass,
                slots: &[],
                pos_flat: &[],
                vel_flat: &[],
                mass_flat: &[],
            };
            let selected = selected(row);
            let step = Step {
                dt: row["dt"].as_f64().unwrap(),
                velocity_dt: row["velocity_dt"].as_f64().unwrap(),
                startup: row["startup"].as_bool().unwrap(),
            };
            let input = scene.pair_input(selected, step).unwrap();
            check(
                input.candidate_stiffness,
                row["expected_candidate_stiffness"].as_f64().unwrap(),
                label,
            );
            check(
                input.geometric_penetration,
                row["source_geometry"]["penetration"].as_f64().unwrap(),
                label,
            );
            for d in 0..3 {
                check(
                    input.normal[d],
                    row["source_geometry"]["normal"][d].as_f64().unwrap(),
                    label,
                );
            }
            for d in 0..4 {
                check(
                    input.weights[d],
                    row["source_geometry"]["weights"][d].as_f64().unwrap(),
                    label,
                );
            }
            let mut histories = BTreeMap::from([(selected.secondary, seed())]);
            let result = scene.forces(&[selected], step, &mut histories).unwrap();
            let pair = result.pairs[0];
            let expected = &row["expected_pair"];
            for d in 0..3 {
                check(
                    pair.secondary_force[d],
                    expected["secondary_force"][d].as_f64().unwrap(),
                    label,
                );
                check(result.nodal.values().map(|f| f[d]).sum(), 0., label);
                for j in 0..4 {
                    check(
                        pair.main_force[j][d],
                        expected["main_force"][j][d].as_f64().unwrap(),
                        label,
                    );
                }
            }
            for (a, key) in [
                (pair.elastic_energy, "elastic_energy"),
                (pair.normal_dissipation_rate, "normal_dissipation_rate"),
                (pair.normal_source_work, "normal_source_work"),
                (pair.friction_source_work, "friction_source_work"),
            ] {
                check(a, expected[key].as_f64().unwrap(), label);
            }
            check(result.elastic_energy, pair.elastic_energy, label);
            check(result.normal_source_work, pair.normal_source_work, label);
            check(
                result.friction_source_work,
                pair.friction_source_work,
                label,
            );
            let old = histories[&selected.secondary].history();
            let expected = &row["expected_history"];
            for (a, key) in [
                (old.normal.current.penetration, "current_penetration"),
                (old.normal.current.stiffness, "current_stiffness"),
                (old.normal.penetration_offset, "offset"),
                (old.half_damping_force, "half_damping"),
            ] {
                check(a, expected[key].as_f64().unwrap(), label);
            }
            for d in 0..3 {
                check(
                    old.current_friction[d],
                    expected["current_friction"][d].as_f64().unwrap(),
                    label,
                );
            }
            for d in 0..3 {
                let tangent = if row["expected_shifted_penetration"].as_f64().unwrap() > 0. {
                    row["expected_history"]["current_friction"][d]
                        .as_f64()
                        .unwrap()
                } else {
                    0.
                };
                let main = -row["expected_pair"]["secondary_force"][d].as_f64().unwrap();
                check(
                    result.normal_impulse[d],
                    (main - tangent) * step.velocity_dt,
                    label,
                );
                check(
                    result.friction_impulse[d],
                    tangent * step.velocity_dt,
                    label,
                );
            }
            // Linear force scatter and velocity interpolation are work duals.
            let power: f64 = result
                .nodal
                .iter()
                .map(|(n, f)| f.iter().zip(velocity[n]).map(|(f, v)| f * v).sum::<f64>())
                .sum();
            let relative: [f64; 3] = std::array::from_fn(|d| {
                input.secondary_velocity[d]
                    - (0..4)
                        .map(|j| input.weights[j] * input.main_velocity[j][d])
                        .sum::<f64>()
            });
            check(
                power,
                pair.secondary_force
                    .iter()
                    .zip(relative)
                    .map(|(f, v)| f * v)
                    .sum(),
                label,
            );
        }
    }

    #[test]
    fn invalid_late_pair_duplicate_and_deletion_exclusion_preserve_all_history() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_selected_forces_reference.json"
        ))
        .unwrap();
        let row = &fixture["records"][0];
        let model = super::super::model::original().unwrap();
        let mut topology = Topology::new(&model).unwrap();
        let positions = serde_json::from_value(row["positions"].clone()).unwrap();
        let mut velocity: BTreeMap<usize, [f64; 3]> =
            serde_json::from_value(row["velocity"].clone()).unwrap();
        let geometry = topology.refresh_geometry(&positions).unwrap();
        let first = selected(row);
        let second = *topology
            .secondary_stiffness
            .keys()
            .find(|&&n| {
                n != first.secondary && !topology.segments[first.segment - 1].nodes.contains(&n)
            })
            .unwrap();
        velocity.insert(second, [f64::NAN; 3]);
        let scene = Scene {
            topology: &topology,
            geometry: &geometry,
            positions: &positions,
            velocity: &velocity,
            mass: &model.mass,
            slots: &[],
            pos_flat: &[],
            vel_flat: &[],
            mass_flat: &[],
        };
        let step = Step {
            dt: 1e-4,
            velocity_dt: 7.5e-5,
            startup: false,
        };
        let mut histories = BTreeMap::from([(first.secondary, seed())]);
        let before = histories.clone();
        assert!(
            scene
                .forces(
                    &[
                        first,
                        Selected {
                            secondary: second,
                            ..first
                        }
                    ],
                    step,
                    &mut histories
                )
                .is_err()
        );
        assert_eq!(histories, before);
        assert!(scene.forces(&[first, first], step, &mut histories).is_err());
        assert_eq!(histories, before);
        histories
            .get_mut(&first.secondary)
            .unwrap()
            .prepare_cycle(PreviousImpact::Deleted);
        let before = histories.clone();
        assert!(scene.forces(&[first], step, &mut histories).is_err());
        assert_eq!(histories, before);
        assert!(
            scene
                .forces(&[], Step { dt: 0., ..step }, &mut histories)
                .is_err()
        );
    }
}
