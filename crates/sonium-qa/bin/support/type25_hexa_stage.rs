//! Source-ordered HA8 nodal support tags, boundary refresh and contact stage.

// Rust guideline compliant 2026-02-21
use super::{
    assembly::Assembly,
    contact::ErosionUpdate,
    forces::{Scene, Step},
    model::Model,
    search::{CycleOutput, CycleState, Query},
};
use std::collections::BTreeSet;

/// Resolves original TAGOFF3N support from current solid activities and shells.
///
/// Rigid membership supplies no element support. Fading solids do not support
/// their nodes; all original fixed obstacle shells remain active independently.
///
/// # Errors
/// Rejects missing/nonfinite activity or unknown physical connectivity.
pub fn shooting_nodes(model: &Model, activity: &[f64]) -> Result<Vec<usize>, &'static str> {
    if activity.len() != model.bricks.len() || activity.iter().any(|v| !v.is_finite()) {
        return Err("invalid HA8 nodal-tag activity");
    }
    let mut support = BTreeSet::new();
    for (brick, activity) in model.bricks.iter().zip(activity) {
        if brick.nodes.iter().any(|n| !model.positions.contains_key(n)) {
            return Err("unknown HA8 nodal-tag solid node");
        }
        // Original TAGOFF3N admits exactly abs(OFF)=ONE or TWO for solids.
        if activity.abs() == 1. || activity.abs() == 2. {
            support.extend(brick.nodes);
        }
    }
    for shell in &model.shells {
        if shell.nodes.iter().any(|n| !model.positions.contains_key(n)) {
            return Err("unknown HA8 nodal-tag shell node");
        }
        support.extend(shell.nodes);
    }
    let connected: BTreeSet<_> = model
        .bricks
        .iter()
        .flat_map(|b| b.nodes)
        .chain(model.shells.iter().flat_map(|s| s.nodes))
        .collect();
    Ok(connected.difference(&support).copied().collect())
}

fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SONIUM_HEXA_PROFILE").is_some())
}

/// Persistent contact stage and deferred source nodal-tag request.
#[derive(Debug, Default)]
pub struct ContactStage {
    pub state: CycleState,
    pending_nodal_tags: bool,
    // Opt-in sub-stage timers (clone, geometry refresh, cycle).
    pub profile_ns: [u128; 3],
    // Slot-aligned nodal snapshots refreshed once per cycle.
    pos_flat: Vec<[f64; 3]>,
    vel_flat: Vec<[f64; 3]>,
}

impl ContactStage {
    /// Schedules tags after material zero transitions, including prior contact removal.
    pub fn schedule(&mut self, erosion: &ErosionUpdate) {
        self.pending_nodal_tags |= erosion.refresh_nodal_tags;
    }

    /// Runs scheduled support tags, boundary refresh, ownership and contact forces.
    ///
    /// Shooting retirement clears owners while retaining normal/friction history.
    /// A failed cycle preserves tag requests, boundary slots and contact state.
    /// Call before material assembly; schedule its erosion result for next time.
    ///
    /// # Errors
    /// Rejects invalid support state, geometry, queries or contact-force inputs.
    pub fn cycle(
        &mut self,
        assembly: &mut Assembly,
        queries: &[Query],
        step: Step,
    ) -> Result<CycleOutput, String> {
        let profile = profile_enabled();
        let t0 = profile.then(std::time::Instant::now);
        let mut next = self.state.clone();
        if self.pending_nodal_tags {
            let activity: Vec<_> = assembly.failure.iter().map(|f| f.activity()).collect();
            for node in shooting_nodes(&assembly.model, &activity)? {
                next.shooting.insert(node);
                next.owners.remove(&node);
            }
        }
        let saved_corners = assembly.contact.boundary_corners.clone();
        if let Some(t) = t0 {
            self.profile_ns[0] += t.elapsed().as_nanos();
        }
        let t1 = profile.then(std::time::Instant::now);
        let geometry = assembly
            .contact
            .refresh_geometry(&assembly.model.positions)?;
        if let Some(t) = t1 {
            self.profile_ns[1] += t.elapsed().as_nanos();
        }
        let t2 = profile.then(std::time::Instant::now);
        // Refresh slot-aligned snapshots once per cycle (sorted-ID
        // order, matching the source maps exactly).
        self.pos_flat.clear();
        self.pos_flat.extend(
            assembly
                .model
                .ids
                .iter()
                .map(|id| assembly.model.positions[id]),
        );
        self.vel_flat.clear();
        self.vel_flat
            .extend(assembly.model.ids.iter().map(|id| assembly.velocity[id]));
        let scene = Scene {
            topology: &assembly.contact,
            geometry: &geometry,
            positions: &assembly.model.positions,
            velocity: &assembly.velocity,
            mass: &assembly.model.mass,
            slots: &assembly.model.slot,
            pos_flat: &self.pos_flat,
            vel_flat: &self.vel_flat,
            mass_flat: &assembly.model.mass_flat,
        };
        let result = scene.contact_cycle(queries, step, &mut next);
        if let Some(t) = t2 {
            self.profile_ns[2] += t.elapsed().as_nanos();
        }
        match result {
            Ok(output) => {
                self.state = next;
                self.pending_nodal_tags = false;
                Ok(output)
            }
            Err(error) => {
                assembly.contact.boundary_corners = saved_corners;
                Err(error.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{forces::Selected, model};
    use super::*;
    use sonium_fem::physics::solid::contact::{
        type25_normal::ImpactKind,
        type25_pair::{PairHistory, SecondaryHistory},
    };

    #[test]
    fn complete_original_support_tags_match_compiled_source() {
        let model = model::original().unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_nodal_tags_reference.json"
        ))
        .unwrap();
        for row in fixture["records"].as_array().unwrap() {
            let activity: Vec<f64> = serde_json::from_value(row["activity"].clone()).unwrap();
            let actual = shooting_nodes(&model, &activity).unwrap();
            let expected: Vec<usize> = serde_json::from_value(row["shooting"].clone()).unwrap();
            assert_eq!(actual, expected, "{}", row["name"]);
            if row["name"] == "all_fading" || row["name"] == "all_deleted" {
                assert!(model.slaves.iter().all(|n| actual.contains(n)));
                assert!(model.fixed.iter().all(|n| !actual.contains(n)));
            }
        }
        assert!(shooting_nodes(&model, &[1.]).is_err());
        assert!(shooting_nodes(&model, &vec![f64::NAN; model.bricks.len()]).is_err());
    }

    #[test]
    fn failed_tag_cycle_retries_and_shooting_retains_force_history() {
        let mut assembly = Assembly::original().unwrap();
        let mut stage = ContactStage::default();
        // Source fading makes all solid-only nodes unsupported. A nodal pass
        // remains deferred until an actual zero transition schedules it.
        for f in &mut assembly.failure {
            let mut increment = [0.; 8];
            increment[7] = 0.3;
            f.advance([[3., 0., 0., 0., 0., 0.]; 8], increment, 1., 0.)
                .unwrap();
            assert!(f.activity() > 0. && f.activity() < 1.);
        }
        let node = *assembly.model.free.iter().next().unwrap();
        let history = SecondaryHistory::new(PairHistory {
            current_friction: [1., 2., 3.],
            ..Default::default()
        });
        stage.state.histories.insert(node, history);
        stage.state.owners.insert(
            node,
            Selected {
                secondary: node,
                segment: 1,
                subtriangle: 0,
                coordinates: [0.2, 0.3],
                maximum_gap: 1e30,
                impact: ImpactKind::Existing,
            },
        );
        let step = Step {
            dt: 1e-4,
            velocity_dt: 1e-4,
            startup: false,
        };
        // No query touches the seeded owner; unscheduled fading alone is inert.
        stage.cycle(&mut assembly, &[], step).unwrap();
        assert!(stage.state.shooting.is_empty());
        stage.schedule(&ErosionUpdate {
            refresh_nodal_tags: true,
            ..Default::default()
        });
        let before = assembly.contact.boundary_corners.clone();
        assert!(
            stage
                .cycle(&mut assembly, &[], Step { dt: 0., ..step })
                .is_err()
        );
        assert!(stage.pending_nodal_tags);
        assert!(stage.state.shooting.is_empty());
        assert!(stage.state.owners.contains_key(&node));
        assert_eq!(assembly.contact.boundary_corners, before);
        let query = Query {
            secondary: node,
            maximum_gap: 1e30,
            previous_dt: 1e-4,
            negative_contact_status: false,
        };
        let output = stage.cycle(&mut assembly, &[query], step).unwrap();
        assert!(output.selected.is_empty());
        assert!(!stage.pending_nodal_tags);
        assert_eq!(stage.state.shooting.len(), 220);
        assert!(!stage.state.owners.contains_key(&node));
        assert_eq!(stage.state.histories[&node], history);
        stage.cycle(&mut assembly, &[query], step).unwrap();
        assert_eq!(stage.state.histories[&node], history);
    }
}
