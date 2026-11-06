//! Independent shell stress, stabilization and actual drift-work accounting.
//!
//! Element tensor/force contractions separate geometry, stress quadrature,
//! hourglass frame effects and the explicit force lag. This is numerical work
//! accounting, not a material stored-energy or physical-conservation certificate.

// Rust guideline compliant 2026-10-09
use super::native::{Coupled, mechanics::assembly::work_terms::Terms};
use std::collections::BTreeMap;
#[derive(Debug)]
pub(crate) struct Snapshot {
    nodes: BTreeMap<i64, ([f64; 3], [f64; 6])>,
    material: f64,
    hourglass: f64,
}
impl Snapshot {
    pub(crate) fn capture(state: &Coupled) -> Self {
        Self {
            nodes: state
                .mechanics
                .nodes
                .iter()
                .map(|(&id, n)| {
                    (
                        id,
                        (
                            n.state.position,
                            state.mechanics.shell_loads.nodes[&id].force,
                        ),
                    )
                })
                .collect(),
            material: state.mechanics.shell_loads.material_caller_work,
            hourglass: state.mechanics.shell_loads.hourglass_work,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) steps: usize,
    pub(crate) terms: Terms,
    pub(crate) applied_work: f64,
    pub(crate) reported_energy_change: f64,
    pub(crate) explicit_force_lag: f64,
    pub(crate) coordinate_drift_rounding_work: f64,
    pub(crate) reporting_reduction_difference: f64,
    pub(crate) component_closure: f64,
    pub(crate) worst_scaled_component_closure: f64,
    pub(crate) force_times_velocity_work: f64,
    pub(crate) worst_element_count: usize,
}
impl Ledger {
    /// Accounts for independently contracted element work on the completed actual drift.
    ///
    /// # Errors
    /// Rejects incomplete element work, nonfinite accounting or nonclosing local components.
    pub(crate) fn advance(mut self, old: Snapshot, next: &Coupled) -> Result<Self, String> {
        let m = &next.mechanics;
        let terms = m
            .shell_loads
            .work_terms
            .ok_or("shell element work audit was not enabled")?;
        if terms.elements != 612 || old.nodes.len() != 602 || m.nodes.keys().ne(old.nodes.keys()) {
            return Err("all original shell elements and actual nodal drifts required".into());
        }
        let mut applied = 0.;
        let mut lag = 0.;
        let mut coordinate = 0.;
        let mut ideal_work = 0.;
        for (&id, node) in &m.nodes {
            let (position, force) = old.nodes[&id];
            let new_force = m.shell_loads.nodes[&id].force;
            for axis in 0..6 {
                let ideal = m.previous_dt
                    * if axis < 3 {
                        node.state.velocity[axis]
                    } else {
                        node.state.angular[axis - 3]
                    };
                let actual = if axis < 3 {
                    node.state.position[axis] - position[axis]
                } else {
                    ideal
                };
                applied -= force[axis] * actual;
                ideal_work -= force[axis] * ideal;
                lag += (new_force[axis] - force[axis]) * ideal;
                coordinate -= force[axis] * (actual - ideal);
            }
        }
        let reported = (m.shell_loads.material_caller_work - old.material)
            + (m.shell_loads.hourglass_work - old.hourglass);
        let reduction = reported - terms.material_reported - terms.hourglass_reported;
        let closure = applied + reported
            - lag
            - coordinate
            - terms.material_quadrature
            - terms.geometry_defect
            - terms.hourglass_frame_defect
            - terms.reporting_closure
            + terms.force_split_rounding
            - reduction;
        let scale = [
            applied.abs(),
            reported.abs(),
            lag.abs(),
            terms.geometry_defect.abs(),
            terms.material_quadrature.abs(),
        ]
        .into_iter()
        .fold(1_f64, f64::max);
        if !closure.is_finite() || closure.abs() / scale > 1e-10 {
            return Err("independent shell-drift work components do not close".into());
        }
        self.steps += 1;
        self.terms.add(terms);
        self.applied_work += applied;
        self.reported_energy_change += reported;
        self.explicit_force_lag += lag;
        self.coordinate_drift_rounding_work += coordinate;
        self.reporting_reduction_difference += reduction;
        self.component_closure += closure;
        self.worst_scaled_component_closure = self
            .worst_scaled_component_closure
            .max(closure.abs() / scale);
        self.force_times_velocity_work += ideal_work;
        self.worst_element_count = self.worst_element_count.max(terms.elements);
        if self
            .terms
            .values()
            .into_iter()
            .chain([
                self.applied_work,
                self.reported_energy_change,
                self.explicit_force_lag,
                self.coordinate_drift_rounding_work,
                self.reporting_reduction_difference,
                self.component_closure,
                self.worst_scaled_component_closure,
                self.force_times_velocity_work,
            ])
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite coupled shell-work ledger".into());
        }
        Ok(self)
    }
}
