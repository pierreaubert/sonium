//! Independent nodal force, drift and projection work for complete fabric models.
//!
//! Every impulse is evaluated from its force or projection operator. Its work
//! uses the mean incoming/outgoing velocity. Actual drift work uses dt*v_out;
//! their difference retains the kick/drift quadrature defect explicitly. Neither
//! work nor impulse is inferred from a global energy or momentum residual.
//! Kinetic closure does not certify shell, contact or gas energy conservation.

// Rust guideline compliant 2026-10-09
use super::native::{Coupled, surface};

/// Pressure, shell resistance, TYPE7, TYPE11, support and wall, respectively.
const COMPONENTS: usize = 6;

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) steps: usize,
    pub(crate) kinetic_change: f64,
    pub(crate) kick_work: [f64; COMPONENTS],
    /// Projection impulses have no separate force-times-drift entry.
    pub(crate) drift_work: [f64; COMPONENTS],
    pub(crate) kick_drift_difference: [f64; COMPONENTS],
    pub(crate) momentum_change: [f64; 3],
    pub(crate) impulse: [[f64; 3]; COMPONENTS],
    pub(crate) worst_local_kinetic_defect: f64,
    pub(crate) worst_local_impulse_defect: f64,
}

impl Ledger {
    /// Accounts for a predicted nodal update without mutating the mechanical model.
    ///
    /// Call before the matching drift; commit the returned ledger only after that
    /// drift succeeds. Prediction uses the same constrained kick as the integrator.
    ///
    /// # Errors
    /// Rejects invalid loads, timesteps, nodal predictions or nonfinite accounting.
    pub(crate) fn advance(self, state: &Coupled, dt: f64) -> Result<Self, String> {
        self.advance_pressure(state, &state.pressure_loads()?, dt)
    }

    /// Accounts for the pressure load actually applied during a structural interval.
    ///
    /// # Errors
    /// Rejects invalid loads, predictions, or nonfinite work components.
    pub(crate) fn advance_pressure(
        self,
        state: &Coupled,
        pressure: &surface::Response,
        dt: f64,
    ) -> Result<Self, String> {
        let mechanics = &state.mechanics;
        let response = state.nodal_epoch(pressure, dt)?;
        let kick = 0.5 * (mechanics.previous_dt + dt);
        let mut next = self;
        next.steps += 1;
        for (&id, node) in &mechanics.nodes {
            let r = response[&id];
            for axis in 0..6 {
                let mass = if axis < 3 {
                    node.parameters.mass
                } else {
                    node.parameters.inertia
                };
                let incoming = if axis < 3 {
                    node.state.velocity[axis]
                } else {
                    node.state.angular[axis - 3]
                };
                let outgoing = if axis < 3 {
                    r.state.velocity[axis]
                } else {
                    r.state.angular[axis - 3]
                };
                let mean = 0.5 * (incoming + outgoing);
                let forces = [
                    pressure.forces[&id][axis],
                    -mechanics.shell_loads.nodes[&id].force[axis],
                    mechanics
                        .face_loads
                        .as_ref()
                        .map_or(0., |f| f.nodes[&id].force[axis]),
                    mechanics
                        .edge_loads
                        .as_ref()
                        .map_or(0., |f| f.nodes[&id].force[axis]),
                    r.reaction[axis],
                    0.,
                ];
                let mut impulse = forces.map(|f| kick * f);
                if axis < 3 {
                    impulse[4] += r.velocity_projection_impulse[axis];
                    impulse[5] = r.wall.node_impulse[axis];
                }
                let delta = 0.5 * mass * (outgoing - incoming) * (outgoing + incoming);
                let actual_impulse = mass * (outgoing - incoming);
                next.kinetic_change += delta;
                let mut work = 0.;
                for component in 0..COMPONENTS {
                    let w = impulse[component] * mean;
                    let drift = forces[component] * dt * outgoing;
                    next.kick_work[component] += w;
                    next.drift_work[component] += drift;
                    next.kick_drift_difference[component] += w - drift;
                    work += w;
                    if axis < 3 {
                        next.impulse[component][axis] += impulse[component];
                    }
                }
                if axis < 3 {
                    next.momentum_change[axis] += actual_impulse;
                }
                next.worst_local_kinetic_defect =
                    next.worst_local_kinetic_defect.max((delta - work).abs());
                next.worst_local_impulse_defect = next
                    .worst_local_impulse_defect
                    .max((actual_impulse - impulse.iter().sum::<f64>()).abs());
            }
        }
        if next
            .kick_work
            .iter()
            .chain(&next.drift_work)
            .chain(&next.kick_drift_difference)
            .chain(&next.momentum_change)
            .chain(next.impulse.iter().flatten())
            .chain([
                &next.kinetic_change,
                &next.worst_local_kinetic_defect,
                &next.worst_local_impulse_defect,
            ])
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite fabric nodal-work accounting".into());
        }
        Ok(next)
    }
}
