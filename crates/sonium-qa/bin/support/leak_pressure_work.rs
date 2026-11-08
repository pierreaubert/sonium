//! Actual constrained pressure drift and independent geometric-volume accounting.
//!
//! Integrates the quadratic face normal along each completed straight nodal drift.
//! Spatial load lumping and explicit-time quadrature defects remain separate.

// Rust guideline compliant 2026-10-09
use super::native::{Coupled, surface};
use std::collections::BTreeMap;
type Vector = [f64; 3];
fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn scale(a: Vector, s: f64) -> Vector {
    a.map(|x| x * s)
}
fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[cfg(test)]
fn normal(points: &[Vector]) -> Vector {
    scale(
        cross(
            sub(points[2], points[0]),
            sub(*points.last().unwrap_or(&points[2]), points[1]),
        ),
        0.5,
    )
}
fn powers(points: &[Vector], drift: &[Vector]) -> (f64, f64) {
    let a = sub(points[2], points[0]);
    let b = sub(*points.last().unwrap_or(&points[2]), points[1]);
    let da = sub(drift[2], drift[0]);
    let db = sub(*drift.last().unwrap_or(&drift[2]), drift[1]);
    let n = scale(cross(a, b), 0.5);
    let dn = scale(add(cross(da, b), cross(a, db)), 0.5);
    let center = scale(add(points[0], points[1]), 0.5);
    let dc = scale(add(drift[0], drift[1]), 0.5);
    let applied = drift.iter().map(|&d| dot(n, d)).sum::<f64>() / (points.len() as f64);
    (applied, (dot(dn, center) + dot(n, dc)) / 3.)
}
fn volume_increment(points: &[Vector], drift: &[Vector]) -> f64 {
    let a = sub(points[2], points[0]);
    let b = sub(*points.last().unwrap_or(&points[2]), points[1]);
    let da = sub(drift[2], drift[0]);
    let db = sub(*drift.last().unwrap_or(&drift[2]), drift[1]);
    let center = scale(add(points[0], points[1]), 0.5);
    let dc = scale(add(drift[0], drift[1]), 0.5);
    let n0 = scale(cross(a, b), 0.5);
    let n1 = scale(add(cross(da, b), cross(a, db)), 0.5);
    let n2 = scale(cross(da, db), 0.5);
    (dot(n0, dc) + dot(n1, center) + dot(n1, dc) + dot(n2, center) + dot(n2, dc)) / 3.
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Components {
    pub(crate) applied_work: f64,
    pub(crate) geometric_volume_work: f64,
    pub(crate) spatial_lumping_defect: f64,
    pub(crate) explicit_time_quadrature_defect: f64,
    pub(crate) volume_change: f64,
    pub(crate) component_closure: f64,
}
/// Independently integrates volume and uniform pressure over a completed face drift.
///
/// # Errors
/// Rejects invalid arity, nonfinite fields or a nonclosing local decomposition.
fn face_work(
    points: &[Vector],
    drift: &[Vector],
    pressure: f64,
    actual_forces: &[Vector],
) -> Result<Components, String> {
    if !matches!(points.len(), 3 | 4)
        || drift.len() != points.len()
        || actual_forces.len() != points.len()
        || !pressure.is_finite()
        || points
            .iter()
            .chain(drift)
            .chain(actual_forces)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid actual pressure-drift face".into());
    }
    let samples = [0., 0.5, 1.].map(|s| {
        let mut positions = [[0.; 3]; 4];
        for (slot, (&x, &d)) in points.iter().zip(drift).enumerate() {
            positions[slot] = add(x, scale(d, s));
        }
        powers(&positions[..points.len()], drift)
    });
    // Normal power is quadratic, so Simpson integrates exactly; the separate
    // cubic volume increment avoids cancellation between large absolute volumes.
    let weights = [1. / 6., 2. / 3., 1. / 6.];
    let integrated = weights
        .into_iter()
        .zip(samples)
        .map(|(w, p)| w * p.0)
        .sum::<f64>();
    let geometry = weights
        .into_iter()
        .zip(samples)
        .map(|(w, p)| w * (p.0 - p.1))
        .sum::<f64>();
    let dv = volume_increment(points, drift);
    let applied = actual_forces
        .iter()
        .zip(drift)
        .map(|(&f, &d)| dot(f, d))
        .sum::<f64>();
    let physical = pressure * dv;
    let spatial = pressure * geometry;
    let temporal = pressure * (samples[0].0 - integrated);
    let closure = applied - physical - spatial - temporal;
    let magnitude = [applied.abs(), physical.abs(), spatial.abs(), temporal.abs()]
        .into_iter()
        .fold(1_f64, f64::max);
    if !closure.is_finite() || closure.abs() / magnitude > 1e-10 {
        return Err("independent actual pressure-drift components do not close".into());
    }
    Ok(Components {
        applied_work: applied,
        geometric_volume_work: physical,
        spatial_lumping_defect: spatial,
        explicit_time_quadrature_defect: temporal,
        volume_change: dv,
        component_closure: closure,
    })
}

#[derive(Debug)]
pub(crate) struct Snapshot {
    positions: BTreeMap<i64, Vector>,
    pressure: surface::Response,
    gauge_pressure: f64,
    gas_reported_work: f64,
}
impl Snapshot {
    /// Captures force-epoch geometry without predicting the following motion.
    ///
    /// # Errors
    /// Rejects invalid current pressure-surface geometry.
    pub(crate) fn capture(state: &Coupled) -> Result<Self, String> {
        Self::capture_applied(
            state,
            state.pressure_loads()?,
            state.gas.state.viscous_pressure + state.gas.state.pressure
                - state.gas.configuration().external_pressure,
        )
    }

    /// Captures independently supplied pressure loads at the current geometry.
    ///
    /// # Errors
    /// Rejects nonfinite pressure coefficients.
    pub(crate) fn capture_applied(
        state: &Coupled,
        pressure: surface::Response,
        gauge_pressure: f64,
    ) -> Result<Self, String> {
        if !gauge_pressure.is_finite() {
            return Err("nonfinite applied pressure coefficient".into());
        }
        Ok(Self {
            positions: state
                .mechanics
                .nodes
                .iter()
                .map(|(&id, n)| (id, n.state.position))
                .collect(),
            pressure,
            gas_reported_work: state.gas.state.reported_work,
            gauge_pressure,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Subcycle {
    pub(crate) planned_volume_change: f64,
    pub(crate) mean_gauge_pressure: f64,
    pub(crate) volume_grid_defect: f64,
    pub(crate) reported_work_rounding: f64,
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) steps: usize,
    pub(crate) faces: usize,
    pub(crate) components: Components,
    pub(crate) worst_local_scaled_closure: f64,
    pub(crate) worst_volume_reduction_difference: f64,
    pub(crate) force_times_velocity_work: f64,
    pub(crate) coordinate_drift_rounding_work: f64,
    pub(crate) gas_reported_work_increment: f64,
    pub(crate) pressure_time_lag_defect: f64,
    pub(crate) volume_reduction_work: f64,
    pub(crate) gas_to_shell_component_closure: f64,
    pub(crate) worst_gas_to_shell_scaled_closure: f64,
    pub(crate) subcycle_load_averaging_defect: f64,
    pub(crate) subcycle_endpoint_volume_defect: f64,
    pub(crate) subcycle_volume_grid_defect: f64,
    pub(crate) subcycle_reported_work_rounding: f64,
}
impl Ledger {
    /// Accounts for the actual committed positions, including support and wall constraints.
    ///
    /// # Errors
    /// Rejects incomplete original surfaces, missing nodes or nonfinite accounting.
    pub(crate) fn advance(self, old: Snapshot, next: &Coupled) -> Result<Self, String> {
        self.measure(old, next, None)
    }

    /// Accounts for the independently measured gas-substep volume and pressure operators.
    ///
    /// # Errors
    /// Rejects nonfinite or nonclosing geometric/gas pressure-work components.
    pub(crate) fn advance_subcycled(
        self,
        old: Snapshot,
        next: &Coupled,
        terms: Subcycle,
    ) -> Result<Self, String> {
        self.measure(old, next, Some(terms))
    }

    fn measure(
        mut self,
        old: Snapshot,
        next: &Coupled,
        subcycle: Option<Subcycle>,
    ) -> Result<Self, String> {
        let topology = &next.pressure_surface().faces;
        if topology.len() != 612
            || old.positions.len() != 602
            || topology.keys().ne(old.pressure.faces.keys())
        {
            return Err("complete original actual pressure surface required".into());
        }
        let mut volume = 0.;
        let mut applied = 0.;
        let mut spatial = 0.;
        let mut temporal = 0.;
        for (&id, nodes) in topology {
            // Fixed corner arrays; velocity is captured from the same node
            // fetch instead of a second map lookup per corner below.
            let mut points = [[0.; 3]; 4];
            let mut drift = [[0.; 3]; 4];
            let mut velocities = [[0.; 3]; 4];
            for (slot, node) in nodes.iter().enumerate() {
                let x = *old
                    .positions
                    .get(node)
                    .ok_or("missing old pressure-drift node")?;
                let current = next
                    .mechanics
                    .nodes
                    .get(node)
                    .ok_or("missing new pressure-drift node")?;
                points[slot] = x;
                drift[slot] = sub(current.state.position, x);
                velocities[slot] = current.state.velocity;
            }
            let points = &points[..nodes.len()];
            let drift = &drift[..nodes.len()];
            let force = &old.pressure.faces[&id].force[..nodes.len()];
            let c = face_work(points, drift, old.gauge_pressure, force)?;
            let scale = c
                .applied_work
                .abs()
                .max(c.geometric_volume_work.abs())
                .max(1.);
            self.worst_local_scaled_closure = self
                .worst_local_scaled_closure
                .max(c.component_closure.abs() / scale);
            self.components.applied_work += c.applied_work;
            self.components.geometric_volume_work += c.geometric_volume_work;
            self.components.spatial_lumping_defect += c.spatial_lumping_defect;
            self.components.explicit_time_quadrature_defect += c.explicit_time_quadrature_defect;
            self.components.volume_change += c.volume_change;
            self.components.component_closure += c.component_closure;
            volume += c.volume_change;
            applied += c.applied_work;
            spatial += c.spatial_lumping_defect;
            temporal += c.explicit_time_quadrature_defect;
            self.faces += 1;
            for ((&f, &d), &velocity) in force.iter().zip(drift).zip(&velocities[..nodes.len()]) {
                let ideal = velocity.map(|x| x * next.mechanics.previous_dt);
                self.force_times_velocity_work += dot(f, ideal);
                self.coordinate_drift_rounding_work += dot(f, sub(d, ideal));
            }
        }
        let after = next.pressure_loads()?;
        self.worst_volume_reduction_difference = self
            .worst_volume_reduction_difference
            .max((after.volume - old.pressure.volume - volume).abs());
        let dv = after.volume - old.pressure.volume;
        let new_pressure = next.gas.state.viscous_pressure + next.gas.state.pressure
            - next.gas.configuration().external_pressure;
        let gas_work = next.gas.state.reported_work - old.gas_reported_work;
        // Both terms come directly from field geometry and the old/new pressure
        // endpoints; neither is inferred from a global energy imbalance.
        let lag = if let Some(terms) = subcycle {
            let averaging =
                (old.gauge_pressure - terms.mean_gauge_pressure) * terms.planned_volume_change;
            let endpoint = old.gauge_pressure * (dv - terms.planned_volume_change);
            self.subcycle_load_averaging_defect += averaging;
            self.subcycle_endpoint_volume_defect += endpoint;
            self.subcycle_volume_grid_defect += terms.volume_grid_defect;
            self.subcycle_reported_work_rounding += terms.reported_work_rounding;
            averaging + endpoint + terms.volume_grid_defect + terms.reported_work_rounding
        } else {
            0.5 * (old.gauge_pressure - new_pressure) * dv
        };
        let reduction = old.gauge_pressure * (volume - dv);
        let closure = applied - gas_work - spatial - temporal - lag - reduction;
        let scale = [
            applied.abs(),
            gas_work.abs(),
            spatial.abs(),
            temporal.abs(),
            lag.abs(),
        ]
        .into_iter()
        .fold(1_f64, f64::max);
        if !closure.is_finite() || closure.abs() / scale > 1e-10 {
            return Err("independent gas-to-shell pressure-work components do not close".into());
        }
        self.gas_reported_work_increment += gas_work;
        self.pressure_time_lag_defect += lag;
        self.volume_reduction_work += reduction;
        self.gas_to_shell_component_closure += closure;
        self.worst_gas_to_shell_scaled_closure = self
            .worst_gas_to_shell_scaled_closure
            .max(closure.abs() / scale);
        self.steps += 1;
        let c = self.components;
        if [
            c.applied_work,
            c.geometric_volume_work,
            c.spatial_lumping_defect,
            c.explicit_time_quadrature_defect,
            c.volume_change,
            c.component_closure,
            self.worst_local_scaled_closure,
            self.worst_volume_reduction_difference,
            self.force_times_velocity_work,
            self.coordinate_drift_rounding_work,
            self.gas_reported_work_increment,
            self.pressure_time_lag_defect,
            self.volume_reduction_work,
            self.gas_to_shell_component_closure,
            self.worst_gas_to_shell_scaled_closure,
            self.subcycle_load_averaging_defect,
            self.subcycle_endpoint_volume_defect,
            self.subcycle_volume_grid_defect,
            self.subcycle_reported_work_rounding,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("nonfinite actual pressure-work ledger".into());
        }
        Ok(self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_face_expansion_separates_exact_geometry_and_time_work() {
        let points = [[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
        let drift = points.map(|x| scale(x, 0.1));
        let n = normal(&points);
        let forces = [scale(n, 0.5); 4];
        let c = face_work(&points, &drift, 2., &forces).unwrap();
        assert!((c.applied_work - 0.2).abs() < 1e-14);
        assert!((c.geometric_volume_work - (1.1_f64.powi(3) - 1.) * 2. / 3.).abs() < 1e-14);
        assert!(c.spatial_lumping_defect.abs() < 1e-14);
        assert!(c.explicit_time_quadrature_defect < 0.);
        assert!(c.component_closure.abs() < 1e-14);
    }
    #[test]
    fn warped_face_lumping_defect_remains_visible() {
        let points = [[0., 0., 0.], [2., 0., 0.], [1., 1., 0.4], [0., 1., 0.]];
        let drift = [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.1], [0., 0., 0.]];
        let force = [scale(normal(&points), 0.25); 4];
        let c = face_work(&points, &drift, 1., &force).unwrap();
        assert!(c.spatial_lumping_defect.abs() > 1e-4);
        assert!(c.component_closure.abs() < 1e-14);
    }
    #[test]
    fn missing_corner_and_corrupted_pressure_forces_are_rejected() {
        let points = [[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]];
        let drift = [[0., 0., 0.1]; 3];
        assert!(face_work(&points, &drift[..2], 1., &[[0.; 3]; 3]).is_err());
        assert!(face_work(&points, &drift, 1., &[[0.; 3]; 3]).is_err());
    }
}
