//! Independent staggered kinetic work and rigid projection defects for IDEL.
//!
//! Finite-time terms follow the centered-velocity quadratic identity. Rotating
//! inertia and rigid-member projection are retained as separate contractions.
//! No correction is defined from the global energy residual.

// Rust guideline compliant 2026-10-09
use crate::native::{State, Step, rigid::Rotor};
use std::collections::BTreeMap;
type Vector = [f64; 3];
type Matrix = [Vector; 3];
type Field = BTreeMap<usize, [f64; 6]>;
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn apply(a: Matrix, v: Vector) -> Vector {
    a.map(|r| dot(r, v))
}
fn inertia(r: Rotor) -> Matrix {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..3)
                .map(|k| r.moments[k] * r.axes[k][i] * r.axes[k][j])
                .sum()
        })
    })
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Report {
    pub(crate) kinetic_change: f64,
    pub(crate) applied_work: f64,
    pub(crate) inertial_time: f64,
    pub(crate) rigid_load: f64,
    pub(crate) rigid_frame: f64,
    pub(crate) rigid_constraint: f64,
    pub(crate) arithmetic: f64,
    pub(crate) force_roundoff: f64,
    pub(crate) identity: f64,
    pub(crate) force_error: f64,
}
impl Report {
    pub(crate) fn defects(&self) -> f64 {
        self.inertial_time
            + self.rigid_load
            + self.rigid_frame
            + self.rigid_constraint
            + self.arithmetic
            + self.force_roundoff
    }
    fn accumulate(self, r: Self) -> Self {
        let mut out = Self {
            kinetic_change: self.kinetic_change + r.kinetic_change,
            applied_work: self.applied_work + r.applied_work,
            inertial_time: self.inertial_time + r.inertial_time,
            rigid_load: self.rigid_load + r.rigid_load,
            rigid_frame: self.rigid_frame + r.rigid_frame,
            rigid_constraint: self.rigid_constraint + r.rigid_constraint,
            arithmetic: self.arithmetic + r.arithmetic,
            force_roundoff: self.force_roundoff + r.force_roundoff,
            identity: 0.,
            force_error: self.force_error.max(r.force_error),
        };
        out.identity = out.kinetic_change - out.applied_work - out.defects();
        out
    }
}
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    cycle: usize,
    kinetic: Option<f64>,
    acceleration: Field,
    centered: Field,
    force: Field,
    plate_force: [f64; 6],
    total: Report,
}
#[derive(Debug, serde::Serialize)]
pub(crate) struct Sample {
    pub(crate) local: Report,
    pub(crate) total: Report,
}
impl Ledger {
    /// Evaluates a candidate kinetic ledger without mutating prior accounting.
    ///
    /// # Errors
    /// Rejects missing physical fields, inconsistent epochs, nonfinite terms,
    /// or force/inertia and six-component rigid load reduction disagreement.
    pub(crate) fn observe(&self, state: &State, step: &Step) -> Result<(Self, Sample), String> {
        if state.cycle != self.cycle
            || state.position.keys().ne(state.shells.model.nodes.keys())
            || state.velocity.keys().ne(state.position.keys())
            || step.acceleration.keys().ne(state.position.keys())
            || step.shells.force.keys().ne(state.position.keys())
            || step.contact.force.keys().ne(state.position.keys())
            || !step.kinetic_energy.is_finite()
            || !state.previous_dt.is_finite()
            || state.previous_dt < 0.
        {
            return Err("invalid original IDEL kinetic-work epoch".into());
        }
        let h = state.previous_dt;
        let force: Field = state
            .position
            .keys()
            .map(|&id| {
                (
                    id,
                    std::array::from_fn(|i| step.contact.force[&id][i] - step.shells.force[&id][i]),
                )
            })
            .collect();
        let centered: Field = state
            .velocity
            .iter()
            .filter(|(id, _)| !state.plate.members.contains(id))
            .map(|(&id, v)| {
                (
                    id,
                    std::array::from_fn(|i| v[i] + 0.5 * h * step.acceleration[&id][i]),
                )
            })
            .collect();
        if force
            .values()
            .flatten()
            .chain(centered.values().flatten())
            .chain(step.acceleration.values().flatten())
            .chain(step.plate.force.iter())
            .any(|x| !x.is_finite())
        {
            return Err("nonfinite IDEL kinetic-work fields".into());
        }
        let mut r = Report::default();
        // Check all reduced loads independently of the rigid work contractions.
        // Otherwise a changed member force or master torque could cancel between
        // applied work and the projection/load terms without changing the identity.
        let master = state.plate.master;
        let mut condensed = force[&master];
        for &id in &state.plate.members {
            let offset: Vector =
                std::array::from_fn(|i| state.position[&id][i] - state.position[&master][i]);
            for i in 0..3 {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                condensed[i] += force[&id][i];
                condensed[i + 3] +=
                    force[&id][i + 3] + offset[j] * force[&id][k] - offset[k] * force[&id][j];
            }
        }
        for (expected, actual) in condensed.into_iter().zip(step.plate.force) {
            r.force_error = r
                .force_error
                .max((expected - actual).abs() / expected.abs().max(actual.abs()).max(1.));
        }
        for (&id, node) in &state.shells.model.nodes {
            if state.plate.members.contains(&id) {
                continue;
            }
            let master = id == state.plate.master;
            for i in 0..if master { 3 } else { 6 } {
                let mass = if master {
                    state.plate.mass
                } else if i < 3 {
                    node.mass
                } else {
                    node.inertia
                };
                let a = step.acceleration[&id][i];
                let f = if master {
                    step.plate.force[i]
                } else {
                    force[&id][i]
                };
                r.force_error = r
                    .force_error
                    .max((mass * a - f).abs() / (mass * a).abs().max(f.abs()).max(1.));
                if self.kinetic.is_some() {
                    let a0 = self
                        .acceleration
                        .get(&id)
                        .ok_or("missing previous kinetic acceleration")?[i];
                    let u0 = self
                        .centered
                        .get(&id)
                        .ok_or("missing previous centered velocity")?[i];
                    let f0 = if master {
                        self.plate_force[i]
                    } else {
                        self.force
                            .get(&id)
                            .ok_or("missing previous kinetic force")?[i]
                    };
                    let u = centered[&id][i];
                    let v = state.velocity[&id][i];
                    let mean = 0.5 * (u + u0);
                    r.inertial_time += 0.125 * h * h * mass * (a - a0) * (a + a0);
                    r.arithmetic += mass * mean * ((u - u0) - 0.5 * h * (a + a0))
                        + 0.5 * h * mass * (a + a0) * (mean - v - 0.25 * h * (a - a0));
                    r.force_roundoff += 0.5 * h * (mass * (a + a0) - f - f0) * v;
                }
            }
        }
        if r.force_error > 5e-13 {
            return Err(format!("IDEL force/inertia mismatch:{}", r.force_error));
        }
        if let Some(old_kinetic) = self.kinetic {
            if self.force.keys().ne(state.position.keys()) {
                return Err("incomplete prior kinetic force coverage".into());
            }
            for (&id, v) in &state.velocity {
                for i in 0..6 {
                    r.applied_work += 0.5 * h * (self.force[&id][i] + force[&id][i]) * v[i];
                }
            }
            let master = state.plate.master;
            let v = state.velocity[&master];
            let a: Vector = std::array::from_fn(|i| step.acceleration[&master][i + 3]);
            let a0: Vector = std::array::from_fn(|i| self.acceleration[&master][i + 3]);
            let u: Vector = std::array::from_fn(|i| centered[&master][i + 3]);
            let u0: Vector = std::array::from_fn(|i| self.centered[&master][i + 3]);
            let omega: Vector = std::array::from_fn(|i| v[i + 3]);
            let mean: Vector = std::array::from_fn(|i| 0.5 * (u[i] + u0[i]));
            let sum: Vector = std::array::from_fn(|i| a[i] + a0[i]);
            let difference: Vector = std::array::from_fn(|i| a[i] - a0[i]);
            let old = inertia(state.plate.rotor);
            let new = inertia(step.plate.rotor);
            let average: Matrix =
                std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (old[i][j] + new[i][j])));
            let change: Matrix =
                std::array::from_fn(|i| std::array::from_fn(|j| new[i][j] - old[i][j]));
            let inertial = apply(average, sum);
            r.inertial_time += 0.125 * h * h * dot(difference, inertial);
            r.rigid_load += 0.5
                * h
                * dot(
                    omega,
                    std::array::from_fn(|i| {
                        inertial[i] - self.plate_force[i + 3] - step.plate.force[i + 3]
                    }),
                );
            r.rigid_frame += 0.25 * (dot(u, apply(change, u)) + dot(u0, apply(change, u0)));
            r.arithmetic += dot(
                mean,
                apply(
                    average,
                    std::array::from_fn(|i| u[i] - u0[i] - 0.5 * h * sum[i]),
                ),
            ) + 0.5
                * h
                * dot(
                    inertial,
                    std::array::from_fn(|i| mean[i] - omega[i] - 0.25 * h * difference[i]),
                );
            let reduced = (0..6)
                .map(|i| 0.5 * h * (self.plate_force[i] + step.plate.force[i]) * v[i])
                .sum::<f64>();
            let mut raw = 0.;
            for &id in state.plate.members.iter().chain(std::iter::once(&master)) {
                for i in 0..6 {
                    raw += 0.5 * h * (self.force[&id][i] + force[&id][i]) * state.velocity[&id][i];
                }
            }
            r.rigid_constraint = reduced - raw;
            r.kinetic_change = step.kinetic_energy - old_kinetic;
            r.identity = r.kinetic_change - r.applied_work - r.defects();
        }
        if [
            r.kinetic_change,
            r.applied_work,
            r.inertial_time,
            r.rigid_load,
            r.rigid_frame,
            r.rigid_constraint,
            r.arithmetic,
            r.force_roundoff,
            r.identity,
        ]
        .iter()
        .any(|x| !x.is_finite())
        {
            return Err("overflowing original IDEL kinetic work".into());
        }
        let total = self.total.accumulate(r);
        let next = Self {
            cycle: self.cycle + 1,
            kinetic: Some(step.kinetic_energy),
            acceleration: step.acceleration.clone(),
            centered,
            force,
            plate_force: step.plate.force,
            total,
        };
        Ok((next, Sample { local: r, total }))
    }
}
