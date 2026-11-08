//! Independent physical-inertia work over completed BOXBEAM drifts.
//!
//! For incoming/outgoing halfstep speeds u/v, use Kx = u^T D v / 2,
//! where D contains the original physical masses and rotary inertias. For
//! a completed drift dq = dt*v, adjacent kicks imply
//! dKx = Wshell + Wcontact + Wconstraint - Wadded + Wfree + Wtime.
//! Wadded integrates (M-D)*a, including scaled rotary inertia. Wfree retains
//! the unconstrained solve residual. Wtime uses the difference between each
//! adjacent kick length and the completed drift length. Every work term is
//! computed directly from nodal forces, inertia products and actual drifts;
//! none is defined by subtracting the global energy residual.
//!
//! Contact potential/damping and signed spatial/time defects are integrated
//! separately. Material/frame,finite-strain and hourglass work use local
//! strain/force duality,mean elastic modes and current viscous forces.
//! Closure here does not certify physical conservation or qualify the case.

// Rust guideline compliant 2026-10-09
use super::contact_work;
use super::native::{State, Step};
use super::shell_work;
use rayon::prelude::*;
type Field = Vec<[f64; 6]>;

#[derive(Debug)]
struct Epoch {
    cycle: usize,
    time: f64,
    dt: f64,
    kick: f64,
    // All private fields share the validated ascending physical-node order.
    node_ids: Vec<i64>,
    position: Field,
    velocity: Field,
    physical_acceleration: Field,
    // Shell, contact, constraint, added-inertia and free-residual forces.
    forces: [Field; 5],
    cross: f64,
    centered: f64,
    staggering: f64,
    contact: contact_work::Rates,
    internal: f64,
    reported_hourglass: f64,
    // Step frames in ascending quad-ID order, reused as the next old frame.
    frames: Vec<super::native::shells::Frame>,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct ShellWork {
    pub(crate) physical_hourglass: f64,
    pub(crate) viscous_hourglass: f64,
    pub(crate) material_frame: f64,
    pub(crate) material_finite: f64,
    pub(crate) material_drift: f64,
    pub(crate) hourglass_frame: f64,
    pub(crate) hourglass_time: f64,
    pub(crate) hourglass_drift: f64,
    pub(crate) hourglass_endpoint: f64,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct ContactWork {
    pub(crate) damping: f64,
    pub(crate) geometric: f64,
    pub(crate) interpolation: f64,
    pub(crate) potential_quadrature: f64,
    pub(crate) force_time: f64,
    pub(crate) arithmetic: f64,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Work {
    pub(crate) shell: f64,
    pub(crate) contact: f64,
    pub(crate) constraint: f64,
    pub(crate) added_inertia: f64,
    pub(crate) free_residual: f64,
    pub(crate) timestep: f64,
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Sample {
    pub(crate) time: f64,
    pub(crate) cycle: usize,
    pub(crate) cross_kinetic: f64,
    pub(crate) centered_kinetic: f64,
    pub(crate) staggering_energy: f64,
    pub(crate) work: Work,
    pub(crate) raw_kinetic_balance: f64,
    pub(crate) accounted_kinetic_balance: f64,
    pub(crate) staggering_identity_error: f64,
    pub(crate) contact_potential: f64,
    pub(crate) contact_work: ContactWork,
    pub(crate) raw_contact_balance: f64,
    pub(crate) accounted_contact_balance: f64,
    pub(crate) contact_force_error: f64,
    pub(crate) internal_energy: f64,
    pub(crate) reported_hourglass: f64,
    pub(crate) shell_work: ShellWork,
    pub(crate) raw_total_balance: f64,
    pub(crate) centered_total_balance: f64,
    pub(crate) accounted_total_balance: f64,
    pub(crate) reported_hourglass_identity_error: f64,
}

#[derive(Debug, Default)]
pub(crate) struct Ledger {
    previous: Option<Epoch>,
    initial_cross: f64,
    work: Work,
    contact_work: ContactWork,
    initial_contact: f64,
    initial_internal: f64,
    initial_staggering: f64,
    shell_work: ShellWork,
}

fn epoch(state: &State, step: &Step) -> Result<Epoch, String> {
    let nodes = &state.shells.model.nodes;
    if [
        &state.velocity,
        &state.displacement,
        &step.velocity,
        &step.acceleration,
        &step.force,
        &step.shells.force,
    ]
    .iter()
    .any(|f| f.keys().ne(nodes.keys()))
        || state.position.keys().ne(nodes.keys())
        || step.inertia.keys().ne(nodes.keys())
        || state
            .shells
            .elements
            .keys()
            .ne(state.shells.model.quads.keys())
        || step
            .shells
            .elements
            .keys()
            .ne(state.shells.model.quads.keys())
        || step.shells.frames.len() != state.shells.model.quads.len()
        || !state.time.is_finite()
        || !state.previous_dt.is_finite()
        || !step.dt.is_finite()
        || state.time < 0.
        || state.previous_dt < 0.
        || step.dt <= 0.
    {
        return Err("invalid BOXBEAM nodal-work coverage or time".into());
    }
    let acceleration: Vec<[f64; 3]> = step
        .acceleration
        .values()
        .map(|a| [a[0], a[1], a[2]])
        .collect();
    let full = step.mass.apply_flat(&acceleration)?;
    let mut e = Epoch {
        cycle: state.cycle,
        time: state.time,
        dt: step.dt,
        kick: 0.5 * (state.previous_dt + step.dt),
        node_ids: nodes.keys().copied().collect(),
        position: Vec::with_capacity(nodes.len()),
        velocity: state.velocity.values().copied().collect(),
        physical_acceleration: Vec::with_capacity(nodes.len()),
        forces: std::array::from_fn(|_| Vec::with_capacity(nodes.len())),
        cross: 0.,
        centered: 0.,
        staggering: 0.,
        contact: contact_work::Rates::default(),
        internal: step
            .shells
            .elements
            .values()
            .map(|e| e.material.energy.iter().sum::<f64>())
            .sum(),
        reported_hourglass: step
            .shells
            .elements
            .values()
            .map(|e| e.hourglass_work)
            .sum(),
        frames: step.shells.frames.clone(),
    };
    // Constraint masks in ascending node-slot order replace set probes;
    // the booleans are identical for every node/component pair.
    let mut fixed_mask = vec![0u8; nodes.len()];
    for &(id, axis) in &state.shells.model.fixed {
        if axis < 8
            && let Ok(slot) = e.node_ids.binary_search(&id)
        {
            fixed_mask[slot] |= 1 << axis;
        }
    }
    let mut driven_flag = vec![false; nodes.len()];
    for &id in &state.shells.model.driven {
        if let Ok(slot) = e.node_ids.binary_search(&id) {
            driven_flag[slot] = true;
        }
    }
    let position_flat: Vec<&[f64; 3]> = state.position.values().collect();
    let displacement_flat: Vec<&[f64; 6]> = state.displacement.values().collect();
    let acceleration_flat: Vec<&[f64; 6]> = step.acceleration.values().collect();
    let force_flat: Vec<&[f64; 6]> = step.force.values().collect();
    let shell_force_flat: Vec<&[f64; 6]> = step.shells.force.values().collect();
    let incoming_flat: Vec<&[f64; 6]> = state.velocity.values().collect();
    let outgoing_flat: Vec<&[f64; 6]> = step.velocity.values().collect();
    let inertia_flat: Vec<&f64> = step.inertia.values().collect();
    for (slot, node) in nodes.values().enumerate() {
        let position = position_flat[slot];
        let displacement = displacement_flat[slot];
        let acceleration = acceleration_flat[slot];
        let mass_acceleration = &full[slot];
        let force = force_flat[slot];
        let shell_force = shell_force_flat[slot];
        let incoming = incoming_flat[slot];
        let outgoing = outgoing_flat[slot];
        let inertia = *inertia_flat[slot];
        let mask = fixed_mask[slot];
        let driven = driven_flag[slot];
        if !node.mass.is_finite()
            || !node.inertia.is_finite()
            || node.mass <= 0.
            || node.inertia <= 0.
            || !inertia.is_finite()
            || inertia <= 0.
        {
            return Err("invalid BOXBEAM physical or scaled inertia".into());
        }
        let q = std::array::from_fn(|d| if d < 3 { position[d] } else { displacement[d] });
        let mut da = [0.; 6];
        let mut forces = [[0.; 6]; 5];
        for d in 0..6 {
            let physical = if d < 3 { node.mass } else { node.inertia };
            let a = acceleration[d];
            let ma = if d < 3 {
                mass_acceleration[d]
            } else {
                inertia * a
            };
            da[d] = physical * a;
            let f = force[d];
            let constrained = mask & (1 << d) != 0 || (d == 2 && driven);
            forces[0][d] = shell_force[d];
            forces[1][d] = f - forces[0][d];
            forces[2][d] = if constrained { ma - f } else { 0. };
            forces[3][d] = ma - da[d];
            forces[4][d] = if constrained { 0. } else { ma - f };
            let u = incoming[d];
            let v = outgoing[d];
            e.cross += 0.5 * physical * u * v;
            e.centered += 0.125 * physical * (u + v) * (u + v);
            e.staggering += 0.125 * physical * (v - u) * (v - u);
        }
        if q.iter()
            .chain(da.iter())
            .chain(forces.iter().flatten())
            .chain(incoming.iter())
            .chain(outgoing.iter())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite BOXBEAM nodal-work state".into());
        }
        e.position.push(q);
        e.physical_acceleration.push(da);
        for (field, value) in e.forces.iter_mut().zip(forces) {
            field.push(value);
        }
    }
    if [
        e.cross,
        e.centered,
        e.staggering,
        e.kick,
        e.internal,
        e.reported_hourglass,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err("overflow in BOXBEAM nodal-work energy".into());
    }
    e.contact = contact_work::at_epoch(state, &step.contact)?;
    Ok(e)
}

impl Ledger {
    /// Computes candidate work ledgers from an independently evaluated force epoch.
    ///
    /// Only consecutive epochs are accepted. Work uses completed physical drifts;
    /// source-reported external work and energy histories are never inputs.
    ///
    /// # Errors
    /// Rejects missing/nonfinite fields, invalid inertia, skipped/repeated epochs,
    /// inconsistent elapsed time, or overflowing work. The old ledger is unchanged.
    pub(crate) fn observe(&self, state: &State, step: &Step) -> Result<(Self, Sample), String> {
        let e = epoch(state, step)?;
        let mut work = self.work;
        let mut contact_work = self.contact_work;
        let mut shell_work = self.shell_work;
        let initial_cross;
        let initial_contact;
        let initial_internal;
        let initial_staggering;
        if let Some(old) = &self.previous {
            if e.cycle != old.cycle + 1
                || e.node_ids != old.node_ids
                || (e.time - old.time - old.dt).abs() > 1e-12 * old.dt.max(1.)
                || (state.previous_dt - old.dt).abs() > 1e-12 * old.dt
            {
                return Err("nonconsecutive BOXBEAM nodal-work epoch".into());
            }
            initial_cross = self.initial_cross;
            initial_contact = self.initial_contact;
            initial_internal = self.initial_internal;
            initial_staggering = self.initial_staggering;
            let evaluate = |index: usize,
                            id: i64,
                            q: &super::native::shells::model::Quad|
             -> Result<shell_work::Report, String> {
                let mut indices = [0; 4];
                for (i, n) in q.nodes.iter().enumerate() {
                    indices[i] = old
                        .node_ids
                        .binary_search(n)
                        .map_err(|_| "unknown BOXBEAM work quad node")?;
                }
                let old_position = indices.map(|i| old.position[i]);
                let position = indices.map(|i| e.position[i]);
                // Epoch frames were evaluated from these same corners.
                shell_work::evaluate_with_frames(
                    shell_work::Input {
                        old_corners: old_position.map(|p| [p[0], p[1], p[2]]),
                        corners: position.map(|p| [p[0], p[1], p[2]]),
                        old_velocity: indices.map(|i| old.velocity[i]),
                        velocity: indices.map(|i| e.velocity[i]),
                        drift: std::array::from_fn(|n| {
                            std::array::from_fn(|d| position[n][d] - old_position[n][d])
                        }),
                        old: &state.shells.elements[&id],
                        new: &step.shells.elements[&id],
                        quad: q,
                        material: &state.shells.model.material,
                        dt: old.dt,
                    },
                    &old.frames[index],
                    &e.frames[index],
                )
            };
            let mut parallel = state.shells.pool.as_ref().map(|pool| {
                let quads = state.shells.model.quads.iter().collect::<Vec<_>>();
                pool.install(|| {
                    quads
                        .par_iter()
                        .enumerate()
                        .map(|(index, &(id, q))| evaluate(index, *id, q))
                        .collect::<Vec<_>>()
                })
                .into_iter()
            });
            for (index, (&id, q)) in state.shells.model.quads.iter().enumerate() {
                let r = if let Some(results) = &mut parallel {
                    results
                        .next()
                        .expect("one work report per original BOXBEAM shell")?
                } else {
                    evaluate(index, id, q)?
                };
                shell_work.physical_hourglass += r.hourglass_physical_work;
                shell_work.viscous_hourglass += r.hourglass_viscous_work;
                shell_work.material_frame += r.material_frame;
                shell_work.material_finite += r.material_finite;
                shell_work.material_drift += r.material_drift;
                shell_work.hourglass_frame += r.hourglass_frame;
                shell_work.hourglass_time += r.hourglass_time;
                shell_work.hourglass_drift += r.hourglass_drift;
                shell_work.hourglass_endpoint += r.hourglass_endpoint;
            }
            let mut increments = [0.; 5];
            for (i, (q, old_position)) in e.position.iter().zip(&old.position).enumerate() {
                // Resolve each immutable nodal field once, retaining the exact
                // node/component/force accumulation order below.
                let old_forces = old.forces.each_ref().map(|field| &field[i]);
                let forces = e.forces.each_ref().map(|field| &field[i]);
                let old_acceleration = &old.physical_acceleration[i];
                let acceleration = &e.physical_acceleration[i];
                for (d, (&current, &previous)) in q.iter().zip(old_position).enumerate() {
                    let drift = current - previous;
                    for (i, value) in increments.iter_mut().enumerate() {
                        *value += 0.5 * drift * (old_forces[i][d] + forces[i][d]);
                    }
                    work.timestep += 0.5
                        * drift
                        * ((old.kick / old.dt - 1.) * old_acceleration[d]
                            + (e.kick / old.dt - 1.) * acceleration[d]);
                }
            }
            work.shell += increments[0];
            work.contact += increments[1];
            work.constraint += increments[2];
            work.added_inertia += increments[3];
            work.free_residual += increments[4];
            contact_work.damping += old.dt * e.contact.damping;
            contact_work.geometric += old.dt * e.contact.geometric;
            contact_work.interpolation += old.dt * e.contact.interpolation;
            // Backward local potential-rate quadrature and force endpoint
            // averaging are independent temporal defects. Neither uses a
            // global energy residual or source external-work history.
            contact_work.potential_quadrature +=
                e.contact.potential - old.contact.potential - old.dt * e.contact.potential_rate;
            contact_work.force_time += increments[1] - old.dt * e.contact.nodal_power;
            contact_work.arithmetic += old.dt * e.contact.arithmetic_power;
        } else {
            if e.cycle != 0 || e.time != 0. || state.previous_dt != 0. {
                return Err("BOXBEAM nodal-work ledger must start at original epoch zero".into());
            }
            initial_cross = e.cross;
            initial_contact = e.contact.potential;
            initial_internal = e.internal;
            initial_staggering = e.staggering;
        }
        let raw = e.cross - initial_cross - work.shell - work.contact - work.constraint;
        let raw_contact =
            e.contact.potential - initial_contact + work.contact + contact_work.damping;
        let raw_total =
            e.internal - initial_internal + shell_work.physical_hourglass + e.contact.potential
                - initial_contact
                + contact_work.damping
                + e.cross
                - initial_cross
                - work.constraint;
        let defects = shell_work.material_frame
            + shell_work.material_finite
            + shell_work.material_drift
            + shell_work.hourglass_frame
            + shell_work.hourglass_time
            + shell_work.hourglass_drift
            + contact_work.potential_quadrature
            + contact_work.force_time
            + contact_work.geometric
            + contact_work.interpolation
            + contact_work.arithmetic;
        let sample = Sample {
            time: e.time,
            cycle: e.cycle,
            cross_kinetic: e.cross,
            centered_kinetic: e.centered,
            staggering_energy: e.staggering,
            work,
            raw_kinetic_balance: raw,
            accounted_kinetic_balance: raw + work.added_inertia
                - work.free_residual
                - work.timestep,
            staggering_identity_error: e.centered - e.cross - e.staggering,
            contact_potential: e.contact.potential,
            contact_work,
            raw_contact_balance: raw_contact,
            accounted_contact_balance: raw_contact
                - contact_work.potential_quadrature
                - contact_work.force_time
                - contact_work.geometric
                - contact_work.interpolation
                - contact_work.arithmetic,
            contact_force_error: e.contact.force_error,
            internal_energy: e.internal,
            reported_hourglass: e.reported_hourglass,
            shell_work,
            raw_total_balance: raw_total,
            centered_total_balance: raw_total + e.staggering - initial_staggering,
            accounted_total_balance: raw_total + work.added_inertia
                - work.free_residual
                - work.timestep
                - defects,
            reported_hourglass_identity_error: e.reported_hourglass
                - shell_work.physical_hourglass
                - shell_work.hourglass_endpoint,
        };
        if [
            work.shell,
            work.contact,
            work.constraint,
            work.added_inertia,
            work.free_residual,
            work.timestep,
            sample.raw_kinetic_balance,
            sample.accounted_kinetic_balance,
            sample.staggering_identity_error,
            sample.contact_potential,
            contact_work.damping,
            contact_work.geometric,
            contact_work.interpolation,
            contact_work.potential_quadrature,
            contact_work.force_time,
            contact_work.arithmetic,
            sample.raw_contact_balance,
            sample.accounted_contact_balance,
            sample.raw_total_balance,
            sample.centered_total_balance,
            sample.accounted_total_balance,
            sample.reported_hourglass_identity_error,
            shell_work.physical_hourglass,
            shell_work.viscous_hourglass,
            shell_work.material_frame,
            shell_work.material_finite,
            shell_work.material_drift,
            shell_work.hourglass_frame,
            shell_work.hourglass_time,
            shell_work.hourglass_drift,
            shell_work.hourglass_endpoint,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("overflow in BOXBEAM nodal-work ledger".into());
        }
        Ok((
            Self {
                previous: Some(e),
                initial_cross,
                work,
                contact_work,
                initial_contact,
                initial_internal,
                initial_staggering,
                shell_work,
            },
            sample,
        ))
    }
}
