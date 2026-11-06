//! Independent point-strain, contact-pair, nodal-kick, and source-clock accounting.
//!
//! Signed defects are evaluated at their operators, never fitted to the global
//! residual. Reported source energy is not asserted to be conserved stored energy.

// Rust guideline compliant 2026-10-09
use super::{
    failure::ElementFailure,
    frame::Frame,
    ha8,
    material::ElementState,
    transient::{Observation, Transient},
};
use std::collections::{BTreeMap, BTreeSet};

const LOCAL: f64 = 1e-10;
const ABSOLUTE: f64 = 1e-8;
const COMPONENTS: [&str; 16] = [
    "stress_strain_time_pairing",
    "bulk_viscosity_time_pairing",
    "assumed_volume_energy_rescale_roundoff",
    "material_energy_storage_roundoff",
    "material_force_scatter_roundoff",
    "active_contact_energy_pairing",
    "released_contact_energy",
    "contact_force_scatter_roundoff",
    "combined_force_assembly_roundoff",
    "free_velocity_update_roundoff",
    "nodal_kinetic_product_roundoff",
    "reported_internal_energy_reduction",
    "reported_contact_energy_reduction",
    "reported_kinetic_clock",
    "reported_constraint_work_clock",
    "reported_contact_work_reduction",
];

#[derive(Debug, Clone, Copy, Default)]
struct Sum {
    value: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.value + x;
        self.correction += if self.value.abs() >= x.abs() {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.value = next;
    }
    fn total(self) -> f64 {
        self.value + self.correction
    }
}
fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut s = Sum::default();
    for value in values {
        s.add(value);
    }
    s.total()
}
fn check(actual: f64, expected: f64, label: &str, worst: &mut f64) -> Result<(), String> {
    let error = (actual - expected).abs();
    if !actual.is_finite() || !expected.is_finite() || error > LOCAL {
        return Err(format!(
            "HA8 independent {label}: {actual} versus {expected}"
        ));
    }
    *worst = worst.max(error);
    Ok(())
}

/// Immutable physical inputs captured before the force/material stage.
#[derive(Debug)]
pub(crate) struct Capture {
    time: f64,
    positions: BTreeMap<usize, [f64; 3]>,
    velocity: BTreeMap<usize, [f64; 3]>,
    material: Vec<ElementState>,
    failure: Vec<ElementFailure>,
}

/// Complete accounting accumulated from actual independent native operators.
#[derive(Debug)]
pub(crate) struct Ledger {
    mass: BTreeMap<usize, f64>,
    constrained: BTreeSet<usize>,
    deformable: usize,
    previous_dt: f64,
    time: f64,
    force_time: f64,
    epochs: u64,
    kicks: u64,
    point_visits: u64,
    active_points: u64,
    deleted_points: u64,
    nodal_kicks: u64,
    contact_pairs: u64,
    previous_pairs: BTreeMap<usize, ((usize, usize), f64)>,
    previous_internal_offset: f64,
    previous_contact_offset: f64,
    previous_kinetic_offset: f64,
    previous_external: f64,
    previous_normal: f64,
    previous_friction: f64,
    initial_kinetic: f64,
    initial_internal: f64,
    physical_kinetic: f64,
    reported: [f64; 6],
    constraint_work: Sum,
    numerical: [Sum; 16],
    worst_energy: f64,
    worst_force: f64,
    worst_pair_reaction: f64,
    finished: bool,
}

impl Ledger {
    /// Initializes accounting from the original rest state.
    ///
    /// # Errors
    /// Rejects a noninitial state or inconsistent original material coverage.
    pub(crate) fn new(driver: &Transient) -> Result<Self, String> {
        let a = &driver.assembly;
        if driver.time != 0.
            || a.material.len() != a.model.bricks.len()
            || a.failure.len() != a.model.bricks.len()
        {
            return Err("original rest HA8 work initialization required".into());
        }
        let initial_kinetic = sum(a
            .model
            .mass
            .iter()
            .flat_map(|(n, m)| a.velocity[n].map(|v| 0.5 * m * v * v)));
        let initial_internal = sum(a
            .model
            .bricks
            .iter()
            .zip(&a.material)
            .filter(|(b, _)| !b.rigid)
            .flat_map(|(_, m)| {
                m.points
                    .map(|p| p.volume.specific_energy * p.volume.reference_volume)
            }));
        if initial_kinetic != 0. || initial_internal != 0. {
            return Err("original zero-energy HA8 rest state required".into());
        }
        Ok(Self {
            mass: a.model.mass.clone(),
            constrained: a
                .model
                .fixed
                .union(&a.model.slaves)
                .copied()
                .chain(std::iter::once(a.model.master))
                .collect(),
            deformable: a.model.bricks.iter().filter(|b| !b.rigid).count(),
            previous_dt: 0.,
            time: 0.,
            force_time: 0.,
            epochs: 0,
            kicks: 0,
            point_visits: 0,
            active_points: 0,
            deleted_points: 0,
            nodal_kicks: 0,
            contact_pairs: 0,
            previous_pairs: BTreeMap::new(),
            previous_internal_offset: 0.,
            previous_contact_offset: 0.,
            previous_kinetic_offset: 0.,
            previous_external: 0.,
            previous_normal: 0.,
            previous_friction: 0.,
            initial_kinetic,
            initial_internal,
            physical_kinetic: initial_kinetic,
            reported: [0.; 6],
            constraint_work: Sum::default(),
            numerical: [Sum::default(); 16],
            worst_energy: 0.,
            worst_force: 0.,
            worst_pair_reaction: 0.,
            finished: false,
        })
    }

    /// Captures only native state, without reading reference responses.
    ///
    /// # Errors
    /// Rejects an already finalized or out-of-sequence driver.
    pub(crate) fn capture(&self, driver: &Transient) -> Result<Capture, String> {
        if self.finished
            || driver.time != self.time
            || driver.completed_interval() != self.previous_dt
        {
            return Err("HA8 work capture out of sequence".into());
        }
        Ok(Capture {
            time: driver.time,
            positions: driver.assembly.model.positions.clone(),
            velocity: driver.assembly.velocity.clone(),
            material: driver.assembly.material.clone(),
            failure: driver.assembly.failure.clone(),
        })
    }

    /// Reconstructs every point, pair, kick, constraint, and source-clock defect.
    ///
    /// # Errors
    /// Rejects altered mass, missing coverage, force/work mismatches, or bad clocks.
    pub(crate) fn record(
        &mut self,
        before: Capture,
        driver: &Transient,
        out: &Observation,
        terminal: bool,
    ) -> Result<(), String> {
        let a = &driver.assembly;
        if self.finished
            || before.time != self.time
            || out.force_time != before.time
            || a.model.mass != self.mass
            || before.material.len() != a.material.len()
            || before.failure.len() != a.failure.len()
            || before.positions.len() != self.mass.len()
            || a.velocity.len() != self.mass.len()
            || out.nodal_forces.keys().any(|n| !self.mass.contains_key(n))
            || out
                .contact
                .forces
                .nodal
                .keys()
                .any(|n| !self.mass.contains_key(n))
        {
            return Err(
                "complete original HA8 work coverage and immutable nodal mass required".into(),
            );
        }
        let epoch_dt = driver.time - before.time;
        let dt = if terminal {
            0.
        } else {
            driver.completed_interval()
        };
        let epoch_bound = 2. * (driver.time.next_up() - driver.time);
        if (epoch_dt - dt).abs() > epoch_bound {
            return Err("HA8 integration interval disagrees with its actual drift epoch".into());
        }
        if !dt.is_finite() || (terminal && (dt != 0. || self.kicks == 0)) || (!terminal && dt <= 0.)
        {
            return Err("invalid HA8 work clocks".into());
        }
        let velocity_dt = if terminal {
            0.
        } else {
            0.5 * (self.previous_dt + dt)
        };
        let means: BTreeMap<_, _> = self
            .mass
            .keys()
            .map(|&n| {
                (
                    n,
                    std::array::from_fn::<_, 3, _>(|d| {
                        0.5 * (before.velocity[&n][d] + a.velocity[&n][d])
                    }),
                )
            })
            .collect();
        let mut material_forces: BTreeMap<_, [f64; 3]> =
            self.mass.keys().map(|&n| (n, [0.; 3])).collect();
        let mut point_force_work = Sum::default();
        let mut internal = Sum::default();
        for (e, brick) in a.model.bricks.iter().enumerate() {
            if brick.rigid {
                continue;
            }
            let old = &before.material[e];
            let new = &a.material[e];
            for point in &new.points {
                internal.add(point.volume.specific_energy * point.volume.reference_volume);
            }
            if self.previous_dt == 0. {
                continue;
            }
            if before.failure[e].activity() == 0. {
                for i in 0..8 {
                    check(
                        new.points[i].volume.specific_energy
                            * new.points[i].volume.reference_volume,
                        old.points[i].volume.specific_energy
                            * old.points[i].volume.reference_volume,
                        "deleted point energy",
                        &mut self.worst_energy,
                    )?;
                }
                self.deleted_points += 8;
                self.point_visits += 8;
                continue;
            }
            let coords = brick.nodes.map(|n| before.positions[&n]);
            let frame = Frame::new(&coords)?;
            let local = coords.map(|x| frame.local(x));
            let velocity = brick.nodes.map(|n| frame.local(before.velocity[&n]));
            let mean = brick.nodes.map(|n| frame.local(means[&n]));
            let poisson =
                ha8::effective_poisson(old.averages.stress, old.averages.plastic_strain, 70., 0.)?;
            let operators = ha8::points_with_poisson(&local, poisson)?;
            let mut incoming = before.failure[e].activity();
            for i in ha8::VISIT_ORDER {
                let p = old.points[i];
                let q = new.points[i];
                let op = &operators[i];
                let k = op.kinematics(&velocity, self.previous_dt, incoming)?;
                // Independent SRHO3 algebra, followed by the work-conjugate
                // six-component stress/strain contraction. No global balance enters.
                let reference = p.volume.reference_volume * k.volume_scale;
                let dv = op.volume - (2.7e-6 / p.volume.density) * reference;
                check(
                    q.volume.reference_volume,
                    reference,
                    "point reference volume",
                    &mut self.worst_energy,
                )?;
                check(
                    q.volume.density,
                    2.7e-6 * reference / op.volume,
                    "point density",
                    &mut self.worst_energy,
                )?;
                let strain = sum((0..6).map(|d| {
                    0.5 * (op.volume - 0.5 * dv)
                        * incoming
                        * (p.stress[d] + q.stress[d])
                        * k.strain_increment[d]
                }));
                let viscous = -0.5 * dv * (p.bulk_pressure + q.bulk_pressure) * incoming;
                let base = (p.volume.specific_energy / k.volume_scale) * reference;
                let old_energy = p.volume.specific_energy * p.volume.reference_volume;
                let stored = q.volume.specific_energy * q.volume.reference_volume;
                check(
                    stored,
                    sum([base, strain, viscous]),
                    "point strain/viscous energy",
                    &mut self.worst_energy,
                )?;
                let rate = op.rate(&mean);
                let stress_power =
                    -op.volume * velocity_dt * sum((0..6).map(|d| q.stress[d] * rate[d]));
                let bulk_power =
                    op.volume * velocity_dt * q.bulk_pressure * sum(rate[..3].iter().copied());
                point_force_work.add(stress_power);
                point_force_work.add(bulk_power);
                self.numerical[0].add(strain);
                self.numerical[0].add(stress_power);
                self.numerical[1].add(viscous);
                self.numerical[1].add(bulk_power);
                self.numerical[2].add(base - old_energy);
                self.numerical[3].add(sum([stored, -base, -strain, -viscous]));
                for (j, &n) in brick.nodes.iter().enumerate() {
                    // Contract every B entry independently rather than replaying
                    // the production primary/cross contraction and scatter order.
                    let local_force = std::array::from_fn(|d| {
                        -op.volume
                            * sum((0..6).map(|s| {
                                (q.stress[s] - if s < 3 { q.bulk_pressure } else { 0. })
                                    * op.strain[s][j][d]
                            }))
                    });
                    let global = frame.global(local_force);
                    let nodal_force = material_forces.get_mut(&n).expect("captured HA8 node");
                    for (force, increment) in nodal_force.iter_mut().zip(global) {
                        *force += increment;
                    }
                }
                incoming = incoming.min(a.failure[e].points()[i].activity());
                self.active_points += 1;
                self.point_visits += 1;
            }
        }
        let internal = internal.total();
        check(
            out.internal_energy,
            internal,
            "reported internal energy reduction",
            &mut self.worst_energy,
        )?;
        let internal_offset = out.internal_energy - internal;
        self.numerical[11].add(internal_offset - self.previous_internal_offset);
        self.previous_internal_offset = internal_offset;

        let contact = &out.contact.forces;
        if out.contact.selected.len() != contact.pairs.len() {
            return Err("all HA8 selected contact pairs required".into());
        }
        let mut current_pairs = BTreeMap::new();
        let mut previous = self.previous_pairs.clone();
        let mut contact_forces: BTreeMap<usize, [Sum; 3]> = BTreeMap::new();
        let (mut pair_work, mut normal, mut friction, mut elastic) = (
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
        );
        for (selected, pair) in out.contact.selected.iter().zip(&contact.pairs) {
            let normal_state = driver
                .contact
                .state
                .histories
                .get(&selected.secondary)
                .ok_or("missing actual HA8 contact history")?
                .history()
                .normal
                .current;
            check(
                pair.elastic_energy,
                0.25 * normal_state.stiffness * normal_state.penetration.powi(2),
                "contact spring potential from owner history",
                &mut self.worst_energy,
            )?;
            let segment = a
                .contact
                .segments
                .get(
                    selected
                        .segment
                        .checked_sub(1)
                        .ok_or("invalid HA8 contact segment")?,
                )
                .ok_or("missing HA8 contact segment")?;
            if current_pairs
                .insert(
                    selected.secondary,
                    (
                        (selected.segment, selected.subtriangle),
                        pair.elastic_energy,
                    ),
                )
                .is_some()
            {
                return Err("duplicate HA8 contact owner".into());
            }
            let old = match previous.remove(&selected.secondary) {
                Some((owner, energy)) if owner == (selected.segment, selected.subtriangle) => {
                    energy
                }
                Some((_, energy)) => {
                    self.numerical[6].add(-energy);
                    0.
                }
                None => 0.,
            };
            let mut power = Sum::default();
            for (n, force) in std::iter::once((selected.secondary, pair.secondary_force))
                .chain(segment.nodes.into_iter().zip(pair.main_force))
            {
                let mean = means.get(&n).ok_or("missing HA8 contact mean velocity")?;
                for d in 0..3 {
                    contact_forces.entry(n).or_default()[d].add(force[d]);
                    power.add(velocity_dt * force[d] * mean[d]);
                }
            }
            for d in 0..3 {
                let reaction =
                    sum(std::iter::once(pair.secondary_force[d])
                        .chain(pair.main_force.map(|f| f[d])));
                check(
                    reaction,
                    0.,
                    "contact pair action/reaction",
                    &mut self.worst_pair_reaction,
                )?;
            }
            let power = power.total();
            pair_work.add(power);
            normal.add(pair.normal_source_work);
            friction.add(pair.friction_source_work);
            elastic.add(pair.elastic_energy);
            self.numerical[5].add(sum([
                pair.elastic_energy,
                -old,
                power,
                pair.normal_source_work,
                pair.friction_source_work,
            ]));
            self.contact_pairs += 1;
        }
        for (_, energy) in previous.values() {
            self.numerical[6].add(-energy);
        }
        self.previous_pairs = current_pairs;
        let elastic = elastic.total();
        check(
            contact.elastic_energy,
            elastic,
            "contact elastic reduction",
            &mut self.worst_energy,
        )?;
        check(
            contact.normal_source_work,
            normal.total(),
            "normal source work reduction",
            &mut self.worst_energy,
        )?;
        check(
            contact.friction_source_work,
            friction.total(),
            "friction source work reduction",
            &mut self.worst_energy,
        )?;
        let contact_offset = contact.elastic_energy - elastic;
        self.numerical[12].add(contact_offset - self.previous_contact_offset);
        self.previous_contact_offset = contact_offset;
        check(
            out.damping_work - self.previous_normal,
            normal.total(),
            "reported normal work clock",
            &mut self.worst_energy,
        )?;
        check(
            out.friction_work - self.previous_friction,
            friction.total(),
            "reported friction work clock",
            &mut self.worst_energy,
        )?;
        self.numerical[15].add(sum([
            out.damping_work,
            -self.previous_normal,
            out.friction_work,
            -self.previous_friction,
            -normal.total(),
            -friction.total(),
        ]));

        let (
            mut kb,
            mut ka,
            mut source_k,
            mut force_work,
            mut material_work,
            mut contact_work,
            mut constraint_work,
            mut free_roundoff,
            mut kinetic_product,
        ) = (
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
            Sum::default(),
        );
        for (&n, &mass) in &self.mass {
            let old = before.velocity[&n];
            let new = a.velocity[&n];
            let mean = means[&n];
            let force = out.nodal_forces.get(&n).copied().unwrap_or([0.; 3]);
            let contact_nodal = contact.nodal.get(&n).copied().unwrap_or([0.; 3]);
            let pair_nodal = contact_forces
                .get(&n)
                .copied()
                .unwrap_or_default()
                .map(Sum::total);
            let mat = material_forces[&n];
            let mut impulse = [0.; 3];
            for d in 0..3 {
                check(
                    a.model.positions[&n][d],
                    before.positions[&n][d] + dt * new[d],
                    "nodal position drift",
                    &mut self.worst_force,
                )?;
                check(
                    contact_nodal[d],
                    pair_nodal[d],
                    "pair/nodal force scatter",
                    &mut self.worst_force,
                )?;
                check(
                    force[d],
                    mat[d] + contact_nodal[d],
                    "material/contact force scatter",
                    &mut self.worst_force,
                )?;
                let b = 0.5 * mass * old[d] * old[d];
                let k = 0.5 * mass * new[d] * new[d];
                kb.add(b);
                ka.add(k);
                kinetic_product.add(sum([k, -b, -mass * (new[d] - old[d]) * mean[d]]));
                force_work.add(velocity_dt * force[d] * mean[d]);
                material_work.add(velocity_dt * mat[d] * mean[d]);
                contact_work.add(velocity_dt * contact_nodal[d] * mean[d]);
                impulse[d] = mass * (new[d] - old[d]) - velocity_dt * force[d];
                if self.constrained.contains(&n) {
                    constraint_work.add(impulse[d] * mean[d]);
                } else {
                    check(
                        new[d],
                        old[d] + velocity_dt * (force[d] * (1. / mass)),
                        "unconstrained nodal velocity update",
                        &mut self.worst_force,
                    )?;
                    free_roundoff.add(impulse[d] * mean[d]);
                }
                let v = if a.model.free.contains(&n) {
                    old[d] + 0.5 * self.previous_dt * (force[d] * (1. / mass))
                } else {
                    old[d]
                };
                source_k.add(0.5 * mass * v * v);
            }
            if !terminal && self.constrained.contains(&n) {
                let reported = out
                    .motion
                    .constraint_impulses
                    .get(&n)
                    .ok_or("missing actual HA8 constraint impulse")?;
                for d in 0..3 {
                    check(
                        reported[d],
                        impulse[d],
                        "nodal constraint impulse",
                        &mut self.worst_force,
                    )?;
                }
            }
        }
        let (kb, ka, wf, wm, wcontact, wc) = (
            kb.total(),
            ka.total(),
            force_work.total(),
            material_work.total(),
            contact_work.total(),
            constraint_work.total(),
        );
        check(
            out.kinetic,
            source_k.total(),
            "force-time kinetic observation",
            &mut self.worst_energy,
        )?;
        if !terminal {
            check(
                out.motion.kinetic_before,
                kb,
                "kick kinetic before",
                &mut self.worst_energy,
            )?;
            check(
                out.motion.kinetic_after,
                ka,
                "kick kinetic after",
                &mut self.worst_energy,
            )?;
            check(
                out.motion.force_work,
                wf,
                "nodal force work",
                &mut self.worst_energy,
            )?;
            check(
                out.motion.constraint_work,
                wc,
                "nodal constraint work",
                &mut self.worst_energy,
            )?;
            if !out
                .motion
                .constraint_impulses
                .keys()
                .copied()
                .eq(self.constrained.iter().copied())
            {
                return Err("complete HA8 constraint impulse coverage required".into());
            }
            self.kicks += 1;
            self.nodal_kicks += self.mass.len() as u64;
        } else if out.motion.kinetic_before != 0.
            || out.motion.kinetic_after != 0.
            || out.motion.force_work != 0.
            || out.motion.constraint_work != 0.
            || !out.motion.constraint_impulses.is_empty()
        {
            return Err("HA8 final force observation cannot perform an extra kick".into());
        }
        check(
            ka - kb,
            sum([wf, wc, free_roundoff.total(), kinetic_product.total()]),
            "nodal kinetic/work identity",
            &mut self.worst_energy,
        )?;
        check(
            wm,
            point_force_work.total(),
            "point/nodal material force work",
            &mut self.worst_energy,
        )?;
        check(
            wcontact,
            pair_work.total(),
            "pair/nodal contact force work",
            &mut self.worst_energy,
        )?;
        self.numerical[4].add(wm - point_force_work.total());
        self.numerical[7].add(wcontact - pair_work.total());
        self.numerical[8].add(sum([wf, -wm, -wcontact]));
        self.numerical[9].add(free_roundoff.total());
        self.numerical[10].add(kinetic_product.total());
        let kinetic_offset = out.kinetic - ka;
        self.numerical[13].add(kinetic_offset - self.previous_kinetic_offset);
        self.numerical[14].add(sum([wc, -out.external_work, self.previous_external]));
        self.constraint_work.add(wc);
        self.previous_kinetic_offset = kinetic_offset;
        self.previous_external = out.external_work;
        self.previous_normal = out.damping_work;
        self.previous_friction = out.friction_work;
        self.physical_kinetic = ka;
        self.reported = [
            out.kinetic,
            out.internal_energy,
            contact.elastic_energy,
            out.damping_work,
            out.friction_work,
            out.external_work,
        ];
        self.epochs += 1;
        self.force_time = before.time;
        self.time = driver.time;
        self.finished = terminal;
        if !terminal {
            self.previous_dt = dt;
        }
        Ok(())
    }

    /// Returns complete, independently accounted source and physical work terms.
    ///
    /// # Errors
    /// Rejects incomplete END, missing operator visits, or failed absolute closure.
    pub(crate) fn summary(&self, end: f64) -> Result<serde_json::Value, String> {
        if !self.finished
            || self.time != end
            || self.force_time != end
            || self.epochs != self.kicks + 1
            || self.point_visits != self.kicks * self.deformable as u64 * 8
            || self.active_points + self.deleted_points != self.point_visits
            || self.nodal_kicks != self.kicks * self.mass.len() as u64
        {
            return Err("complete HA8 END and all point/nodal work coverage required".into());
        }
        let [kinetic, internal, elastic, normal, friction, external] = self.reported;
        let raw = sum([
            kinetic,
            -self.initial_kinetic,
            internal,
            -self.initial_internal,
            elastic,
            normal,
            friction,
            -external,
        ]);
        let physical = sum([
            self.physical_kinetic,
            -self.initial_kinetic,
            internal,
            -self.initial_internal,
            elastic,
            normal,
            friction,
            -self.constraint_work.total(),
        ]);
        let components: BTreeMap<_, _> = COMPONENTS
            .into_iter()
            .zip(self.numerical.map(Sum::total))
            .collect();
        let accounted = sum(components.values().copied());
        let residual = (raw - accounted).abs();
        if !raw.is_finite()
            || components.values().any(|v| !v.is_finite())
            || !residual.is_finite()
            || residual > ABSOLUTE
        {
            return Err(format!(
                "HA8 full independently accounted work residual {residual}"
            ));
        }
        Ok(
            serde_json::json!({"end":end,"force_epochs":self.epochs,"kicks":self.kicks,"nodes":self.mass.len(),"deformable_bricks":self.deformable,"point_visits":self.point_visits,"active_points":self.active_points,"deleted_points":self.deleted_points,"nodal_kicks":self.nodal_kicks,"contact_pairs":self.contact_pairs,
            "raw_reported_physical_balance":raw,"raw_impulse_work_physical_balance":physical,"independently_accounted_numerical_work":accounted,"absolute_accounted_residual":residual,"absolute_tolerance":ABSOLUTE,"local_absolute_tolerance":LOCAL,"maximum_energy_identity_error":self.worst_energy,"maximum_force_identity_error":self.worst_force,"maximum_pair_reaction_error":self.worst_pair_reaction,
            "physical_terms":{"reported_kinetic":kinetic,"nodal_kinetic":self.physical_kinetic,"reported_internal":internal,"contact_elastic":elastic,"signed_normal_source_work":normal,"signed_friction_source_work":friction,"reported_external_work":external,"constraint_impulse_work":self.constraint_work.total()},
            "numerical_components":components,"full_coupled_work_audit_complete":true,"full_case_qualified":false,"physical_work_certified":false}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_original_point_strain_and_nodal_work_close_with_source_clocks() {
        let mut driver = Transient::original().unwrap();
        let mut ledger = Ledger::new(&driver).unwrap();
        for _ in 0..100 {
            let capture = ledger.capture(&driver).unwrap();
            let observation = driver.step(1e-4).unwrap();
            ledger
                .record(capture, &driver, &observation, false)
                .unwrap();
        }
        assert!(ledger.summary(driver.time).is_err());
        let capture = ledger.capture(&driver).unwrap();
        let observation = driver.finish().unwrap();
        ledger.record(capture, &driver, &observation, true).unwrap();
        let result = ledger.summary(driver.time).unwrap();
        assert_eq!(result["force_epochs"], 101);
        assert_eq!(result["kicks"], 100);
        assert_eq!(
            result["point_visits"].as_u64().unwrap(),
            100 * ledger.deformable as u64 * 8
        );
        assert!(result["absolute_accounted_residual"].as_f64().unwrap() < ABSOLUTE);
        assert_eq!(
            result["numerical_components"].as_object().unwrap().len(),
            16
        );
        assert_eq!(result["full_case_qualified"], false);
        assert_eq!(result["physical_work_certified"], false);
        assert!(ledger.capture(&driver).is_err());
    }

    #[test]
    fn modified_force_constraint_and_material_energy_cannot_pass() {
        for corrupt in 0..3 {
            let mut driver = Transient::original().unwrap();
            let mut ledger = Ledger::new(&driver).unwrap();
            let capture = ledger.capture(&driver).unwrap();
            let mut observation = driver.step(1e-4).unwrap();
            match corrupt {
                0 => *observation.nodal_forces.entry(13).or_default() = [1., 0., 0.],
                1 => observation.motion.constraint_work += 1e-4,
                _ => observation.internal_energy += 1e-4,
            }
            assert!(
                ledger
                    .record(capture, &driver, &observation, false)
                    .is_err(),
                "corruption{corrupt}"
            );
        }
    }

    #[test]
    fn an_extra_free_kick_cannot_be_reclassified_as_numerical_roundoff() {
        let mut driver = Transient::original().unwrap();
        let mut ledger = Ledger::new(&driver).unwrap();
        let capture = ledger.capture(&driver).unwrap();
        let mut observation = driver.step(1e-4).unwrap();
        let node = *driver.assembly.model.free.iter().next().unwrap();
        driver.assembly.velocity.get_mut(&node).unwrap()[0] += 1.;
        driver.assembly.model.positions.get_mut(&node).unwrap()[0] += 1e-4;
        observation.motion.kinetic_after = sum(driver
            .assembly
            .model
            .mass
            .iter()
            .flat_map(|(n, m)| driver.assembly.velocity[n].map(|v| 0.5 * m * v * v)));
        let error = ledger
            .record(capture, &driver, &observation, false)
            .unwrap_err();
        assert!(
            error.contains("unconstrained nodal velocity update"),
            "{error}"
        );
    }
}
