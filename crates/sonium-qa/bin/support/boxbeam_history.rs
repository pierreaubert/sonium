//! All original BOXBEAM physical history channels and separate reporting ledgers.

// Rust guideline compliant 2026-10-09
use super::native::{State, Step, shells::material};
#[path = "boxbeam_plastic.rs"]
mod plastic;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) struct Ledger {
    pub(crate) plastic: BTreeMap<i64, f64>,
    pub(crate) external_work: f64,
    pub(crate) work_carry: BTreeMap<i64, f64>,
    pub(crate) impulses: BTreeMap<i64, [f64; 3]>,
    pub(crate) previous_kick: f64,
    pub(crate) initial_mass: f64,
    pub(crate) cycle: usize,
}
#[derive(Debug)]
pub(crate) struct Report {
    pub(crate) channels: BTreeMap<String, f64>,
    pub(crate) ledger: Ledger,
}

impl Ledger {
    /// Initializes original zero reporting histories from the physical model.
    pub(crate) fn new(state: &State) -> Self {
        Self {
            plastic: state
                .shells
                .model
                .quads
                .keys()
                .map(|&id| (id, 0.))
                .collect(),
            external_work: 0.,
            work_carry: state
                .shells
                .model
                .driven
                .iter()
                .map(|&id| (id, 0.))
                .collect(),
            impulses: state
                .contact
                .surfaces
                .keys()
                .map(|&id| (id, [0.; 3]))
                .collect(),
            previous_kick: 0.,
            initial_mass: state.shells.model.nodes.values().map(|n| n.mass).sum(),
            cycle: 0,
        }
    }
}

/// Observes a force epoch and returns candidate source reporting ledgers.
///
/// ECRIT centers global velocities using half the completed interval. SMS
/// projects added momentum out of constrained components. CBILAN part histories
/// instead use physical element mass and the incoming staggered velocity.
/// SMS_FIXVEL's work recurrence and TYPE7's prior-kick impulses are retained.
/// These observables do not constitute an independent physical-work certificate.
///
/// # Errors
/// Rejects inconsistent ledger coverage, invalid material/frame updates, or
/// nonfinite histories. Committed physics and reporting state remain unchanged.
pub(crate) fn observe(state: &State, step: &Step, old: &Ledger) -> Result<Report, String> {
    let model = &state.shells.model;
    if old.cycle != state.cycle
        || old.plastic.keys().ne(model.quads.keys())
        || old.work_carry.keys().ne(model.driven.iter())
        || old.impulses.keys().ne(state.contact.surfaces.keys())
        || !old.previous_kick.is_finite()
        || old.previous_kick < 0.
        || !old.initial_mass.is_finite()
        || old.initial_mass <= 0.
        || !old.external_work.is_finite()
        || old
            .work_carry
            .values()
            .chain(old.plastic.values())
            .any(|v| !v.is_finite())
    {
        return Err("invalid BOXBEAM reporting ledger".into());
    }
    let mut ledger = old.clone();
    let kick = 0.5 * (state.previous_dt + step.dt);
    for &id in &model.driven {
        let v = state.velocity[&id][2];
        let a = step.acceleration[&id][2];
        let power = 0.25 * (a * kick + 2. * v) * (model.nodes[&id].mass * a - step.force[&id][2]);
        ledger.external_work += old.work_carry[&id];
        ledger.external_work += state.previous_dt * power;
        ledger.work_carry.insert(id, step.dt * power);
    }
    for p in &step.contact.pairs {
        let sum = ledger
            .impulses
            .get_mut(&p.interface)
            .ok_or("unknown BOXBEAM interface impulse")?;
        for (value, force) in sum.iter_mut().zip(p.response.secondary_force) {
            *value -= old.previous_kick * force;
        }
    }
    let centered: BTreeMap<_, [f64; 3]> = state
        .velocity
        .iter()
        .map(|(&id, v)| {
            let acceleration = &step.acceleration[&id];
            (
                id,
                std::array::from_fn(|i| v[i] + 0.5 * state.previous_dt * acceleration[i]),
            )
        })
        .collect();
    let full_momentum = step.mass.apply(&centered)?;
    let mut momentum = [0.; 3];
    let mut mass = 0.;
    let mut kinetic = 0.;
    let mut rotation = 0.;
    for (&id, node) in &model.nodes {
        mass += node.mass;
        let centered = &centered[&id];
        let full_momentum = &full_momentum[&id];
        let velocity = &state.velocity[&id];
        let acceleration = &step.acceleration[&id];
        let inertia = step.inertia[&id];
        for axis in 0..3 {
            let constrained =
                model.fixed.contains(&(id, axis)) || (axis == 2 && model.driven.contains(&id));
            let p = if constrained {
                node.mass * centered[axis]
            } else {
                full_momentum[axis]
            };
            momentum[axis] += p;
            kinetic += 0.5 * centered[axis] * p;
            let angular = velocity[axis + 3] + 0.5 * state.previous_dt * acceleration[axis + 3];
            rotation += 0.5 * inertia * angular * angular;
        }
    }
    let mut internal = 0.;
    let mut hourglass = 0.;
    let mut part = [0.; 7];
    for (&id, q) in &model.quads {
        let new = &step.shells.elements[&id];
        let previous = &state.shells.elements[&id];
        let frame = super::native::shells::Frame::new(q.nodes.map(|n| state.position[&n]))?;
        let work = plastic::advance(
            old.plastic[&id],
            &previous.material.points,
            &new.material.points,
            frame.area,
            q.geometry.thickness,
        )?;
        ledger.plastic.insert(id, work);
        let energy = new.material.energy[0] + new.material.energy[1];
        internal += energy;
        hourglass += new.hourglass_work;
        // Original /TH/PART selects physical part1 (display name SHELL2).
        if q.part == 1 {
            let corner_mass = q.geometry.lumped_masses(model.material.density)[0];
            part[0] += energy;
            part[5] += 4. * corner_mass;
            part[6] += new.hourglass_work;
            for node in q.nodes {
                let velocity = &state.velocity[&node];
                for axis in 0..3 {
                    let v = velocity[axis];
                    part[1] += 0.5 * corner_mass * v * v;
                    part[2 + axis] += corner_mass * v;
                }
            }
        }
    }
    let contact = step.contact.elastic_energy;
    let external = ledger.external_work;
    let mut channels = BTreeMap::new();
    for (name, value) in [
        ("INTERNAL ENERGY", internal),
        ("KINETIC ENERGY", kinetic),
        ("ROTATION ENERGY", rotation),
        ("EXTERNAL WORK", external),
        ("MASS", mass),
        ("X-MOMENTUM", momentum[0]),
        ("Y-MOMENTUM", momentum[1]),
        ("Z-MOMENTUM", momentum[2]),
        ("HOURGLASS ENERGY", hourglass),
        ("CONTACT ENERGY", contact),
        ("ELASTIC CONTACT ENERGY", contact),
        ("PLASTIC WORK", ledger.plastic.values().sum()),
        ("ADDED MASS", mass - old.initial_mass),
        (
            "PERCENTAGE ADDED MASS",
            100. * (mass - old.initial_mass) / old.initial_mass,
        ),
        (
            "NO NAME",
            internal + kinetic + rotation + contact + hourglass - external,
        ),
    ] {
        channels.insert(name.to_string(), value);
    }
    for name in [
        "SPRING ENERGY",
        "FRICTIONAL CONTACT ENERGY",
        "DAMPING CONTACT ENERGY",
        "INLET MASS",
        "OUTLET MASS",
        "INLET ENERGY",
        "OUTLET ENERGY",
    ] {
        channels.insert(name.to_string(), 0.);
    }
    for (name, value) in ["IE", "KE", "XMOM", "YMOM", "ZMOM", "MASS", "HE"]
        .into_iter()
        .zip(part)
    {
        channels.insert(format!("SHELL2 {name}"), value);
    }
    for name in ["ERODED", "HEAT"] {
        channels.insert(format!("SHELL2 {name}"), 0.);
    }
    let impulse = ledger
        .impulses
        .get(&3)
        .ok_or("missing original impactor interface")?;
    for (index, value) in impulse.iter().copied().chain([0.; 3]).enumerate() {
        channels.insert(format!("Wall 3 impacteur ~{}", index + 1), value);
    }
    ledger.previous_kick = kick;
    ledger.cycle += 1;
    if channels.len() != 37
        || channels.values().any(|v| !v.is_finite())
        || ledger.work_carry.values().any(|v| !v.is_finite())
    {
        return Err("invalid BOXBEAM complete history observation".into());
    }
    Ok(Report { channels, ledger })
}
