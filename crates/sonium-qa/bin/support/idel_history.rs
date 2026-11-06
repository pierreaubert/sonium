//! Every original IDEL physical history from independently evolving native state.
//!
//! Interface impulses use the prior nodal kick (source DT12); friction work
//! uses the completed drift (source DT1). Part/subset kinetics use incoming
//! staggered velocities; global kinetic/momentum reporting uses centered ones.

// Rust guideline compliant 2026-10-09
use super::native::{State, Step};
use std::collections::BTreeMap;
#[derive(Debug, Clone)]
pub(crate) struct Ledger {
    pub(crate) cycle: usize,
    pub(crate) previous_kick: f64,
    pub(crate) impulses: [[f64; 6]; 2],
    pub(crate) friction_work: f64,
}
#[derive(Debug)]
pub(crate) struct Report {
    pub(crate) channels: BTreeMap<String, f64>,
    pub(crate) ledger: Ledger,
}
impl Ledger {
    pub(crate) fn new() -> Self {
        Self {
            cycle: 0,
            previous_kick: 0.,
            impulses: [[0.; 6]; 2],
            friction_work: 0.,
        }
    }
}
/// Observes all70 physical histories and returns candidate reporting state.
///
/// These source reporting conventions do not independently certify physical
/// energy conservation. No source history or trajectory drives the dynamics.
///
/// # Errors
/// Rejects inconsistent ledger epochs, nonfinite values or invalid coverage.
pub(crate) fn observe(state: &State, step: &Step, old: &Ledger) -> Result<Report, String> {
    if old.cycle != state.cycle
        || !old.previous_kick.is_finite()
        || old.previous_kick < 0.
        || !old.friction_work.is_finite()
        || old.friction_work < 0.
        || old.impulses.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("invalid IDEL reporting ledger".into());
    }
    let mut ledger = old.clone();
    for (impulse, force) in ledger.impulses.iter_mut().zip(step.contact.interface_force) {
        for i in 0..6 {
            impulse[i] += old.previous_kick * force[i];
        }
    }
    ledger.friction_work += step.contact.friction_work;
    ledger.previous_kick = 0.5 * (state.previous_dt + step.dt);
    ledger.cycle += 1;
    let model = &state.shells.model;
    let mut mass = state.plate.mass;
    let mut translation = 0.;
    let mut rotation = 0.;
    let mut momentum = [0.; 3];
    let mut part = [0.; 7]; // IE,KE,XMOM,YMOM,ZMOM,MASS,HE.
    part[0] = step.shells.internal_energy;
    part[6] = step.shells.hourglass_energy;
    for (&id, n) in &model.nodes {
        if state.plate.members.contains(&id) || id == state.plate.master {
            continue;
        }
        let v: [f64; 6] = std::array::from_fn(|i| {
            state.velocity[&id][i] + 0.5 * state.previous_dt * step.acceleration[&id][i]
        });
        mass += n.mass;
        part[5] += n.reporting_mass;
        for i in 0..3 {
            translation += 0.5 * n.mass * v[i] * v[i];
            rotation += 0.5 * n.inertia * v[i + 3] * v[i + 3];
            momentum[i] += n.mass * v[i];
            // C3BILAN uses uniform element thirds, unlike C3INMAS's
            // angle-weighted physical triangle mass used for global motion.
            part[1] += 0.5 * n.reporting_mass * state.velocity[&id][i] * state.velocity[&id][i];
            part[i + 2] += n.reporting_mass * state.velocity[&id][i];
        }
    }
    let id = state.plate.master;
    let v: [f64; 6] = std::array::from_fn(|i| {
        state.velocity[&id][i] + 0.5 * state.previous_dt * step.acceleration[&id][i]
    });
    for i in 0..3 {
        translation += 0.5 * state.plate.mass * v[i] * v[i];
        momentum[i] += state.plate.mass * v[i];
    }
    for (axis, moment) in step.plate.rotor.axes.iter().zip(step.plate.rotor.moments) {
        let w = axis[0] * v[3] + axis[1] * v[4] + axis[2] * v[5];
        rotation += 0.5 * moment * w * w;
    }
    let contact = step.contact.elastic_energy + ledger.friction_work;
    let mut channels = BTreeMap::new();
    for (name, value) in [
        ("MASS", mass),
        ("INTERNAL ENERGY", part[0]),
        ("HOURGLASS ENERGY", part[6]),
        ("KINETIC ENERGY", translation),
        ("ROTATION ENERGY", rotation),
        ("PLASTIC WORK", step.shells.plastic_work),
        ("X-MOMENTUM", momentum[0]),
        ("Y-MOMENTUM", momentum[1]),
        ("Z-MOMENTUM", momentum[2]),
        ("CONTACT ENERGY", contact),
        ("ELASTIC CONTACT ENERGY", step.contact.elastic_energy),
        ("FRICTIONAL CONTACT ENERGY", ledger.friction_work),
        (
            "NO NAME",
            translation + rotation + part[0] + part[6] + contact,
        ),
    ] {
        channels.insert(name.to_string(), value);
    }
    for name in [
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "EXTERNAL WORK",
        "DAMPING CONTACT ENERGY",
        "INLET ENERGY",
        "OUTLET ENERGY",
        "INLET MASS",
        "OUTLET MASS",
        "SPRING ENERGY",
    ] {
        channels.insert(name.to_string(), 0.);
    }
    for i in 0..2 {
        for j in 0..6 {
            channels.insert(
                format!("Interfaces {} Contact {} ~{}", i + 1, i + 1, j + 1),
                ledger.impulses[i][j],
            );
        }
    }
    for kind in ["Part_", "Subset "] {
        for id in 1..=2 {
            for (name, value) in ["IE", "KE", "XMOM", "YMOM", "ZMOM", "MASS", "HE"]
                .into_iter()
                .zip(if id == 1 { [0.; 7] } else { part })
            {
                channels.insert(format!("{kind}{id} {name}"), value);
            }
            for name in ["ERODED", "HEAT"] {
                channels.insert(format!("{kind}{id} {name}"), 0.);
            }
        }
    }
    if channels.len() != 70 || channels.values().any(|v| !v.is_finite()) {
        return Err("incomplete/nonfinite IDEL histories".into());
    }
    Ok(Report { channels, ledger })
}
