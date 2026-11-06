//! All175 original physical histories from the coupled native transient.
//!
//! Reporting follows ECRIT, CBILAN, THRES, THNOD and RGBODFP conventions.
//! These source-format observables are separate from independent work audits.

// Rust guideline compliant 2026-10-09
use super::{State, Step};
use std::collections::BTreeMap;
#[derive(Debug, Clone)]
pub(crate) struct Ledger {
    pub(crate) cycle: usize,
    pub(crate) external_work: f64,
    carry: f64,
    body_impulse: [[f64; 6]; 2],
    damping_contact: f64,
    friction_contact: f64,
    initial_mass: f64,
}
#[derive(Debug)]
pub(crate) struct Report {
    pub(crate) channels: BTreeMap<String, f64>,
    pub(crate) ledger: Ledger,
}
impl Ledger {
    pub(crate) fn original(state: &State) -> Self {
        Self {
            cycle: 0,
            external_work: 0.,
            carry: 0.,
            body_impulse: [[0.; 6]; 2],
            damping_contact: 0.,
            friction_contact: 0.,
            initial_mass: state.model.nodes.values().map(|n| n.mass).sum(),
        }
    }
}
/// Advances all cumulative reporting ledgers at a complete force epoch.
///
/// # Errors
/// Rejects skipped epochs, incomplete physical scope or nonfinite cumulative work.
pub(crate) fn advance_ledger(state: &State, step: &Step, old: &Ledger) -> Result<Ledger, String> {
    if old.cycle != state.cycle
        || step.position.len() != 786
        || step.shell.states.len() != 322
        || step.spring.states.len() != 7
        || !step.added_inertia.is_finite()
        || step.added_inertia < 0.
    {
        return Err("incomplete original history epoch".into());
    }
    let mut ledger = old.clone();
    let kick = 0.5 * (state.previous_dt + step.dt);
    let mut power = 0.;
    for &i in &state.driven {
        power += 0.25
            * (step.acceleration[i][0] * kick + 2. * state.velocity[i][0])
            * step.reaction[i][0];
    }
    ledger.external_work += ledger.carry + state.previous_dt * power;
    ledger.carry = step.dt * power;
    ledger.damping_contact += state.previous_dt * step.contact_dissipation;
    ledger.friction_contact += step.contact_friction_work;
    for (i, id) in [789, 790].into_iter().enumerate() {
        let n = state
            .node_ids
            .binary_search(&id)
            .map_err(|_| "missing original master history")?;
        for d in 0..6 {
            ledger.body_impulse[i][d] += state.previous_dt * step.force[n][d];
        }
    }
    ledger.cycle += 1;
    if [
        ledger.external_work,
        ledger.carry,
        ledger.damping_contact,
        ledger.friction_contact,
    ]
    .iter()
    .chain(ledger.body_impulse.iter().flatten())
    .any(|v| !v.is_finite())
    {
        return Err("nonfinite cumulative original history ledger".into());
    }
    Ok(ledger)
}

/// Observes every original channel at a complete native force epoch.
///
/// # Errors
/// Rejects inconsistent ledgers, incomplete physical coverage or nonfinite output.
pub(crate) fn observe(state: &State, step: &Step, old: &Ledger) -> Result<Report, String> {
    let ledger = advance_ledger(state, step, old)?;
    let mut kinetic = 0.;
    let mut rotation = 0.;
    let mut momentum = [0.; 3];
    for i in 0..786 {
        for d in 0..3 {
            let v = state.velocity[i][d] + 0.5 * state.previous_dt * step.acceleration[i][d];
            let w =
                state.velocity[i][d + 3] + 0.5 * state.previous_dt * step.acceleration[i][d + 3];
            momentum[d] += step.mass[i] * v;
            kinetic += 0.5 * step.mass[i] * v * v;
            rotation += 0.5 * step.inertia[i] * w * w;
        }
    }
    let internal = step.shell_energy.iter().sum::<f64>() + step.spring_energy;
    let mass = step.mass.iter().sum::<f64>();
    let mut channels = BTreeMap::new();
    for (name, value) in [
        ("INTERNAL ENERGY", internal),
        ("KINETIC ENERGY", kinetic),
        ("ROTATION ENERGY", rotation),
        ("SPRING ENERGY", step.spring_energy),
        ("HOURGLASS ENERGY", 0.),
        ("PLASTIC WORK", step.plastic_work),
        (
            "CONTACT ENERGY",
            step.contact_energy + ledger.damping_contact + ledger.friction_contact,
        ),
        ("ELASTIC CONTACT ENERGY", step.contact_energy),
        ("DAMPING CONTACT ENERGY", ledger.damping_contact),
        ("FRICTIONAL CONTACT ENERGY", ledger.friction_contact),
        ("EXTERNAL WORK", ledger.external_work),
        ("MASS", mass),
        ("ADDED MASS", mass - old.initial_mass),
        (
            "PERCENTAGE ADDED MASS",
            100. * (mass - old.initial_mass) / old.initial_mass,
        ),
        ("X-MOMENTUM", momentum[0]),
        ("Y-MOMENTUM", momentum[1]),
        ("Z-MOMENTUM", momentum[2]),
        (
            "NO NAME",
            internal + kinetic + rotation + step.contact_energy - ledger.external_work,
        ),
        ("INLET ENERGY", 0.),
        ("OUTLET ENERGY", 0.),
        ("INLET MASS", 0.),
        ("OUTLET MASS", 0.),
    ] {
        channels.insert(name.to_owned(), value);
    }
    for (i, s) in step.spring.states.iter().enumerate() {
        let s = &s.constitutive;
        // TH/SPRING DEF: OFF,FOR(3),MOM(3),DEPL(3),ROT(3),EINT,LENGTH.
        let values = std::iter::once(s.active)
            .chain(s.force)
            .chain(s.displacement)
            .chain([s.energy, s.reference[0] + s.displacement[0]]);
        for (variable, value) in values.enumerate() {
            channels.insert(
                format!(
                    "CONNECTION_SPOTWELD {} E_SPOTWELD_{} ~{}",
                    state.model.springs[i].id,
                    i + 1,
                    variable + 1
                ),
                value,
            );
        }
    }
    for (i, id) in [789, 790].into_iter().enumerate() {
        let n = state
            .node_ids
            .binary_search(&id)
            .map_err(|_| "missing original master history")?;
        for (d, value) in state.displacement[n][..3]
            .iter()
            .chain(state.velocity[n][..3].iter())
            .enumerate()
        {
            channels.insert(
                format!("Master_Node {id} Original single {} ~{}", i + 1, d + 1),
                *value,
            );
        }
        for (d, value) in ledger.body_impulse[i]
            .into_iter()
            .chain([0.; 3])
            .enumerate()
        {
            channels.insert(format!("top_1 {} top_{} ~{}", i + 5, i + 1, d + 1), value);
        }
    }
    let mut parts = [[0.; 7]; 2];
    for ((q, s), id) in state
        .model
        .shells
        .iter()
        .zip(&step.shell.states)
        .zip(&step.shell.element_ids)
    {
        if q.id != *id {
            return Err("changed physical shell reporting order".into());
        }
        if ![9, 10].contains(&q.part) {
            continue;
        }
        let p = &mut parts[(q.part - 9) as usize];
        p[0] += s.energy().iter().sum::<f64>();
        p[6] += s.stabilization.damping_work;
        let m = state.model.density * state.model.thickness * q.area;
        p[5] += m;
        for id in q.nodes {
            let n = state
                .node_ids
                .binary_search(&id)
                .map_err(|_| "missing part physical node")?;
            for d in 0..3 {
                let v = state.velocity[n][d];
                p[1] += 0.125 * m * v * v;
                p[d + 2] += 0.25 * m * v;
            }
        }
    }
    for (i, p) in parts.into_iter().enumerate() {
        for (name, value) in ["IE", "KE", "XMOM", "YMOM", "ZMOM", "MASS", "HE"]
            .into_iter()
            .zip(p)
        {
            channels.insert(format!("SHELL_5mm_{} {name}", i + 1), value);
        }
        for name in ["ERODED", "HEAT"] {
            channels.insert(format!("SHELL_5mm_{} {name}", i + 1), 0.);
        }
    }
    if channels.len() != 175
        || channels.values().any(|v| !v.is_finite())
        || !ledger.carry.is_finite()
    {
        return Err(format!(
            "invalid complete native history coverage: {} channels",
            channels.len()
        ));
    }
    Ok(Report { channels, ledger })
}
