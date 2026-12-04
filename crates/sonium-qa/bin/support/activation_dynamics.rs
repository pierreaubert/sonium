//! Full original ACTIV mesh with fixed-step Lagrangian time integration.
//!
//! This execution path is diagnostic until all physical histories and independent
//! temporal-convergence/work gates pass. Component probes alone do not admit it.

// Rust guideline compliant 2026-02-21
use super::{contact, contact_search, element, eos, events, material, model, viscosity};
use std::collections::BTreeMap;
#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub kinetic: f64,
    pub internal: f64,
    pub hourglass: f64,
    pub energy_difference: f64,
    pub disabled_elements: usize,
    pub minimum_local_dt: f64,
    pub maximum_displacement: f64,
    pub contact_impulse: BTreeMap<usize, [f64; 2]>,
    pub node_displacement: BTreeMap<usize, [f64; 2]>,
    pub node_velocity: BTreeMap<usize, [f64; 2]>,
    pub elements: BTreeMap<usize, element::State>,
    pub parts: BTreeMap<usize, PartSummary>,
    pub momentum: [f64; 2],
    pub plastic_work: f64,
    /// Separate audit diagnostic; does not replace the original zero TH channel.
    pub radius_weighted_penalty_potential: f64,
    /// Incoming-velocity hourglass power with physical/acceleration mass ratio.
    /// Distinct from area-based QHVIS2 work in the original history channels.
    pub mass_weighted_hourglass_work: f64,
    /// Cumulative work of the penalty contact forces through the
    /// drift velocities. Audit-only ledger term; the original
    /// history channels keep zero tracked contact energy.
    pub contact_work: f64,
}
#[derive(Debug, Default, serde::Serialize)]
pub struct PartSummary {
    pub internal: f64,
    pub kinetic: f64,
    pub mass: f64,
    pub momentum: [f64; 2],
    pub hourglass: f64,
}

/// QBILAN uses element lumped mass and the incoming half-step velocities,
/// before the nodal acceleration/velocity update. OFF masks mass and energy.
fn part_summaries(
    spatial: &model::Model,
    materials: &[material::Material],
    states: &[element::State],
    velocity: &BTreeMap<usize, [f64; 2]>,
    controller: &events::Controller,
    hourglass: &[f64; 3],
) -> BTreeMap<usize, PartSummary> {
    let mut parts: BTreeMap<_, _> = (1..=3)
        .map(|p| {
            (
                p,
                PartSummary {
                    hourglass: hourglass[p - 1],
                    ..PartSummary::default()
                },
            )
        })
        .collect();
    for (q, state) in spatial.quads.iter().zip(states) {
        if !controller.element_enabled(q.id) {
            continue;
        }
        let mass = materials[q.part - 1].density * q.volume_per_radian;
        let part = parts.get_mut(&q.part).unwrap();
        part.internal += state.energy;
        part.mass += mass;
        for n in q.nodes {
            let v = velocity[&n];
            part.kinetic += mass * (v[0] * v[0] + v[1] * v[1]) / 8.;
            for (d, value) in v.iter().enumerate() {
                part.momentum[d] += mass * value / 4.;
            }
        }
    }
    parts
}
#[derive(Debug, serde::Serialize)]
pub struct Run {
    pub verified: bool,
    pub dt: f64,
    pub end: f64,
    pub steps: usize,
    pub nodes: usize,
    pub quads: usize,
    pub free_dofs: usize,
    pub independent_dofs: usize,
    pub evaluated_element_updates: usize,
    pub history: Vec<Sample>,
    pub transitions: Vec<events::Transition>,
    pub final_position: BTreeMap<usize, [f64; 2]>,
    pub final_velocity: BTreeMap<usize, [f64; 2]>,
    pub final_element_state: BTreeMap<usize, element::State>,
    pub contact: contact_search::State,
}
/// Runs all original elements, contacts and activation events to the original end.
///
/// The timestep is reduced uniformly to divide the full duration. Fixed
/// constraints retain original coordinates, including tiny negative axis radii.
/// Forces use QMASS2 area masses; energy uses retained physical ring masses.
///
/// # Errors
/// Rejects invalid timestep, unstable/inverted states or component failures.
pub fn run(requested_dt: f64) -> Result<Run, String> {
    if !requested_dt.is_finite() || requested_dt <= 0. || requested_dt > model::END {
        return Err("invalid ACTIV transient timestep".into());
    }
    let steps = (model::END / requested_dt).ceil() as usize;
    if steps > 10_000_000 {
        return Err("ACTIV timestep requires more than ten million steps".into());
    }
    let dt = model::END / steps as f64;
    let spatial = model::Model::original()?;
    let linked: Vec<usize> = spatial.engine_cards["/VEL/TRA/Z"]
        .iter()
        .flat_map(|row| row.split_whitespace())
        .map(|s| {
            s.parse()
                .map_err(|_| "invalid axial velocity link".to_owned())
        })
        .collect::<Result<_, _>>()?;
    if linked != [1014, 1019]
        || linked.iter().any(|n| spatial.fixed.contains(&(*n, 1)))
        || spatial.initial_velocity[&linked[0]][1] != spatial.initial_velocity[&linked[1]][1]
    {
        return Err("original ACTIV axial velocity link changed".into());
    }
    let materials = (1..=3)
        .map(|p| material::Material::original(&spatial, p))
        .collect::<Result<Vec<_>, _>>()?;
    let eos = (1..=3)
        .map(|p| eos::Eos::original(&spatial, p))
        .collect::<Result<Vec<_>, _>>()?;
    let viscosity = (1..=3)
        .map(|p| viscosity::Viscosity::original(&spatial, p))
        .collect::<Result<Vec<_>, _>>()?;
    let interfaces = contact::original(&spatial)?;
    let mut contacts = contact_search::State::new(&spatial, &interfaces)?;
    let mut controller = events::Controller::original()?;
    let initial: BTreeMap<_, _> = spatial
        .nodes
        .iter()
        .map(|(&n, p)| (n, [p[1], p[2]]))
        .collect();
    let mut position = initial.clone();
    let mut velocity = spatial.initial_velocity.clone();
    let mut centered = velocity.clone();
    let mut state: Vec<_> = spatial
        .quads
        .iter()
        .map(|q| element::State {
            material: material::State::default(),
            stress: [0.; 6],
            energy: 0.,
            volume: q.volume_per_radian,
            bulk_pressure: 0.,
        })
        .collect();
    let initial_energy = spatial.initial_kinetic_energy();
    let history_ids = |card: &str| -> Result<Vec<usize>, String> {
        spatial.cards[card]
            .iter()
            .skip(2)
            .map(|row| {
                row.split_whitespace()
                    .next()
                    .ok_or("empty history row")?
                    .parse()
                    .map_err(|_| "invalid history identifier".to_owned())
            })
            .collect()
    };
    let history_nodes = history_ids("/TH/NODE/2")?;
    let history_quads = history_ids("/TH/QUAD/3")?;
    let element_history = |states: &[element::State]| {
        spatial
            .quads
            .iter()
            .zip(states)
            .filter(|(q, _)| history_quads.contains(&q.id))
            .map(|(q, s)| (q.id, s.clone()))
            .collect()
    };
    let mut history = vec![Sample {
        time: 0.,
        kinetic: initial_energy,
        internal: 0.,
        hourglass: 0.,
        energy_difference: 0.,
        disabled_elements: 0,
        minimum_local_dt: 0.,
        maximum_displacement: 0.,
        contact_impulse: contacts.cumulative_impulse.clone(),
        node_displacement: history_nodes.iter().map(|&n| (n, [0.; 2])).collect(),
        node_velocity: history_nodes.iter().map(|&n| (n, centered[&n])).collect(),
        elements: element_history(&state),
        parts: part_summaries(
            &spatial,
            &materials,
            &state,
            &velocity,
            &controller,
            &[0.; 3],
        ),
        momentum: std::array::from_fn(|d| {
            centered
                .iter()
                .map(|(n, v)| spatial.nodal_mass[n] * v[d])
                .sum()
        }),
        plastic_work: 0.,
        radius_weighted_penalty_potential: contacts
            .passes
            .iter()
            .map(|p| p.radius_weighted_penalty_potential)
            .sum(),
        mass_weighted_hourglass_work: 0.,
        contact_work: 0.,
    }];
    let mut transitions = Vec::new();
    let mut hourglass = 0.;
    let mut part_hourglass = [0.; 3];
    let mut plastic_work = 0.;
    let mut mass_weighted_hourglass_work = 0.;
    let mut contact_work = 0.;
    let mut next_sample = 0.001;
    let mut time = 0.;
    controller.observe(0., dt)?;
    // Initial stress and contact forces vanish in the admitted original model,
    // so the initial half-step velocity equals the prescribed initial velocity.
    for step in 1..=steps {
        // RESOL advances TT_DOUBLE by DT2 each cycle. Multiplication changes
        // strict sensor boundaries through rounding (notably at dt = 5e-6).
        time += dt;
        for (&n, x) in &mut position {
            for d in 0..2 {
                if spatial.fixed.contains(&(n, d)) {
                    x[d] = initial[&n][d];
                    velocity.get_mut(&n).unwrap()[d] = 0.;
                } else {
                    x[d] += dt * velocity[&n][d];
                }
            }
        }
        let event = controller.apply(time)?;
        let transitioned = event.is_some();
        if let Some(event) = event {
            transitions.push(event);
        }
        // Keep both sides of each activation discontinuity at integration-step
        // resolution; a lone event sample would smear the preceding jump.
        let sample_step = time + 1e-12 >= next_sample
            || transitioned
            || (0.499..=0.501).contains(&time)
            || time >= 0.999
            || step == steps;
        let mut mass: BTreeMap<_, f64> = position.keys().map(|&n| (n, 0.)).collect();
        let mut force: BTreeMap<_, [f64; 2]> = position.keys().map(|&n| (n, [0.; 2])).collect();
        let mut hourglass_power: BTreeMap<_, f64> = position.keys().map(|&n| (n, 0.)).collect();
        let mut local_dt = f64::INFINITY;
        let mut disabled = 0;
        for (i, q) in spatial.quads.iter().enumerate() {
            let active = controller.element_enabled(q.id);
            disabled += usize::from(!active);
            let part = q.part - 1;
            let update = element::update(
                &materials[part],
                &eos[part],
                &viscosity[part],
                element::Step {
                    old: &state[i],
                    position: q.nodes.map(|n| position[&n]),
                    velocity: q.nodes.map(|n| velocity[&n]),
                    reference_volume: q.volume_per_radian,
                    dt,
                    active,
                },
            )
            .map_err(|e| format!("ACTIV step {step}, element {}: {e}", q.id))?;
            if active {
                local_dt = local_dt.min(update.constitutive.viscosity.stable_dt);
            }
            hourglass += update.hourglass.work;
            part_hourglass[part] += update.hourglass.work;
            // MMAIN's default WPLA branch uses the final von Mises stress
            // and current volume, separately from LAW4's plastic heating.
            let s = update.state.stress;
            let vm = (0.5
                * ((s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2))
                + 3. * (s[3].powi(2) + s[4].powi(2) + s[5].powi(2)))
            .sqrt();
            plastic_work +=
                vm * update.constitutive.state.material.plastic_increment * update.state.volume;
            for (j, n) in q.nodes.iter().enumerate() {
                *mass.get_mut(n).unwrap() += update.acceleration_mass;
                let f = force.get_mut(n).unwrap();
                for (d, value) in f.iter_mut().enumerate() {
                    *value -= update.residual[j][d];
                }
                *hourglass_power.get_mut(n).unwrap() += update.hourglass.residual[j][0]
                    * velocity[n][0]
                    + update.hourglass.residual[j][1] * velocity[n][1];
            }
            state[i] = update.state;
        }
        if dt > local_dt {
            return Err(format!(
                "ACTIV fixed dt {dt} exceeds local stability {local_dt} at {time}"
            ));
        }
        mass_weighted_hourglass_work += dt
            * hourglass_power
                .iter()
                .filter(|(n, _)| mass[n] > 0.)
                .map(|(n, power)| spatial.nodal_mass[n] / mass[n] * power)
                .sum::<f64>();
        contacts.advance(&interfaces, &position, &mass, time, dt)?;
        // Discrete work of the contact forces through this step's
        // drift (pre-update staggered velocities), audit-only.
        for pass in &contacts.passes {
            for (n, f) in &pass.force {
                contact_work += dt * (f[0] * velocity[n][0] + f[1] * velocity[n][1]);
            }
        }
        for pass in &contacts.passes {
            for (n, f) in &pass.force {
                let total = force
                    .get_mut(n)
                    .ok_or("contact force node missing from mesh")?;
                for d in 0..2 {
                    total[d] += f[d];
                }
            }
        }
        let parts = sample_step.then(|| {
            part_summaries(
                &spatial,
                &materials,
                &state,
                &velocity,
                &controller,
                &part_hourglass,
            )
        });
        let linked_acceleration = axial_link_acceleration(&linked, &mass, &force);
        for (&n, v) in &mut velocity {
            let mut a = if mass[&n] > 0. {
                force[&n].map(|f| f / mass[&n])
            } else {
                [0.; 2]
            };
            if linked.contains(&n)
                && let Some(value) = linked_acceleration
            {
                a[1] = value;
            }
            let center = centered.get_mut(&n).unwrap();
            for d in 0..2 {
                if spatial.fixed.contains(&(n, d)) {
                    v[d] = 0.;
                    center[d] = 0.;
                } else {
                    center[d] = v[d] + 0.5 * dt * a[d];
                    v[d] += dt * a[d];
                }
                if !v[d].is_finite() || !center[d].is_finite() {
                    return Err("nonfinite ACTIV velocity".into());
                }
            }
        }
        controller.observe(time, dt)?;
        // Resolve the short reactivation pulse rather than interpolating across it.
        if sample_step {
            while next_sample <= time + 1e-12 {
                next_sample += 0.001;
            }
            let kinetic = centered
                .iter()
                .map(|(n, v)| 0.5 * spatial.nodal_mass[n] * (v[0] * v[0] + v[1] * v[1]))
                .sum::<f64>();
            let internal = state.iter().map(|s| s.energy).sum::<f64>();
            let maximum_displacement = position
                .iter()
                .map(|(n, p)| {
                    ((p[0] - initial[n][0]).powi(2) + (p[1] - initial[n][1]).powi(2)).sqrt()
                })
                .fold(0., f64::max);
            history.push(Sample {
                time,
                kinetic,
                internal,
                hourglass,
                energy_difference: kinetic + internal + hourglass - initial_energy,
                disabled_elements: disabled,
                minimum_local_dt: local_dt,
                maximum_displacement,
                contact_impulse: contacts.cumulative_impulse.clone(),
                node_displacement: history_nodes
                    .iter()
                    .map(|&n| (n, std::array::from_fn(|d| position[&n][d] - initial[&n][d])))
                    .collect(),
                node_velocity: history_nodes.iter().map(|&n| (n, centered[&n])).collect(),
                elements: element_history(&state),
                parts: parts.unwrap(),
                momentum: std::array::from_fn(|d| {
                    centered
                        .iter()
                        .map(|(n, v)| spatial.nodal_mass[n] * v[d])
                        .sum()
                }),
                plastic_work,
                radius_weighted_penalty_potential: contacts
                    .passes
                    .iter()
                    .map(|p| p.radius_weighted_penalty_potential)
                    .sum(),
                mass_weighted_hourglass_work,
                contact_work,
            });
        }
    }
    Ok(Run {
        verified: false,
        dt,
        end: model::END,
        steps,
        nodes: spatial.nodes.len(),
        quads: spatial.quads.len(),
        free_dofs: spatial.free_dofs.len(),
        independent_dofs: spatial.free_dofs.len() - (linked.len() - 1),
        evaluated_element_updates: steps * spatial.quads.len(),
        history,
        transitions,
        final_position: position,
        final_velocity: centered,
        final_element_state: spatial
            .quads
            .iter()
            .zip(state)
            .map(|(q, s)| (q.id, s))
            .collect(),
        contact: contacts,
    })
}

/// RLINK1 follows ACCELE: mass-weight the axial accelerations, using the same
/// area masses. Zero-mass nodes contribute no force, as ACCELE set their A=0.
fn axial_link_acceleration(
    nodes: &[usize],
    mass: &BTreeMap<usize, f64>,
    force: &BTreeMap<usize, [f64; 2]>,
) -> Option<f64> {
    let total: f64 = nodes.iter().map(|n| mass[n]).sum();
    (total > 0.).then(|| {
        nodes
            .iter()
            .filter(|n| mass[n] > 0.)
            .map(|n| force[n][1])
            .sum::<f64>()
            / total
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axial_link_matches_original_rlink1() {
        let probes: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/velocity_link_reference.json"
        )).unwrap();
        for record in probes["records"].as_array().unwrap() {
            let mass = BTreeMap::from([
                (1, record["mass"][0].as_f64().unwrap()),
                (2, record["mass"][1].as_f64().unwrap()),
            ]);
            let force = BTreeMap::from(std::array::from_fn::<_, 2, _>(|i| {
                let m = mass[&(i + 1)];
                (
                    i + 1,
                    [0., m * record["acceleration"][i][2].as_f64().unwrap()],
                )
            }));
            let linked = axial_link_acceleration(&[1, 2], &mass, &force);
            for i in 0..2 {
                let actual = linked.unwrap_or(record["acceleration"][i][2].as_f64().unwrap());
                let expected = record["expected"][i][2].as_f64().unwrap();
                assert!((actual - expected).abs() < 1e-13 * expected.abs().max(1.));
            }
        }
    }
    #[test]
    fn axial_link_preserves_resultant_and_ignores_massless_force() {
        let mut mass = BTreeMap::from([(1014, 2.), (1019, 3.)]);
        let force = BTreeMap::from([(1014, [100., 8.]), (1019, [-100., -3.])]);
        assert_eq!(
            axial_link_acceleration(&[1014, 1019], &mass, &force),
            Some(1.)
        );
        mass.insert(1014, 0.);
        assert_eq!(
            axial_link_acceleration(&[1014, 1019], &mass, &force),
            Some(-1.)
        );
        mass.insert(1019, 0.);
        assert_eq!(axial_link_acceleration(&[1014, 1019], &mass, &force), None);
    }
}
