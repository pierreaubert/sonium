//! Full spatial LAW49/LAW4 ALE transient driver, pending parity validation.
//!
//! All original cells, nodes, material/grid constraints, transport, SUPG,
//! constitutive laws, and viscous terms participate in each timestep.

// Rust guideline compliant 2026-02-21
use super::{
    damping, element,
    grid::Grid,
    material::{Material, State},
    momentum,
    native::{END, Model},
    state::Cells,
    transport::Transport,
};
use std::collections::BTreeMap;

/// Independent work diagnostics; no term corrects the evolving physical state.
///
/// Kinetic work uses the reported ring masses and the actual acceleration masses.
/// Constitutive work is accumulated separately from force work so spatial
/// inconsistency remains visible. Closing the kinetic identity alone does not
/// establish total-energy conservation or qualify the parity gate.
#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct EnergyAudit {
    pub kinetic_stress_work: f64,
    pub kinetic_bulk_work: f64,
    pub kinetic_hourglass_work: f64,
    pub kinetic_convection_work: f64,
    pub kinetic_mass_transfer: f64,
    pub internal_stress_work: f64,
    pub internal_bulk_work: f64,
    pub internal_transport_change: f64,
    pub kinetic_closure_error: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub mass: f64,
    pub added_mass: f64,
    pub percentage_added_mass: f64,
    pub plastic_work: f64,
    pub internal_energy: f64,
    pub kinetic_energy: f64,
    pub momentum: [f64; 3],
    /// Diagnostic integrated hourglass work; not the original ALE global EHOUR.
    pub hourglass_work: f64,
    pub energy_audit: EnergyAudit,
    pub observed: BTreeMap<usize, Observation>,
}
#[derive(Debug, serde::Serialize)]
pub struct Observation {
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub temperature: f64,
    pub density: f64,
    pub volume: f64,
    pub specific_energy: f64,
}

impl Sample {
    /// Returns an original physical history, leaving unknown channels unmapped.
    pub fn channel(&self, name: &str) -> Option<f64> {
        match name {
            "MASS" => Some(self.mass),
            "ADDED MASS" => Some(self.added_mass),
            "PERCENTAGE ADDED MASS" => Some(self.percentage_added_mass),
            "PLASTIC WORK" => Some(self.plastic_work),
            "INTERNAL ENERGY" => Some(self.internal_energy),
            "KINETIC ENERGY" => Some(self.kinetic_energy),
            "NO NAME" => Some(self.internal_energy + self.kinetic_energy),
            "X-MOMENTUM" => Some(self.momentum[0]),
            "Y-MOMENTUM" => Some(self.momentum[1]),
            "Z-MOMENTUM" => Some(self.momentum[2]),
            // Original fixture has no contacts, applied work, springs, rotation,
            // or open flow boundaries. QHVIS2 does not add ALE work to EHOUR.
            "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "EXTERNAL WORK"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "ROTATION ENERGY"
            | "SPRING ENERGY" => Some(0.),
            _ => {
                let fields: Vec<_> = name
                    .strip_prefix("BAR2V21D00_th_2Dsolid ")?
                    .split_whitespace()
                    .collect();
                if fields.len() != 3 {
                    return None;
                }
                let id = fields[0].parse::<usize>().ok()?;
                let slot = fields[2].strip_prefix('~')?.parse::<usize>().ok()?;
                let observed = self.observed.get(&id)?;
                match slot {
                    1 => Some(1.),
                    2..=7 => Some(observed.stress[slot - 2]),
                    // QBILAN reports EINT, an energy density, in slot 8.
                    8 => Some(observed.specific_energy * observed.density),
                    9 => Some(observed.density),
                    10 => Some(observed.plastic_strain),
                    11 => Some(observed.temperature),
                    _ => None,
                }
            }
        }
    }
}
#[derive(Debug, serde::Serialize)]
pub struct Solution {
    pub samples: Vec<Sample>,
    pub node_ids: Vec<usize>,
    pub element_ids: Vec<usize>,
    pub position: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    pub material_displacement: Vec<[f64; 3]>,
    pub cells: Cells,
}

/// Evolves the complete original spatial model through END=71.
///
/// # Errors
/// Rejects invalid timestep/output cadence and any invalid evolving state.
pub fn solve(model: &Model, dt: f64, output_dt: f64) -> Result<Solution, String> {
    evolve(model, dt, output_dt, END)
}

/// Runs the complete original model with the candidate compatible ring forces.
///
/// # Errors
/// Rejects invalid controls and invalid evolving states, as the original driver does.
pub fn solve_compatible(model: &Model, dt: f64, output_dt: f64) -> Result<Solution, String> {
    evolve_with_forces(model, dt, output_dt, END, true)
}

fn evolve(model: &Model, dt: f64, output_dt: f64, end: f64) -> Result<Solution, String> {
    evolve_with_forces(model, dt, output_dt, end, false)
}

fn evolve_with_forces(
    model: &Model,
    dt: f64,
    output_dt: f64,
    end: f64,
    compatible: bool,
) -> Result<Solution, String> {
    if !dt.is_finite()
        || dt <= 0.
        || !output_dt.is_finite()
        || output_dt < dt
        || !end.is_finite()
        || end <= 0.
    {
        return Err("invalid transient time controls".into());
    }
    let grid = Grid::new(model)?;
    let transport = Transport::new(model)?;
    let index: BTreeMap<_, _> = grid
        .node_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let connectivity: Vec<_> = model
        .elements
        .iter()
        .map(|e| e.nodes.map(|n| index[&n]))
        .collect();
    let materials = model
        .elements
        .iter()
        .map(|e| Material::original(model, e.part))
        .collect::<Result<Vec<_>, _>>()?;
    let mut position = grid.reference.clone();
    let mut velocity: Vec<_> = grid
        .node_ids
        .iter()
        .map(|id| model.initial_velocity[id])
        .collect();
    grid.constrain_material(&mut velocity)?;
    let mut grid_velocity = velocity.clone();
    let mut displacement = vec![[0.; 3]; position.len()];
    let mut volumes = transport.volumes(&position)?;
    let mut cells = Cells {
        mass: volumes
            .iter()
            .zip(&materials)
            .map(|(v, m)| v * m.reference_density)
            .collect(),
        internal_energy: vec![0.; volumes.len()],
        material: vec![State::default(); volumes.len()],
    };
    let observed: BTreeMap<_, _> = model
        .elements
        .iter()
        .enumerate()
        .filter(|(_, e)| model.observed_elements.contains(&e.id))
        .map(|(i, e)| (e.id, i))
        .collect();
    let initial_physical_mass: f64 = cells.mass.iter().sum();
    let mut initial_acceleration_mass = 0.;
    for (nodes, m) in connectivity.iter().zip(&materials) {
        let x = nodes.map(|n| [position[n][1], position[n][2]]);
        initial_acceleration_mass +=
            4. * element::Geometry::new(x)?.nodal_masses(m.reference_density)?[0];
    }
    let mut plastic_work = 0.;
    let mut previous_bulk_pressure = vec![0.; volumes.len()];
    let unit_density = vec![1.; volumes.len()];
    let mut samples = vec![];
    let mut hourglass_work = 0.;
    let mut energy_audit = EnergyAudit::default();
    let mut time = 0.;
    let mut next_output = 0.;
    let steps = (end / dt).ceil() as usize;
    for step in 0..=steps {
        if time + 1e-10 >= next_output || step == steps {
            let mut physical_mass = vec![0.; position.len()];
            for (e, nodes) in connectivity.iter().enumerate() {
                for &n in nodes {
                    physical_mass[n] += cells.mass[e] / 4.;
                }
            }
            let kinetic_energy = 0.5
                * velocity
                    .iter()
                    .zip(&physical_mass)
                    .map(|(v, m)| m * v.iter().map(|v| v * v).sum::<f64>())
                    .sum::<f64>();
            let momentum = std::array::from_fn(|d| {
                velocity
                    .iter()
                    .zip(&physical_mass)
                    .map(|(v, m)| m * v[d])
                    .sum()
            });
            let observations = observed
                .iter()
                .map(|(&id, &e)| {
                    let s = cells.material[e];
                    (
                        id,
                        Observation {
                            stress: s.stress,
                            plastic_strain: s.plastic_strain,
                            temperature: s.temperature,
                            density: cells.mass[e] / volumes[e],
                            volume: volumes[e],
                            specific_energy: cells.internal_energy[e] / cells.mass[e],
                        },
                    )
                })
                .collect();
            samples.push(Sample {
                time,
                mass: cells.mass.iter().sum(),
                // HIST2 mixes reported ring mass with the starter's area mass.
                added_mass: cells.mass.iter().sum::<f64>() - initial_acceleration_mass,
                percentage_added_mass: 100.
                    * (cells.mass.iter().sum::<f64>() - initial_acceleration_mass)
                    / initial_physical_mass,
                plastic_work,
                internal_energy: cells.internal_energy.iter().sum(),
                kinetic_energy,
                momentum,
                hourglass_work,
                energy_audit,
                observed: observations,
            });
            next_output += output_dt;
        }
        if step == steps {
            break;
        }
        let h = dt.min(end - time);
        let stage = (|| -> Result<(), String> {
            let old_velocity = velocity.clone();
            grid_velocity = grid.velocity(&position, &grid_velocity, &mut velocity, h)?;
            let fluxes = transport.fluxes(&position, &velocity, &grid_velocity)?;
            for i in 0..position.len() {
                for d in 0..3 {
                    position[i][d] += h * grid_velocity[i][d];
                    displacement[i][d] += h * velocity[i][d];
                }
            }
            let next_volumes = transport.volumes(&position)?;
            // ALERO2: DVOL = Vnew - Vold + dt * sum(raw outward face flux).
            // Unit-density extensive transport gives Vold - dt * sum(flux).
            let advected_volume = transport.advance(&volumes, &unit_density, &fluxes, h, 1.)?;
            let frozen = cells.clone();
            cells = cells.transport(&frozen, &transport, &volumes, &next_volumes, &fluxes, h)?;
            energy_audit.internal_transport_change += cells.internal_energy.iter().sum::<f64>()
                - frozen.internal_energy.iter().sum::<f64>();
            let mut residual = vec![[0.; 3]; position.len()];
            let mut acceleration_mass = vec![0.; position.len()];
            // Separate force contributions preserve an independently inspectable
            // work ledger instead of assigning the final energy defect to heat.
            let mut stress_residual = vec![[0.; 2]; position.len()];
            let mut bulk_residual = vec![[0.; 2]; position.len()];
            let mut hourglass_residual = vec![[0.; 2]; position.len()];
            let mut convection_residual = vec![[0.; 2]; position.len()];
            let mut old_physical_mass = vec![0.; position.len()];
            let mut new_physical_mass = vec![0.; position.len()];
            for (e, nodes) in connectivity.iter().enumerate() {
                let x = nodes.map(|n| [position[n][1], position[n][2]]);
                let v = nodes.map(|n| [velocity[n][1], velocity[n][2]]);
                let w = nodes.map(|n| [grid_velocity[n][1], grid_velocity[n][2]]);
                let g = element::Geometry::new(x)?;
                let k = element::kinematics(x, v, w, h)?;
                let midpoint = element::Geometry::new(std::array::from_fn(|a| {
                    std::array::from_fn(|axis| x[a][axis] - 0.5 * h * w[a][axis])
                }))?;
                let old = cells.material[e];
                let rotated = State {
                    stress: element::rotate_stress(old.stress, k.rotation_increment)?,
                    ..old
                };
                let rho = cells.mass[e] / next_volumes[e];
                let update = materials[e].update(rotated, k.strain_increment, rho)?;
                let d = damping::evaluate(
                    x,
                    v,
                    k.strain_increment.map(|s| s / h),
                    rho,
                    update.sound_speed,
                )?;
                let force = g.residual(update.state.stress, [0.; 6], d.bulk_pressure)?;
                let stress_force = if compatible {
                    midpoint.compatible_residual(update.state.stress, 0.)?
                } else {
                    g.residual(update.state.stress, [0.; 6], 0.)?
                };
                let bulk_force = if compatible {
                    midpoint.compatible_residual([0.; 6], d.bulk_pressure)?
                } else {
                    g.residual([0.; 6], [0.; 6], d.bulk_pressure)?
                };
                let convection = momentum::residual(
                    x,
                    v,
                    w,
                    momentum::Parameters {
                        density: rho,
                        viscosity: 0.,
                        length: momentum::characteristic_length(x)?,
                    },
                )?;
                let material_volume_change = next_volumes[e] - advected_volume[e];
                let [stress_work, bulk_work] = element::internal_work(
                    old.stress,
                    update.state.stress,
                    k.strain_increment,
                    [previous_bulk_pressure[e], d.bulk_pressure],
                    next_volumes[e],
                    material_volume_change,
                )?;
                cells.internal_energy[e] += stress_work + bulk_work;
                energy_audit.internal_stress_work += stress_work;
                energy_audit.internal_bulk_work += bulk_work;
                let sig = update.state.stress;
                let equivalent = (0.5
                    * ((sig[0] - sig[1]).powi(2)
                        + (sig[1] - sig[2]).powi(2)
                        + (sig[2] - sig[0]).powi(2))
                    + 3. * sig[3..].iter().map(|v| v * v).sum::<f64>())
                .sqrt();
                plastic_work += equivalent * update.plastic_increment * next_volumes[e];
                cells.material[e] = update.state;
                // MMAIN adds shock entropy after plastic heating. QOLD is the
                // preceding cell viscosity, not a rezoned constitutive field.
                let shock = materials[e].shock_temperature_increment(
                    previous_bulk_pressure[e],
                    d.bulk_pressure,
                    material_volume_change,
                    cells.mass[e],
                )?;
                cells.material[e].temperature = (cells.material[e].temperature + shock).max(0.);
                previous_bulk_pressure[e] = d.bulk_pressure;
                // QHVIS2's local work is per meridional area; physical diagnostic
                // work carries the current ring-volume/area weight.
                hourglass_work += h * d.hourglass_power * g.volume / g.area;
                let mass = g.nodal_masses(rho)?[0];
                for (a, &n) in nodes.iter().enumerate() {
                    acceleration_mass[n] += mass;
                    old_physical_mass[n] += frozen.mass[e] / 4.;
                    new_physical_mass[n] += cells.mass[e] / 4.;
                    for axis in 0..2 {
                        stress_residual[n][axis] += stress_force[a][axis];
                        bulk_residual[n][axis] += bulk_force[a][axis];
                        hourglass_residual[n][axis] += d.hourglass_residual[a][axis];
                        convection_residual[n][axis] += convection[a][axis];
                        residual[n][axis + 1] +=
                            force[a][axis] + d.hourglass_residual[a][axis] + convection[a][axis];
                    }
                }
            }
            if compatible {
                // The stress/bulk terms now carry physical ring force. Keep
                // original hourglass and SUPG contributions unchanged, and
                // convert only those ring forces to the area-mass equations.
                for n in 0..velocity.len() {
                    let scale = acceleration_mass[n] / new_physical_mass[n];
                    for axis in 0..2 {
                        stress_residual[n][axis] *= scale;
                        bulk_residual[n][axis] *= scale;
                        residual[n][axis + 1] = stress_residual[n][axis]
                            + bulk_residual[n][axis]
                            + hourglass_residual[n][axis]
                            + convection_residual[n][axis];
                    }
                }
            }
            for n in 0..velocity.len() {
                if acceleration_mass[n] <= 0. || !acceleration_mass[n].is_finite() {
                    return Err("invalid assembled acceleration mass".into());
                }
                for axis in 1..3 {
                    velocity[n][axis] -= h * residual[n][axis] / acceleration_mass[n];
                }
            }
            grid.constrain_material(&mut velocity)?;
            let mut kinetic_change = 0.;
            let mut predicted_kinetic_change = 0.;
            for n in 0..velocity.len() {
                let old_speed2 = old_velocity[n].iter().map(|v| v * v).sum::<f64>();
                let new_speed2 = velocity[n].iter().map(|v| v * v).sum::<f64>();
                kinetic_change +=
                    0.5 * (new_physical_mass[n] * new_speed2 - old_physical_mass[n] * old_speed2);
                let mass_work = 0.5 * (new_physical_mass[n] - old_physical_mass[n]) * old_speed2;
                energy_audit.kinetic_mass_transfer += mass_work;
                predicted_kinetic_change += mass_work;
                for axis in 0..2 {
                    let weight = -h * new_physical_mass[n] / acceleration_mass[n]
                        * 0.5
                        * (old_velocity[n][axis + 1] + velocity[n][axis + 1]);
                    let sw = weight * stress_residual[n][axis];
                    let bw = weight * bulk_residual[n][axis];
                    let hw = weight * hourglass_residual[n][axis];
                    let cw = weight * convection_residual[n][axis];
                    energy_audit.kinetic_stress_work += sw;
                    energy_audit.kinetic_bulk_work += bw;
                    energy_audit.kinetic_hourglass_work += hw;
                    energy_audit.kinetic_convection_work += cw;
                    predicted_kinetic_change += sw + bw + hw + cw;
                }
            }
            energy_audit.kinetic_closure_error += kinetic_change - predicted_kinetic_change;
            volumes = next_volumes;
            Ok(())
        })();
        stage.map_err(|e| format!("LAW49 step {step}, time {time:.12}: {e}"))?;
        time = ((step + 1) as f64 * dt).min(end);
    }
    Ok(Solution {
        samples,
        node_ids: grid.node_ids,
        element_ids: transport.element_ids,
        position,
        velocity,
        material_displacement: displacement,
        cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_unloaded_mesh_stays_at_rest() {
        let mut m = Model::original().unwrap();
        for v in m.initial_velocity.values_mut() {
            *v = [0.; 3];
        }
        let s = evolve(&m, 0.001, 0.001, 0.003).unwrap();
        assert_eq!(s.node_ids.len(), 612);
        assert_eq!(s.element_ids.len(), 500);
        assert_eq!(s.samples.len(), 4);
        assert!(s.velocity.iter().flatten().all(|v| v.abs() < 1e-14));
        assert!(s.cells.material.iter().all(|s| s.plastic_strain == 0.));
        assert!((s.samples.last().unwrap().mass - s.samples[0].mass).abs() < 1e-13);
        assert!(
            s.samples
                .last()
                .unwrap()
                .energy_audit
                .kinetic_closure_error
                .abs()
                < 1e-30
        );
    }
    #[test]
    fn original_impact_activates_full_spatial_dynamics() {
        let m = Model::original().unwrap();
        let s = evolve(&m, 0.0001, 0.0001, 0.0003).unwrap();
        assert!(
            s.cells
                .material
                .iter()
                .any(|s| s.stress.iter().any(|s| s.abs() > 1e-8))
        );
        assert_eq!(s.samples.last().unwrap().observed.len(), 14);
        assert!(
            s.material_displacement
                .iter()
                .flatten()
                .any(|v| v.abs() > 1e-7)
        );
        assert!((s.samples[0].added_mass + 15.55449).abs() < 1e-5);
        assert!((s.samples[0].percentage_added_mass + 525.).abs() < 1e-4);
        assert_eq!(s.samples[0].plastic_work, 0.);
        assert!(
            s.samples
                .windows(2)
                .all(|w| w[1].plastic_work >= w[0].plastic_work)
        );
        assert!(solve(&m, 0., 0.1).is_err());
        let a = s.samples.last().unwrap().energy_audit;
        assert!(a.internal_bulk_work > 0.);
        assert!(a.kinetic_bulk_work < 0.);
        assert!(a.kinetic_closure_error.abs() < 1e-16);
        let golden: sonium_qa::rad::oc_golden::Golden = serde_json::from_str(include_str!(
            "../../goldens/miniqa/LOIS/LOI49/bar2_v44/loi_4_49.json"
        ))
        .unwrap();
        let final_sample = s.samples.last().unwrap();
        let mut mapped = 0;
        for name in golden.channels.keys().filter(|n| n.as_str() != "TIME STEP") {
            assert!(
                final_sample.channel(name).is_some_and(f64::is_finite),
                "{name}"
            );
            mapped += 1;
        }
        assert_eq!(mapped, 176);
        assert_eq!(final_sample.channel("TIME STEP"), None);
        assert_eq!(final_sample.channel("unknown physical history"), None);
    }
}
