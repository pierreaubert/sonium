//! Full original NEW_BOX transient with independent mechanical work accounting.

// Rust guideline compliant 2026-02-21
use super::{Case, Model, conditions::Conditions};
use std::collections::{BTreeMap, BTreeSet};
type Point = [f64; 3];
type Field = BTreeMap<usize, Point>;
const END: f64 = 0.01;

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub kinetic: f64,
    pub internal: f64,
    pub hourglass: f64,
    pub external_work: f64,
    pub contact_elastic: f64,
    pub contact_damping: f64,
    pub contact_friction: f64,
    pub contact_tangent: f64,
    pub momentum: Point,
    pub rigid_displacement: Point,
    pub rigid_velocity: Point,
    pub interface_force: [Point; 3],
    pub interface_normal_force: [Point; 3],
    pub interface_normal_energy: [f64; 3],
    pub interface_damping_work: [f64; 3],
    pub interface_friction_work: [f64; 3],
    pub contact_work_defect: f64,
    pub interpolation_work_defect: f64,
    pub work_residual: f64,
    pub active_pairs: usize,
}
#[derive(Debug, serde::Serialize)]
pub struct Solution {
    pub verified: bool,
    pub dt: f64,
    pub end: f64,
    pub steps: usize,
    pub nodes: usize,
    pub bricks: usize,
    pub rigid_shells: usize,
    pub wall_shells: usize,
    pub evaluated_bricks: usize,
    pub evaluated_interfaces: usize,
    pub mass: f64,
    pub samples: Vec<Sample>,
    pub displacement: Field,
    pub velocity: Field,
    pub element_ids: Vec<usize>,
    pub final_strain: Vec<[f64; 6]>,
    pub final_stress: Vec<[f64; 6]>,
}

fn gravity(c: &Conditions, mass: &BTreeMap<usize, f64>, time: f64) -> Field {
    let t = time / c.gravity_time_scale;
    let j = c
        .gravity_curve
        .partition_point(|p| p[0] <= t)
        .clamp(1, c.gravity_curve.len() - 1);
    let [a, b] = [c.gravity_curve[j - 1], c.gravity_curve[j]];
    let acceleration =
        (a[1] + (t - a[0]) * (b[1] - a[1]) / (b[0] - a[0])) * c.gravity_amplitude_scale;
    c.gravity_nodes
        .iter()
        .map(|&n| {
            let mut force = [0.; 3];
            force[c.gravity_axis] = mass[&n] * acceleration;
            (n, force)
        })
        .collect()
}
fn acceleration(
    force: &Field,
    mass: &BTreeMap<usize, f64>,
    rigid: &BTreeSet<usize>,
    fixed: &BTreeMap<usize, [bool; 3]>,
    rigid_mass: f64,
) -> Result<Field, String> {
    let resultant: Point = std::array::from_fn(|d| {
        rigid
            .iter()
            .map(|n| force.get(n).map_or(0., |f| f[d]))
            .sum::<f64>()
            / rigid_mass
    });
    let mut result = Field::new();
    for (&n, &m) in mass {
        let mask = if rigid.contains(&n) {
            fixed[&6144]
        } else {
            fixed.get(&n).copied().unwrap_or([false; 3])
        };
        let mut value = [0.; 3];
        for d in 0..3 {
            if !mask[d] {
                if rigid.contains(&n) {
                    value[d] = resultant[d];
                } else {
                    if m <= 0. {
                        return Err(format!("unconstrained massless node {n}"));
                    }
                    value[d] = force.get(&n).map_or(0., |f| f[d]) / m;
                }
            }
        }
        if value.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite acceleration".into());
        }
        result.insert(n, value);
    }
    Ok(result)
}

/// Evolves the full original spatial model through its original end time.
///
/// # Errors
/// Rejects invalid steps, unsupported constraints, missing masses, and any
/// geometry, constitutive, or contact failure. No reference histories enter.
pub fn solve(case: Case, dt: f64) -> Result<Solution, String> {
    if !dt.is_finite() || dt <= 0. || dt > 0.0001 {
        return Err("invalid NEW_BOX time step".into());
    }
    let steps = (END / dt).round() as usize;
    if (steps as f64 * dt - END).abs() > 1e-13 {
        return Err("step must divide original duration".into());
    }
    let model = Model::original(case)?;
    let mass = model.mass_properties()?;
    let conditions = model.conditions()?;
    let mut bricks = model.brick_system()?;
    let mut interfaces = model.interfaces()?;
    let mut rigid = model.groups[&18].clone();
    rigid.insert(6144);
    let mut fixed = BTreeMap::new();
    for boundary in &conditions.boundaries {
        if !boundary.fixed[3..].iter().all(|v| *v) {
            return Err("unsupported free shell rotation".into());
        }
        for &n in &boundary.nodes {
            fixed.insert(n, [boundary.fixed[0], boundary.fixed[1], boundary.fixed[2]]);
        }
    }
    let mut displacement: Field = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
    let mut velocity = displacement.clone();
    let mut loads = gravity(&conditions, &mass.nodal_mass, 0.);
    let mut accel = acceleration(&loads, &mass.nodal_mass, &rigid, &fixed, mass.rigid_mass)?;
    let mut external_work = 0.;
    let mut damping = [0.; 3];
    let mut friction = [0.; 3];
    let mut contact_defect = 0.;
    let mut interpolation_defect = 0.;
    let mut samples = vec![Sample {
        time: 0.,
        kinetic: 0.,
        internal: 0.,
        hourglass: 0.,
        external_work: 0.,
        contact_elastic: 0.,
        contact_damping: 0.,
        contact_friction: 0.,
        contact_tangent: 0.,
        momentum: [0.; 3],
        rigid_displacement: [0.; 3],
        rigid_velocity: [0.; 3],
        interface_force: [[0.; 3]; 3],
        interface_normal_force: [[0.; 3]; 3],
        interface_normal_energy: [0.; 3],
        interface_damping_work: [0.; 3],
        interface_friction_work: [0.; 3],
        contact_work_defect: 0.,
        interpolation_work_defect: 0.,
        work_residual: 0.,
        active_pairs: 0,
    }];
    for step in 1..=steps {
        let time = step as f64 * dt;
        let next_loads = gravity(&conditions, &mass.nodal_mass, time);
        for (&n, u) in &mut displacement {
            let v = velocity.get_mut(&n).ok_or("missing velocity")?;
            for d in 0..3 {
                v[d] += 0.5 * dt * accel[&n][d];
                let increment = dt * v[d];
                u[d] += increment;
                external_work += 0.5
                    * (loads.get(&n).map_or(0., |f| f[d])
                        + next_loads.get(&n).map_or(0., |f| f[d]))
                    * increment;
            }
        }
        let x = model
            .nodes
            .iter()
            .map(|(&n, p)| (n, std::array::from_fn(|d| p[d] + displacement[&n][d])))
            .collect();
        let resisting = bricks.update(&displacement, &velocity, dt)?;
        let mut force = next_loads.clone();
        for (n, f) in resisting {
            let node = force.entry(n).or_default();
            for d in 0..3 {
                node[d] -= f[d];
            }
        }
        let mut interface_force = [[0.; 3]; 3];
        let mut interface_normal_force = [[0.; 3]; 3];
        let mut interface_normal = [0.; 3];
        let mut tangent_energy = 0.;
        let mut pairs = 0;
        for (i, interface) in interfaces.iter_mut().enumerate() {
            let assembly = interface.assemble(&x, &velocity, dt)?;
            interface_force[i] = assembly.secondary_force;
            interface_normal_force[i] = assembly.secondary_normal_force;
            interface_normal[i] = assembly.normal_energy;
            damping[i] += dt * assembly.normal_dissipation;
            friction[i] += assembly.friction_plastic_work;
            tangent_energy += assembly.tangent_energy;
            contact_defect += assembly.tangent_work_defect;
            interpolation_defect += dt * assembly.interpolation_power_defect;
            pairs += assembly.pairs;
            for (n, f) in assembly.force {
                let node = force.entry(n).or_default();
                for d in 0..3 {
                    node[d] += f[d];
                }
            }
        }
        accel = acceleration(&force, &mass.nodal_mass, &rigid, &fixed, mass.rigid_mass)?;
        for (&n, v) in &mut velocity {
            for d in 0..3 {
                v[d] += 0.5 * dt * accel[&n][d];
            }
        }
        let kinetic = velocity
            .iter()
            .map(|(n, v)| 0.5 * mass.nodal_mass[n] * v.iter().map(|x| x * x).sum::<f64>())
            .sum::<f64>();
        let momentum = std::array::from_fn(|d| {
            velocity
                .iter()
                .map(|(n, v)| mass.nodal_mass[n] * v[d])
                .sum()
        });
        let internal = bricks.elements.iter().map(|e| e.internal_work).sum::<f64>();
        let hourglass = bricks
            .elements
            .iter()
            .map(|e| e.hourglass_work)
            .sum::<f64>();
        let contact_elastic = interface_normal.iter().sum::<f64>();
        let contact_damping = damping.iter().sum::<f64>();
        let contact_friction = friction.iter().sum::<f64>();
        let work_residual = kinetic
            + internal
            + hourglass
            + contact_elastic
            + tangent_energy
            + contact_damping
            + contact_friction
            - external_work;
        if !work_residual.is_finite() {
            return Err("nonfinite native work ledger".into());
        }
        samples.push(Sample {
            time,
            kinetic,
            internal,
            hourglass,
            external_work,
            contact_elastic,
            contact_damping,
            contact_friction,
            contact_tangent: tangent_energy,
            momentum,
            rigid_displacement: displacement[&6144],
            rigid_velocity: velocity[&6144],
            interface_force,
            interface_normal_force,
            interface_normal_energy: interface_normal,
            interface_damping_work: damping,
            interface_friction_work: friction,
            contact_work_defect: contact_defect,
            interpolation_work_defect: interpolation_defect,
            work_residual,
            active_pairs: pairs,
        });
        loads = next_loads;
    }
    Ok(Solution {
        verified: false,
        dt,
        end: END,
        steps,
        nodes: model.nodes.len(),
        bricks: model.bricks.len(),
        rigid_shells: model.shells.iter().filter(|e| e.part == 1).count() + model.triangles.len(),
        wall_shells: 1,
        evaluated_bricks: steps * bricks.elements.len(),
        evaluated_interfaces: steps * interfaces.len(),
        mass: mass.total_mass,
        samples,
        displacement,
        velocity,
        element_ids: bricks.elements.iter().map(|e| e.id).collect(),
        final_strain: bricks.elements.iter().map(|e| e.strain).collect(),
        final_stress: bricks.elements.iter().map(|e| e.stress).collect(),
    })
}

impl Sample {
    /// Maps only physical channels defined by the original deck.
    pub fn channel(&self, name: &str, mass: f64) -> Option<f64> {
        let value = match name {
            "MASS" => mass,
            "KINETIC ENERGY" => self.kinetic,
            "INTERNAL ENERGY" => self.internal,
            "HOURGLASS ENERGY" => self.hourglass,
            "EXTERNAL WORK" => self.external_work,
            "CONTACT ENERGY" => self.contact_elastic + self.contact_damping + self.contact_friction,
            "ELASTIC CONTACT ENERGY" => self.contact_elastic,
            "DAMPING CONTACT ENERGY" => self.contact_damping,
            "FRICTIONAL CONTACT ENERGY" => self.contact_friction,
            "NO NAME" => {
                self.kinetic
                    + self.internal
                    + self.hourglass
                    + self.contact_elastic
                    + self.contact_damping
                    + self.contact_friction
                    - self.external_work
            }
            "X-MOMENTUM" => self.momentum[0],
            "Y-MOMENTUM" => self.momentum[1],
            "Z-MOMENTUM" => self.momentum[2],
            // No mass scaling, springs, material flow, plastic-work variable,
            // or free shell/rigid rotations occur in these hash-pinned decks.
            "ADDED MASS"
            | "PERCENTAGE ADDED MASS"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PLASTIC WORK"
            | "ROTATION ENERGY"
            | "SPRING ENERGY" => 0.,
            _ => {
                let (prefix, index) = name.rsplit_once(" ~")?;
                let component = index.parse::<usize>().ok()?.checked_sub(1)?;
                let interface = match prefix {
                    "solid 5 sphere - foam" => 0,
                    "solid 6 sphere - foam" => 1,
                    "solid 7 wall" => 2,
                    _ => return None,
                };
                match component {
                    0..=2 => self.interface_normal_force[interface][component],
                    3..=5 => {
                        self.interface_force[interface][component - 3]
                            - self.interface_normal_force[interface][component - 3]
                    }
                    _ => return None,
                }
            }
        };
        value.is_finite().then_some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_or_truncated_time_domains_are_rejected() {
        assert!(solve(Case::Brick, 0.).is_err());
        assert!(solve(Case::Brick, 0.001).is_err());
        assert!(solve(Case::Brick, 0.00003).is_err());
    }
}
