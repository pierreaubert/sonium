//! Full deformable LAW2 mesh coupled to three freely moving finite rigid parts.

// Rust guideline compliant 2026-02-21
use super::native::{DENSITY, END, Model};
use sonium_fem::physics::solid::{
    joints::rotation_matrix,
    nonlinear_solid::{HexExplicitGeom, HexExplicitParams, HexExplicitState, hex_explicit_forces},
    plasticity::{
        foam_explicit::rotate_voigt6,
        law_metals::{Law2, Law2Flow, Law2State, MaxRateEffect},
    },
};
#[path = "solid_stabilization.rs"]
mod stabilization;
use stabilization::{configure_bulk, solid_hourglass};

type Matrix = [[f64; 3]; 3];
const IDENTITY: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn apply(r: Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| r[i][j] * v[j]).sum())
}
fn transpose(r: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]))
}
fn multiply(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn increment(w: [f64; 3], dt: f64) -> Matrix {
    let norm = w[0].hypot(w[1]).hypot(w[2]);
    if norm == 0. {
        IDENTITY
    } else {
        rotation_matrix(w, norm * dt)
    }
}
fn omega(rotation: Matrix, inertia: Matrix, momentum: [f64; 3]) -> [f64; 3] {
    // The admitted original rigid tensors are diagonal in reference axes.
    let local = apply(transpose(rotation), momentum);
    apply(rotation, std::array::from_fn(|i| local[i] / inertia[i][i]))
}

#[derive(Debug, serde::Serialize)]
pub struct WorkAudit {
    /// Trapezoidal assembled physical-force work on actual nodal increments.
    pub physical: f64,
    /// Trapezoidal assembled hourglass-force work on actual nodal increments.
    pub hourglass: f64,
    /// Force work plus kinetic energies minus imposed external work.
    pub balance: f64,
    /// Largest accepted fixed-point force defect over the trajectory.
    pub damping_defect: f64,
    /// Largest number of centered damping iterations in one step.
    pub damping_iterations: usize,
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub internal: f64,
    pub plastic: f64,
    pub hourglass: f64,
    pub kinetic: f64,
    pub rotation: f64,
    pub external: f64,
    pub momentum: [f64; 3],
    pub balance: f64,
    pub rigid_error: f64,
    /// Independent diagnostic; never substituted into original output channels.
    pub work_audit: WorkAudit,
    pub displacement: Vec<[f64; 3]>,
}
impl Sample {
    pub fn channel(&self, name: &str) -> Option<f64> {
        Some(match name {
            "INTERNAL ENERGY" => self.internal,
            "PLASTIC WORK" => self.plastic,
            "HOURGLASS ENERGY" => self.hourglass,
            "KINETIC ENERGY" => self.kinetic,
            "ROTATION ENERGY" => self.rotation,
            "EXTERNAL WORK" => self.external,
            "NO NAME" => self.balance,
            "MASS" => 21060.,
            "X-MOMENTUM" => self.momentum[0],
            "Y-MOMENTUM" => self.momentum[1],
            "Z-MOMENTUM" => self.momentum[2],
            "ADDED MASS"
            | "PERCENTAGE ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "SPRING ENERGY" => 0.,
            _ => return None,
        })
    }
}

pub fn solve(model: &Model, requested_dt: f64, output: f64) -> Result<Vec<Sample>, String> {
    if !requested_dt.is_finite()
        || requested_dt <= 0.
        || !output.is_finite()
        || output < requested_dt
    {
        return Err("invalid native timestep or output interval".into());
    }
    let steps = (END / requested_dt).ceil() as usize;
    let dt = END / steps as f64;
    let law = Law2::new(
        210000.,
        0.3,
        Law2Flow::JohnsonCook {
            a: 206.,
            b: 450.,
            n: 0.5,
            c: 0.,
        },
        1.,
        0.,
        0.,
        298.,
        0.,
        1e30,
        MaxRateEffect::Scaled,
        1e30,
        0.,
        1e30,
    );
    let sound_speed = (210000. * 0.7 / (DENSITY * 1.3 * 0.4)).sqrt();
    let mut x = model.nodes.clone();
    let mut previous_x = x.clone();
    let count = x.len();
    let mut v = vec![[0.; 3]; count];
    let mut rigid = vec![false; count];
    for body in &model.bodies {
        for &n in body.secondary.iter().chain([body.main].iter()) {
            rigid[n] = true;
        }
        for i in 0..3 {
            for j in 0..3 {
                if i != j && body.inertia[i][j].abs() > 1e-8 {
                    return Err("original rigid inertia is not diagonal".into());
                }
            }
        }
    }
    let mut rotations = vec![IDENTITY; model.bodies.len()];
    let mut angular_momentum = vec![[0.; 3]; model.bodies.len()];
    let mut states: Vec<_> = model
        .bricks
        .iter()
        .map(|_| HexExplicitState::new(Law2State::new(298.)))
        .collect();
    let mut previous_bulk_pressure = vec![0.; model.bricks.len()];
    let mut previous_volume: Vec<_> = model.bricks.iter().map(|brick| brick.volume).collect();
    let (mut internal, mut plastic, mut hourglass, mut work, mut previous_power) =
        (0., 0., 0., 0., 0.);
    let mut previous_physical_force = vec![[0.; 3]; count];
    let mut previous_hourglass_force = vec![[0.; 3]; count];
    let (mut physical_force_work, mut hourglass_force_work) = (0., 0.);
    let mut previous_hg_power = 0.;
    let mut damping_defect: f64 = 0.;
    let mut damping_iterations = 0;
    let mut samples = Vec::new();
    let mut next_output = 0.;
    for step in 0..=steps {
        let time = step as f64 * dt;
        let mut force = vec![[0.; 3]; count];
        let mut physical_force = vec![[0.; 3]; count];
        let mut hourglass_force = vec![[0.; 3]; count];
        let mut damping_geometry = Vec::new();
        if step > 0 {
            for (e, brick) in model.bricks.iter().enumerate().filter(|(_, b)| b.part == 1) {
                let ids = brick.nodes;
                let end = HexExplicitGeom::new(ids.map(|n| x[n])).map_err(|e| e.to_string())?;
                let mut mid = HexExplicitGeom::new(
                    ids.map(|n| std::array::from_fn(|d| 0.5 * (x[n][d] + previous_x[n][d]))),
                )
                .map_err(|e| e.to_string())?;
                let velocities = std::array::from_fn(|i| v[ids[i / 3]][i % 3]);
                let gradient: Matrix = std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        (0..8)
                            .map(|n| velocities[3 * n + a] * mid.grad_b[n][b])
                            .sum()
                    })
                });
                let spin = [
                    0.5 * (gradient[2][1] - gradient[1][2]),
                    0.5 * (gradient[0][2] - gradient[2][0]),
                    0.5 * (gradient[1][0] - gradient[0][1]),
                ];
                let rotation = increment(spin, dt * 0.5);
                let old = rotate_voigt6(&rotation, &states[e].centroid.stress);
                states[e].centroid.stress = old;
                let ep = states[e].centroid.equiv_plastic_strain;
                let mut params =
                    HexExplicitParams::new(DENSITY * brick.volume / mid.volume, sound_speed);
                configure_bulk(&mut mid, &mut params);
                params.hg_scale = 0.;
                let out = hex_explicit_forces(&mid, &mut states[e], &law, &velocities, dt, &params)
                    .map_err(|e| e.to_string())?;
                let strain = [
                    gradient[0][0],
                    gradient[1][1],
                    gradient[2][2],
                    gradient[0][1] + gradient[1][0],
                    gradient[1][2] + gradient[2][1],
                    gradient[2][0] + gradient[0][2],
                ];
                internal += mid.volume
                    * dt
                    * (0..6)
                        .map(|i| 0.5 * (old[i] + out.stress[i]) * strain[i])
                        .sum::<f64>();
                // LAW2 integrates bulk pressure over the actual volume increment
                // with old/new pressure averaging (m2law.F, EINC).
                internal -= 0.5
                    * (previous_bulk_pressure[e] + out.bulk_q)
                    * (end.volume - previous_volume[e]);
                previous_bulk_pressure[e] = out.bulk_q;
                previous_volume[e] = end.volume;
                let new_ep = states[e].centroid.equiv_plastic_strain;
                plastic +=
                    mid.volume * (206. * (new_ep - ep) + 300. * (new_ep.powf(1.5) - ep.powf(1.5)));
                let s = rotate_voigt6(&rotation, &out.stress);
                states[e].centroid.stress = s;

                for n in 0..8 {
                    let b = end.grad_b[n];
                    let traction = [
                        (s[0] - out.bulk_q) * b[0] + s[3] * b[1] + s[5] * b[2],
                        s[3] * b[0] + (s[1] - out.bulk_q) * b[1] + s[4] * b[2],
                        s[5] * b[0] + s[4] * b[1] + (s[2] - out.bulk_q) * b[2],
                    ];
                    for d in 0..3 {
                        physical_force[ids[n]][d] -= end.volume * traction[d];
                    }
                }
                let density = DENSITY * brick.volume / end.volume;
                damping_geometry.push((ids, end, density));
            }
            // Damping depends on velocity. Resolve it at the same integer time
            // as the elastic force and kinetic-energy observation, rather than
            // using the incoming half-step velocity. Material history is frozen
            // during these iterations; only dissipative forces are reevaluated.
            let mut converged = false;
            for iteration in 1..=40 {
                let mut total: Vec<[f64; 3]> = physical_force
                    .iter()
                    .zip(&hourglass_force)
                    .map(|(a, b)| std::array::from_fn(|d| a[d] + b[d]))
                    .collect();
                let mut torque = vec![[0.; 3]; model.bodies.len()];
                for (i, body) in model.bodies.iter().enumerate() {
                    for &n in &body.secondary {
                        let arm = std::array::from_fn(|d| x[n][d] - x[body.main][d]);
                        let moment = cross(arm, total[n]);
                        for d in 0..3 {
                            total[body.main][d] += total[n][d];
                            torque[i][d] += moment[d];
                        }
                    }
                }
                let mut centered = v.clone();
                for n in 0..count {
                    if rigid[n] {
                        continue;
                    }
                    for d in 0..3 {
                        if let Some(scale) = model.prescribed[n][d] {
                            centered[n][d] = scale * 0.05 * time;
                        } else if model.mass[n] > 0. {
                            centered[n][d] += 0.5 * dt * total[n][d] / model.mass[n];
                        }
                    }
                }
                for (i, body) in model.bodies.iter().enumerate() {
                    let linear: [f64; 3] = std::array::from_fn(|d| {
                        v[body.main][d] + 0.5 * dt * total[body.main][d] / body.mass
                    });
                    let spin = omega(
                        rotations[i],
                        body.inertia,
                        std::array::from_fn(|d| angular_momentum[i][d] + 0.5 * dt * torque[i][d]),
                    );
                    centered[body.main] = linear;
                    for &n in &body.secondary {
                        let arm = std::array::from_fn(|d| x[n][d] - x[body.main][d]);
                        let rotational = cross(spin, arm);
                        centered[n] = std::array::from_fn(|d| linear[d] + rotational[d]);
                    }
                }
                let mut next = vec![[0.; 3]; count];
                let mut power = 0.;
                for (ids, geometry, rho) in &damping_geometry {
                    let velocities = std::array::from_fn(|i| centered[ids[i / 3]][i % 3]);
                    let (hg, power_element) =
                        solid_hourglass(geometry, &velocities, *rho, sound_speed);
                    power += power_element;
                    for n in 0..8 {
                        for d in 0..3 {
                            next[ids[n]][d] -= hg[3 * n + d];
                        }
                    }
                }
                let scale = next.iter().flatten().map(|f| f.abs()).fold(1., f64::max);
                let defect = next
                    .iter()
                    .flatten()
                    .zip(hourglass_force.iter().flatten())
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0., f64::max);
                if !power.is_finite() || !defect.is_finite() {
                    return Err("nonfinite centered damping solve".into());
                }
                hourglass_force = next;
                if defect <= 1e-12 {
                    hourglass += 0.5 * dt * (previous_hg_power + power);
                    previous_hg_power = power;
                    damping_defect = damping_defect.max(defect);
                    damping_iterations = damping_iterations.max(iteration);
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(format!("centered damping did not converge at {time}"));
            }
            // Audit before rigid aggregation: every element force is conjugate
            // to its own original nodal increment, including rigid secondaries.
            for n in 0..count {
                for d in 0..3 {
                    let delta = x[n][d] - previous_x[n][d];
                    physical_force_work -=
                        0.5 * (previous_physical_force[n][d] + physical_force[n][d]) * delta;
                    hourglass_force_work -=
                        0.5 * (previous_hourglass_force[n][d] + hourglass_force[n][d]) * delta;
                }
            }
        }
        for n in 0..count {
            for d in 0..3 {
                force[n][d] = physical_force[n][d] + hourglass_force[n][d];
            }
        }
        previous_physical_force = physical_force;
        previous_hourglass_force = hourglass_force;
        let mut torques = vec![[0.; 3]; model.bodies.len()];
        for (i, body) in model.bodies.iter().enumerate() {
            for &n in &body.secondary {
                let arm = std::array::from_fn(|d| x[n][d] - x[body.main][d]);
                let torque = cross(arm, force[n]);
                for d in 0..3 {
                    force[body.main][d] += force[n][d];
                    torques[i][d] += torque[d];
                }
            }
        }
        // Original ramp velocity v=.05*t, with exact displacement .025*t^2.
        let imposed = 0.05 * time;
        let mut power = 0.;
        let mut imposed_ke = 0.;
        for n in 0..count {
            for d in 0..3 {
                if let Some(scale) = model.prescribed[n][d] {
                    let speed = scale * imposed;
                    power -= force[n][d] * speed;
                    imposed_ke += 0.5 * model.mass[n] * speed * speed;
                }
            }
        }
        if step > 0 {
            work += 0.5 * dt * (power + previous_power);
        }
        previous_power = power;
        if time + 1e-12 >= next_output || step == steps {
            let mut kinetic = 0.;
            let mut rotation_energy = 0.;
            let mut momentum = [0.; 3];
            for n in 0..count {
                if rigid[n] {
                    continue;
                }
                for (d, component) in momentum.iter_mut().enumerate() {
                    let speed = if let Some(scale) = model.prescribed[n][d] {
                        scale * imposed
                    } else if model.mass[n] > 0. {
                        v[n][d] + 0.5 * dt * force[n][d] / model.mass[n]
                    } else {
                        v[n][d]
                    };
                    kinetic += 0.5 * model.mass[n] * speed * speed;
                    *component += model.mass[n] * speed;
                }
            }
            let mut rigid_error: f64 = 0.;
            for (i, body) in model.bodies.iter().enumerate() {
                for (d, component) in momentum.iter_mut().enumerate() {
                    let speed = v[body.main][d] + 0.5 * dt * force[body.main][d] / body.mass;
                    kinetic += 0.5 * body.mass * speed * speed;
                    *component += body.mass * speed;
                }
                let centered =
                    std::array::from_fn(|d| angular_momentum[i][d] + 0.5 * dt * torques[i][d]);
                let w = omega(rotations[i], body.inertia, centered);
                rotation_energy += 0.5 * (0..3).map(|d| w[d] * centered[d]).sum::<f64>();
                for &n in &body.secondary {
                    let arm = apply(
                        rotations[i],
                        std::array::from_fn(|d| model.nodes[n][d] - body.center[d]),
                    );
                    for d in 0..3 {
                        rigid_error = rigid_error.max((x[n][d] - x[body.main][d] - arm[d]).abs());
                    }
                }
            }
            let external = work + imposed_ke;
            samples.push(Sample {
                time,
                internal,
                plastic,
                hourglass,
                kinetic,
                rotation: rotation_energy,
                external,
                momentum,
                balance: internal + hourglass + kinetic + rotation_energy - external,
                rigid_error,
                work_audit: WorkAudit {
                    damping_defect,
                    damping_iterations,
                    physical: physical_force_work,
                    hourglass: hourglass_force_work,
                    balance: physical_force_work + hourglass_force_work + kinetic + rotation_energy
                        - external,
                },
                displacement: (0..count)
                    .map(|n| std::array::from_fn(|d| x[n][d] - model.nodes[n][d]))
                    .collect(),
            });
            next_output += output;
        }
        if step == steps {
            break;
        }
        previous_x.clone_from(&x);
        for n in 0..count {
            if rigid[n] {
                continue;
            }
            for d in 0..3 {
                if let Some(scale) = model.prescribed[n][d] {
                    let target = model.nodes[n][d] + scale * 0.025 * (time + dt).powi(2);
                    v[n][d] = (target - x[n][d]) / dt;
                    x[n][d] = target;
                } else if model.mass[n] > 0. {
                    v[n][d] += dt * if step == 0 { 0.5 } else { 1. } * force[n][d] / model.mass[n];
                    x[n][d] += dt * v[n][d];
                }
            }
        }
        for (i, body) in model.bodies.iter().enumerate() {
            for d in 0..3 {
                v[body.main][d] +=
                    dt * if step == 0 { 0.5 } else { 1. } * force[body.main][d] / body.mass;
                x[body.main][d] += dt * v[body.main][d];
                angular_momentum[i][d] += dt * if step == 0 { 0.5 } else { 1. } * torques[i][d];
            }
            let mut w = omega(rotations[i], body.inertia, angular_momentum[i]);
            for _ in 0..3 {
                let mid = multiply(increment(w, 0.5 * dt), rotations[i]);
                w = omega(mid, body.inertia, angular_momentum[i]);
            }
            rotations[i] = multiply(increment(w, dt), rotations[i]);
            for &n in &body.secondary {
                let arm = apply(
                    rotations[i],
                    std::array::from_fn(|d| model.nodes[n][d] - body.center[d]),
                );
                for d in 0..3 {
                    x[n][d] = x[body.main][d] + arm[d];
                    v[n][d] = (x[n][d] - previous_x[n][d]) / dt;
                }
            }
        }
        if !x.iter().chain(&v).flatten().all(|v| v.is_finite()) {
            return Err(format!("nonfinite native state at step {step}"));
        }
    }
    Ok(samples)
}
