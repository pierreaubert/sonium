//! Full spatial shell dynamics for the original ACCELEROMETRES deck.
//!
//! This diagnostic retains all original nodes, five material points per shell,
//! six nodal degrees of freedom, rigid grips, and the complete loading interval.
//! Numerical parity is established separately; completing a trajectory is insufficient.

// Rust guideline compliant 2026-02-21
#[path = "shell_hourglass.rs"]
mod shell_hourglass;
use super::{native::Model, observation::Accelerometer};
use sonium_fem::physics::solid::{
    plasticity::law_metals::Law36State,
    shell::crash::{
        DefShell, ElasticShearHook, HourglassParams, LayerStates, Q4CrashGeom, ShellResultants,
        q4_crash_forces,
    },
};
use std::collections::BTreeMap;

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub node_ids: Vec<usize>,
    pub displacement: Vec<[f64; 6]>,
    pub velocity: Vec<[f64; 6]>,
    pub internal: f64,
    pub kinetic: f64,
    pub rotation: f64,
    pub hourglass: f64,
    pub plastic: f64,
    pub external: f64,
    pub balance: f64,
    pub mass: f64,
    pub momentum: [f64; 3],
    pub accelerometer: [f64; 3],
    pub shells: BTreeMap<usize, [f64; 11]>,
    pub rigid: BTreeMap<usize, [f64; 9]>,
}

impl Sample {
    /// Maps original output names; unknown observations are rejected.
    pub fn channel(&self, name: &str) -> Option<f64> {
        let global = match name {
            "INTERNAL ENERGY" => self.internal,
            "KINETIC ENERGY" => self.kinetic,
            "ROTATION ENERGY" => self.rotation,
            "HOURGLASS ENERGY" => self.hourglass,
            "PLASTIC WORK" => self.plastic,
            "EXTERNAL WORK" => self.external,
            "NO NAME" => self.balance,
            "MASS" => self.mass,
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
            _ => {
                let (prefix, slot) = name.rsplit_once('~')?;
                let slot = slot.parse::<usize>().ok()?.checked_sub(1)?;
                if prefix == "ACCELEROMETER 9 ACCEL No.: 9 " {
                    return self.accelerometer.get(slot).copied();
                }
                for (&id, values) in &self.shells {
                    if prefix == format!("NULL {id} TH-SHELL: {id} ") {
                        return values.get(slot).copied();
                    }
                }
                for (&id, values) in &self.rigid {
                    if prefix
                        == format!(
                            "TIME HISTORY OF RIGID BODIES {id} RIGID BODY PRIMARY NODE {id} "
                        )
                    {
                        return values.get(slot).copied();
                    }
                    if prefix == format!("TIME HISTORY OF NODES {id} TH-NODE: {id} ") && slot < 6 {
                        let n = self.node_ids.iter().position(|n| *n == id)?;
                        return Some(if slot < 3 {
                            self.displacement[n][slot]
                        } else {
                            self.velocity[n][slot - 3]
                        });
                    }
                }
                return None;
            }
        };
        Some(global)
    }
}

fn local(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    [g.ex, g.ey, g.ez].map(|axis| (0..3).map(|d| axis[d] * v[d]).sum())
}
fn global(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| g.ex[d] * v[0] + g.ey[d] * v[1] + g.ez[d] * v[2])
}

/// Evolves the complete original mesh and preserves every requested history.
///
/// # Errors
/// Rejects invalid steps, unstable/nonfinite trajectories, and failed material updates.
pub fn solve(model: &Model, max_dt: f64, output_dt: f64) -> Result<Vec<Sample>, String> {
    if !max_dt.is_finite()
        || max_dt <= 0.
        || !output_dt.is_finite()
        || output_dt <= 0.
        || model.end / max_dt > 1e7
    {
        return Err("invalid full-shell integration interval".into());
    }
    let steps = (model.end / max_dt).ceil() as usize;
    let dt = model.end / steps as f64;
    let material = model.material.native()?;
    let def = DefShell::from_flags(4, 2, 1, 1, 1, 2).map_err(|e| e.to_string())?;
    let shear = ElasticShearHook::new(model.material.young / (2. * (1. + model.material.poisson)));
    let ids: Vec<_> = model.nodes.keys().copied().collect();
    let index: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let mut reference: Vec<_> = ids.iter().map(|n| model.nodes[n]).collect();
    for g in &model.grips {
        reference[index[&g.main]] = g.center;
    }
    let mass: Vec<_> = ids.iter().map(|n| model.mass[n]).collect();
    let connections: Vec<_> = model
        .shells
        .iter()
        .map(|s| s.nodes.map(|n| index[&n]))
        .collect();
    let mut owner = vec![None; ids.len()];
    for (i, g) in model.grips.iter().enumerate() {
        for n in g.secondary.iter().chain(std::iter::once(&g.main)) {
            owner[index[n]] = Some(i);
        }
    }
    let mut position = reference.clone();
    let mut displacement = vec![[0.; 6]; ids.len()];
    let mut velocity = displacement.clone();
    let mut force = displacement.clone();
    let mut physical = displacement.clone();
    let mut stabilization = displacement.clone();
    let mut layers = model
        .shells
        .iter()
        .map(|s| {
            LayerStates::new_piecewise_linear(Law36State::new(), 5, s.thickness)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut hourglass = vec![shell_hourglass::Hourglass::default(); model.shells.len()];
    let mut old_resultants = vec![ShellResultants::default(); model.shells.len()];
    let mut membrane_work = vec![0.; model.shells.len()];
    let mut bending_work = membrane_work.clone();
    let mut internal = 0.;
    let mut hg_work = 0.;
    let mut plastic = 0.;
    let mut external = 0.;
    let mut rigid_impulse = vec![[0.; 9]; model.grips.len()];
    let mut filter = Accelerometer::default();
    let mut next_output = 0.;
    let mut samples = Vec::new();
    let total_mass: f64 = mass.iter().map(|m| m[0]).sum();
    for step in 0..=steps {
        let time = (step as f64 * dt).min(model.end);
        if time + dt * 1e-6 >= next_output || step == steps {
            let kinetic: f64 = velocity
                .iter()
                .zip(&mass)
                .map(|(v, m)| (0..3).map(|d| 0.5 * m[d] * v[d] * v[d]).sum::<f64>())
                .sum();
            let rotation: f64 = velocity
                .iter()
                .zip(&mass)
                .map(|(v, m)| (3..6).map(|d| 0.5 * m[d] * v[d] * v[d]).sum::<f64>())
                .sum();
            let momentum =
                std::array::from_fn(|d| velocity.iter().zip(&mass).map(|(v, m)| m[d] * v[d]).sum());
            let shells = model
                .observed_shells
                .iter()
                .map(|id| {
                    let i = model.shells.iter().position(|s| s.id == *id).unwrap();
                    let l = &layers[i];
                    let mut v = [0.; 11];
                    for (s, p) in l.states.iter().zip(&l.points) {
                        for (a, d) in [0, 1, 3].into_iter().enumerate() {
                            v[a] += p.weight * s.stress[d] / model.shells[i].thickness;
                            v[a + 3] +=
                                p.moment_weight * s.stress[d] / model.shells[i].thickness.powi(2);
                        }
                    }
                    v[6] = membrane_work[i];
                    v[7] = bending_work[i];
                    v[8] = if l.states.iter().all(|s| s.deleted) {
                        0.
                    } else {
                        1.
                    };
                    v[9] = l
                        .states
                        .iter()
                        .map(|s| s.equiv_plastic_strain)
                        .fold(f64::INFINITY, f64::min);
                    v[10] = l
                        .states
                        .iter()
                        .map(|s| s.equiv_plastic_strain)
                        .fold(0., f64::max);
                    (*id, v)
                })
                .collect();
            let rigid = model
                .grips
                .iter()
                .enumerate()
                .map(|(i, g)| (g.main, rigid_impulse[i]))
                .collect();
            let balance = kinetic + rotation + internal + hg_work - external;
            if ![
                kinetic, rotation, internal, hg_work, external, plastic, balance,
            ]
            .iter()
            .all(|x| x.is_finite())
            {
                return Err(format!("nonfinite native shell trajectory at {time}"));
            }
            samples.push(Sample {
                time,
                node_ids: ids.clone(),
                displacement: displacement.clone(),
                velocity: velocity.clone(),
                internal,
                kinetic,
                rotation,
                hourglass: hg_work,
                plastic,
                external,
                balance,
                mass: total_mass,
                momentum,
                accelerometer: filter.acceleration,
                shells,
                rigid,
            });
            next_output += output_dt;
        }
        if step == steps {
            break;
        }
        let end_time = ((step + 1) as f64 * dt).min(model.end);
        let (end_v, end_u) = model.motion(end_time)?;
        let mut half = velocity.clone();
        let mut delta = displacement.clone();
        for n in 0..ids.len() {
            for d in 0..6 {
                if let Some(g) = owner[n] {
                    let target = if model.grips[g].main == 208 && d == 0 {
                        end_u
                    } else {
                        0.
                    };
                    delta[n][d] = target - displacement[n][d];
                    half[n][d] = delta[n][d] / dt;
                } else {
                    if mass[n][d] <= 0. {
                        return Err("unconstrained massless original DOF".into());
                    }
                    half[n][d] -= 0.5 * dt * force[n][d] / mass[n][d];
                    delta[n][d] = dt * half[n][d];
                }
            }
        }
        let midpoint: Vec<[f64; 3]> = position
            .iter()
            .enumerate()
            .map(|(n, p)| std::array::from_fn(|d| p[d] + 0.5 * delta[n][d]))
            .collect();
        let mut new_physical = vec![[0.; 6]; ids.len()];
        let mut new_hg = new_physical.clone();
        for (i, shell) in model.shells.iter().enumerate() {
            let nodes = connections[i];
            let g =
                Q4CrashGeom::from_corners_convected_v4(nodes.map(|n| midpoint[n]), shell.thickness)
                    .map_err(|e| format!("shell {}: {e}", shell.id))?;
            let mut v = [0.; 24];
            for (a, n) in nodes.into_iter().enumerate() {
                for block in 0..2 {
                    let lv = local(&g, std::array::from_fn(|d| half[n][3 * block + d]));
                    for d in 0..3 {
                        v[6 * a + 3 * block + d] = lv[d];
                    }
                }
            }
            let out = q4_crash_forces(
                &g,
                &mut layers[i],
                &material,
                &def,
                &[0.; 24],
                &v,
                dt,
                &HourglassParams::default(),
                &shear,
            )
            .map_err(|e| format!("shell {}: {e}", shell.id))?;
            let h = 0.01;
            let t = shell.thickness;
            let rho = model.material.density;
            let e = model.material.young;
            let factor = (5. / (18. * (1. + model.material.poisson))).sqrt();
            let diagonal = 0.25
                * ((g.local[2].0 - g.local[0].0).powi(2)
                    + (g.local[2].1 - g.local[0].1).powi(2)
                    + (g.local[3].0 - g.local[1].0).powi(2)
                    + (g.local[3].1 - g.local[1].1).powi(2));
            let km = 0.5 * e * h * t / 4.;
            let kw = 0.5 * e * h * factor * factor * t.powi(3) / (4. * diagonal);
            let qm = rho * 100. * 0.5 * h * t * g.area.sqrt() / 4.;
            let qw = rho * 100. * 0.5 * h * t * t * factor / 4.;
            let qr = shell_hourglass::rotational_quadratic(rho, h, t, g.area);
            let hg = hourglass[i].advance(&g, &v, dt, [km, km, kw], [qm, qm, qw, qr, qr]);
            let mut em = [0.; 3];
            let mut bend = [0.; 3];
            for n in 0..4 {
                for row in 0..3 {
                    em[row] += g.membrane_b[8 * row + 2 * n] * v[6 * n]
                        + g.membrane_b[8 * row + 2 * n + 1] * v[6 * n + 1];
                    for d in 0..3 {
                        bend[row] += g.bending_b[12 * row + 3 * n + d] * v[6 * n + 2 + d];
                    }
                }
            }
            for d in 0..3 {
                membrane_work[i] += 0.5
                    * dt
                    * g.area
                    * (old_resultants[i].membrane[d] + out.resultants.membrane[d])
                    * em[d];
                bending_work[i] += 0.5
                    * dt
                    * g.area
                    * (old_resultants[i].bending[d] + out.resultants.bending[d])
                    * bend[d];
            }
            old_resultants[i] = out.resultants;
            plastic += out.plastic_work_rate * dt;
            for (a, n) in nodes.into_iter().enumerate() {
                for block in 0..2 {
                    let f = global(
                        &g,
                        std::array::from_fn(|d| out.forces[6 * a + 3 * block + d]),
                    );
                    let fh = global(
                        &g,
                        std::array::from_fn(|d| hg.forces[6 * a + 3 * block + d]),
                    );
                    for d in 0..3 {
                        new_physical[n][3 * block + d] += f[d];
                        new_hg[n][3 * block + d] += fh[d];
                    }
                }
            }
        }
        // Original RBODY FS(1:6) accumulates force/moment impulses (RGBODFP),
        // rather than exposing the instantaneous force in these default slots.
        for (i, g) in model.grips.iter().enumerate() {
            for n in &g.secondary {
                let n = index[n];
                let impulse: [f64; 6] = std::array::from_fn(|d| {
                    -0.5 * dt * (force[n][d] + new_physical[n][d] + new_hg[n][d])
                });
                let arm: [f64; 3] = std::array::from_fn(|d| reference[n][d] - g.center[d]);
                for d in 0..6 {
                    rigid_impulse[i][d] += impulse[d];
                }
                rigid_impulse[i][3] += arm[1] * impulse[2] - arm[2] * impulse[1];
                rigid_impulse[i][4] += arm[2] * impulse[0] - arm[0] * impulse[2];
                rigid_impulse[i][5] += arm[0] * impulse[1] - arm[1] * impulse[0];
            }
        }
        for n in 0..ids.len() {
            for d in 0..6 {
                internal += 0.5 * (physical[n][d] + new_physical[n][d]) * delta[n][d];
                hg_work += 0.5 * (stabilization[n][d] + new_hg[n][d]) * delta[n][d];
                let next_force = new_physical[n][d] + new_hg[n][d];
                if let Some(g) = owner[n] {
                    let next_v = if model.grips[g].main == 208 && d == 0 {
                        end_v
                    } else {
                        0.
                    };
                    external += 0.5 * (force[n][d] + next_force) * delta[n][d]
                        + 0.5 * mass[n][d] * (next_v * next_v - velocity[n][d] * velocity[n][d]);
                    velocity[n][d] = next_v;
                } else {
                    velocity[n][d] = half[n][d] - 0.5 * dt * next_force / mass[n][d];
                }
                displacement[n][d] += delta[n][d];
                force[n][d] = next_force;
                if d < 3 {
                    position[n][d] = reference[n][d] + displacement[n][d];
                }
            }
        }
        physical = new_physical;
        stabilization = new_hg;
        let old_v = if step == 0 { 0. } else { model.motion(time)?.0 };
        let kick = if step == 0 { 0.5 * dt } else { dt };
        filter.advance([(end_v - old_v) / kick, 0., 0.], model.cutoff, dt, kick)?;
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_transient_intervals_fail_closed() {
        let model = Model::original().unwrap();
        for dt in [0., -1., f64::NAN, f64::INFINITY, 1e-12] {
            assert!(solve(&model, dt, 1e-4).is_err());
        }
    }

    #[test]
    fn full_duration_preserves_grips_and_impulse_balance() {
        let model = Model::original().unwrap();
        let samples = solve(&model, 1e-5, model.end / 4.).unwrap();
        let last = samples.last().unwrap();
        assert_eq!(last.time, model.end);
        assert_eq!(last.node_ids.len(), 207);
        assert_eq!(last.displacement.len(), 207);
        assert_eq!(last.velocity.len(), 207);
        assert!(last.internal > 0. && last.plastic > 0. && last.hourglass > 0.);
        assert!(last.balance.abs() / last.external < 1e-4);
        let motion = model.motion(model.end).unwrap();
        for grip in &model.grips {
            for id in grip.secondary.iter().chain(std::iter::once(&grip.main)) {
                let n = last.node_ids.iter().position(|n| n == id).unwrap();
                for d in 0..6 {
                    let u = if grip.main == 208 && d == 0 {
                        motion.1
                    } else {
                        0.
                    };
                    let v = if grip.main == 208 && d == 0 {
                        motion.0
                    } else {
                        0.
                    };
                    assert!((last.displacement[n][d] - u).abs() < 1e-12);
                    assert!((last.velocity[n][d] - v).abs() < 1e-12);
                }
            }
        }
        let free_x_momentum = last.momentum[0] - model.grips[1].mass * motion.0;
        let grip_impulse: f64 = last.rigid.values().map(|r| r[0]).sum();
        assert!((free_x_momentum + grip_impulse).abs() < 1e-11);
        assert!(last.displacement.iter().any(|u| u[1].abs() > 1e-6));
        assert!(last.channel("unknown output").is_none());
    }
}
