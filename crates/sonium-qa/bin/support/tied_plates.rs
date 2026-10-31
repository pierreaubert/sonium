//! Full deformable two-plate TYPE2 spot-tie development model.
//!
//! Retains all ten original Q4 shells, eighteen nodes and six spring modes.
//! This is an unverified development solver; history mapping and convergence
//! must pass before a native parity gate can be registered.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::{
    contact::spot_tie::QuadSpotTie,
    shell::{
        crash::Q4CrashGeom,
        global_plasticity::{GlobalShellPlasticity, GlobalShellState},
    },
};

pub const END: f64 = 0.501;
const E: f64 = 210000.;
const NU: f64 = 0.3;
const RHO: f64 = 7.8e-6;
const XY: [[f64; 2]; 9] = [
    [0., 0.],
    [100., 0.],
    [30., 30.],
    [70., 30.],
    [50., 50.],
    [30., 70.],
    [70., 70.],
    [0., 100.],
    [100., 100.],
];
const ELEMENTS: [[usize; 4]; 5] = [
    [0, 1, 3, 2],
    [2, 3, 6, 5],
    [0, 2, 5, 7],
    [5, 6, 8, 7],
    [1, 8, 6, 3],
];
const TIE_NODES: [usize; 4] = [2, 3, 6, 5];

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: [[f64; 3]; 18],
    pub velocity: [[f64; 6]; 18],
    pub internal: [f64; 2],
    pub hourglass: [f64; 2],
    pub kinetic: [f64; 3],
    pub rotation: [f64; 3],
    pub momentum: [[f64; 3]; 3],
    pub spring_deformation: [f64; 6],
    pub spring_force: [f64; 6],
    pub spring_energy: f64,
    pub interface_impulse: [[f64; 6]; 2],
    pub added_mass: f64,
    pub external_work: f64,
    pub work_residual: f64,
    pub global_kinetic: f64,
    pub global_rotation: f64,
    pub global_momentum: [f64; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|d| a[d] * b[d]).sum()
}
fn local(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    [dot(g.ex, v), dot(g.ey, v), dot(g.ez, v)]
}
fn global(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| g.ex[d] * v[0] + g.ey[d] * v[1] + g.ez[d] * v[2])
}

// Retain increments smaller than an absolute coordinate's floating-point ULP.
// Fine timestep runs otherwise accumulate geometry drift and artificial moments.
fn compensated_add(value: &mut f64, correction: &mut f64, increment: f64) {
    let adjusted = increment - *correction;
    let next = *value + adjusted;
    *correction = (next - *value) - adjusted;
    *value = next;
}

fn applied_load(node: usize, component: usize) -> f64 {
    if component == 2 && [0, 1, 7, 8].contains(&(node % 9)) {
        if node < 9 { -5. } else { 5. }
    } else {
        0.
    }
}

// Integrate elastic modal work with the average force over the increment.
// Endpoint force remains the force used by the explicit equations of motion.
fn advance_hourglass_mode(
    elastic_force: &mut f64,
    stiffness: f64,
    quadratic: f64,
    speed: f64,
    dt: f64,
) -> (f64, f64) {
    let previous = *elastic_force;
    *elastic_force += stiffness * dt * speed;
    let viscous = quadratic * speed.abs() * speed;
    let work = (0.5 * (previous + *elastic_force) + viscous) * speed * dt;
    (*elastic_force + viscous, work)
}

/// Integrate the complete original fixture, without reading reference responses.
///
/// # Errors
/// Rejects invalid intervals, degenerate geometry and nonfinite dynamics.
pub fn solve(dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0. || !output_interval.is_finite() || output_interval < dt {
        return Err("invalid tied-plate intervals".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (output_interval / dt).round() as usize;
    if steps == 0
        || (steps as f64 * dt - END).abs() > 1e-12
        || (stride as f64 * dt - output_interval).abs() > 1e-12
    {
        return Err("tied-plate intervals must divide duration".into());
    }
    let reference: [[f64; 3]; 18] =
        std::array::from_fn(|n| [XY[n % 9][0], XY[n % 9][1], if n < 9 { -5. } else { 0. }]);
    let mut x = reference;
    let mut v = [[0.; 6]; 18];
    let mut x_correction = [[0.; 3]; 18];
    let mut v_correction = [[0.; 6]; 18];
    let mut spring_correction = [0.; 3];
    let mut physical_mass = [[0.; 6]; 18];
    for plate in 0..2 {
        for nodes in ELEMENTS {
            let g =
                Q4CrashGeom::from_corners_convected_v4(nodes.map(|n| reference[9 * plate + n]), 1.)
                    .map_err(|e| e.to_string())?;
            let m = g.lumped_masses(RHO);
            for n in 0..4 {
                for d in 0..6 {
                    physical_mass[9 * plate + nodes[n]][d] +=
                        m[6 * n + d] + if d >= 3 { m[6 * n] * g.area / 9. } else { 0. };
                }
            }
        }
    }
    for n in [4, 13] {
        physical_mass[n] = [0.0005; 6];
    }
    // LAW1 is the elastic branch of the same global section: unreachable yield.
    let material = GlobalShellPlasticity::new(E, NU, 1., 1e30, 0., 1., 1e30)?;
    let mut states = [GlobalShellState::default(); 10];
    let mut hg_force = [[0.; 3]; 10];
    let mut internal = [0.; 2];
    let mut hourglass = [0.; 2];
    let mut external_work = 0.;
    let mut spring_deformation = [0.; 6];
    let mut spring_force = [0.; 6];
    let mut interface_impulse = [[0.; 6]; 2];
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
        let mut mass = physical_mass;
        let mut added_mass = 0.;
        let mut ties = Vec::with_capacity(2);
        for plate in 0..2 {
            let nodes = TIE_NODES.map(|n| 9 * plate + n);
            let slave = 9 * plate + 4;
            // Both original secondary points are at their master centroids.
            x[slave] = std::array::from_fn(|d| nodes.iter().map(|n| 0.25 * x[*n][d]).sum());
            let tie = QuadSpotTie::new(nodes.map(|n| x[n]), x[slave])?;
            v[slave] = tie.recover_velocity(nodes.map(|n| [v[n][0], v[n][1], v[n][2]]))?;
            let transfer = tie.lumped_mass(0.0005, 0.0005)?;
            for n in nodes {
                for d in 0..3 {
                    mass[n][d] += transfer.per_master;
                }
            }
            mass[slave] = [0.; 6];
            added_mass += transfer.added_mass;
            ties.push(tie);
        }
        for d in 0..3 {
            spring_deformation[d] = x[13][d] - x[4][d] - (reference[13][d] - reference[4][d]);
        }
        for d in 0..6 {
            spring_force[d] = spring_deformation[d] * if d < 3 { 10000. } else { 100000. };
        }
        let spring_energy = 0.5
            * (0..6)
                .map(|d| spring_force[d] * spring_deformation[d])
                .sum::<f64>();
        let mut force = [[0.; 6]; 18];
        for plate in 0..2 {
            for (element, nodes) in ELEMENTS.into_iter().enumerate() {
                let id = 5 * plate + element;
                let nodes = nodes.map(|n| 9 * plate + n);
                let g = Q4CrashGeom::from_corners_convected_v4(nodes.map(|n| x[n]), 1.)
                    .map_err(|e| e.to_string())?;
                // v is the midpoint velocity of the completed drift. Evaluate
                // its strain increment and volume work at that same midpoint;
                // end geometry is retained below for the force divergence.
                let midpoint = Q4CrashGeom::from_corners_convected_v4(
                    nodes.map(|n| std::array::from_fn(|d| x[n][d] - 0.5 * dt * v[n][d])),
                    1.,
                )
                .map_err(|e| e.to_string())?;
                let mut lv = [0.; 24];
                let mut midpoint_velocity = [0.; 24];
                for n in 0..4 {
                    for block in 0..2 {
                        let vector = local(
                            &g,
                            std::array::from_fn(|d| {
                                v[nodes[n]][3 * block + d]
                                    - if block == 0 { v[nodes[0]][d] } else { 0. }
                            }),
                        );
                        lv[6 * n + 3 * block..6 * n + 3 * block + 3].copy_from_slice(&vector);
                        let vector = local(
                            &midpoint,
                            std::array::from_fn(|d| {
                                v[nodes[n]][3 * block + d]
                                    - if block == 0 { v[nodes[0]][d] } else { 0. }
                            }),
                        );
                        midpoint_velocity[6 * n + 3 * block..6 * n + 3 * block + 3]
                            .copy_from_slice(&vector);
                    }
                }
                let mut membrane = [0.; 3];
                let mut curvature = [0.; 3];
                let mut shear = [0.; 2];
                for n in 0..4 {
                    for row in 0..3 {
                        membrane[row] += dt
                            * (midpoint.membrane_b[8 * row + 2 * n] * midpoint_velocity[6 * n]
                                + midpoint.membrane_b[8 * row + 2 * n + 1]
                                    * midpoint_velocity[6 * n + 1]);
                        for d in 0..3 {
                            curvature[row] += dt
                                * midpoint.bending_b[12 * row + 3 * n + d]
                                * midpoint_velocity[6 * n + 2 + d];
                        }
                    }
                    for row in 0..2 {
                        for d in 0..3 {
                            shear[row] += dt
                                * midpoint.shear_b[12 * row + 3 * n + d]
                                * midpoint_velocity[6 * n + 2 + d];
                        }
                    }
                }
                let previous = states[id];
                let result = material.update(&mut states[id], membrane, curvature, shear)?;
                internal[plate] += midpoint.area
                    * (states[id].membrane_work + states[id].bending_work
                        - previous.membrane_work
                        - previous.bending_work);
                let mut f = [0.; 24];
                for n in 0..4 {
                    for row in 0..3 {
                        f[6 * n] += g.area * g.membrane_b[8 * row + 2 * n] * result.membrane[row];
                        f[6 * n + 1] +=
                            g.area * g.membrane_b[8 * row + 2 * n + 1] * result.membrane[row];
                        for d in 0..3 {
                            f[6 * n + 2 + d] +=
                                g.area * g.bending_b[12 * row + 3 * n + d] * result.bending[row];
                        }
                    }
                    for row in 0..2 {
                        for d in 0..3 {
                            f[6 * n + 2 + d] +=
                                g.area * g.shear_b[12 * row + 3 * n + d] * result.shear[row];
                        }
                    }
                }
                // CHVIS3 defaults: Hm=Hf=Hr=.01, HELAS=HVISC=.5,
                // HVLIN=0. Translational modes use the orthogonalized pattern.
                let shear_factor = (5. / 6.) / (3. * (1. + NU));
                let px1 = g.area * g.membrane_b[0];
                let px2 = g.area * g.membrane_b[2];
                let py1 = g.area * g.membrane_b[9];
                let py2 = g.area * g.membrane_b[11];
                let stiffness = [
                    0.00125 * E,
                    0.00125 * E,
                    0.00125 * E * shear_factor / (px1 * px1 + px2 * px2 + py1 * py1 + py2 * py2),
                ];
                let quadratic = [
                    0.125 * RHO * g.area.sqrt(),
                    0.125 * RHO * g.area.sqrt(),
                    0.125 * RHO * shear_factor.sqrt(),
                    0.125 * RHO * 0.072169 * g.area,
                    0.125 * RHO * 0.072169 * g.area,
                ];
                for d in 0..5 {
                    let pattern = if d < 3 { g.gamma } else { [1., -1., 1., -1.] };
                    let speed: f64 = (0..4).map(|n| pattern[n] * lv[6 * n + d]).sum();
                    let (modal, work) = if d < 3 {
                        advance_hourglass_mode(
                            &mut hg_force[id][d],
                            stiffness[d],
                            quadratic[d],
                            speed,
                            dt,
                        )
                    } else {
                        let modal = quadratic[d] * speed.abs() * speed;
                        (modal, modal * speed * dt)
                    };
                    hourglass[plate] += work;
                    for n in 0..4 {
                        f[6 * n + d] += pattern[n] * modal;
                    }
                }
                for n in 0..4 {
                    for block in 0..2 {
                        let vector = global(&g, std::array::from_fn(|d| f[6 * n + 3 * block + d]));
                        for d in 0..3 {
                            force[nodes[n]][3 * block + d] -= vector[d];
                        }
                    }
                }
            }
        }
        for plate in 0..2 {
            let sign = if plate == 0 { 1. } else { -1. };
            let load = std::array::from_fn(|d| sign * spring_force[d]);
            let moment = std::array::from_fn(|d| sign * spring_force[3 + d]);
            let distributed = ties[plate].transfer_force(load, moment)?;
            for (i, n) in TIE_NODES.into_iter().enumerate() {
                for d in 0..3 {
                    force[9 * plate + n][d] += distributed[i][d];
                }
            }
            for d in 0..6 {
                interface_impulse[plate][d] += sign * spring_force[d] * dt;
            }
        }
        // Velocity is staggered at t-dt/2. Global energies use its centered
        // value at t, after the constitutive update for the completed drift.
        let mut centered = v;
        if step > 0 {
            for n in 0..18 {
                if n % 9 == 4 {
                    continue;
                }
                for d in 0..6 {
                    centered[n][d] += 0.5 * dt * (force[n][d] + applied_load(n, d)) / mass[n][d];
                }
            }
            for plate in 0..2 {
                centered[9 * plate + 4] = ties[plate].recover_velocity(TIE_NODES.map(|n| {
                    [
                        centered[9 * plate + n][0],
                        centered[9 * plate + n][1],
                        centered[9 * plate + n][2],
                    ]
                }))?;
            }
        }
        if step % stride == 0 || step == steps {
            let mut kinetic = [0.; 3];
            let mut rotation = [0.; 3];
            let mut momentum = [[0.; 3]; 3];
            for n in 0..18 {
                let part = if n % 9 == 4 { 2 } else { n / 9 };
                for d in 0..6 {
                    if d < 3 {
                        kinetic[part] += 0.5 * physical_mass[n][d] * centered[n][d].powi(2);
                        momentum[part][d] += physical_mass[n][d] * centered[n][d];
                    } else {
                        rotation[part] += 0.5 * physical_mass[n][d] * centered[n][d].powi(2);
                    }
                }
            }
            // Report source-compatible lumped kinetic energy independently
            // from the physical part masses, which include the spring inertia.
            let lumped_ke: f64 = (0..18)
                .flat_map(|n| (0..6).map(move |d| (n, d)))
                .map(|(n, d)| 0.5 * mass[n][d] * centered[n][d].powi(2))
                .sum();
            let work_residual = lumped_ke
                + internal.iter().sum::<f64>()
                + hourglass.iter().sum::<f64>()
                + spring_energy
                - external_work;
            let global_kinetic: f64 = (0..18)
                .map(|n| {
                    (0..3)
                        .map(|d| 0.5 * mass[n][d] * centered[n][d].powi(2))
                        .sum::<f64>()
                })
                .sum();
            let global_momentum =
                std::array::from_fn(|d| (0..18).map(|n| mass[n][d] * centered[n][d]).sum());
            samples.push(Sample {
                time,
                displacement: std::array::from_fn(|n| {
                    std::array::from_fn(|d| x[n][d] - reference[n][d])
                }),
                velocity: v,
                internal,
                hourglass,
                kinetic,
                rotation,
                momentum,
                spring_deformation,
                spring_force,
                spring_energy,
                interface_impulse,
                added_mass,
                external_work,
                work_residual,
                global_kinetic,
                global_rotation: lumped_ke - global_kinetic,
                global_momentum,
            });
        }
        if step == steps {
            break;
        }
        for n in 0..18 {
            if n % 9 == 4 {
                continue;
            }
            for d in 0..6 {
                let applied = applied_load(n, d);
                let kick = if step == 0 { 0.5 * dt } else { dt };
                compensated_add(
                    &mut v[n][d],
                    &mut v_correction[n][d],
                    kick * (force[n][d] + applied) / mass[n][d],
                );
                // Constant original loads: integrate work over the actual drift.
                external_work += applied * v[n][d] * dt;
            }
        }
        for plate in 0..2 {
            v[9 * plate + 4] = ties[plate].recover_velocity(TIE_NODES.map(|n| {
                [
                    v[9 * plate + n][0],
                    v[9 * plate + n][1],
                    v[9 * plate + n][2],
                ]
            }))?;
        }
        for d in 0..3 {
            compensated_add(
                &mut spring_deformation[d + 3],
                &mut spring_correction[d],
                dt * (v[13][d + 3] - v[4][d + 3]),
            );
        }
        for n in 0..18 {
            if n % 9 != 4 {
                for d in 0..3 {
                    compensated_add(&mut x[n][d], &mut x_correction[n][d], dt * v[n][d]);
                }
            }
        }
        if !x
            .iter()
            .flatten()
            .chain(v.iter().flatten())
            .all(|x| x.is_finite())
        {
            return Err(format!("nonfinite tied-plate state at {time}"));
        }
    }
    Ok(samples)
}

impl Sample {
    /// Map original physical history channels; unknown channels remain unmapped.
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(tail) = name.strip_prefix("PLREGD00_th_nodes ") {
            let (id, index) = tail.split_once(" ~")?;
            let id = id.parse::<usize>().ok()?;
            let n = if (1..=9).contains(&id) {
                id - 1
            } else if (11..=19).contains(&id) {
                id - 2
            } else {
                return None;
            };
            let index = index.parse::<usize>().ok()?;
            return match index {
                1..=3 => Some(self.displacement[n][index - 1]),
                4..=6 => Some(self.velocity[n][index - 4]),
                _ => None,
            };
        }
        if let Some(tail) = name.strip_prefix("Part number ") {
            let (part, field) = tail.split_once(' ')?;
            let p = part.parse::<usize>().ok()?.checked_sub(1)?;
            if p >= 2 {
                return None;
            }
            return Some(match field {
                "IE" => self.internal[p],
                "KE" => self.kinetic[p],
                "HE" => self.hourglass[p],
                "MASS" => 0.078,
                "XMOM" => self.momentum[p][0],
                "YMOM" => self.momentum[p][1],
                "ZMOM" => self.momentum[p][2],
                "ERODED" | "HEAT" => 0.,
                _ => return None,
            });
        }
        for (p, prefix) in ["Interfaces 1 soudure ~", "Interfaces 11 soudure_2 ~"]
            .iter()
            .enumerate()
        {
            if let Some(index) = name.strip_prefix(prefix) {
                return self.interface_impulse[p]
                    .get(index.parse::<usize>().ok()?.checked_sub(1)?)
                    .copied();
            }
        }
        if let Some(index) = name.strip_prefix("PLREGD00_th_Spring 1 PLREGD00_th_Spring ~") {
            let index = index.parse::<usize>().ok()?;
            // Original spring local x is the initial +Z axis. Its remaining
            // transverse axes are +X,+Y; equal stiffnesses retain all modes.
            let axes = [2, 0, 1, 5, 3, 4];
            return Some(match index {
                1 => 1.,
                2..=7 => self.spring_force[axes[index - 2]],
                8..=13 => self.spring_deformation[axes[index - 8]],
                14 => self.spring_energy,
                15 => ((self.displacement[13][0] - self.displacement[4][0]).powi(2)
                    + (self.displacement[13][1] - self.displacement[4][1]).powi(2)
                    + (5. + self.displacement[13][2] - self.displacement[4][2]).powi(2))
                .sqrt(),
                _ => return None,
            });
        }
        Some(match name {
            "INTERNAL ENERGY" => self.internal.iter().sum::<f64>() + self.spring_energy,
            "SPRING ENERGY" => self.spring_energy,
            "HOURGLASS ENERGY" => self.hourglass.iter().sum(),
            "KINETIC ENERGY" => self.global_kinetic,
            "ROTATION ENERGY" => self.global_rotation,
            "EXTERNAL WORK" => self.external_work,
            "NO NAME" => self.work_residual,
            "X-MOMENTUM" => self.global_momentum[0],
            "Y-MOMENTUM" => self.global_momentum[1],
            "Z-MOMENTUM" => self.global_momentum[2],
            "MASS" => 0.157 + self.added_mass,
            "ADDED MASS" => self.added_mass,
            "PERCENTAGE ADDED MASS" => 100. * self.added_mass / 0.157,
            "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "PLASTIC WORK"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS" => 0.,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn elastic_hourglass_cycle_recovers_energy_and_only_viscosity_dissipates() {
        let mut force = 0.;
        let mut displacement = 0.;
        let mut work = 0.;
        let mut dissipated = 0.;
        let stiffness = 37.;
        let quadratic = 0.2;
        let dt = 0.125;
        for speed in [2., -0.5, 3., -1., -3.5] {
            let (modal, increment) =
                advance_hourglass_mode(&mut force, stiffness, quadratic, speed, dt);
            displacement += dt * speed;
            work += increment;
            dissipated += quadratic * speed.abs().powi(3) * dt;
            assert!(
                (modal - stiffness * displacement - quadratic * speed.abs() * speed).abs() < 1e-13
            );
            assert!((work - dissipated - 0.5 * stiffness * displacement.powi(2)).abs() < 1e-13);
        }
        assert_eq!(displacement, 0.);
        assert_eq!(force, 0.);
        assert!(dissipated > 0.);
        assert!((work - dissipated).abs() < 1e-13);
    }
    #[test]
    fn original_plates_balance_momentum_and_keep_spot_kinematics() {
        let samples = solve(1e-5, 0.001).unwrap();
        assert_eq!(samples.last().unwrap().time, END);
        assert!((samples[0].added_mass - 2.5e-6).abs() < 1e-18);
        for s in &samples {
            for d in 0..3 {
                assert!(s.momentum.iter().map(|p| p[d]).sum::<f64>().abs() < 1e-8);
            }
            for plate in 0..2 {
                for d in 0..3 {
                    let mean: f64 = TIE_NODES
                        .iter()
                        .map(|n| 0.25 * s.displacement[9 * plate + n][d])
                        .sum();
                    assert!((mean - s.displacement[9 * plate + 4][d]).abs() < 1e-12);
                }
            }
        }
        assert!(samples.last().unwrap().internal[0] > 0.);
        let work_scale = samples
            .iter()
            .map(|s| s.external_work.abs())
            .fold(0., f64::max);
        let residual = samples
            .iter()
            .map(|s| s.work_residual.abs())
            .fold(0., f64::max);
        assert!(
            residual < 1e-4 * work_scale,
            "inconsistent energy epochs: {residual} / {work_scale}"
        );
        assert!(solve(f64::NAN, 0.001).is_err());
    }
}
