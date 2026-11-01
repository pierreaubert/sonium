//! Full spatial dynamics diagnostic for INTERF/INT_7/friction.
//!
//! All twelve original nodes and three shells are retained. This development
//! driver is not a parity gate: shell transport, wall integration and every
//! history still require convergence against the original external fixture.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::{
    contact::{gap_penalty::GapContactDamping, quad_gap::quad_gap_response},
    plasticity::{
        law_metals::{Law2, Law2Flow, Law2State, MaxRateEffect},
        update::StressUpdateModel,
    },
    shell::crash::{
        DefShell, HourglassParams, LayerStates, Q4CrashGeom, ShellResultants, plane_stress_step,
    },
};

#[path = "shell_law2.rs"]
mod shell_law2;
use shell_law2::ExplicitShellLaw2;

pub const END: f64 = 0.001;
const THICKNESS: f64 = 0.0045;
const E: f64 = 210000003000.;
const NU: f64 = 0.300000012;
const RHO: f64 = 8000.;
const REFERENCE: [[f64; 3]; 12] = [
    [0., 0., 0.005],
    [0.05, 0., 0.005],
    [0.05, 0.05, 0.005],
    [0., 0.05, 0.005],
    [-10., 10., 0.],
    [10., 10., 0.],
    [10., -10., 0.],
    [-10., -10., 0.],
    [0., 0., 0.3],
    [0.05, 0., 0.3],
    [0.05, 0.05, 0.3],
    [0., 0.05, 0.3],
];

/// Deck /RWALL/PLANE/1 location (ZM): positive-side nodes start above it.
const WALL_Z: f64 = 0.2995;
/// Deck /RWALL/PLANE/1 Coulomb coefficient (fric, Slide=2).
const WALL_FRICTION: f64 = 0.2;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: [[f64; 3]; 12],
    pub velocity: [[f64; 6]; 12],
    pub internal: [f64; 3],
    pub hourglass: [f64; 3],
    pub plastic_work: f64,
    pub kinetic: [f64; 3],
    pub rotation: [f64; 3],
    pub momentum: [[f64; 3]; 3],
    pub max_plastic_strain: [f64; 3],
    pub shell_history: [[f64; 11]; 3],
    pub external_work: f64,
    pub contact_elastic: f64,
    pub contact_damping: f64,
    pub contact_friction: f64,
    pub contact_geometric_work: f64,
    pub contact_interpolation_work: f64,
    pub wall_loss: f64,
    /// Signed wall work in the vendor WFEXT ledger convention (rgwalp.F):
    /// the tied tangential stop is uncredited, unlike `wall_loss`.
    pub wall_work: f64,
    pub wall_impulse: [f64; 3],
    pub interface_impulse: [f64; 3],
    pub interface_normal_impulse: [f64; 3],
    pub interface_tangential_impulse: [f64; 3],
    pub work_residual: f64,
    /// Integrator residual after separately accounting for signed contact defects.
    pub accounted_work_residual: f64,
}

fn local(g: &Q4CrashGeom, x: [f64; 3]) -> [f64; 3] {
    [dot(g.ex, x), dot(g.ey, x), dot(g.ez, x)]
}
fn global(g: &Q4CrashGeom, x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| g.ex[d] * x[0] + g.ey[d] * x[1] + g.ez[d] * x[2])
}
fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    (0..3).map(|d| x[d] * y[d]).sum()
}

fn compensated_add(value: &mut f64, correction: &mut f64, increment: f64) {
    let adjusted = increment - *correction;
    let next = *value + adjusted;
    *correction = (next - *value) - adjusted;
    *value = next;
}

// CDEFO3's selected IHBE<=1 branch followed by CSTRA3's dt/area scaling.
// This is the legacy explicit shell correction, not a generic finite-strain
// update: retain its two diagonal velocity differences and mixed component.
fn transverse_membrane_correction(g: &Q4CrashGeom, velocity: &[f64; 24], dt: f64) -> [f64; 3] {
    let px1 = g.area * g.membrane_b[0];
    let px2 = g.area * g.membrane_b[2];
    let py1 = g.area * g.membrane_b[9];
    let py2 = g.area * g.membrane_b[11];
    let v13 = velocity[2] - velocity[14];
    let v24 = velocity[8] - velocity[20];
    let bounded = |x: f64| x.abs().max(1e-20).copysign(x);
    let a = 0.25 * dt * (v13 - v24).powi(2) / bounded(py1 + py2);
    let b = 0.25 * dt * (v13 + v24).powi(2) / bounded(px2 - px1);
    [
        (px2 - px1) * a * dt / g.area,
        (py1 + py2) * b * dt / g.area,
        ((py2 - py1) * a + (px1 + px2) * b) * dt / g.area,
    ]
}

/// Integrate all original shell degrees of freedom through the full duration.
///
/// # Errors
/// Rejects invalid steps, failed constitutive updates and nonfinite dynamics.
/// The fixed-step kick/drift scheme must be refined before judging parity.
pub fn solve(dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0. || !output_interval.is_finite() || output_interval < dt {
        return Err("invalid friction integration intervals".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (output_interval / dt).round() as usize;
    if steps == 0
        || (steps as f64 * dt - END).abs() > 1e-13
        || (stride as f64 * dt - output_interval).abs() > 1e-13
    {
        return Err("friction steps must divide duration and output interval".into());
    }
    // Vendor-resolved LAW2 with the IPLA=0 radial projection at
    // NPT=3 Gauss points (linear hardening, rate/thermal terms off).
    let material = ExplicitShellLaw2 {
        law: Law2::new(
            E,
            NU,
            Law2Flow::JohnsonCook {
                a: 0.00295000011,
                b: 0.0054299999,
                n: 1.,
                c: 0.,
            },
            0.,
            0.,
            0.,
            298.,
            0.,
            0.00344999996,
            MaxRateEffect::Scaled,
            1e30,
            0.,
            1e30,
        ),
        projection: true,
        shell_rate: None,
    };
    let def = DefShell::explicit_defaults();
    let damping = GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: 1.,
        friction: 0.2,
    };
    let mut layers: Vec<LayerStates<Law2State>> = (0..3)
        .map(|_| LayerStates::new(Law2State::new(298.), 3, THICKNESS).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut previous_resultants = [ShellResultants::default(); 3];
    let mut shear_stress = [[0.; 2]; 3];
    let mut shell_plastic = [0.0_f64; 3];
    let mut mass = [[0.; 6]; 12];
    for part in 0..3 {
        let g = Q4CrashGeom::from_corners_convected_v4(
            std::array::from_fn(|n| REFERENCE[4 * part + n]),
            THICKNESS,
        )
        .map_err(|e| e.to_string())?;
        let m = g.lumped_masses(RHO);
        for n in 0..4 {
            for d in 0..6 {
                mass[4 * part + n][d] =
                    m[6 * n + d] + if d >= 3 { m[6 * n] * g.area / 9. } else { 0. };
            }
        }
    }
    let mut x = REFERENCE;
    let mut v = [[0.; 6]; 12];
    // Fine steps can move nodes by less than one spacing of their coordinates.
    // Retain those increments instead of losing them at each kick or drift.
    let mut x_correction = [[0.; 3]; 12];
    let mut v_correction = [[0.; 6]; 12];
    let mut internal = [0.; 3];
    let mut membrane_energy = [0.; 3];
    let mut bending_energy = [0.; 3];
    let mut hourglass = [0.; 3];
    let mut plastic_work = 0.;
    let mut external_work = 0.;
    let mut contact_damping = 0.;
    let mut contact_friction = 0.;
    let mut contact_geometric_work = 0.;
    let mut contact_interpolation_work = 0.;
    let mut wall_loss = 0.;
    let mut wall_work = 0.;
    let mut wall_impulse = [0.; 3];
    let mut interface_impulse = [0.; 3];
    let mut interface_normal_impulse = [0.; 3];
    let mut interface_tangential_impulse = [0.; 3];
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
        let mut force = [[0.; 6]; 12];
        for part in 0..3 {
            let g = Q4CrashGeom::from_corners_convected_v4(
                std::array::from_fn(|n| x[4 * part + n]),
                THICKNESS,
            )
            .map_err(|e| e.to_string())?;
            let mut lv = [0.; 24];
            let mut lu = [0.; 24];
            for n in 0..4 {
                for block in 0..2 {
                    // A uniform translation is in the exact strain/hourglass
                    // nullspace. Form differences before multiplying by B so
                    // its large common velocity cannot seed spurious stress.
                    // Director rotations must retain their absolute values
                    // because the shear strain includes their mean.
                    let a = local(
                        &g,
                        std::array::from_fn(|d| {
                            v[4 * part + n][3 * block + d]
                                - if block == 0 { v[4 * part][d] } else { 0. }
                        }),
                    );
                    lv[6 * n + 3 * block..6 * n + 3 * block + 3].copy_from_slice(&a);
                }
                lu[6 * n..6 * n + 3].copy_from_slice(&local(
                    &g,
                    std::array::from_fn(|d| x[4 * part + n][d] - REFERENCE[4 * part + n][d]),
                ));
            }
            let mut hg = HourglassParams::for_shell(
                def.formulation,
                RHO,
                (E / RHO).sqrt(),
                E / (2. * (1. + NU)),
                g.area,
                THICKNESS,
                g.char_length,
                false,
            )
            .map_err(|e| e.to_string())?;
            // Original card explicitly specifies all three coefficients 1e-15.
            // Constructor coefficients are .05; retain the supplied tiny scale.
            hg.membrane_viscous *= 1e-15 / 0.05;
            hg.bending_viscous *= 1e-15 / 0.05;
            hg.transverse_viscous *= 1e-15 / 0.05;
            hg.membrane_stiffness *= 1e-15 / 0.05;
            hg.bending_stiffness *= 1e-15 / 0.05;
            hg.transverse_stiffness *= 1e-15 / 0.05;
            let mut membrane = [0.; 3];
            let mut curvature = [0.; 3];
            let mut shear_increment = [0.; 2];
            for n in 0..4 {
                for row in 0..3 {
                    membrane[row] += dt
                        * (g.membrane_b[8 * row + 2 * n] * lv[6 * n]
                            + g.membrane_b[8 * row + 2 * n + 1] * lv[6 * n + 1]);
                    for d in 0..3 {
                        curvature[row] +=
                            dt * g.bending_b[12 * row + 3 * n + d] * lv[6 * n + 2 + d];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        shear_increment[row] +=
                            dt * g.shear_b[12 * row + 3 * n + d] * lv[6 * n + 2 + d];
                    }
                }
            }
            let correction = transverse_membrane_correction(&g, &lv, dt);
            for d in 0..3 {
                membrane[d] += correction[d];
            }
            // Layerwise NPT=3 LAW2 update (IPLA=0 projection);
            // trapezoidal resultant work densities as in the boule
            // driver, transverse shear elastic at 5/6 G.
            let previous = previous_resultants[part];
            let mut resultants = ShellResultants::default();
            let mut plastic_density = 0.;
            {
                let layer_set = &mut layers[part];
                for slot in 0..layer_set.states.len() {
                    let point = layer_set.points[slot];
                    let (update, _) = plane_stress_step(
                        &material,
                        &layer_set.states[slot],
                        &membrane,
                        &curvature,
                        point.z,
                        dt,
                        def.plasticity,
                    )
                    .map_err(|e| e.to_string())?;
                    material.commit(&mut layer_set.states[slot], &update);
                    resultants.membrane[0] += point.weight * update.stress[0];
                    resultants.membrane[1] += point.weight * update.stress[1];
                    resultants.membrane[2] += point.weight * update.stress[3];
                    resultants.bending[0] += point.moment_weight * update.stress[0];
                    resultants.bending[1] += point.moment_weight * update.stress[1];
                    resultants.bending[2] += point.moment_weight * update.stress[3];
                    let s = update.stress;
                    let q = (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                    plastic_density +=
                        point.weight * q * update.delta_equiv_plastic_strain / THICKNESS;
                    shell_plastic[part] =
                        shell_plastic[part].max(layer_set.states[slot].equiv_plastic_strain);
                }
            }
            let shear_modulus = (5. / 6.) * E / (2. * (1. + NU));
            for d in 0..2 {
                shear_stress[part][d] += shear_modulus * shear_increment[d];
            }
            resultants.shear = shear_stress[part].map(|s| s * THICKNESS);
            let trap3 = |old: [f64; 3], new: [f64; 3], inc: [f64; 3]| {
                0.5 * (0..3).map(|d| (old[d] + new[d]) * inc[d]).sum::<f64>() / THICKNESS
            };
            let d_membrane_density = trap3(previous.membrane, resultants.membrane, membrane)
                + 0.5
                    * (0..2)
                        .map(|d| (previous.shear[d] + resultants.shear[d]) * shear_increment[d])
                        .sum::<f64>()
                    / THICKNESS;
            let d_bending_density = trap3(previous.bending, resultants.bending, curvature);
            previous_resultants[part] = resultants;
            let mut local_force = [0.; 24];
            for n in 0..4 {
                for row in 0..3 {
                    local_force[6 * n] +=
                        g.area * g.membrane_b[8 * row + 2 * n] * resultants.membrane[row];
                    local_force[6 * n + 1] +=
                        g.area * g.membrane_b[8 * row + 2 * n + 1] * resultants.membrane[row];
                    for d in 0..3 {
                        local_force[6 * n + 2 + d] +=
                            g.area * g.bending_b[12 * row + 3 * n + d] * resultants.bending[row];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        local_force[6 * n + 2 + d] +=
                            g.area * g.shear_b[12 * row + 3 * n + d] * resultants.shear[row];
                    }
                }
            }
            let gamma = g.hg_vector(def.formulation);
            for d in 0..5 {
                let viscous = if d < 2 {
                    hg.membrane_viscous
                } else if d == 2 {
                    hg.transverse_viscous
                } else {
                    hg.bending_viscous
                };
                let stiffness = if d < 2 {
                    hg.membrane_stiffness
                } else if d == 2 {
                    hg.transverse_stiffness
                } else {
                    hg.bending_stiffness
                };
                let modal_v: f64 = (0..4).map(|n| gamma[n] * lv[6 * n + d]).sum();
                let modal_u: f64 = (0..4).map(|n| gamma[n] * lu[6 * n + d]).sum();
                let modal_force = viscous * modal_v + stiffness * modal_u;
                hourglass[part] += modal_force * modal_v * dt;
                for n in 0..4 {
                    local_force[6 * n + d] += gamma[n] * modal_force;
                }
            }
            let volume = g.area * THICKNESS;
            membrane_energy[part] += volume * d_membrane_density;
            bending_energy[part] += volume * d_bending_density;
            internal[part] = membrane_energy[part] + bending_energy[part];
            plastic_work += volume * plastic_density;
            for n in 0..4 {
                for block in 0..2 {
                    let f = global(
                        &g,
                        std::array::from_fn(|d| local_force[6 * n + 3 * block + d]),
                    );
                    for d in 0..3 {
                        force[4 * part + n][3 * block + d] -= f[d];
                    }
                }
            }
        }
        let mut contact_elastic = 0.;
        // Contact rates belong to the upcoming velocity update. Save them so
        // the snapshot observes current potential and completed accumulated work.
        let mut contact_work_rates = [[0.; 4]; 4];
        let mut contact_forces = [[0.; 3]; 4];
        let mut contact_normals = [[0.; 3]; 4];
        for n in 0..4 {
            if let Some(pair) = quad_gap_response(
                std::array::from_fn(|i| x[4 + i]),
                std::array::from_fn(|i| std::array::from_fn(|d| v[4 + i][d])),
                x[n],
                std::array::from_fn(|d| v[n][d]),
                mass[n][0],
                E * THICKNESS,
                THICKNESS,
                damping,
            )? {
                contact_elastic += pair.response.elastic.energy;
                contact_work_rates[n] = [
                    pair.response.normal_dissipation,
                    pair.response.friction_dissipation,
                    pair.geometric_power_defect,
                    pair.interpolation_power_defect,
                ];
                contact_forces[n] = pair.secondary_force;
                contact_normals[n] = pair.secondary_normal_force;
                for d in 0..3 {
                    force[n][d] += pair.secondary_force[d];
                    for i in 0..4 {
                        force[4 + i][d] += pair.master_forces[i][d];
                    }
                }
            }
        }
        // The constitutive update above completes the preceding drift, including
        // at END. Record its stress/work together with the current coordinates.
        if step % stride == 0 || step == steps {
            let mut kinetic = [0.; 3];
            let mut rotation = [0.; 3];
            let mut momentum = [[0.; 3]; 3];
            for n in 0..12 {
                for d in 0..6 {
                    if d < 3 {
                        kinetic[n / 4] += 0.5 * mass[n][d] * v[n][d] * v[n][d];
                        momentum[n / 4][d] += mass[n][d] * v[n][d];
                    } else {
                        rotation[n / 4] += 0.5 * mass[n][d] * v[n][d] * v[n][d];
                    }
                }
            }
            let total = kinetic
                .iter()
                .chain(rotation.iter())
                .chain(internal.iter())
                .chain(hourglass.iter())
                .sum::<f64>()
                + contact_elastic
                + contact_damping
                + contact_friction
                + wall_loss;
            samples.push(Sample {
                time,
                displacement: std::array::from_fn(|n| {
                    std::array::from_fn(|d| x[n][d] - REFERENCE[n][d])
                }),
                velocity: v,
                internal,
                hourglass,
                plastic_work,
                kinetic,
                rotation,
                momentum,
                max_plastic_strain: shell_plastic,
                shell_history: std::array::from_fn(|p| {
                    let r = previous_resultants[p];
                    [
                        r.membrane[0] / THICKNESS,
                        r.membrane[1] / THICKNESS,
                        r.membrane[2] / THICKNESS,
                        r.bending[0] / (THICKNESS * THICKNESS),
                        r.bending[1] / (THICKNESS * THICKNESS),
                        r.bending[2] / (THICKNESS * THICKNESS),
                        membrane_energy[p],
                        bending_energy[p],
                        1.,
                        shell_plastic[p],
                        shell_plastic[p],
                    ]
                }),
                external_work,
                contact_elastic,
                contact_damping,
                contact_friction,
                contact_geometric_work,
                contact_interpolation_work,
                wall_loss,
                wall_work,
                wall_impulse,
                interface_impulse,
                interface_normal_impulse,
                interface_tangential_impulse,
                work_residual: total - external_work,
                accounted_work_residual: total
                    - external_work
                    - contact_geometric_work
                    - contact_interpolation_work,
            });
        }
        if step == steps {
            break;
        }
        for n in 0..4 {
            contact_damping += contact_work_rates[n][0] * dt;
            contact_friction += contact_work_rates[n][1] * dt;
            contact_geometric_work += contact_work_rates[n][2] * dt;
            contact_interpolation_work += contact_work_rates[n][3] * dt;
            for d in 0..3 {
                interface_impulse[d] += contact_forces[n][d] * dt;
                interface_normal_impulse[d] += contact_normals[n][d] * dt;
                interface_tangential_impulse[d] +=
                    (contact_forces[n][d] - contact_normals[n][d]) * dt;
            }
        }
        let load = [(time + 0.5 * dt) * 1e6, 0., -1000.];
        for n in 0..12 {
            let old = v[n];
            for d in 0..6 {
                if (4..8).contains(&n) && d < 3 {
                    v[n][d] = 0.;
                    continue;
                }
                let applied = if d < 3 && !(4..8).contains(&n) {
                    load[d]
                } else {
                    0.
                };
                compensated_add(
                    &mut v[n][d],
                    &mut v_correction[n][d],
                    dt * (force[n][d] + applied) / mass[n][d],
                );
                external_work += applied * 0.5 * (old[d] + v[n][d]) * dt;
            }
            // Only nodes initially on the positive side belong to this wall.
            // Slide=2 plane wall as in rgwalp.F: predictive contact on the
            // end-of-step velocity, penetration recovered through a normal
            // velocity (no position reset), tied when the stick impulse fits
            // the Coulomb cone, else sliding with the capped impulse. The
            // vendor WFEXT ledger (TFXTN/TFXT there) credits -1/2 v_old_n J_n
            // for the normal part (DT1/(2 DT12) = 1/2 at constant step) and
            // -v_old_t J_t only while sliding; the tied tangential stop is
            // uncredited, which is the hist2.F WA(23) jump at first contact.
            if n >= 8 {
                let dp0 = x[n][2] - WALL_Z;
                let vn = v[n][2];
                let dp = dp0 + vn * dt;
                let tol = 2. * dt * vn.abs();
                if dp <= 0. && dp0 > -tol && !(vn > 0. && dp0 > 0.) {
                    let before = v[n];
                    let recovery = if dp0 < 0. { -dp0 / dt } else { 0. };
                    let jn = (vn - recovery) * mass[n][2];
                    let jt = [mass[n][0] * v[n][0], mass[n][1] * v[n][1]];
                    wall_work += -0.5 * old[2] * jn;
                    let stick2 = jt[0] * jt[0] + jt[1] * jt[1];
                    let cone2 = WALL_FRICTION * WALL_FRICTION * jn * jn;
                    if stick2 <= cone2 {
                        v[n][0] = 0.;
                        v[n][1] = 0.;
                    } else {
                        let fcoe = WALL_FRICTION * (jn * jn / stick2.max(1e-20)).sqrt();
                        let applied = [fcoe * jt[0], fcoe * jt[1]];
                        wall_work += -(old[0] * applied[0] + old[1] * applied[1]);
                        v[n][0] -= applied[0] / mass[n][0];
                        v[n][1] -= applied[1] / mass[n][1];
                    }
                    v[n][2] = recovery;
                    // The wall projection replaces these values, including any
                    // sub-spacing remainder from their previous unconstrained state.
                    v_correction[n][..3].fill(0.);
                    for d in 0..3 {
                        wall_impulse[d] += mass[n][d] * (v[n][d] - before[d]);
                        wall_loss +=
                            0.5 * mass[n][d] * (before[d] * before[d] - v[n][d] * v[n][d]);
                    }
                }
            }
            for d in 0..3 {
                compensated_add(&mut x[n][d], &mut x_correction[n][d], dt * v[n][d]);
            }
        }
        if !x
            .iter()
            .flatten()
            .chain(v.iter().flatten())
            .all(|a| a.is_finite())
        {
            return Err(format!("nonfinite friction dynamics at step {step}"));
        }
    }
    Ok(samples)
}

/// Maps native samples onto the 130 original TH histories of the deck.
///
/// Field conventions follow the hist2.F global/part blocks, THKIN
/// interface impulses (force on the master), the rgwalp.F wall ledger
/// in `wall_work`, and the shell history layout of the reference
/// harvest. The deck's one unmapped reference history is TIME STEP.
pub fn mapped_histories(samples: &[Sample]) -> std::collections::BTreeMap<String, Vec<f64>> {
    let mut native = std::collections::BTreeMap::new();
    for (id, node) in [(31, 0), (32, 1), (51, 4), (52, 5), (71, 8), (72, 9)] {
        for d in 0..6 {
            native.insert(
                format!("FRICTD00_th_nodes {id} ~{}", d + 1),
                samples
                    .iter()
                    .map(|s| {
                        if d < 3 {
                            s.displacement[node][d]
                        } else {
                            s.velocity[node][d - 3]
                        }
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    for (part, id) in [31, 51, 71].into_iter().enumerate() {
        for d in 0..11 {
            native.insert(
                format!("TH Shell selection {id} ~{}", d + 1),
                samples.iter().map(|s| s.shell_history[part][d]).collect(),
            );
        }
    }
    for part in 0..3 {
        for field in [
            "IE", "KE", "XMOM", "YMOM", "ZMOM", "HE", "MASS", "HEAT", "ERODED",
        ] {
            native.insert(
                format!("Part number {} {field}", part + 1),
                samples
                    .iter()
                    .map(|s| match field {
                        "IE" => s.internal[part],
                        "KE" => s.kinetic[part],
                        "XMOM" => s.momentum[part][0],
                        "YMOM" => s.momentum[part][1],
                        "ZMOM" => s.momentum[part][2],
                        "HE" => s.hourglass[part],
                        "MASS" => {
                            if part == 1 {
                                14400.
                            } else {
                                0.09
                            }
                        }
                        // No thermal coupling or erosion in this fixture.
                        "HEAT" | "ERODED" => 0.,
                        _ => unreachable!(),
                    })
                    .collect(),
            );
        }
    }
    for d in 0..6 {
        // THKIN writes cumulative normal/tangential impulses. Its convention
        // is the force on the master, opposite to the secondary force here.
        native.insert(
            format!("Interfaces 2 interface ~{}", d + 1),
            samples
                .iter()
                .map(|s| {
                    if d < 3 {
                        -s.interface_normal_impulse[d]
                    } else {
                        -s.interface_tangential_impulse[d - 3]
                    }
                })
                .collect(),
        );
        native.insert(
            format!("Rigid walls 1 rwall ~{}", d + 1),
            samples
                .iter()
                .map(|s| match d {
                    2 => -s.wall_impulse[2],
                    3 => -s.wall_impulse[0],
                    4 => -s.wall_impulse[1],
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "EXTERNAL WORK",
        "CONTACT ENERGY",
        "ELASTIC CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
        "DAMPING CONTACT ENERGY",
        "HOURGLASS ENERGY",
        "PLASTIC WORK",
        "NO NAME",
        "MASS",
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "INLET MASS",
        "OUTLET MASS",
        "INLET ENERGY",
        "OUTLET ENERGY",
        "SPRING ENERGY",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    // hist2.F includes rigid-wall work in WFEXT under the rgwalp.F
                    // ledger convention kept in `wall_work`. The untied quadratic
                    // TYPE7 branch omits normal loss from ECONTDT; preserve that
                    // output convention while retaining true damping in the
                    // native snapshot.
                    "EXTERNAL WORK" => s.external_work + s.wall_work,
                    "CONTACT ENERGY" => s.contact_elastic + s.contact_friction,
                    "ELASTIC CONTACT ENERGY" => s.contact_elastic,
                    "FRICTIONAL CONTACT ENERGY" => s.contact_friction,
                    "DAMPING CONTACT ENERGY" => 0.,
                    "HOURGLASS ENERGY" => s.hourglass.iter().sum(),
                    "PLASTIC WORK" => s.plastic_work,
                    // hist2.F WA(23), the unnamed global balance:
                    // IE + KE + ROT + contact + hourglass - WFEXT.
                    "NO NAME" => {
                        s.internal.iter().sum::<f64>()
                            + s.kinetic.iter().sum::<f64>()
                            + s.rotation.iter().sum::<f64>()
                            + s.contact_elastic
                            + s.contact_friction
                            + s.hourglass.iter().sum::<f64>()
                            - (s.external_work + s.wall_work)
                    }
                    "MASS" => 14400.18,
                    // No mass scaling, flux boundaries or spring elements are active.
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "INTERNAL ENERGY",
        "KINETIC ENERGY",
        "ROTATION ENERGY",
        "X-MOMENTUM",
        "Y-MOMENTUM",
        "Z-MOMENTUM",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    "INTERNAL ENERGY" => s.internal.iter().sum(),
                    "KINETIC ENERGY" => s.kinetic.iter().sum(),
                    "ROTATION ENERGY" => s.rotation.iter().sum(),
                    "X-MOMENTUM" => s.momentum.iter().map(|m| m[0]).sum(),
                    "Y-MOMENTUM" => s.momentum.iter().map(|m| m[1]).sum(),
                    _ => s.momentum.iter().map(|m| m[2]).sum(),
                })
                .collect(),
        );
    }    native
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transverse_correction_has_the_selected_shell_scaling() {
        let g =
            Q4CrashGeom::from_corners_convected_v4(REFERENCE[..4].try_into().unwrap(), THICKNESS)
                .unwrap();
        let mut velocity = [0.; 24];
        for n in 0..4 {
            velocity[6 * n + 2] = 2. * REFERENCE[n][0] + 3. * REFERENCE[n][1] + 7.;
        }
        let dt = 1e-6;
        let correction = transverse_membrane_correction(&g, &velocity, dt);
        // On a rectangle this legacy branch subtracts dt² times the squared
        // transverse slopes, with no mixed term. Uniform translation cancels.
        assert!((correction[0] / (-4. * dt * dt) - 1.).abs() < 1e-12);
        assert!((correction[1] / (-9. * dt * dt) - 1.).abs() < 1e-12);
        assert!(correction[2].abs() < 1e-25);
        let refined = transverse_membrane_correction(&g, &velocity, dt / 2.);
        assert!((refined[0] / correction[0] - 0.25).abs() < 1e-15);
    }

    #[test]
    fn sub_spacing_motion_accumulates_without_coordinate_sticking() {
        let mut position = 0.05;
        let mut correction = 0.;
        let increment = 1e-18;
        assert_eq!(position + increment, position);
        for _ in 0..100_000 {
            compensated_add(&mut position, &mut correction, increment);
        }
        assert_eq!(position, 0.05 + 1e-13);
        for _ in 0..100_000 {
            compensated_add(&mut position, &mut correction, -increment);
        }
        assert_eq!(position, 0.05);
    }

    #[test]
    fn original_shells_reproduce_free_flight_and_fixed_master() {
        let samples = solve(1e-7, 1e-6).unwrap();
        assert_eq!(samples.last().unwrap().time, END);
        let early = &samples[100];
        let t = early.time;
        // Both loaded plates are still separated at 100 microseconds.
        let expected_vx = 1e6 * t * t / (2. * 0.0225);
        let expected_vz = -1000. * t / 0.0225;
        let expected_x = 1e6 * t.powi(3) / (6. * 0.0225);
        let expected_z = -1000. * t * t / (2. * 0.0225);
        assert_eq!(early.internal, [0.; 3]);
        assert_eq!(early.rotation, [0.; 3]);
        for n in [0, 1, 2, 3, 8, 9, 10, 11] {
            assert!((early.velocity[n][0] / expected_vx - 1.).abs() < 1e-9);
            assert!((early.velocity[n][2] / expected_vz - 1.).abs() < 1e-9);
            assert!((early.displacement[n][0] / expected_x - 1.).abs() < 0.002);
            assert!((early.displacement[n][2] / expected_z - 1.).abs() < 0.002);
        }
        for sample in &samples {
            for n in 4..8 {
                assert_eq!(sample.displacement[n], [0.; 3]);
                assert_eq!(&sample.velocity[n][..3], &[0.; 3]);
            }
        }
        assert!(samples.last().unwrap().max_plastic_strain[0] > 0.);
        assert!(solve(f64::NAN, 1e-6).is_err());
    }
}
