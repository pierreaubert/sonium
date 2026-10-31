//! Full spatial FOAM429 transient with original solid, contact, and constraint behavior.

// Rust guideline compliant 2026-02-21
use super::native::{END, Model};
use sonium_fem::physics::solid::{
    contact::{gap_penalty::GapContactDamping, quad_gap::quad_gap_response},
    joints::rotation_matrix,
    nonlinear_solid::{HexExplicitGeom, HexExplicitParams, HexExplicitState, hex_explicit_forces},
    plasticity::{
        foam_explicit::rotate_voigt6,
        foam_plas33::{FoamPlas33, FoamPlasIncrement, FoamPlasState},
        update::{StressUpdate, StressUpdateModel},
    },
};

const RHO: f64 = 4.33e-7;
const YOUNG: f64 = 0.35;

#[path = "solid_stabilization.rs"]
mod stabilization;
use stabilization::{configure_bulk, solid_hourglass};

struct AtVolume<'a>(&'a FoamPlas33, f64);
impl StressUpdateModel for AtVolume<'_> {
    type State = FoamPlasState;
    type StrainIncrement = [f64; 6];
    fn update(&self, s: &FoamPlasState, strain: &[f64; 6]) -> StressUpdate {
        let point = self.0.trial_explicit(
            s,
            &FoamPlasIncrement {
                strain: *strain,
                volume_ratio: self.1,
            },
        );
        // This private adapter serves only hex_explicit_forces, which consumes
        // stress and plastic increments, never a Newton tangent.
        StressUpdate {
            stress: point.stress,
            yielding: point.yielding,
            delta_equiv_plastic_strain: point.delta_equiv_plastic_strain,
            tangent: [0.; 36],
        }
    }
    fn commit(&self, s: &mut FoamPlasState, out: &StressUpdate) {
        self.0.commit(s, out);
        s.volume_ratio = self.1;
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    pub stress: Vec<[f64; 6]>,
    pub density: Vec<f64>,
    pub element_internal: Vec<f64>,
    pub internal: f64,
    pub hourglass: f64,
    pub kinetic: f64,
    pub foam_kinetic: f64,
    pub momentum: [f64; 3],
    pub foam_momentum: [f64; 3],
    pub external_work: f64,
    pub contact_elastic: f64,
    pub contact_damping: f64,
    pub balance: f64,
    /// Force/moment impulses followed by integrated angular velocity, in platen order.
    pub rigid_body_history: [[f64; 9]; 2],
}

// RGBODFP accumulates resultant force and moment about the rigid main node.
fn accumulate_rigid_impulse(history: &mut [f64; 9], arm: [f64; 3], force: [f64; 3], dt: f64) {
    let moment = [
        arm[1] * force[2] - arm[2] * force[1],
        arm[2] * force[0] - arm[0] * force[2],
        arm[0] * force[1] - arm[1] * force[0],
    ];
    for d in 0..3 {
        history[d] += dt * force[d];
        history[d + 3] += dt * moment[d];
    }
    // RGBODV's remaining three outputs integrate angular velocity. All original
    // platen rotations are constrained, so these remain exactly zero.
}

// Exact integral of the original piecewise-linear imposed velocity.
fn motion(curve: &[[f64; 2]], t: f64) -> (f64, f64) {
    let mut integral = 0.;
    for p in curve.windows(2) {
        let h = (t.min(p[1][0]) - p[0][0]).max(0.);
        let slope = (p[1][1] - p[0][1]) / (p[1][0] - p[0][0]);
        integral += h * (p[0][1] + 0.5 * slope * h);
        if t <= p[1][0] {
            return (integral, p[0][1] + slope * h);
        }
    }
    let p = curve[curve.len() - 1];
    (integral + (t - p[0]) * p[1], p[1])
}

/// Integrate every original solid DOF and both rigid platen constraints through END.
pub fn solve(model: &Model, dt: f64, output: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0. || !output.is_finite() || output < dt {
        return Err("invalid FOAM429 time step/output interval".into());
    }
    let steps = (END / dt).ceil() as usize;
    let dt = END / steps as f64;
    let count = model.nodes.len();
    let reference: Vec<_> = (1..=count).map(|id| model.nodes[&id]).collect();
    let mut x = reference.clone();
    let mut old_x = x.clone();
    let mut v = vec![[0.; 3]; count];
    let mass: Vec<_> = (1..=count)
        .map(|id| model.initial_nodal_mass.get(&id).copied().unwrap_or(0.))
        .collect();
    let mut prescribed = vec![[None; 3]; count];
    for (&id, flags) in &model.fixed {
        for d in 0..3 {
            if flags[d] {
                prescribed[id - 1][d] = Some(0.);
            }
        }
    }
    for p in &model.platens {
        let moving = model.velocity_nodes.contains(&p.main_node);
        for id in p.corners.into_iter().chain([p.main_node]) {
            prescribed[id - 1] = [Some(0.), Some(0.), Some(if moving { 1. } else { 0. })];
        }
    }
    // GRAVIT adds acceleration after ACCELE's zero-mass branch, so unattached
    // nodes still fall under the original prescribed gravitational acceleration.
    let gravity_member: Vec<_> = (1..=count)
        .map(|id| model.gravity_nodes.binary_search(&id).is_ok())
        .collect();
    let law = FoamPlas33::new(YOUNG, -1.77e-4, 6.77e-4, -3.34, 1e-4, 0.1, 0.)?;
    let mut states: Vec<_> = model
        .bricks
        .iter()
        .map(|_| HexExplicitState {
            centroid: FoamPlasState::default(),
            hg_energy: 0.,
        })
        .collect();
    let mut internal = vec![0.; model.bricks.len()];
    let mut external = 0.;
    let mut previous_constraint_power = 0.;
    let mut damping_work = 0.;
    let mut next_output = 0.;
    let mut samples = Vec::new();
    let mut rigid_body_history = [[0.; 9]; 2];
    // Original default TYPE7 damping (friction is explicitly zero).
    let damping = GapContactDamping {
        normal_ratio: 0.05,
        // i7for3.F: IVIS2=0 selects V227 with VISCA=.4; zero is a
        // formulation selector, not a zero quadratic damping coefficient.
        quadratic_ratio: 0.4,
        tangential_ratio: 0.,
        friction: 0.,
    };
    for step in 0..=steps {
        let t = step as f64 * dt;
        let gravity = motion(&model.gravity_curve, t).1;
        let mut force = vec![[0.; 3]; count];
        for &id in &model.gravity_nodes {
            force[id - 1][2] += mass[id - 1] * motion(&model.gravity_curve, t).1;
        }
        for (e, brick) in model.bricks.iter().enumerate() {
            let ids = brick.nodes.map(|n| n - 1);
            let end = HexExplicitGeom::new(ids.map(|n| x[n])).map_err(|e| e.to_string())?;
            let mut midpoint = HexExplicitGeom::new(
                ids.map(|n| std::array::from_fn(|d| 0.5 * (x[n][d] + old_x[n][d]))),
            )
            .map_err(|e| e.to_string())?;
            let velocities: [f64; 24] = std::array::from_fn(|i| v[ids[i / 3]][i % 3]);
            let mut params =
                HexExplicitParams::new(RHO * brick.volume / midpoint.volume, (YOUNG / RHO).sqrt());
            configure_bulk(&mut midpoint, &mut params);
            // Use the selected SHVIS3 response below, not the generic linear
            // length-based stabilization bundled with the production H8 kernel.
            params.hg_scale = 0.;
            let previous = states[e].centroid.stress;
            if step > 0 {
                let gradient: [[f64; 3]; 3] = std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        (0..8)
                            .map(|n| velocities[3 * n + a] * midpoint.grad_b[n][b])
                            .sum()
                    })
                });
                let spin = [
                    0.5 * (gradient[2][1] - gradient[1][2]),
                    0.5 * (gradient[0][2] - gradient[2][0]),
                    0.5 * (gradient[1][0] - gradient[0][1]),
                ];
                let speed = spin[0].hypot(spin[1]).hypot(spin[2]);
                let rotation = if speed == 0. {
                    [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
                } else {
                    rotation_matrix(spin, 0.5 * speed * dt)
                };
                states[e].centroid.stress = rotate_voigt6(&rotation, &previous);
                let old = states[e].centroid.stress;
                let out = hex_explicit_forces(
                    &midpoint,
                    &mut states[e],
                    &AtVolume(&law, end.volume / brick.volume),
                    &velocities,
                    dt,
                    &params,
                )
                .map_err(|e| e.to_string())?;
                let strain: [f64; 6] = [
                    gradient[0][0],
                    gradient[1][1],
                    gradient[2][2],
                    gradient[0][1] + gradient[1][0],
                    gradient[1][2] + gradient[2][1],
                    gradient[2][0] + gradient[0][2],
                ];
                internal[e] += midpoint.volume
                    * dt
                    * (0..6)
                        .map(|i| {
                            (0.5 * (old[i] + out.stress[i]) - if i < 3 { out.bulk_q } else { 0. })
                                * strain[i]
                        })
                        .sum::<f64>();
                states[e].centroid.stress = rotate_voigt6(&rotation, &out.stress);
                let (hourglass_force, hourglass_power) =
                    solid_hourglass(&midpoint, &velocities, params.density, params.sound_speed);
                states[e].hg_energy += hourglass_power * dt;
                // Assemble end-configuration stress forces, retaining the
                // production kernel's separately computed viscous stabilization.
                let s = states[e].centroid.stress;
                for n in 0..8 {
                    let a = midpoint.grad_b[n];
                    let b = end.grad_b[n];
                    let tensor = |s: [f64; 6], g: [f64; 3]| {
                        [
                            (s[0] - out.bulk_q) * g[0] + s[3] * g[1] + s[5] * g[2],
                            s[3] * g[0] + (s[1] - out.bulk_q) * g[1] + s[4] * g[2],
                            s[5] * g[0] + s[4] * g[1] + (s[2] - out.bulk_q) * g[2],
                        ]
                    };
                    let before = tensor(out.stress, a);
                    let after = tensor(s, b);
                    for d in 0..3 {
                        force[ids[n]][d] -= out.forces[3 * n + d] - midpoint.volume * before[d]
                            + end.volume * after[d]
                            + hourglass_force[3 * n + d];
                    }
                }
            }
        }
        let mut elastic = 0.;
        let mut damping_rate = 0.;
        for p in &model.platens {
            for &id in &p.secondary_nodes {
                if let Some(pair) = quad_gap_response(
                    p.corners.map(|n| x[n - 1]),
                    p.corners.map(|n| v[n - 1]),
                    x[id - 1],
                    v[id - 1],
                    mass[id - 1],
                    0.1,
                    p.gap,
                    damping,
                )? {
                    elastic += pair.response.elastic.energy;
                    damping_rate += pair.response.normal_dissipation;
                    for d in 0..3 {
                        force[id - 1][d] += pair.secondary_force[d];
                        for i in 0..4 {
                            force[p.corners[i] - 1][d] += pair.master_forces[i][d];
                        }
                    }
                }
            }
        }
        // Constraint reaction is m*a_prescribed - assembled_force. Integrate
        // its force-work part at integer times, and its inertial part exactly
        // as the prescribed kinetic-energy change. A sum of half-step impulse
        // work would lag the integer-time output by half a step.
        let imposed_velocity = motion(&model.velocity_curve, t).1;
        let mut constraint_power = 0.;
        let mut prescribed_kinetic = 0.;
        for n in 0..count {
            for d in 0..3 {
                if let Some(scale) = prescribed[n][d] {
                    let speed = scale * imposed_velocity;
                    constraint_power -= force[n][d] * speed;
                    prescribed_kinetic += 0.5 * mass[n] * speed * speed;
                }
            }
        }
        if step > 0 {
            external += 0.5 * dt * (previous_constraint_power + constraint_power);
        }
        previous_constraint_power = constraint_power;
        // The original deck starts with zero imposed velocity and kinetic energy.
        let output_work = external + prescribed_kinetic;
        if t + 1e-12 >= next_output || step == steps {
            let velocity: Vec<[f64; 3]> = (0..count)
                .map(|n| {
                    std::array::from_fn(|d| {
                        if let Some(scale) = prescribed[n][d] {
                            scale * motion(&model.velocity_curve, t).1
                        } else if mass[n] > 0. && step > 0 {
                            v[n][d] + 0.5 * dt * force[n][d] / mass[n]
                        } else if step > 0 && d == 2 && gravity_member[n] {
                            v[n][d] + 0.5 * dt * gravity
                        } else {
                            v[n][d]
                        }
                    })
                })
                .collect();
            let kinetic = |range: std::ops::Range<usize>| {
                range
                    .map(|n| 0.5 * mass[n] * velocity[n].iter().map(|v| v * v).sum::<f64>())
                    .sum::<f64>()
            };
            let momentum = |range: std::ops::Range<usize>| {
                std::array::from_fn(|d| range.clone().map(|n| mass[n] * velocity[n][d]).sum())
            };
            let ie: f64 = internal.iter().sum();
            let hg: f64 = states.iter().map(|s| s.hg_energy).sum();
            let ke = kinetic(0..count);
            samples.push(Sample {
                time: t,
                displacement: (0..count)
                    .map(|n| std::array::from_fn(|d| x[n][d] - reference[n][d]))
                    .collect(),
                stress: states.iter().map(|s| s.centroid.stress).collect(),
                density: states
                    .iter()
                    .map(|s| RHO / s.centroid.volume_ratio)
                    .collect(),
                element_internal: internal.clone(),
                internal: ie,
                hourglass: hg,
                kinetic: ke,
                foam_kinetic: kinetic(0..1331),
                momentum: momentum(0..count),
                foam_momentum: momentum(0..1331),
                velocity,
                external_work: output_work,
                contact_elastic: elastic,
                contact_damping: damping_work,
                balance: ie + hg + ke + elastic + damping_work - output_work,
                rigid_body_history,
            });
            next_output += output;
        }
        if step == steps {
            break;
        }
        for (p, platen) in model.platens.iter().enumerate() {
            for id in platen.corners {
                let arm = std::array::from_fn(|d| x[id - 1][d] - x[platen.main_node - 1][d]);
                let mut structural_force = force[id - 1];
                // RBYFOR runs before GRAVIT; its histories exclude gravity.
                if gravity_member[id - 1] {
                    structural_force[2] -= mass[id - 1] * gravity;
                }
                accumulate_rigid_impulse(&mut rigid_body_history[p], arm, structural_force, dt);
            }
        }
        damping_work += dt * damping_rate;
        let (q_next, _) = motion(&model.velocity_curve, t + dt);
        let (q_now, _) = motion(&model.velocity_curve, t);
        for n in 0..count {
            for d in 0..3 {
                let old_v = v[n][d];
                let new_v = if let Some(scale) = prescribed[n][d] {
                    scale * (q_next - q_now) / dt
                } else if mass[n] > 0. {
                    old_v + dt * if step == 0 { 0.5 } else { 1. } * force[n][d] / mass[n]
                } else {
                    old_v
                        + if d == 2 && gravity_member[n] {
                            dt * if step == 0 { 0.5 } else { 1. } * gravity
                        } else {
                            0.
                        }
                };
                // Gravity is an original external load, including on the platens.
                if d == 2 && model.gravity_nodes.binary_search(&(n + 1)).is_ok() {
                    external += mass[n] * motion(&model.gravity_curve, t).1 * new_v * dt;
                }
                old_x[n][d] = x[n][d];
                x[n][d] += dt * new_v;
                v[n][d] = new_v;
                if !x[n][d].is_finite() || !new_v.is_finite() {
                    return Err(format!("nonfinite state at step {step}"));
                }
            }
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_piecewise_linear_motion_integral() {
        let c = [[0., 0.], [1., 2.], [2., 0.]];
        assert_eq!(motion(&c, 0.5), (0.25, 1.));
        assert_eq!(motion(&c, 1.5), (1.75, 1.));
        assert_eq!(motion(&c, 2.), (2., 0.));
    }

    #[test]
    fn rectangular_brick_compression_uses_volume_bulk_length() {
        let mut geom = HexExplicitGeom::new([
            [0., 0., 0.],
            [4., 0., 0.],
            [4., 2., 0.],
            [0., 2., 0.],
            [0., 0., 1.],
            [4., 0., 1.],
            [4., 2., 1.],
            [0., 2., 1.],
        ])
        .unwrap();
        assert_eq!(geom.char_length, 1.);
        let law = FoamPlas33::new(0.35, -1.77e-4, 6.77e-4, -3.34, 1e-4, 0.1, 0.).unwrap();
        let mut params = HexExplicitParams::new(2., 3.);
        configure_bulk(&mut geom, &mut params);
        params.hg_scale = 0.;
        for rate in [-0.25, 0.25] {
            let velocity = std::array::from_fn(|i| {
                if i % 3 == 2 {
                    rate * geom.coords[i / 3][2]
                } else {
                    0.
                }
            });
            let mut state = HexExplicitState::new(FoamPlasState::default());
            let out = hex_explicit_forces(
                &geom,
                &mut state,
                &AtVolume(&law, 1.),
                &velocity,
                1e-4,
                &params,
            )
            .unwrap();
            // rho * compression * cbrt(V) * (qa^2 * compression * cbrt(V) + qb*c).
            let expected = if rate < 0. { 0.755 } else { 0. };
            assert!((out.bulk_q - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn solid_hourglass_annihilates_affine_cube_motion_and_dissipates_pure_mode() {
        let corners = [
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ];
        let g = HexExplicitGeom::new(corners).unwrap();
        let affine =
            std::array::from_fn(|i| 3. + 2. * corners[i / 3][i % 3] - corners[i / 3][(i + 1) % 3]);
        let (force, power) = solid_hourglass(&g, &affine, 2., 3.);
        assert!(force.iter().all(|f| f.abs() < 1e-12));
        assert!(power.abs() < 1e-12);
        let pattern = [1., -1., 1., -1., 1., -1., 1., -1.];
        let mode = std::array::from_fn(|i| if i % 3 == 0 { pattern[i / 3] } else { 0. });
        let (force, power) = solid_hourglass(&g, &mode, 2., 3.);
        // Unit mode has modal rate 8, linear coefficient .15 and quadratic .125.
        assert!((force[0] - 9.2).abs() < 1e-12);
        assert!((power - 73.6).abs() < 1e-12);
        assert!((force.iter().zip(mode).map(|(f, v)| f * v).sum::<f64>() - power).abs() < 1e-12);
        let rotation = rotation_matrix([1., 2., 3.], 0.7);
        let rotate = |v: [f64; 3]| {
            std::array::from_fn(|i| (0..3).map(|j| rotation[i][j] * v[j]).sum::<f64>())
        };
        let rotated = HexExplicitGeom::new(corners.map(rotate)).unwrap();
        let rotated_velocity: [[f64; 3]; 8] =
            std::array::from_fn(|n| rotate([mode[3 * n], mode[3 * n + 1], mode[3 * n + 2]]));
        let (rotated_force, rotated_power) = solid_hourglass(
            &rotated,
            &std::array::from_fn(|i| rotated_velocity[i / 3][i % 3]),
            2.,
            3.,
        );
        assert!((rotated_power - power).abs() < 1e-10);
        for n in 0..8 {
            let expected = rotate([force[3 * n], force[3 * n + 1], force[3 * n + 2]]);
            for d in 0..3 {
                assert!((rotated_force[3 * n + d] - expected[d]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn rigid_impulses_use_main_node_lever_arm_and_leave_fixed_angles_zero() {
        let mut history = [0.; 9];
        accumulate_rigid_impulse(&mut history, [2., 3., 0.], [0., 0., 4.], 0.5);
        assert_eq!(history, [0., 0., 2., 6., -4., 0., 0., 0., 0.]);
        accumulate_rigid_impulse(&mut history, [-2., -3., 0.], [0., 0., 4.], 0.5);
        assert_eq!(history, [0., 0., 4., 0., 0., 0., 0., 0., 0.]);
    }
}
