//! Full-mesh CT3A integration for the registered native parity gate.
//!
//! Retains the original 32 nodes, 40 triangles, capped isotropic material,
//! five thickness points, boundary groups, initial velocities, and duration.
//! The dedicated gate checks full histories, convergence, and energy balance.

// Rust guideline compliant 2026-02-21
use sonium_fem::{
    mesh::Point,
    physics::solid::{
        plasticity::{PlasticState, StressUpdateModel, update::StressUpdate},
        shell::{
            ShellElement, ShellSection,
            c0::C0Triangle,
            crash::{DefShell, ElasticShearHook, LayerStates, TriShellFormulation},
        },
    },
};

pub const END: f64 = 2000.0;
const THICKNESS: f64 = 0.3175;
const DENSITY: f64 = 2.7;
const DOFS: usize = 192;

#[derive(Clone, Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    pub internal: f64,
    pub kinetic: f64,
    pub rotation: f64,
    pub plastic: f64,
    pub momentum: [f64; 3],
    pub mass: f64,
    pub max_plastic_strain: f64,
    pub shells: Vec<[f64; 11]>,
    pub part_kinetic: f64,
    pub part_momentum: [f64; 3],
}

fn points() -> Vec<Point> {
    (0..32)
        .map(|n| {
            let (x, y) = if n < 11 {
                (0.0, 1.225 * n as f64)
            } else if n < 22 {
                (1.525, 1.225 * (n - 11) as f64)
            } else {
                (0.7625, 1.225 * ((n - 22) as f64 + 0.5))
            };
            Point::new_3d(x, y, 0.0)
        })
        .collect()
}
fn connectivity() -> Vec<[usize; 3]> {
    (0..10)
        .flat_map(|j| {
            [
                [j + 1, 22 + j, j],
                [12 + j, 22 + j, j + 1],
                [11 + j, 22 + j, 12 + j],
                [j, 22 + j, 11 + j],
            ]
        })
        .collect()
}
fn fixed(node: usize, axis: usize) -> bool {
    match node {
        0 => true,
        1..=9 => matches!(axis, 0 | 4 | 5),
        10 => matches!(axis, 0 | 1 | 3 | 4 | 5),
        11 => matches!(axis, 1..=5),
        12..=20 => matches!(axis, 4 | 5),
        21 => matches!(axis, 1 | 3 | 4 | 5),
        _ => false,
    }
}
fn element(nodes: [usize; 3], positions: &[Point]) -> ShellElement {
    ShellElement::from_points(
        nodes,
        &positions[nodes[0]],
        &positions[nodes[1]],
        &positions[nodes[2]],
        ShellSection::new(0.7173, 0.3, THICKNESS, DENSITY),
    )
}
fn mass_fractions(e: &ShellElement) -> [f64; 3] {
    // Original C3INMAS/PTG corner-angle lumping, also used for rotary inertia.
    std::array::from_fn(|i| {
        let p = e.local_coords[i];
        let a = e.local_coords[(i + 1) % 3];
        let b = e.local_coords[(i + 2) % 3];
        let u = [a.0 - p.0, a.1 - p.1];
        let v = [b.0 - p.0, b.1 - p.1];
        ((u[0] * v[0] + u[1] * v[1]) / (u[0].hypot(u[1]) * v[0].hypot(v[1])))
            .clamp(-1.0, 1.0)
            .acos()
            / std::f64::consts::PI
    })
}
fn local_velocity(e: &ShellElement, v: &[f64; DOFS]) -> [f64; 18] {
    std::array::from_fn(|i| {
        (0..3)
            .map(|a| e.rotation[3 * a + i % 3] * v[6 * e.nodes[i / 6] + 3 * ((i % 6) / 3) + a])
            .sum()
    })
}
/// Original CT3A plane-stress radial projection (IPLAS=0).
///
/// The yield radius uses committed plastic strain. Its explicit increment is
/// the trial equivalent-stress excess divided by Young's modulus. This is the
/// legacy projection algorithm, not an associative three-dimensional J2 return.
struct Ct3Material {
    compute_tangent: bool,
}
impl Ct3Material {
    const fn explicit() -> Self {
        Self {
            compute_tangent: false,
        }
    }
    fn shear_modulus(&self) -> f64 {
        0.7173 / (2.0 * (1.0 + 0.3))
    }
}
impl StressUpdateModel for Ct3Material {
    type State = PlasticState;
    type StrainIncrement = [f64; 6];

    fn update(&self, state: &PlasticState, strain: &[f64; 6]) -> StressUpdate {
        let young = 0.7173;
        let poisson = 0.3;
        let c = young / (1.0 - poisson * poisson);
        let elastic = [
            [c, c * poisson, 0.0],
            [c * poisson, c, 0.0],
            [0.0, 0.0, self.shear_modulus()],
        ];
        let indices = [0, 1, 3];
        let trial: [f64; 3] = [
            state.stress[0] + elastic[0][0] * strain[0] + elastic[0][1] * strain[1],
            state.stress[1] + elastic[1][0] * strain[0] + elastic[1][1] * strain[1],
            state.stress[5] + elastic[2][2] * strain[3],
        ];
        let [x, y, xy] = trial;
        let equivalent = (x * x + y * y - x * y + 3.0 * xy * xy).sqrt();
        let yield_stress = (0.00295 + 0.00543 * state.equiv_plastic_strain).min(0.00345);
        let yielding = equivalent > yield_stress;
        let scale = if yielding {
            yield_stress / equivalent
        } else {
            1.0
        };
        let mut stress = [0.0; 6];
        let mut tangent = [0.0; 36];
        stress[0] = scale * x;
        stress[1] = scale * y;
        stress[3] = scale * xy;
        if self.compute_tangent {
            for i in 0..3 {
                for j in 0..3 {
                    let derivative = if yielding {
                        let gradient = [
                            (x - 0.5 * y) / equivalent,
                            (y - 0.5 * x) / equivalent,
                            3.0 * xy / equivalent,
                        ];
                        let dq = (0..3).map(|k| gradient[k] * elastic[k][j]).sum::<f64>();
                        scale * (elastic[i][j] - trial[i] * dq / equivalent)
                    } else {
                        elastic[i][j]
                    };
                    tangent[6 * indices[i] + indices[j]] = derivative;
                }
            }
        }
        StressUpdate {
            stress,
            tangent,
            yielding,
            delta_equiv_plastic_strain: (equivalent - yield_stress).max(0.0) / young,
        }
    }

    fn commit(&self, state: &mut PlasticState, update: &StressUpdate) {
        for (i, j) in [0, 1, 2, 5, 3, 4].into_iter().enumerate() {
            state.stress[j] = update.stress[i];
        }
        state.equiv_plastic_strain += update.delta_equiv_plastic_strain;
    }
}

/// Integrates the full original duration; no external response enters the solve.
///
/// # Errors
/// Rejects invalid timesteps, material failures, and nonfinite trajectories.
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || !(0.001..=0.2).contains(&dt) {
        return Err("CT3A timestep must be finite in [0.001,0.2]".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (1.0 / dt).round() as usize;
    if (steps as f64 * dt - END).abs() > 1e-10 || (stride as f64 * dt - 1.0).abs() > 1e-10 {
        return Err("timestep must divide the duration and output interval".into());
    }
    let reference = points();
    let mut position = reference.clone();
    let connections = connectivity();
    let mut mass = [0.0; DOFS];
    for nodes in &connections {
        let e = element(*nodes, &position);
        let m = DENSITY * THICKNESS * e.area;
        // Original starter C3INMAS default rotary-inertia augmentation.
        let inertia = m * (e.area / 4.5 + THICKNESS * THICKNESS / 12.0);
        for (&node, fraction) in nodes.iter().zip(mass_fractions(&e)) {
            for a in 0..6 {
                mass[6 * node + a] += fraction * if a < 3 { m } else { inertia };
            }
        }
    }
    let material = Ct3Material::explicit();
    let hook = ElasticShearHook::new(material.shear_modulus());
    let mut flags = DefShell::explicit_defaults();
    flags.tri = TriShellFormulation::C0;
    let mut layers = vec![
        // Property TYPE1 uses coqini/layini surface samples and distinct
        // membrane/moment weights, not Gauss quadrature.
        LayerStates::new_piecewise_linear(PlasticState::new_3d(), 5, THICKNESS)
            .map_err(|e| e.to_string())?;
        40
    ];
    let mut velocity = [0.0; DOFS];
    for node in [8, 9, 10, 19, 20, 21, 30, 31] {
        velocity[6 * node + 2] = -0.0117208;
    }
    let mut force = [0.0; DOFS];
    let mut internal = 0.0;
    let mut plastic = 0.0;
    let mut membrane_work = [0.0; 40];
    let mut bending_work = [0.0; 40];
    let mut part_mass = [0.0; 32];
    for nodes in &connections {
        let m = element(*nodes, &reference).area * DENSITY * THICKNESS / 3.0;
        for &node in nodes {
            part_mass[node] += m;
        }
    }
    let mut output = Vec::new();
    let mut midpoint = [Point::new_3d(0.0, 0.0, 0.0); 32];
    let mut scratch_states = Vec::with_capacity(5);
    for step in 0..=steps {
        if step % stride == 0 {
            let centered: [f64; DOFS] = std::array::from_fn(|i| {
                if fixed(i / 6, i % 6) {
                    0.0
                } else {
                    velocity[i] + 0.5 * dt * force[i] / mass[i]
                }
            });
            let kinetic = (0..DOFS)
                .filter(|i| i % 6 < 3)
                .map(|i| 0.5 * mass[i] * centered[i].powi(2))
                .sum();
            let rotation = (0..DOFS)
                .filter(|i| i % 6 >= 3)
                .map(|i| 0.5 * mass[i] * centered[i].powi(2))
                .sum();
            let displacement = position
                .iter()
                .zip(&reference)
                .map(|(p, r)| [p.x - r.x, p.y - r.y, p.z - r.z])
                .collect();
            let nodal_velocity = (0..32)
                .map(|n| std::array::from_fn(|a| centered[6 * n + a]))
                .collect();
            let momentum = std::array::from_fn(|a| {
                (0..32).map(|n| mass[6 * n + a] * centered[6 * n + a]).sum()
            });
            let max_plastic_strain = layers
                .iter()
                .flat_map(|l| &l.states)
                .map(|s| s.equiv_plastic_strain)
                .fold(0.0, f64::max);
            let shells = layers
                .iter()
                .enumerate()
                .map(|(i, layer)| {
                    let mut values = [0.0; 11];
                    for (state, point) in layer.states.iter().zip(&layer.points) {
                        for (a, k) in [0, 1, 5].into_iter().enumerate() {
                            values[a] += point.weight * state.stress[k] / THICKNESS;
                            values[3 + a] +=
                                point.moment_weight * state.stress[k] / THICKNESS.powi(2);
                        }
                    }
                    values[6] = membrane_work[i];
                    values[7] = bending_work[i];
                    values[8] = 1.0;
                    values[9] = layer
                        .states
                        .iter()
                        .map(|s| s.equiv_plastic_strain)
                        .fold(f64::INFINITY, f64::min);
                    values[10] = layer
                        .states
                        .iter()
                        .map(|s| s.equiv_plastic_strain)
                        .fold(0.0, f64::max);
                    values
                })
                .collect();
            let part_kinetic = (0..32)
                .map(|n| {
                    0.5 * part_mass[n] * (0..3).map(|a| centered[6 * n + a].powi(2)).sum::<f64>()
                })
                .sum();
            let part_momentum =
                std::array::from_fn(|a| (0..32).map(|n| part_mass[n] * centered[6 * n + a]).sum());
            output.push(Sample {
                time: step as f64 * dt,
                displacement,
                velocity: nodal_velocity,
                internal,
                kinetic,
                rotation,
                plastic,
                momentum,
                mass: (0..32).map(|n| mass[6 * n]).sum(),
                max_plastic_strain,
                shells,
                part_kinetic,
                part_momentum,
            });
        }
        if step == steps {
            break;
        }
        for (n, p) in position.iter().enumerate() {
            midpoint[n] = Point::new_3d(
                p.x + 0.5 * dt * velocity[6 * n],
                p.y + 0.5 * dt * velocity[6 * n + 1],
                p.z + 0.5 * dt * velocity[6 * n + 2],
            );
        }
        for (n, p) in position.iter_mut().enumerate() {
            p.x += dt * velocity[6 * n];
            p.y += dt * velocity[6 * n + 1];
            p.z += dt * velocity[6 * n + 2];
        }
        force.fill(0.0);
        for (index, nodes) in connections.iter().enumerate() {
            let e = element(*nodes, &midpoint);
            let geometry = C0Triangle::from_local(e.local_coords.map(|(x, y)| [x, y]))
                .map_err(|e| e.to_string())?;
            let v = local_velocity(&e, &velocity);
            let rates = geometry.strains(&v);
            // ISH3N=1 keeps material components in the rotating edge frame.
            // C3FORC3 selects IFRAM_OLD=1; CMAIN3/MULAWC advance those local
            // components directly. An additional Jaumann spin would change
            // this formulation's constitutive transport.
            let old_stress: [[f64; 3]; 5] = std::array::from_fn(|p| {
                let s = &layers[index].states[p].stress;
                [s[0], s[1], s[5]]
            });
            let old_shear = layers[index].transverse_shear;
            let response = geometry
                .advance_layers_with_scratch(
                    &mut layers[index],
                    &material,
                    &hook,
                    &flags,
                    &v,
                    dt,
                    &mut scratch_states,
                )
                .map_err(|e| format!("element {index} step {step}: {e}"))?;
            for ((a, b), point) in old_stress
                .iter()
                .zip(&layers[index].states)
                .zip(&layers[index].points)
            {
                for k in 0..3 {
                    let stress = 0.5 * (a[k] + b.stress[[0, 1, 5][k]]);
                    let membrane = geometry.area() * dt * stress * point.weight * rates[k];
                    let bending =
                        geometry.area() * dt * stress * point.moment_weight * rates[3 + k];
                    membrane_work[index] += membrane;
                    bending_work[index] += bending;
                    internal += membrane + bending;
                }
            }
            let shear_factor = (5.0 / 6.0) * material.shear_modulus() * THICKNESS;
            let shear_work = geometry.area()
                * dt
                * (0..2)
                    .map(|k| {
                        0.5 * shear_factor
                            * (old_shear[k] + layers[index].transverse_shear[k])
                            * rates[6 + k]
                    })
                    .sum::<f64>();
            internal += shear_work;
            membrane_work[index] += shear_work;
            plastic += response.plastic_work_rate * dt;
            // The drift ends at t[n+1]. Evaluate its acceleration using
            // endpoint geometry; midpoint geometry belongs to the strain
            // integration only. Reusing it here introduces a half-step lag.
            let endpoint = element(*nodes, &position);
            let endpoint_geometry =
                C0Triangle::from_local(endpoint.local_coords.map(|(x, y)| [x, y]))
                    .map_err(|e| e.to_string())?;
            let r = response.resultants;
            let end_forces = endpoint_geometry.forces(&[
                r.membrane[0],
                r.membrane[1],
                r.membrane[2],
                r.bending[0],
                r.bending[1],
                r.bending[2],
                r.shear[0],
                r.shear[1],
            ]);
            for (i, f) in end_forces.iter().enumerate() {
                for a in 0..3 {
                    force[6 * nodes[i / 6] + 3 * ((i % 6) / 3) + a] +=
                        endpoint.rotation[3 * a + i % 3] * f;
                }
            }
        }
        for i in 0..DOFS {
            if fixed(i / 6, i % 6) {
                velocity[i] = 0.0;
            } else {
                velocity[i] -= dt * force[i] / mass[i];
            }
            if !velocity[i].is_finite() {
                return Err(format!("nonfinite velocity at step {step}"));
            }
        }
    }
    Ok(output)
}

/// Returns a named physical observation, rejecting all unrecognized channels.
///
/// # Errors
/// Rejects malformed indices, unsupported names, and nonfinite observations.
pub fn value(s: &Sample, name: &str) -> Result<f64, String> {
    let indexed =
        |prefix: &str, count: usize, width: usize| -> Result<Option<(usize, usize)>, String> {
            let Some(rest) = name.strip_prefix(prefix) else {
                return Ok(None);
            };
            let (n, a) = rest
                .split_once(" ~")
                .ok_or_else(|| format!("malformed history: {name}"))?;
            let n = n.parse::<usize>().map_err(|e| e.to_string())?;
            let a = a.parse::<usize>().map_err(|e| e.to_string())?;
            if n == 0 || n > count || a == 0 || a > width {
                return Err(format!("out-of-range history: {name}"));
            }
            Ok(Some((n - 1, a - 1)))
        };
    let v = if let Some((n, a)) = indexed("CT3AV30D00_th_nodes ", 32, 6)? {
        if a < 3 {
            s.displacement[n][a]
        } else {
            s.velocity[n][a - 3]
        }
    } else if let Some((n, a)) = indexed("CT3AV30D00_th_Shell ", 40, 11)? {
        s.shells[n][a]
    } else {
        match name {
            "INTERNAL ENERGY" | "Part number 1 IE" => s.internal,
            "KINETIC ENERGY" => s.kinetic,
            "ROTATION ENERGY" => s.rotation,
            "PLASTIC WORK" => s.plastic,
            "MASS" | "Part number 1 MASS" => s.mass,
            "Part number 1 KE" => s.part_kinetic,
            "Part number 1 XMOM" => s.part_momentum[0],
            "Part number 1 YMOM" => s.part_momentum[1],
            "Part number 1 ZMOM" => s.part_momentum[2],
            "X-MOMENTUM" => s.momentum[0],
            "Y-MOMENTUM" => s.momentum[1],
            "Z-MOMENTUM" => s.momentum[2],
            "NO NAME" => s.internal + s.kinetic + s.rotation,
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "EXTERNAL WORK"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "SPRING ENERGY"
            | "Part number 1 ERODED"
            | "Part number 1 HE"
            | "Part number 1 HEAT" => 0.0,
            _ => return Err(format!("unmapped physical history: {name}")),
        }
    };
    if !v.is_finite() {
        return Err(format!("nonfinite native history: {name}"));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_original_physical_history_is_mapped_and_unknown_names_fail() {
        let reference: sonium_qa::rad::oc_golden::Golden =
            serde_json::from_str(include_str!("../../goldens/miniqa/COQUES3N/ct3a.json")).unwrap();
        let sample = Sample {
            time: 0.0,
            displacement: vec![[0.0; 3]; 32],
            velocity: vec![[0.0; 3]; 32],
            internal: 2.0,
            kinetic: 3.0,
            rotation: 5.0,
            plastic: 0.0,
            momentum: [0.0; 3],
            mass: 1.0,
            max_plastic_strain: 0.0,
            shells: vec![[0.0; 11]; 40],
            part_kinetic: 7.0,
            part_momentum: [0.0; 3],
        };
        let mut count = 0;
        for name in reference
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
        {
            assert!(value(&sample, name).is_ok(), "unmapped {name}");
            count += 1;
        }
        assert_eq!(count, 663);
        assert_eq!(value(&sample, "NO NAME").unwrap(), 10.0);
        assert_eq!(value(&sample, "Part number 1 KE").unwrap(), 7.0);
        for name in [
            "unknown",
            "TIME STEP",
            "CT3AV30D00_th_nodes 0 ~1",
            "CT3AV30D00_th_Shell 41 ~1",
            "CT3AV30D00_th_Shell 1 ~12",
        ] {
            assert!(value(&sample, name).is_err());
        }
        let mut nonfinite = sample;
        nonfinite.internal = f64::NAN;
        assert!(value(&nonfinite, "INTERNAL ENERGY").is_err());
    }
    #[test]
    fn mesh_and_initial_energy_match_original_geometry() {
        let p = points();
        let c = connectivity();
        assert_eq!(p.len(), 32);
        assert_eq!(c.len(), 40);
        let area: f64 = c.iter().map(|n| element(*n, &p).area).sum();
        assert!((area - 1.525 * 12.25).abs() < 1e-12);
        let mut nodal_mass = [0.0; 32];
        for nodes in &c {
            let e = element(*nodes, &p);
            let m = e.area * DENSITY * THICKNESS;
            let fractions = mass_fractions(&e);
            assert!((fractions.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            for (&n, fraction) in nodes.iter().zip(fractions) {
                nodal_mass[n] += fraction * m;
            }
        }
        let moving_mass: f64 = [8, 9, 10, 19, 20, 21, 30, 31]
            .into_iter()
            .map(|n| nodal_mass[n])
            .sum();
        assert!((nodal_mass.iter().sum::<f64>() - 16.0145015625).abs() < 1e-12);
        assert!((0.5 * moving_mass * 0.0117208_f64.powi(2) - 0.00024750299538057156).abs() < 1e-16);
        assert!(fixed(0, 2));
        assert!(!fixed(10, 2));
        assert!(fixed(11, 2));
        assert!(!fixed(21, 2));
        assert!(solve(f64::NAN).is_err());
    }

    #[test]
    fn radial_plane_stress_projection_and_tangent() {
        let model = Ct3Material {
            compute_tangent: true,
        };
        let mut state = PlasticState::new_3d();
        let strain = [0.02, -0.004, 0.0, 0.01, 0.0, 0.0];
        let result = model.update(&state, &strain);
        assert!(result.yielding);
        let [x, y, _, xy, _, _] = result.stress;
        assert!(((x * x + y * y - x * y + 3.0 * xy * xy).sqrt() - 0.00295).abs() < 1e-14);
        for j in [0, 1, 3] {
            let mut plus = strain;
            let mut minus = strain;
            plus[j] += 1e-8;
            minus[j] -= 1e-8;
            let a = model.update(&state, &plus);
            let b = model.update(&state, &minus);
            for i in 0..6 {
                let numerical = (a.stress[i] - b.stress[i]) / 2e-8;
                assert!((numerical - result.tangent[6 * i + j]).abs() < 1e-9);
            }
        }
        assert_eq!(state.equiv_plastic_strain, 0.0);
        model.commit(&mut state, &result);
        assert!(state.equiv_plastic_strain > 0.0);
        let unloaded = model.update(&state, &strain.map(|v| -0.001 * v));
        assert!(!unloaded.yielding);
        state.equiv_plastic_strain = 1.0;
        let capped = model.update(&state, &strain);
        let [x, y, _, xy, _, _] = capped.stress;
        assert!(((x * x + y * y - x * y + 3.0 * xy * xy).sqrt() - 0.00345).abs() < 1e-14);
    }
    #[test]
    fn free_motion_work_balance_converges_quadratically() {
        let balance = |dt| {
            let run = solve(dt).unwrap();
            let initial = run[0].kinetic + run[0].rotation;
            run.iter()
                .map(|s| (s.internal + s.kinetic + s.rotation - initial).abs() / initial)
                .fold(0.0, f64::max)
        };
        let coarse = balance(0.05);
        let fine = balance(0.025);
        assert!(fine < 1e-4, "physical work balance: {fine}");
        assert!(fine < 0.35 * coarse, "coarse={coarse}, fine={fine}");
    }
}
