//! Full original LAW42 reference-state initialization and explicit solid dynamics.

// Rust guideline compliant 2026-02-21
use super::native::{END, Model};
use sonium_fem::physics::solid::{
    nonlinear_solid::HexExplicitGeom,
    plasticity::{
        foam_explicit::{rotate_voigt6, spin_increment},
        law_foams::{jacobi_eigen_c1, voigt_from_principal},
    },
};
#[expect(
    dead_code,
    reason = "Shared module also contains bulk defaults for other original fixtures"
)]
#[path = "solid_stabilization.rs"]
mod stabilization;
use stabilization::solid_hourglass;

type Tensor = [f64; 6];
#[derive(Debug, Clone, Default)]
struct State {
    strain: Tensor,
    stress: Tensor,
    wave_modulus: f64,
}

/// Evaluates the original Ogden terms in principal logarithmic strain axes.
fn response(model: &Model, strain: &Tensor, density: f64) -> (Tensor, f64) {
    let (principal, axes) = jacobi_eigen_c1(strain, 12);
    let trace = principal.iter().sum::<f64>();
    let j = trace.exp();
    let mut dw = [0.; 3];
    let mut cii = [0.; 3];
    let mut twice_shear = 0.;
    for &[mu, alpha] in &model.ogden_terms {
        let powers = principal.map(|e| (alpha * (e - trace / 3.)).exp());
        let mean = powers.iter().sum::<f64>() / 3.;
        twice_shear += mu * alpha;
        for d in 0..3 {
            dw[d] += mu * powers[d];
            cii[d] += mu * alpha * (powers[d] + mean);
        }
    }
    let mean = dw.iter().sum::<f64>() / 3.;
    let stress = dw.map(|v| (v - mean) / j + model.bulk * (j - 1.));
    // SIGEPS42 strain-dependent wave-speed estimate; no Prony terms in this deck.
    let factor =
        (0.81 * 0.5 / twice_shear * cii.into_iter().fold(f64::NEG_INFINITY, f64::max)).max(1.);
    let sound = ((model.bulk + (2. / 3.) * twice_shear * factor) / density).sqrt();
    (voigt_from_principal(&stress, &axes), sound)
}

fn update(
    model: &Model,
    state: &mut State,
    geom: &HexExplicitGeom,
    velocity: &[f64; 24],
    dt: f64,
    reference_increment: bool,
) -> (f64, f64) {
    let l: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..8)
                .map(|n| velocity[3 * n + a] * geom.grad_b[n][b])
                .sum()
        })
    });
    let spin = std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (l[a][b] - l[b][a])));
    let rotation = spin_increment(&spin, 0.5 * dt);
    let old = rotate_voigt6(&rotation, &state.stress);
    let mut strain = rotate_voigt6(&rotation, &state.strain);
    let mut rate = [
        l[0][0],
        l[1][1],
        l[2][2],
        0.5 * (l[0][1] + l[1][0]),
        0.5 * (l[1][2] + l[2][1]),
        0.5 * (l[2][0] + l[0][2]),
    ];
    if reference_increment {
        // Starter SDEFO3, JCVT != 0: sym(L) - 0.5 L^T L for
        // each unit reference-state increment, before MULAW accumulates strain.
        for (i, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]
            .into_iter()
            .enumerate()
        {
            rate[i] -= 0.5 * dt * (0..3).map(|k| l[k][a] * l[k][b]).sum::<f64>();
        }
    }
    for i in 0..6 {
        strain[i] += dt * rate[i];
    }
    let (stress, sound_speed) = response(model, &strain, model.density);
    let work = geom.volume
        * dt
        * (0..6)
            .map(|i| 0.5 * (old[i] + stress[i]) * rate[i] * if i < 3 { 1. } else { 2. })
            .sum::<f64>();
    state.strain = rotate_voigt6(&rotation, &strain);
    state.stress = rotate_voigt6(&rotation, &stress);
    // The wave modulus is rotation invariant; density is applied during assembly.
    state.wave_modulus = model.density * sound_speed * sound_speed;
    (work, dt * rate[..3].iter().sum::<f64>())
}

fn initialize(model: &Model) -> Result<(Vec<State>, f64), String> {
    let mut states = Vec::with_capacity(model.bricks.len());
    let mut energy = 0.;
    for brick in &model.bricks {
        let mut state = State::default();
        let delta: [[f64; 3]; 8] = brick.nodes.map(|n| {
            std::array::from_fn(|d| {
                (model.nodes[n][d] - model.reference_nodes[n][d])
                    / model.reference_iterations as f64
            })
        });
        let velocity = std::array::from_fn(|i| delta[i / 3][i % 3]);
        let mut previous_volume = brick.reference_volume;
        for step in 1..=model.reference_iterations {
            // Original XREF applies the reference-to-current path in NITRS increments.
            let coords = std::array::from_fn(|i| {
                std::array::from_fn(|d| {
                    model.reference_nodes[brick.nodes[i]][d] + step as f64 * delta[i][d]
                })
            });
            let geom = HexExplicitGeom::new(coords).map_err(|e| e.to_string())?;
            let old_mean = state.stress[..3].iter().sum::<f64>() / 3.;
            let (increment, dilatation) = update(model, &mut state, &geom, &velocity, 1., true);
            let mean = 0.5 * (old_mean + state.stress[..3].iter().sum::<f64>() / 3.);
            // Starter MULAW separates deviatoric work at mean volume from
            // pressure work over the exact volume change during XREF.
            energy += (increment - mean * geom.volume * dilatation)
                * (0.5 * (previous_volume + geom.volume) / geom.volume)
                + mean * (geom.volume - previous_volume);
            previous_volume = geom.volume;
        }
        states.push(state);
    }
    Ok((states, energy))
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub internal: f64,
    pub hourglass: f64,
    pub kinetic: f64,
    pub external: f64,
    pub balance: f64,
    pub momentum: [f64; 3],
    pub mass: f64,
    pub relaxation_events: usize,
    /// Full nodal snapshots at the requested output interval; global histories retain every step.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub displacement: Vec<[f64; 3]>,
}
impl Sample {
    pub fn channel(&self, name: &str) -> Option<f64> {
        Some(match name {
            "INTERNAL ENERGY" => self.internal,
            "HOURGLASS ENERGY" => self.hourglass,
            "KINETIC ENERGY" => self.kinetic,
            "EXTERNAL WORK" => self.external,
            "NO NAME" => self.balance,
            "MASS" => self.mass,
            "X-MOMENTUM" => self.momentum[0],
            "Y-MOMENTUM" => self.momentum[1],
            "Z-MOMENTUM" => self.momentum[2],
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "PLASTIC WORK"
            | "ROTATION ENERGY"
            | "SPRING ENERGY" => 0.,
            _ => return None,
        })
    }
}

/// Uses native kinetic-energy curvature to resolve a decreasing-energy event.
#[derive(Debug, Default)]
struct PeakSteps {
    history: Vec<(f64, f64)>,
    refining: bool,
}
impl PeakSteps {
    fn next(&mut self, time: f64, energy: f64, reset: bool, maximum: f64) -> f64 {
        if reset {
            self.history.clear();
            self.refining = false;
        }
        self.history.push((time, energy));
        if self.history.len() > 3 {
            self.history.remove(0);
        }
        if self.history.len() < 3 {
            return maximum;
        }
        let [(t0, e0), (t1, e1), (t2, e2)] = self.history[..] else {
            unreachable!()
        };
        let h0 = t1 - t0;
        let h1 = t2 - t1;
        let slope0 = (e1 - e0) / h0;
        let slope1 = (e2 - e1) / h1;
        let curvature = 2. * (slope1 - slope0) / (h0 + h1);
        if curvature < 0. {
            // Secant slope is centered at the preceding interval midpoint.
            let distance = -slope1 / curvature - 0.5 * h1;
            if distance < 8. * maximum {
                self.refining = true;
            }
            if self.refining {
                // Refinement depends only on native history and maximum step.
                // The floor makes the original first-decrease rule terminate.
                return (0.125 * distance).clamp(maximum / 1024., maximum);
            }
        }
        if self.refining {
            maximum / 1024.
        } else {
            maximum
        }
    }
}

/// Solves every original solid through the full prescribed duration.
///
/// # Errors
/// Rejects invalid time steps, inverted elements, and nonfinite states.
pub fn solve(model: &Model, requested_dt: f64, output: f64) -> Result<Vec<Sample>, String> {
    if !requested_dt.is_finite() || requested_dt <= 0. || !output.is_finite() || output <= 0. {
        return Err("invalid native time step or output interval".into());
    }
    let maximum_dt = requested_dt.min(END);
    let mut dt = 0.;
    let mut time = 0.;
    let mut peak_steps = PeakSteps::default();
    let (mut states, mut internal) = initialize(model)?;
    let mut x = model.nodes.clone();
    let mut previous = x.clone();
    let mut velocity = vec![[0.; 3]; x.len()];
    let (mut hourglass, mut external, mut previous_ke) = (0., 0., 0.);
    let mut relaxation_peak = 0.;
    let mut relaxation_events = 0;
    let mut next_output = 0.;
    let mut samples = Vec::new();
    let mass = model.mass.iter().sum();
    // Reject a stalled controller rather than returning a truncated history.
    for step in 0..10_000_000 {
        let mut force = vec![[0.; 3]; x.len()];
        for (e, brick) in model.bricks.iter().enumerate() {
            let end = HexExplicitGeom::new(brick.nodes.map(|n| x[n])).map_err(|e| e.to_string())?;
            let v = std::array::from_fn(|i| velocity[brick.nodes[i / 3]][i % 3]);
            let mid = HexExplicitGeom::new(
                brick
                    .nodes
                    .map(|n| std::array::from_fn(|d| 0.5 * (x[n][d] + previous[n][d]))),
            )
            .map_err(|e| e.to_string())?;
            if step > 0 {
                internal += update(model, &mut states[e], &mid, &v, dt, false).0;
            }
            let density = model.density * brick.reference_volume / mid.volume;
            let stress = states[e].stress;
            let sound = (states[e].wave_modulus / density).sqrt();
            let (hg, power) = solid_hourglass(&mid, &v, density, sound);
            if step > 0 {
                hourglass += power * dt;
            }
            let div: f64 = (0..8)
                .map(|n| (0..3).map(|d| v[3 * n + d] * mid.grad_b[n][d]).sum::<f64>())
                .sum();
            let length = mid.volume.cbrt();
            let q = if div < 0. {
                density
                    * (model.bulk_viscosity[0].powi(2) * length * length * div * div
                        - model.bulk_viscosity[1] * sound * length * div)
            } else {
                0.
            };
            if step > 0 {
                internal -= q * mid.volume * div * dt;
            }
            for n in 0..8 {
                let b = end.grad_b[n];
                let traction = [
                    (stress[0] - q) * b[0] + stress[3] * b[1] + stress[5] * b[2],
                    stress[3] * b[0] + (stress[1] - q) * b[1] + stress[4] * b[2],
                    stress[5] * b[0] + stress[4] * b[1] + (stress[2] - q) * b[2],
                ];
                for d in 0..3 {
                    force[brick.nodes[n]][d] -= end.volume * traction[d] + hg[3 * n + d];
                }
            }
        }
        let mut centered = velocity.clone();
        for n in 0..x.len() {
            for d in 0..3 {
                if model.fixed[n][d] {
                    force[n][d] = 0.;
                    centered[n][d] = 0.;
                } else if step > 0 {
                    centered[n][d] += 0.5 * dt * force[n][d] / model.mass[n];
                }
            }
        }
        let mut kinetic: f64 = centered
            .iter()
            .zip(&model.mass)
            .map(|(v, m)| 0.5 * m * v.iter().map(|a| a * a).sum::<f64>())
            .sum();
        // STATIC runs before ECRIT: ENCIN is the previous cycle's reported
        // energy, compared with STATIC's saved ENCINO. ECRIT then centers the
        // reset half-step velocity with the current acceleration.
        let reset = step > 0 && previous_ke < relaxation_peak;
        if reset {
            external -= previous_ke;
            velocity.fill([0.; 3]);
            for n in 0..x.len() {
                centered[n] = std::array::from_fn(|d| 0.5 * dt * force[n][d] / model.mass[n]);
            }
            kinetic = centered
                .iter()
                .zip(&model.mass)
                .map(|(v, m)| 0.5 * m * v.iter().map(|a| a * a).sum::<f64>())
                .sum();
            relaxation_peak = 0.;
            relaxation_events += 1;
        } else {
            relaxation_peak = previous_ke;
        }
        previous_ke = kinetic;
        let snapshot = time + 1e-12 >= next_output || time >= END;
        {
            let momentum = std::array::from_fn(|d| {
                centered
                    .iter()
                    .zip(&model.mass)
                    .map(|(v, m)| m * v[d])
                    .sum()
            });
            samples.push(Sample {
                time,
                internal,
                hourglass,
                kinetic,
                external,
                balance: internal + hourglass + kinetic - external,
                momentum,
                mass,
                relaxation_events,
                displacement: if snapshot {
                    x.iter()
                        .zip(&model.nodes)
                        .map(|(x, r)| std::array::from_fn(|d| x[d] - r[d]))
                        .collect()
                } else {
                    Vec::new()
                },
            });
            if snapshot {
                next_output += output;
            }
        }
        if time >= END {
            break;
        }
        let next_dt = peak_steps
            .next(time, kinetic, reset, maximum_dt)
            .min(END - time);
        if !next_dt.is_finite() || next_dt <= 0. || time + next_dt == time {
            return Err("native event refinement stalled".into());
        }
        previous.clone_from(&x);
        for n in 0..x.len() {
            for d in 0..3 {
                if !model.fixed[n][d] {
                    velocity[n][d] += 0.5 * (dt + next_dt) * force[n][d] / model.mass[n];
                    x[n][d] += next_dt * velocity[n][d];
                }
            }
        }
        time = (time + next_dt).min(END);
        dt = next_dt;
        if !x.iter().chain(&velocity).flatten().all(|v| v.is_finite()) || !internal.is_finite() {
            return Err(format!("nonfinite native state at step {step}"));
        }
    }
    if samples.last().is_none_or(|s| s.time != END) {
        return Err("native integration did not reach the original end time".into());
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::nonlinear_solid::{HyperelasticMaterial, OgdenMaterial};
    #[test]
    fn native_energy_peak_is_resolved_without_external_event_times() {
        let mut controller = PeakSteps::default();
        let maximum = 0.003;
        let mut time: f64 = 0.;
        let peak = 0.107;
        let mut previous = 0.;
        for iteration in 0..1000 {
            let energy = 1. - (time - peak) * (time - peak);
            if iteration > 0 && energy < previous {
                assert!((time - peak).abs() < 2. * maximum / 1024.);
                return;
            }
            let h = controller.next(time, energy, false, maximum);
            assert!(h.is_finite() && h > 0. && h <= maximum);
            previous = energy;
            time += h;
        }
        panic!("energy maximum was never crossed");
    }

    #[test]
    fn original_reference_initialization_matches_independent_starter_energy() {
        let model = Model::original().unwrap();
        let (states, energy) = initialize(&model).unwrap();
        assert_eq!(states.len(), 1000);
        for state in &states {
            let (direct, sound) = response(&model, &state.strain, model.density);
            for (actual, expected) in state.stress.iter().zip(direct) {
                assert!((actual - expected).abs() < 1e-8);
            }
            assert!((state.wave_modulus - model.density * sound * sound).abs() < 1e-8);
        }
        // Original OpenCourant time-zero energy, rounded by its history writer.
        assert!(
            (energy - 3_526_834.).abs() < 0.5,
            "initialized energy: {energy}"
        );
    }

    #[test]
    fn principal_response_matches_independent_energy_derivative() {
        let model = Model::original().unwrap();
        let material = OgdenMaterial::new(vec![827.6, 55.], vec![2., -2.], model.bulk);
        for stretch in [[1., 1., 1.], [1.1, 0.9, 0.7], [0.8, 1.2, 1.1]] {
            let strain = [
                f64::ln(stretch[0]),
                f64::ln(stretch[1]),
                f64::ln(stretch[2]),
                0.,
                0.,
                0.,
            ];
            let (s, c) = response(&model, &strain, model.density);
            let f = [stretch[0], 0., 0., 0., stretch[1], 0., 0., 0., stretch[2]];
            let p = material.stress(&f);
            let j = stretch.iter().product::<f64>();
            for d in 0..3 {
                let expected = p[4 * d] * stretch[d] / j;
                assert!((s[d] - expected).abs() < 2e-3, "{} {}", s[d], expected);
            }
            assert!(c.is_finite() && c > 0.);
            // Rotating the strain must rotate stress and preserve wave speed;
            // assembly reuses this invariant after the corotational update.
            let rotation = [[0.6, -0.8, 0.], [0.8, 0.6, 0.], [0., 0., 1.]];
            let (rotated, rotated_speed) =
                response(&model, &rotate_voigt6(&rotation, &strain), model.density);
            let expected = rotate_voigt6(&rotation, &s);
            for (actual, expected) in rotated.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-8);
            }
            assert!((rotated_speed - c).abs() < 1e-10);
        }
    }
}
