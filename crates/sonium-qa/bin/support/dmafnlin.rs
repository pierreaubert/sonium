//! Full fifteen-brick DMAFNLIN diagnostic; parity remains unverified.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::{
    elasticity::{
        IsotropicMaterial,
        viscoelastic_time::{
            BoltzmannSolid, BoltzmannState, FoamRelaxation, FoamRelaxationState, KelvinState,
            StandardLinearSolid,
        },
    },
    plasticity::principal_foam::PrincipalFoamCurve,
};

pub const END: f64 = 0.0201;
const RHO: f64 = 2e-10;
const VOLUME: f64 = 1000.0;
const NODE_MASS: f64 = RHO * VOLUME / 8.0;
const CORNERS: [[f64; 3]; 8] = [
    [0., 0., 0.],
    [10., 0., 0.],
    [10., 10., 0.],
    [0., 10., 0.],
    [0., 0., 10.],
    [10., 0., 10.],
    [10., 10., 10.],
    [0., 10., 10.],
];
// q, v, internal strain, work pair, objective total strain, reference rotation.
type State = [f64; 71];

#[derive(Clone, Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: [[f64; 24]; 15],
    pub velocity: [[f64; 24]; 15],
    pub stress: [[f64; 6]; 15],
    pub density: [f64; 15],
    pub internal: [f64; 15],
    pub external: f64,
}

impl Sample {
    fn kinetic(&self, e: usize) -> f64 {
        0.5 * NODE_MASS * self.velocity[e].iter().map(|v| v * v).sum::<f64>()
    }
    fn momentum(&self, e: usize, a: usize) -> f64 {
        NODE_MASS * (0..8).map(|n| self.velocity[e][3 * n + a]).sum::<f64>()
    }
    pub fn balance(&self) -> f64 {
        self.internal.iter().sum::<f64>() + (0..15).map(|e| self.kinetic(e)).sum::<f64>()
            - self.external
    }
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(rest) = name.strip_prefix("th_nodes ") {
            let (node, a) = rest.split_once(" ~")?;
            let node = node.parse::<usize>().ok()?;
            let e = (node / 1000).checked_sub(1)?;
            let n = (node % 1000).checked_sub(1)?;
            let a = a.parse::<usize>().ok()?.checked_sub(1)?;
            if e >= 15 || n >= 8 || a >= 6 {
                return None;
            }
            return Some(if a < 3 {
                self.displacement[e][3 * n + a]
            } else {
                self.velocity[e][3 * n + a - 3]
            });
        }
        if let Some(rest) = name.strip_prefix("th_3Dsolid ") {
            let (element, a) = rest.split_once(" ~")?;
            let id = element.parse::<usize>().ok()?;
            let e = (id / 1000).checked_sub(1)?;
            if id % 1000 != 1 || e >= 15 {
                return None;
            }
            return match a.parse::<usize>().ok()? {
                1 => Some(2.0),
                a @ 2..=7 => Some(self.stress[e][a - 2]),
                8 => Some(self.internal[e] / VOLUME),
                9 => Some(self.density[e]),
                10 | 11 => Some(0.),
                _ => None,
            };
        }
        if let Some(rest) = name.strip_prefix("LAW ") {
            let (law, rest) = rest.split_once(' ')?;
            let group = [28, 33, 34, 35, 38]
                .iter()
                .position(|&n| n == law.parse::<usize>().unwrap_or(0))?;
            let (mode, field) = rest.rsplit_once(' ')?;
            let mode = ["PURE COMPRESSION", "PURE SHEAR", "HYDROSTATIC LOADING"]
                .iter()
                .position(|&s| s == mode)?;
            let e = 3 * group + mode;
            let factor = self.density[e] / RHO;
            return match field {
                "IE" => Some(self.internal[e]),
                "MASS" => Some(self.density[e] * VOLUME),
                "KE" => Some(factor * self.kinetic(e)),
                "XMOM" => Some(factor * self.momentum(e, 0)),
                "YMOM" => Some(factor * self.momentum(e, 1)),
                "ZMOM" => Some(factor * self.momentum(e, 2)),
                "HE" | "HEAT" | "ERODED" => Some(0.),
                _ => None,
            };
        }
        Some(match name {
            "MASS" => 15. * RHO * VOLUME,
            "INTERNAL ENERGY" => self.internal.iter().sum(),
            "KINETIC ENERGY" => (0..15).map(|e| self.kinetic(e)).sum(),
            "EXTERNAL WORK" => self.external,
            "X-MOMENTUM" => (0..15).map(|e| self.momentum(e, 0)).sum(),
            "Y-MOMENTUM" => (0..15).map(|e| self.momentum(e, 1)).sum(),
            "Z-MOMENTUM" => (0..15).map(|e| self.momentum(e, 2)).sum(),
            "NO NAME" => self.balance(),
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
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

fn loading(t: f64) -> (f64, f64, f64) {
    if t <= 0.008 {
        (-1000.0 * t, -1000.0, 0.0)
    } else if t <= 0.009 {
        let s = t - 0.008;
        (-8.0 - 1000.0 * s + 1e6 * s * s, -1000.0 + 2e6 * s, 2e6)
    } else if t <= 0.017 {
        (-8.0 + 1000.0 * (t - 0.009), 1000.0, 0.0)
    } else if t <= 0.018 {
        let s = t - 0.017;
        (1000.0 * s - 5e5 * s * s, 1000.0 - 1e6 * s, -1e6)
    } else {
        (0.5, 0.0, 0.0)
    }
}

// Some(scale) is prescribed motion; zero is a fixed coordinate. None is free.
fn constraint(mode: usize, node: usize, axis: usize) -> Option<f64> {
    match mode {
        0 => {
            if axis == 2 {
                Some(if node >= 4 { 1.0 } else { 0.0 })
            } else {
                None
            }
        }
        1 => Some(if node >= 4 && axis == 0 { 1.0 } else { 0.0 }),
        _ => Some(if CORNERS[node][axis] == 0.0 {
            -0.5
        } else {
            0.5
        }),
    }
}
fn enforce(s: &mut State, mode: usize, t: f64) {
    let (q, v, _) = loading(t);
    for n in 0..8 {
        for a in 0..3 {
            if let Some(scale) = constraint(mode, n, a) {
                s[3 * n + a] = scale * q;
                s[24 + 3 * n + a] = scale * v;
            }
        }
    }
}
fn gradient(n: usize, a: usize) -> f64 {
    if CORNERS[n][a] == 0.0 { -0.025 } else { 0.025 }
}
fn velocity_gradient(s: &State) -> [[f64; 3]; 3] {
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..8)
                .map(|n| s[24 + 3 * n + a] * rotated_gradient(s, n, b))
                .sum()
        })
    })
}
fn rotated_gradient(s: &State, n: usize, a: usize) -> f64 {
    (0..3).map(|b| s[62 + 3 * a + b] * gradient(n, b)).sum()
}
fn strain_rate(s: &State) -> [f64; 6] {
    let g = velocity_gradient(s);
    [
        g[0][0],
        g[1][1],
        g[2][2],
        g[0][1] + g[1][0],
        g[1][2] + g[2][1],
        g[2][0] + g[0][2],
    ]
}
fn spin(s: &State) -> [[f64; 3]; 3] {
    let g = velocity_gradient(s);
    std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (g[a][b] - g[b][a])))
}
// Jaumann transport for an engineering-strain tensor, W E - E W.
fn transport(e: [f64; 6], w: [[f64; 3]; 3]) -> [f64; 6] {
    let t = [
        [e[0], 0.5 * e[3], 0.5 * e[5]],
        [0.5 * e[3], e[1], 0.5 * e[4]],
        [0.5 * e[5], 0.5 * e[4], e[2]],
    ];
    let r: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| (0..3).map(|c| w[a][c] * t[c][b] - t[a][c] * w[c][b]).sum())
    });
    [
        r[0][0],
        r[1][1],
        r[2][2],
        2. * r[0][1],
        2. * r[1][2],
        2. * r[2][0],
    ]
}
// Transform a symmetric tensor between global and rotating reference axes.
fn rotate_tensor(e: [f64; 6], s: &State, to_local: bool, engineering: bool) -> [f64; 6] {
    let shear = if engineering { 0.5 } else { 1. };
    let t = [
        [e[0], shear * e[3], shear * e[5]],
        [shear * e[3], e[1], shear * e[4]],
        [shear * e[5], shear * e[4], e[2]],
    ];
    let q = |a: usize, b: usize| {
        if to_local {
            s[62 + 3 * b + a]
        } else {
            s[62 + 3 * a + b]
        }
    };
    let r: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..3)
                .map(|i| (0..3).map(|j| q(a, i) * t[i][j] * q(b, j)).sum::<f64>())
                .sum()
        })
    });
    [
        r[0][0],
        r[1][1],
        r[2][2],
        r[0][1] / shear,
        r[1][2] / shear,
        r[2][0] / shear,
    ]
}
struct Materials {
    foam: FoamRelaxation,
    boltzmann: BoltzmannSolid,
    kelvin: StandardLinearSolid,
    table: PrincipalFoamCurve,
}
impl Materials {
    fn new() -> Result<Self, String> {
        Ok(Self {
            foam: FoamRelaxation::new(200., 2., 0.2, 0.1)?,
            boltzmann: BoltzmannSolid::new(66.6666667, 100., 1., 1000.)?,
            kelvin: StandardLinearSolid {
                instantaneous: IsotropicMaterial::new(200., 0.),
                kelvin: IsotropicMaterial::new(2., 0.),
                shear_viscosity: 0.1,
                bulk_viscosity: 0.2 / 3.,
            },
            table: PrincipalFoamCurve::new(
                200.,
                vec![(0., 0.), (0.1, 20.), (0.9, 21.6), (1., 200.)],
            )?,
        })
    }
    fn evaluate(&self, law: usize, s: &State) -> Result<([f64; 6], [f64; 6]), String> {
        let e: [f64; 6] = std::array::from_fn(|i| s[56 + i]);
        let rate = strain_rate(s);
        let memory = std::array::from_fn(|i| s[48 + i]);
        let (stress, internal_rate) = match law {
            0 => (
                std::array::from_fn(|i| e[i] * if i < 3 { 200. } else { 100. }),
                [0.; 6],
            ),
            1 => {
                let local_strain = rotate_tensor(e, s, true, true);
                let local_rate = rotate_tensor(rate, s, true, true);
                let local_stress = self
                    .foam
                    .response(&FoamRelaxationState {
                        strain: local_strain,
                        branch_strain: memory,
                    })?
                    .stress;
                (
                    rotate_tensor(local_stress, s, false, false),
                    std::array::from_fn(|i| {
                        local_rate[i] - (if i < 3 { 1010. } else { 2020. }) * memory[i]
                    }),
                )
            }
            2 => {
                let mean = rate[..3].iter().sum::<f64>() / 3.;
                (
                    self.boltzmann
                        .response(&BoltzmannState {
                            strain: e,
                            branch_strain: memory,
                        })?
                        .stress,
                    std::array::from_fn(|i| {
                        rate[i] - if i < 3 { mean } else { 0. } - 1000. * memory[i]
                    }),
                )
            }
            3 => {
                let r = self.kelvin.response(&KelvinState { strain: memory }, e)?;
                (r.stress, r.kelvin_rate)
            }
            _ => (self.table.response(e)?.stress, [0.; 6]),
        };
        // Original LAW28/33 caps are above 1e29, and all trapped-air pressures
        // are zero. Reject departure rather than silently using an uncapped law.
        if stress.iter().any(|v| v.abs() > 1e20) {
            return Err("DMAFNLIN uncapped material domain exceeded".into());
        }
        Ok((stress, internal_rate))
    }
}
fn density(s: &State) -> f64 {
    let e: [f64; 6] = std::array::from_fn(|i| s[56 + i]);
    RHO * (1. - e[0] - e[1] - e[2])
}
fn derivative(materials: &Materials, index: usize, state: &State, t: f64) -> Result<State, String> {
    let mut s = *state;
    enforce(&mut s, index % 3, t);
    let (stress, memory_rate) = materials.evaluate(index / 3, &s)?;
    let rate = strain_rate(&s);
    let rho = density(&s);
    if !rho.is_finite() || rho <= 0. {
        return Err("nonpositive linearized density".into());
    }
    // LAW28 explicitly sets qa=1e-20; the other properties select qa=1.1
    // through the original zero-field default. All select qb=.05.
    let compression = (-rate[..3].iter().sum::<f64>()).max(0.);
    // LAW35 evaluates its acoustic speed with current reported density;
    // LAW28/33/34/38 use initial density for these fixture parameters.
    let sound_speed = if index / 3 == 3 {
        (200. / rho).sqrt()
    } else {
        1e6
    };
    let qa: f64 = if index / 3 == 0 { 1e-20 } else { 1.1 };
    let qvis = rho * compression * 10. * (qa * qa * compression * 10. + 0.05 * sound_speed);
    let total = std::array::from_fn::<_, 6, _>(|i| stress[i] - if i < 3 { qvis } else { 0. });
    let sigma = [
        [total[0], total[3], total[5]],
        [total[3], total[1], total[4]],
        [total[5], total[4], total[2]],
    ];
    let mut d = [0.; 71];
    let (_, _, acceleration) = loading(t);
    for n in 0..8 {
        for a in 0..3 {
            let i = 3 * n + a;
            let force = -VOLUME
                * (0..3)
                    .map(|b| sigma[a][b] * rotated_gradient(&s, n, b))
                    .sum::<f64>();
            d[i] = s[24 + i];
            if let Some(scale) = constraint(index % 3, n, a) {
                d[24 + i] = scale * acceleration;
                d[55] += (NODE_MASS * d[24 + i] - force) * s[24 + i];
            } else {
                d[24 + i] = force / NODE_MASS;
            }
        }
    }
    // SMALLA3 rotates the reference geometry; MULAW transports total strain.
    let w = spin(&s);
    let strain_transport = transport(std::array::from_fn(|i| s[56 + i]), w);
    let mut memory_transport = transport(std::array::from_fn(|i| s[48 + i]), w);
    if index / 3 == 1 {
        // LAW33 branch strains are stored in the rotating material frame.
        memory_transport = [0.; 6];
    }
    for i in 0..6 {
        d[48 + i] = memory_rate[i] + memory_transport[i];
        d[56 + i] = rate[i] + strain_transport[i];
    }
    for a in 0..3 {
        for b in 0..3 {
            d[62 + 3 * a + b] = (0..3).map(|c| w[a][c] * s[62 + 3 * c + b]).sum();
        }
    }
    d[54] = VOLUME * (0..6).map(|i| total[i] * rate[i]).sum::<f64>();
    Ok(d)
}

/// Solve every original brick coordinate through the full loading/unloading cycle.
///
/// # Errors
/// Rejects invalid timesteps, material-domain departures, nonfinite states,
/// and hourglass modes outside this affine fixture's zero-mode domain.
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    solve_observed(dt, 0.0001)
}

/// Solve with a uniform observation period independent of external values.
///
/// # Errors
/// Rejects invalid timesteps, observation periods, and physical-domain departures.
pub fn solve_observed(dt: f64, period: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite()
        || !(1e-9..=1e-6).contains(&dt)
        || (END / dt - (END / dt).round()).abs() > 1e-6
        || !period.is_finite()
        || period < dt
        || period > END
        || (period / dt - (period / dt).round()).abs() > 1e-6
        || (END / period - (END / period).round()).abs() > 1e-6
    {
        return Err("invalid DMAFNLIN timestep".into());
    }
    let materials = Materials::new()?;
    let mut states = [[0.; 71]; 15];
    for (i, s) in states.iter_mut().enumerate() {
        for a in 0..3 {
            s[62 + 4 * a] = 1.;
        }
        enforce(s, i % 3, 0.);
        s[55] = 0.5 * NODE_MASS * s[24..48].iter().map(|v| v * v).sum::<f64>();
    }
    let mut output = Vec::new();
    let steps = (END / dt).round() as usize;
    let stride = (period / dt).round() as usize;
    for step in 0..=steps {
        let t = step as f64 * dt;
        if step % stride == 0 {
            // All original boundary modes preserve affine motion. Retain the
            // full coordinates and fail if a nonaffine hourglass mode develops.
            for s in &states {
                for a in 0..3 {
                    let center = (0..8).map(|n| s[3 * n + a]).sum::<f64>() / 8.;
                    let slopes: [f64; 3] = std::array::from_fn(|b| {
                        (0..8).map(|n| s[3 * n + a] * gradient(n, b)).sum()
                    });
                    for n in 0..8 {
                        let affine = center
                            + (0..3)
                                .map(|b| slopes[b] * (CORNERS[n][b] - 5.))
                                .sum::<f64>();
                        if (s[3 * n + a] - affine).abs() > 1e-8 {
                            return Err("nonaffine DMAFNLIN hourglass mode".into());
                        }
                    }
                }
            }
            let mut stress = [[0.; 6]; 15];
            for i in 0..15 {
                stress[i] = materials.evaluate(i / 3, &states[i])?.0;
            }
            output.push(Sample {
                time: t,
                displacement: states.map(|s| std::array::from_fn(|i| s[i])),
                velocity: states
                    .map(|s| std::array::from_fn(|i| if step == 0 { 0. } else { s[24 + i] })),
                stress,
                density: states.map(|s| density(&s)),
                internal: states.map(|s| s[54]),
                external: if step == 0 {
                    0.
                } else {
                    states.iter().map(|s| s[55]).sum()
                },
            });
        }
        if step == steps {
            break;
        }
        for (i, s) in states.iter_mut().enumerate() {
            let a = derivative(&materials, i, s, t)?;
            let stage = |d: State, f: f64| std::array::from_fn(|j| s[j] + dt * f * d[j]);
            let b = derivative(&materials, i, &stage(a, 0.5), t + 0.5 * dt)?;
            let c = derivative(&materials, i, &stage(b, 0.5), t + 0.5 * dt)?;
            let d = derivative(&materials, i, &stage(c, 1.), t + dt)?;
            for j in 0..71 {
                s[j] += dt / 6. * (a[j] + 2. * b[j] + 2. * c[j] + d[j]);
            }
            enforce(s, i % 3, t + dt);
            if !s.iter().all(|v| v.is_finite()) {
                return Err("nonfinite DMAFNLIN trajectory".into());
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_frame_preserves_stress_power_under_rotation() {
        let mut s = [0.; 71];
        let (sin, cos) = 0.73_f64.sin_cos();
        s[62..71].copy_from_slice(&[cos, 0., sin, 0., 1., 0., -sin, 0., cos]);
        let local_strain = [0.02, -0.03, 0.01, 0.04, -0.02, 0.06];
        let local_stress = [12., -7., 3., 4., -2., 9.];
        let global_strain = rotate_tensor(local_strain, &s, false, true);
        let global_stress = rotate_tensor(local_stress, &s, false, false);
        let local_power: f64 = (0..6).map(|i| local_strain[i] * local_stress[i]).sum();
        let global_power: f64 = (0..6).map(|i| global_strain[i] * global_stress[i]).sum();
        assert!((local_power - global_power).abs() < 1e-14);
        let roundtrip = rotate_tensor(global_strain, &s, true, true);
        for i in 0..6 {
            assert!((roundtrip[i] - local_strain[i]).abs() < 1e-14);
        }

        let materials = Materials::new().unwrap();
        s[56..62].copy_from_slice(&global_strain);
        s[48..54].copy_from_slice(&[0.01, -0.02, 0.03, 0.05, 0.04, -0.01]);
        let rotated_stress = materials.evaluate(1, &s).unwrap().0;
        s[62..71].copy_from_slice(&[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        s[56..62].copy_from_slice(&local_strain);
        let aligned_stress = materials.evaluate(1, &s).unwrap().0;
        s[62..71].copy_from_slice(&[cos, 0., sin, 0., 1., 0., -sin, 0., cos]);
        let expected = rotate_tensor(aligned_stress, &s, false, false);
        for i in 0..6 {
            assert!((rotated_stress[i] - expected[i]).abs() < 1e-12);
        }
    }
}
