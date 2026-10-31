//! Native original LAW35 shell membrane with independent Kelvin-state evolution.
//!
//! Original loading, geometry and supports preserve the flat membrane subspace.
//! All four in-plane free nodal coordinates are integrated; transverse motion
//! and bending vanish by symmetry. The registered LAW35 gate verifies all histories.

// Rust guideline compliant 2026-02-21

use serde::Serialize;
use sonium_fem::physics::solid::elasticity::{
    IsotropicMaterial,
    viscoelastic_time::{KelvinState, StandardLinearSolid},
};
pub const END: f64 = 4e-5;
pub const MASS: f64 = 2e-4;
const INITIAL: [[f64; 2]; 4] = [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01]];
// Positions, velocities, four (in-plane strain + Kelvin strain) blocks,
// stress work, external work, dashpot dissipation, and shell viscosity work.
type State = [f64; 56];
#[derive(Clone, Debug, Serialize)]
pub struct Sample {
    pub time: f64,
    pub position: [[f64; 2]; 4],
    pub velocity: [[f64; 2]; 4],
    pub stress: [f64; 3],
    pub thickness: f64,
    pub internal: f64,
    pub work: f64,
    pub dissipation: f64,
    pub shell_viscosity_work: f64,
}
impl Sample {
    pub fn kinetic(&self) -> f64 {
        MASS / 8.0 * self.velocity.iter().flatten().map(|v| v * v).sum::<f64>()
    }
    pub fn balance(&self) -> f64 {
        self.internal + self.shell_viscosity_work + self.kinetic() - self.work
    }
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(c) = name.strip_prefix("FLEXPURSD00_th_nodes 2 ~") {
            return match c.parse::<usize>().ok()? {
                1 => Some(self.position[1][0] - INITIAL[1][0]),
                2 => Some(self.position[1][1]),
                3 | 6 => Some(0.0),
                4 => Some(self.velocity[1][0]),
                5 => Some(self.velocity[1][1]),
                _ => None,
            };
        }
        if let Some(c) = name.strip_prefix("shell 1 FLEXPURSD00_th_3Dsolid ~") {
            return match c.parse::<usize>().ok()? {
                i @ 1..=3 => Some(self.stress[i - 1]),
                4..=6 | 8 | 10 | 11 => Some(0.0),
                7 => Some(self.internal + 0.5 * self.shell_viscosity_work),
                9 => Some(1.0),
                _ => None,
            };
        }
        match name {
            // The old force entering MULAWGLC already includes the previous
            // CBAVISC term; the new force does not yet include it. Its
            // trapezoidal stress work therefore reports half this dashpot work.
            "INTERNAL ENERGY" => Some(self.internal + 0.5 * self.shell_viscosity_work),
            "EXTERNAL WORK" => Some(self.work),
            "NO NAME" => Some(self.balance() - 0.5 * self.shell_viscosity_work),
            "KINETIC ENERGY" => Some(self.kinetic()),
            "MASS" => Some(MASS),
            "X-MOMENTUM" => Some(MASS / 4.0 * self.velocity.iter().map(|v| v[0]).sum::<f64>()),
            "Y-MOMENTUM" => Some(MASS / 4.0 * self.velocity.iter().map(|v| v[1]).sum::<f64>()),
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
            | "SPRING ENERGY"
            | "Z-MOMENTUM" => Some(0.0),
            _ => None,
        }
    }
}
fn supported(node: usize, axis: usize) -> bool {
    match axis {
        0 => node == 0 || node == 3,
        _ => node == 0 || node == 1,
    }
}
fn material() -> StandardLinearSolid {
    StandardLinearSolid {
        instantaneous: IsotropicMaterial::new(50e9, 0.3),
        kelvin: IsotropicMaterial::new(20e9, 0.3),
        shear_viscosity: 80000.0,
        bulk_viscosity: 2.0 * 80000.0 / 3.0,
    }
}
// The normal membrane strains use four-point quadrature. QBAT's membrane
// shear uses the element-average gradient (equal to the center gradient for
// a bilinear planar quadrilateral). Use its transpose for shear forces too.
fn gradient(x: &[[f64; 2]; 4], xi: f64, eta: f64) -> Result<([[f64; 2]; 4], f64), String> {
    let signs = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let d = signs.map(|[a, b]| [0.25 * a * (1.0 + b * eta), 0.25 * b * (1.0 + a * xi)]);
    let j: [[f64; 2]; 2] =
        std::array::from_fn(|i| std::array::from_fn(|k| (0..4).map(|a| x[a][i] * d[a][k]).sum()));
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !det.is_finite() || det <= 0.0 {
        return Err("inverted or invalid native shell".into());
    }
    let grad = d.map(|p| {
        [
            (j[1][1] * p[0] - j[1][0] * p[1]) / det,
            (-j[0][1] * p[0] + j[0][0] * p[1]) / det,
        ]
    });
    Ok((grad, det))
}
fn evaluate(y: &State, time: f64, quadrature_shift: f64) -> Result<(State, Sample), String> {
    let x: [[f64; 2]; 4] = std::array::from_fn(|a| std::array::from_fn(|i| y[2 * a + i]));
    let v: [[f64; 2]; 4] = std::array::from_fn(|a| std::array::from_fn(|i| y[8 + 2 * a + i]));
    let mut dy = [0.0; 56];
    let mut force = [[0.0; 2]; 4];
    let mut mean_stress = [0.0; 3];
    let mut mean_thickness = 0.0;
    let mut area = 0.0;
    let (shear_grad, _) = gradient(&x, 0.0, 0.0)?;
    let shear_rate: f64 = (0..4)
        .map(|a| v[a][0] * shear_grad[a][1] + v[a][1] * shear_grad[a][0])
        .sum();
    let g = 1.0 / 3.0_f64.sqrt();
    let points = [[-g, -g], [g, -g], [g, g], [-g, g]];
    for (gp, [xi, eta]) in points.into_iter().enumerate() {
        let (grad, det) = gradient(&x, xi, eta)?;
        let l: [[f64; 2]; 2] = std::array::from_fn(|i| {
            std::array::from_fn(|k| (0..4).map(|a| v[a][i] * grad[a][k]).sum())
        });
        let spin = 0.5 * (l[0][1] - l[1][0]);
        let offset = 16 + 9 * gp;
        let strain = [y[offset], y[offset + 1], y[offset + 2]];
        let state = KelvinState {
            strain: std::array::from_fn(|i| y[offset + 3 + i]),
        };
        let response = material().plane_stress_response(&state, strain)?;
        let sigma = [
            response.response.stress[0],
            response.response.stress[1],
            response.response.stress[3],
        ];
        // All five through-thickness points share the same membrane state.
        let h = 0.001 * response.strain[2].exp();
        let volume = det * h;
        // Diagnostic first variation of QBAT's sequential quarter-thickness
        // updates. Centering the four stages isolates their antisymmetric
        // force contribution; zero shift is the physical native solve.
        let kr = response.response.kelvin_rate;
        let thickness_rate = h * (kr[2] - 0.3 / (1.0 - 0.3) * (l[0][0] + l[1][1] - kr[0] - kr[1]));
        let force_volume = det * (h + quadrature_shift * (gp as f64 - 1.5) * thickness_rate / 4.0);
        if !h.is_finite() || !(0.0005..0.002).contains(&h) {
            return Err("shell thickness left original trajectory domain".into());
        }
        // Original ISHELL=12 resolves dn=0 to 0.001. The membrane dashpot
        // is separate from LAW35's Kelvin element. Density follows conserved
        // element mass; the wave modulus is E/(1-nu^2), not the relaxed modulus.
        let rho = (MASS / 4.0) / volume;
        let sound_speed = (50e9 / (1.0 - 0.3 * 0.3) / rho).sqrt();
        let viscosity = 2.0_f64.sqrt() * 0.001 * rho * sound_speed * det.sqrt();
        let viscous = [
            viscosity * (l[0][0] + 0.3 * l[1][1]),
            viscosity * (l[1][1] + 0.3 * l[0][0]),
            viscosity * shear_rate / (2.0 * (1.0 + 0.3)),
        ];
        let total: [f64; 3] = std::array::from_fn(|i| sigma[i] + viscous[i]);
        dy[55] += volume * (viscous[0] * l[0][0] + viscous[1] * l[1][1] + viscous[2] * shear_rate);
        for a in 0..4 {
            force[a][0] -= force_volume * (total[0] * grad[a][0] + total[2] * shear_grad[a][1]);
            force[a][1] -= force_volume * (total[2] * shear_grad[a][0] + total[1] * grad[a][1]);
        }
        dy[offset] = l[0][0] + spin * strain[2];
        dy[offset + 1] = l[1][1] - spin * strain[2];
        dy[offset + 2] = shear_rate + 2.0 * spin * (strain[1] - strain[0]);
        dy[offset + 3..offset + 9].copy_from_slice(&response.response.kelvin_rate);
        dy[offset + 3] += spin * state.strain[3];
        dy[offset + 4] -= spin * state.strain[3];
        dy[offset + 6] += 2.0 * spin * (state.strain[1] - state.strain[0]);
        dy[offset + 7] -= spin * state.strain[5];
        dy[offset + 8] += spin * state.strain[4];
        dy[52] += volume * (sigma[0] * l[0][0] + sigma[1] * l[1][1] + sigma[2] * shear_rate);
        dy[54] += volume * response.response.dissipation_rate;
        for i in 0..3 {
            mean_stress[i] += det * sigma[i];
        }
        mean_thickness += det * h;
        area += det;
    }
    // /CLOAD function -2000, scale 0.5, on nodes 2 and 3.
    for a in [1, 2] {
        force[a][0] -= 1000.0;
        dy[53] -= 1000.0 * v[a][0];
    }
    for a in 0..4 {
        for i in 0..2 {
            if !supported(a, i) {
                dy[2 * a + i] = v[a][i];
                dy[8 + 2 * a + i] = force[a][i] / (MASS / 4.0);
            }
        }
    }
    Ok((
        dy,
        Sample {
            time,
            position: x,
            velocity: v,
            stress: mean_stress.map(|s| s / area),
            thickness: mean_thickness / area,
            internal: y[52],
            work: y[53],
            dissipation: y[54],
            shell_viscosity_work: y[55],
        },
    ))
}
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    solve_quadrature_probe(dt, 0.0)
}
/// Runs a diagnostic quadrature-order perturbation, independent of integration dt.
///
/// This is not a physical solver mode or an accepted parity observation. Its
/// signed time shift exposes the first-order force asymmetry for investigation.
pub fn solve_quadrature_probe(dt: f64, quadrature_shift: f64) -> Result<Vec<Sample>, String> {
    if !quadrature_shift.is_finite() || quadrature_shift.abs() > 1e-8 {
        return Err("invalid diagnostic quadrature shift".into());
    }
    if !dt.is_finite() || dt <= 0.0 || dt > 1e-7 {
        return Err("invalid native viscoelastic timestep".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (4e-8 / dt).round() as usize;
    if stride == 0
        || (steps as f64 * dt - END).abs() > 1e-15
        || (stride as f64 * dt - 4e-8).abs() > 1e-15
    {
        return Err("timestep must divide duration and output interval".into());
    }
    let mut y = [0.0; 56];
    for a in 0..4 {
        for i in 0..2 {
            y[2 * a + i] = INITIAL[a][i];
        }
    }
    let mut samples = vec![evaluate(&y, 0.0, quadrature_shift)?.1];
    for step in 0..steps {
        let t = step as f64 * dt;
        let a = evaluate(&y, t, quadrature_shift)?.0;
        let stage = |k: &State, s: f64| std::array::from_fn(|i| y[i] + s * dt * k[i]);
        let b = evaluate(&stage(&a, 0.5), t + 0.5 * dt, quadrature_shift)?.0;
        let c = evaluate(&stage(&b, 0.5), t + 0.5 * dt, quadrature_shift)?.0;
        let d = evaluate(&stage(&c, 1.0), t + dt, quadrature_shift)?.0;
        for i in 0..56 {
            y[i] += dt / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]);
        }
        if (step + 1) % stride == 0 {
            samples.push(evaluate(&y, (step + 1) as f64 * dt, quadrature_shift)?.1);
        }
    }
    Ok(samples)
}
pub fn at(run: &[Sample], t: f64, name: &str, h: f64) -> Result<f64, String> {
    if run.is_empty()
        || run.first().is_some_and(|s| s.time != 0.0)
        || run.last().is_some_and(|s| (s.time - END).abs() > 1e-15)
        || !t.is_finite()
        || !(0.0..=END).contains(&t)
        || !h.is_finite()
        || h <= 0.0
    {
        return Err("invalid observation".into());
    }
    let velocity = name
        .strip_prefix("FLEXPURSD00_th_nodes 2 ~")
        .and_then(|s| s.parse::<usize>().ok())
        .is_some_and(|i| (4..=6).contains(&i));
    let t = if velocity { (t - h / 2.0).max(0.0) } else { t };
    let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
    let i = j.saturating_sub(1);
    let span = run[j].time - run[i].time;
    let w = if span > 0.0 {
        (t - run[i].time) / span
    } else {
        0.0
    };
    let a = run[i]
        .channel(name)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    let b = run[j]
        .channel(name)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    Ok(a + w * (b - a))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_free_membrane_trajectory_is_passive_and_balanced() {
        let r = solve(2e-8).unwrap();
        let last = r.last().unwrap();
        assert!((last.time - END).abs() < 1e-15);
        assert!(last.dissipation > 0.0);
        assert!(last.shell_viscosity_work > 0.0);
        for s in &r {
            assert!(s.balance().abs() / last.work < 1e-7);
            assert!(s.dissipation >= 0.0);
        }
        assert!(last.position[1][0] < 0.01);
        assert!(last.position[2][1] > 0.01);
    }
    #[test]
    fn assumed_shear_preserves_affine_fields_on_distorted_quads() {
        let x = [[0.0, 0.0], [0.012, -0.001], [0.009, 0.011], [-0.002, 0.008]];
        let (grad, _) = gradient(&x, 0.0, 0.0).unwrap();
        // An affine velocity field has the same exact shear at every point.
        let v = x.map(|[x, y]| [2.0 * x + 3.0 * y + 0.4, -x + 4.0 * y - 0.2]);
        let shear: f64 = (0..4)
            .map(|a| v[a][0] * grad[a][1] + v[a][1] * grad[a][0])
            .sum();
        assert!((shear - 2.0).abs() < 1e-13);
    }
    #[test]
    fn assumed_shear_forces_preserve_virtual_work_with_nonuniform_stress() {
        let mut y = [0.0; 56];
        let x = [[0.0, 0.0], [0.009, 0.0], [0.011, 0.012], [0.0, 0.008]];
        for a in 0..4 {
            for i in 0..2 {
                y[2 * a + i] = x[a][i];
                if !supported(a, i) {
                    y[8 + 2 * a + i] = (2 * a + i) as f64 - 4.5;
                }
            }
        }
        for gp in 0..4 {
            y[16 + 9 * gp] = 0.0001 * (gp + 1) as f64;
            y[18 + 9 * gp] = 0.0003 * (gp + 1) as f64;
        }
        let (dy, _) = evaluate(&y, 0.0, 0.0).unwrap();
        let kinetic_power: f64 = (0..8).map(|i| MASS / 4.0 * y[8 + i] * dy[8 + i]).sum();
        assert!((kinetic_power + dy[52] + dy[55] - dy[53]).abs() < 1e-10);
    }
    #[test]
    fn native_temporal_refinement_converges() {
        let a = solve(4e-8).unwrap();
        let b = solve(2e-8).unwrap();
        let c = solve(1e-8).unwrap();
        let error = |r: &[Sample]| {
            r.iter()
                .zip(&c)
                .map(|(a, b)| (a.position[1][0] - b.position[1][0]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!(error(&b) < 0.2 * error(&a));
    }
}
