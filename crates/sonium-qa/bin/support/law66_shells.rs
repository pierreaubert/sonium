//! Native two-shell LAW66 specimen with prescribed axial and free lateral motion.
//!
//! Original units are g, mm, ms. Both rectangular membranes retain all original
//! in-plane degrees of freedom. Planar loading and constrained rotations leave
//! bending and hourglass modes unexcited. The registered LAW66 gate checks parity.

// Rust guideline compliant 2026-02-21
use serde::Serialize;
use sonium_fem::physics::solid::plasticity::{
    funct::{Funct1D, Table2D},
    law_metals::{Law66, Law66Rate, Law66Shell, Law66ShellState},
};
pub const END: f64 = 1.5;
const MASS: f64 = 0.21;
const NODE_MASS: f64 = MASS / 4.0;
const SIGNS: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];
#[derive(Clone, Debug, Serialize)]
pub struct Body {
    pub y: [f64; 4],
    pub vy: [f64; 4],
    pub stress: [f64; 3],
    pub thickness: f64,
    pub pla: f64,
    pub internal: f64,
    pub plastic_work: f64,
    pub work: f64,
    // Coefficient of the leading external shell-work quadrature defect.
    // MULAWGLC averages stresses with current geometry; CFINT3 uses the
    // step's pre-update thickness. The difference from trapezoidal nodal
    // force work is h/2 integral sigma : d(geometric force operator) v.
    // This is diagnostic bookkeeping, not stored energy or dissipation.
    pub geometry_work: f64,
}
impl Body {
    fn width(&self) -> f64 {
        0.5 * (-self.y[0] - self.y[1] + self.y[2] + self.y[3])
    }
    fn kinetic(&self) -> f64 {
        // Two right-edge nodes have imposed vx=-5, left-edge vx=0.
        1.3125 + 0.5 * NODE_MASS * self.vy.iter().map(|v| v * v).sum::<f64>()
    }
    fn force_y(&self, length: f64) -> [f64; 4] {
        SIGNS.map(|s| -s * 0.5 * length * self.thickness * self.stress[1])
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Sample {
    pub time: f64,
    pub bodies: [Body; 2],
}
impl Sample {
    pub fn balance(&self) -> f64 {
        if self.time == 0.0 {
            return 0.0;
        }
        self.bodies
            .iter()
            .map(|b| b.internal + b.kinetic() - b.work)
            .sum()
    }
    pub fn channel(&self, name: &str) -> Option<f64> {
        for (index, prefix) in ["SPECT ", "SPEC "].into_iter().enumerate() {
            if let Some(key) = name.strip_prefix(prefix) {
                let b = &self.bodies[index];
                return match key {
                    "MASS" => Some(MASS),
                    "IE" => Some(b.internal),
                    "KE" => Some(if self.time == 0.0 { 0.0 } else { b.kinetic() }),
                    "XMOM" => Some(if self.time == 0.0 { 0.0 } else { -0.525 }),
                    "YMOM" => Some(NODE_MASS * b.vy.iter().sum::<f64>()),
                    "ZMOM" | "HE" | "HEAT" | "ERODED" => Some(0.0),
                    _ => None,
                };
            }
        }
        for (index, prefix) in ["spect 1000000 tens ~", "spec 1000001 compr ~"]
            .into_iter()
            .enumerate()
        {
            if let Some(key) = name.strip_prefix(prefix) {
                let b = &self.bodies[index];
                return match key.parse::<usize>().ok()? {
                    i @ 1..=3 => Some(b.stress[i - 1]),
                    4..=6 | 8 => Some(0.0),
                    7 => Some(b.internal),
                    9 => Some(1.0),
                    10 | 11 => Some(b.pla),
                    _ => None,
                };
            }
        }
        match name {
            "MASS" => Some(2.0 * MASS),
            "INTERNAL ENERGY" => Some(self.bodies.iter().map(|b| b.internal).sum()),
            "PLASTIC WORK" => Some(self.bodies.iter().map(|b| b.plastic_work).sum()),
            "EXTERNAL WORK" => Some(self.bodies.iter().map(|b| b.work).sum()),
            "KINETIC ENERGY" => Some(if self.time == 0.0 {
                0.0
            } else {
                self.bodies.iter().map(Body::kinetic).sum()
            }),
            "NO NAME" => Some(self.balance()),
            "X-MOMENTUM" => Some(if self.time == 0.0 { 0.0 } else { -1.05 }),
            "Y-MOMENTUM" => Some(NODE_MASS * self.bodies.iter().flat_map(|b| b.vy).sum::<f64>()),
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
            | "ROTATION ENERGY"
            | "SPRING ENERGY"
            | "Z-MOMENTUM" => Some(0.0),
            _ => None,
        }
    }
}
fn material(rated: bool) -> Result<Law66Shell, String> {
    // Original FUNCT/5 is exactly 1 throughout this trajectory's active strain
    // range. Reject leaving that original constant branch rather than extending
    // this specialization into the nonconstant remainder of the curve.
    let flat = Funct1D::new(vec![-100.0, 82.145248], vec![1.0, 1.0])?;
    let rate = if rated {
        let table = Table2D::new(
            vec![0.0, 82.145248],
            vec![0.0, 10000.0],
            vec![1.0, 1.0, 1.001, 1.001],
        )?;
        Law66Rate::MultiTable {
            tension: table.clone(),
            compression: table,
        }
    } else {
        Law66Rate::Static
    };
    Ok(Law66Shell::new(Law66::new(
        60000.0,
        0.32,
        0.0,
        500.0,
        600.0,
        (flat.clone(), 1.0),
        (flat, 1.0),
        rate,
        false,
        0.0,
    )))
}
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0.0 || dt > 1e-4 {
        return Err("invalid native timestep".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (0.001 / dt).round() as usize;
    if stride == 0
        || (steps as f64 * dt - END).abs() > 1e-12
        || (stride as f64 * dt - 0.001).abs() > 1e-12
    {
        return Err("native timestep must divide duration and sample interval".into());
    }
    let materials = [material(false)?, material(true)?];
    let mut states = [Law66ShellState::new(), Law66ShellState::new()];
    let mut bodies = std::array::from_fn(|_| Body {
        y: [0.0, 0.0, 2.5, 2.5],
        vy: [0.0; 4],
        stress: [0.0; 3],
        thickness: 3.0,
        pla: 0.0,
        internal: 0.0,
        plastic_work: 0.0,
        work: 0.0,
        geometry_work: 0.0,
    });
    let mut run = vec![Sample {
        time: 0.0,
        bodies: bodies.clone(),
    }];
    // Initial imposed-velocity jump supplies this exact kinetic work.
    for b in &mut bodies {
        b.work = 1.3125;
    }
    for step in 0..steps {
        let t = step as f64 * dt;
        let l0 = 10.0 - 5.0 * t;
        let l1 = 10.0 - 5.0 * (t + dt);
        for index in 0..2 {
            let b = &mut bodies[index];
            let old = b.clone();
            if index == 1 {
                let f = b.force_y(l0);
                for (a, force) in f.into_iter().enumerate() {
                    b.vy[a] += 0.5 * dt * force / NODE_MASS;
                    b.y[a] += dt * b.vy[a];
                }
            }
            let width0 = old.width();
            let width1 = b.width();
            if width1 <= 0.0 {
                return Err("inverted native shell".into());
            }
            let ex = (l1 / l0).ln();
            let ey = (width1 / width0).ln();
            let rate = ex.abs().max(ey.abs()) / dt;
            if states[index].pla >= 82.145248 || rate > 10000.0 {
                return Err("native trajectory left original material branch".into());
            }
            let (next, out) = materials[index].step_at_rate(&states[index], ex, ey, 0.0, rate);
            b.thickness *= out.dezz.exp();
            b.stress = next.stress;
            b.pla = next.pla;
            let hmid = (old.thickness * b.thickness).sqrt();
            let lmid = 0.5 * (l0 + l1);
            let wmid = 0.5 * (width0 + width1);
            let volume = lmid * wmid * hmid;
            let sx = 0.5 * (old.stress[0] + b.stress[0]);
            let sy = 0.5 * (old.stress[1] + b.stress[1]);
            b.internal += volume * (sx * ex + sy * ey);
            b.plastic_work += volume * out.yld * out.dpla;
            b.work += sx * hmid * wmid * (l1 - l0);
            // Half the stress contracted with the changing force geometry.
            // Multiplication by the external observation timestep happens only
            // in `at`; this coefficient never changes native mechanics/work.
            b.geometry_work += 0.5
                * (sx * (b.thickness * width1 - old.thickness * width0) * (l1 - l0) / dt
                    + sy * (b.thickness * l1 - old.thickness * l0) * (width1 - width0) / dt);
            if index == 1 {
                let f = b.force_y(l1);
                for (a, force) in f.into_iter().enumerate() {
                    b.vy[a] += 0.5 * dt * force / NODE_MASS;
                }
            }
            states[index] = next;
        }
        if (step + 1) % stride == 0 {
            run.push(Sample {
                time: (step + 1) as f64 * dt,
                bodies: bodies.clone(),
            });
        }
    }
    Ok(run)
}
pub fn at(run: &[Sample], t: f64, name: &str, h: f64) -> Result<f64, String> {
    if run.len() < 2
        || run[0].time != 0.0
        || (run.last().unwrap().time - END).abs() > 1e-12
        || !h.is_finite()
        || h <= 0.0
        || !t.is_finite()
        || !(0.0..=END).contains(&t)
    {
        return Err("invalid native observation".into());
    }
    let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
    let i = j.saturating_sub(1);
    let weight = if j == i {
        0.0
    } else {
        (t - run[i].time) / (run[j].time - run[i].time)
    };
    let observe = |s: &Sample| -> Result<f64, String> {
        let value = s
            .channel(name)
            .ok_or_else(|| format!("unsupported channel {name}"))?;
        let defect = h * s.bodies.iter().map(|b| b.geometry_work).sum::<f64>();
        Ok(match name {
            "NO NAME" => value + defect,
            "EXTERNAL WORK" => value - defect,
            _ => value,
        })
    };
    let a = observe(&run[i])?;
    let b = observe(&run[j])?;
    Ok(a + weight * (b - a))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_motion_stress_and_plastic_work_converge() {
        let coarse = solve(1e-5).unwrap();
        let fine = solve(5e-6).unwrap();
        for body in 0..2 {
            for observable in 0..7 {
                let mut error = 0.0;
                let mut norm = 0.0;
                for (a, b) in coarse.iter().zip(&fine).skip(1) {
                    let value = |s: &Sample| {
                        let b = &s.bodies[body];
                        match observable {
                            0 => b.y[2],
                            1 => b.vy[2],
                            2 => b.stress[0],
                            3 => b.stress[1],
                            4 => b.pla,
                            5 => b.internal,
                            _ => b.plastic_work,
                        }
                    };
                    error += (value(a) - value(b)).powi(2);
                    norm += value(b).powi(2);
                }
                assert!(
                    error.sqrt() <= 0.001 * norm.sqrt() + 1e-10,
                    "body {body} observable {observable}: {error}/{norm}"
                );
            }
        }
    }

    #[test]
    fn original_free_coordinates_move_and_preserve_momentum() {
        let run = solve(1e-5).unwrap();
        assert!((run.last().unwrap().time - END).abs() < 1e-12);
        for s in &run {
            assert_eq!(s.bodies[0].y, [0.0, 0.0, 2.5, 2.5]);
            assert!(s.bodies[1].vy.iter().sum::<f64>().abs() < 1e-12);
        }
        let last = run.last().unwrap();
        assert!(last.bodies[1].y[0] < 0.0 && last.bodies[1].y[2] > 2.5);
        assert!(
            last.bodies
                .iter()
                .all(|b| b.pla > 1.0 && b.plastic_work > 0.0)
        );
        assert!(last.balance().abs() < 1e-3);
    }
}
