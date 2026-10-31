//! Native original LAW12/14 three-brick orientation trajectory.
//!
//! The original path remains elastic and affine, but its lateral coordinates
//! are free and respond to the original default artificial bulk viscosity.

// Rust guideline compliant 2026-02-21

use serde::Serialize;
use sonium_compute::explicit_hourglass::bulk_viscosity_q;
use sonium_fem::physics::solid::{
    composites::OrthotropicSolid,
    nonlinear_solid::{hex_jacobian, hex_shape_derivatives, physical_gradients},
};

pub const END: f64 = 4.0;
const MASS: f64 = 7800.0;
const INITIAL: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [100.0, 0.0, 0.0],
    [100.0, 100.0, 0.0],
    [0.0, 100.0, 0.0],
    [0.0, 0.0, 100.0],
    [100.0, 0.0, 100.0],
    [100.0, 100.0, 100.0],
    [0.0, 100.0, 100.0],
];
type State = [f64; 51];
#[derive(Clone, Debug, Serialize)]
pub struct Body {
    pub position: [[f64; 3]; 8],
    pub velocity: [[f64; 3]; 8],
    pub stress: [f64; 6],
    pub volume: f64,
    pub viscosity: f64,
    pub internal: f64,
    pub work: f64,
    pub viscous_work: f64,
}
impl Body {
    pub fn kinetic(&self) -> f64 {
        0.5 * MASS / 8.0 * self.velocity.iter().flatten().map(|v| v * v).sum::<f64>()
    }
    pub fn balance(&self) -> f64 {
        self.internal + self.kinetic() - self.work
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Sample {
    pub time: f64,
    pub bodies: [Body; 3],
}
fn initial(body: usize) -> [[f64; 3]; 8] {
    if body == 2 {
        [1, 5, 6, 2, 0, 4, 7, 3].map(|i| INITIAL[i])
    } else {
        INITIAL
    }
}
fn axes(body: usize) -> [[f64; 3]; 3] {
    // JCVT-positive SOL_ORTH uses natural eta as R and zeta as S. The
    // IP=1/2/3 cards cyclically select (R,S), (S,T), (T,R); T=R cross S.
    let x = initial(body);
    let r = std::array::from_fn(|i| (x[3][i] - x[0][i]) / 100.0);
    let s = std::array::from_fn(|i| (x[4][i] - x[0][i]) / 100.0);
    let t = [
        r[1] * s[2] - r[2] * s[1],
        r[2] * s[0] - r[0] * s[2],
        r[0] * s[1] - r[1] * s[0],
    ];
    match body {
        0 => [r, s, t],
        1 => [s, t, r],
        _ => [t, r, s],
    }
}
fn evaluate(y: &State, body: usize) -> Result<(State, Body), String> {
    let x: [[f64; 3]; 8] = std::array::from_fn(|a| std::array::from_fn(|i| y[3 * a + i]));
    let v: [[f64; 3]; 8] = std::array::from_fn(|a| std::array::from_fn(|i| y[24 + 3 * a + i]));
    let d = hex_shape_derivatives(&[0.0; 3]);
    let (j, det, inv) = hex_jacobian(&x, &d);
    if det <= 0.0 || !det.is_finite() {
        return Err("invalid orthotropic brick volume".into());
    }
    let (_, _, inv0) = hex_jacobian(&initial(body), &d);
    let f: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|k| (0..3).map(|a| j[3 * i + a] * inv0[3 * a + k]).sum())
    });
    for i in 0..3 {
        for k in 0..3 {
            if i != k && f[i][k].abs() > 1e-10 {
                return Err("left original affine principal-stretch domain".into());
            }
        }
    }
    let x0 = initial(body);
    let center: [f64; 3] = std::array::from_fn(|i| x.iter().map(|p| p[i]).sum::<f64>() / 8.0);
    for a in 0..8 {
        for i in 0..3 {
            let affine = center[i] + (0..3).map(|j| f[i][j] * (x0[a][j] - 50.0)).sum::<f64>();
            if (x[a][i] - affine).abs() > 1e-8 {
                return Err("active nonaffine/hourglass mode".into());
            }
        }
    }
    let material = OrthotropicSolid {
        young: [10.0, 100.0, 1.0],
        poisson: [0.0; 3],
        shear: [0.0; 3],
    };
    let stress = material.stress_in_frame(
        &[f[0][0].ln(), f[1][1].ln(), f[2][2].ln(), 0.0, 0.0, 0.0],
        axes(body),
    );
    // Original material strengths are 1e5. LAW12 additionally carries a
    // Hashin card with IFAIL_SH=2 and IFAIL_SO=0: solid failure is disabled.
    // Do not treat its small compressive strength as an active solid law.
    if stress.iter().any(|s| !s.is_finite() || s.abs() >= 0.01) {
        return Err("left original elastic/failure-inactive domain".into());
    }
    let grad = physical_gradients(&inv, &d);
    let rate: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|k| (0..8).map(|a| v[a][i] * grad[a][k]).sum())
    });
    let volume = 8.0 * det;
    let trace = rate[0][0] + rate[1][1] + rate[2][2];
    // OpenCourant's qa enters quadratically; zero property cards resolve to
    // qa=1.1, qb=0.05. The compute API takes the already-squared coefficient.
    let q = bulk_viscosity_q(
        MASS / volume,
        (100.0_f64 / 0.0078).sqrt(),
        volume.cbrt(),
        1.1 * 1.1,
        0.05,
        trace,
    );
    let tensor = [
        [stress[0] - q, stress[3], stress[5]],
        [stress[3], stress[1] - q, stress[4]],
        [stress[5], stress[4], stress[2] - q],
    ];
    let mut dy = [0.0; 51];
    for a in 0..8 {
        for i in 0..3 {
            dy[3 * a + i] = v[a][i];
            let force = -volume * (0..3).map(|k| tensor[i][k] * grad[a][k]).sum::<f64>();
            if i < 2 {
                dy[24 + 3 * a + i] = force / (MASS / 8.0);
            } else {
                dy[49] -= force * v[a][i];
            }
        }
    }
    dy[48] = volume
        * (0..3)
            .flat_map(|i| (0..3).map(move |k| tensor[i][k] * rate[i][k]))
            .sum::<f64>();
    dy[50] = -q * volume * trace;
    let out = Body {
        position: x,
        velocity: v,
        stress,
        volume,
        viscosity: q,
        internal: y[48],
        work: y[49],
        viscous_work: y[50],
    };
    Ok((dy, out))
}
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0.0 || dt > 0.01 {
        return Err("invalid orthotropic timestep".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (0.01 / dt).round() as usize;
    if (steps as f64 * dt - END).abs() > 1e-12
        || stride == 0
        || (stride as f64 * dt - 0.01).abs() > 1e-12
    {
        return Err("timestep must divide trajectory and output interval".into());
    }
    let mut states = [[0.0; 51]; 3];
    for (b, state) in states.iter_mut().enumerate() {
        for (a, x) in initial(b).iter().enumerate() {
            for i in 0..3 {
                state[3 * a + i] = x[i];
            }
        }
    }
    let snapshot = |states: &[State; 3], time: f64| -> Result<Sample, String> {
        Ok(Sample {
            time,
            bodies: [
                evaluate(&states[0], 0)?.1,
                evaluate(&states[1], 1)?.1,
                evaluate(&states[2], 2)?.1,
            ],
        })
    };
    let mut result = vec![snapshot(&states, 0.0)?];
    for (b, state) in states.iter_mut().enumerate() {
        for (a, x) in initial(b).iter().enumerate() {
            if x[2] > 0.0 {
                state[24 + 3 * a + 2] = -0.001;
            }
        }
        state[49] = 0.25 * MASS * 1e-6;
    }
    for step in 0..steps {
        for (b, y) in states.iter_mut().enumerate() {
            let k1 = evaluate(y, b)?.0;
            let stage = |k: &State, f: f64| std::array::from_fn(|i| y[i] + f * dt * k[i]);
            let k2 = evaluate(&stage(&k1, 0.5), b)?.0;
            let k3 = evaluate(&stage(&k2, 0.5), b)?.0;
            let k4 = evaluate(&stage(&k3, 1.0), b)?.0;
            for i in 0..51 {
                y[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        if (step + 1) % stride == 0 {
            result.push(snapshot(&states, (step + 1) as f64 * dt)?);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_lateral_motion_and_energy_are_resolved() {
        let run = solve(0.002).unwrap();
        let last = run.last().unwrap();
        assert_eq!(last.time, END);
        for body in &last.bodies {
            assert!(body.balance().abs() / body.work < 1e-8);
            assert!(body.viscous_work > 0.0);
            assert!(body.velocity.iter().any(|v| v[0].abs() + v[1].abs() > 1e-6));
        }
        assert!(last.bodies[0].stress[2].abs() > 9.0 * last.bodies[1].stress[2].abs());
        assert!((last.bodies[1].stress[2] - last.bodies[2].stress[2]).abs() < 1e-12);
    }
}

impl Sample {
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(suffix) = name.strip_prefix("th_3Dsolid ") {
            let (identity, component) = suffix.split_once(" ~")?;
            let number = identity.split_whitespace().next()?.parse::<usize>().ok()?;
            if !(1..=3).contains(&number) || identity != format!("{number} b{number}") {
                return None;
            }
            let b = &self.bodies[number - 1];
            return match component.parse::<usize>().ok()? {
                1 => Some(1.0),
                i @ 2..=7 => Some(b.stress[i - 2]),
                // LAW12/14 exports constitutive work per initial volume;
                // artificial-viscosity dissipation is absent from this field.
                8 => Some((b.internal - b.viscous_work) / 1e6),
                9 => Some(MASS / b.volume),
                10 | 11 => Some(0.0),
                _ => None,
            };
        }
        if let Some(suffix) = name.strip_prefix("th_nodes ") {
            let (number, component) = suffix.split_once(" ~")?;
            let (body, node) = match number {
                "5" => (0, 4),
                "14" => (1, 4),
                "23" => (2, 5),
                _ => return None,
            };
            let b = &self.bodies[body];
            return match component.parse::<usize>().ok()? {
                i @ 1..=3 => Some(b.position[node][i - 1] - initial(body)[node][i - 1]),
                i @ 4..=6 => Some(b.velocity[node][i - 4]),
                _ => None,
            };
        }
        match name {
            "INTERNAL ENERGY" => Some(
                self.bodies
                    .iter()
                    .map(|b| b.internal - b.viscous_work)
                    .sum(),
            ),
            "EXTERNAL WORK" => Some(self.bodies.iter().map(|b| b.work).sum()),
            "NO NAME" => Some(
                self.bodies
                    .iter()
                    .map(|b| b.balance() - b.viscous_work)
                    .sum(),
            ),
            "KINETIC ENERGY" => Some(self.bodies.iter().map(Body::kinetic).sum()),
            "MASS" => Some(3.0 * MASS),
            "X-MOMENTUM" | "Y-MOMENTUM" | "Z-MOMENTUM" => {
                let axis = match name {
                    "X-MOMENTUM" => 0,
                    "Y-MOMENTUM" => 1,
                    _ => 2,
                };
                Some(
                    MASS / 8.0
                        * self
                            .bodies
                            .iter()
                            .flat_map(|b| b.velocity.iter())
                            .map(|v| v[axis])
                            .sum::<f64>(),
                )
            }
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
            | "SPRING ENERGY" => Some(0.0),
            _ => None,
        }
    }
}
pub fn at(run: &[Sample], time: f64, name: &str, observation_dt: f64) -> Result<f64, String> {
    if run.is_empty()
        || run.first().is_some_and(|s| s.time != 0.0)
        || run.last().is_some_and(|s| s.time != END)
        || !time.is_finite()
        || !(0.0..=END).contains(&time)
        || !observation_dt.is_finite()
        || observation_dt <= 0.0
    {
        return Err("invalid native observation trajectory or epoch".into());
    }
    let velocity = name.starts_with("th_nodes ")
        && name
            .rsplit_once(" ~")
            .and_then(|(_, s)| s.parse::<usize>().ok())
            .is_some_and(|i| (4..=6).contains(&i));
    let time = if velocity {
        (time - 0.5 * observation_dt).max(0.0)
    } else {
        time
    };
    let j = run.partition_point(|s| s.time < time).min(run.len() - 1);
    let i = j.saturating_sub(1);
    let span = run[j].time - run[i].time;
    let w = if span > 0.0 {
        (time - run[i].time) / span
    } else {
        0.0
    };
    let a = run[i]
        .channel(name)
        .ok_or_else(|| format!("unknown history {name}"))?;
    let b = run[j]
        .channel(name)
        .ok_or_else(|| format!("unknown history {name}"))?;
    Ok(a + w * (b - a))
}
