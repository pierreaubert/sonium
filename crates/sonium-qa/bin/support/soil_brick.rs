//! Original LAW21 brick: prescribed axial motion and sixteen free lateral DOFs.

// Rust guideline compliant 2026-02-21

use serde::Serialize;
use sonium_fem::physics::solid::nonlinear_solid::{
    hex_jacobian, hex_shape_derivatives, physical_gradients,
};
use sonium_fem::physics::solid::plasticity::{
    funct::Funct1D,
    soil::{CompactionSoil, CompactionSoilState},
};
use sonium_fem::solver::explicit_dynamics::hex8_hourglass_gammas;

pub const END: f64 = 0.5;
pub const MASS: f64 = 10000.0;
// Original connectivity [1,2,4,3,5,6,8,7], in HEX8 natural order.
const INITIAL: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, -1.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 0.0, -1.0],
    [1.0, 1.0, -1.0],
    [1.0, 1.0, 0.0],
];

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sample {
    pub time: f64,
    pub position: [[f64; 3]; 8],
    pub velocity: [[f64; 3]; 8],
    pub stress: [f64; 6],
    pub volume: f64,
    pub internal: f64,
    pub work: f64,
    pub plastic_work: f64,
    pub equivalent_plastic_strain: f64,
    pub hourglass_mode: f64,
}
impl Sample {
    pub fn kinetic(&self) -> f64 {
        0.5 * MASS / 8.0 * self.velocity.iter().flatten().map(|v| v * v).sum::<f64>()
    }
    pub fn momentum(&self, axis: usize) -> f64 {
        MASS / 8.0 * self.velocity.iter().map(|v| v[axis]).sum::<f64>()
    }
    pub fn balance(&self) -> f64 {
        self.internal + self.kinetic() - self.work
    }
    pub fn channel(&self, name: &str, observation_dt: f64) -> Option<f64> {
        // Leading observation correction only. Deviatoric work is 2/3 of
        // total work along this trajectory. The external end-configuration
        // strain gradient times average volume overestimates that work by
        // h/(2*length). Its CFL step/length is constant for this brick.
        // Verify this term against BOTH original and half-step references.
        let bias = observation_dt * self.internal / (3.0 * (1.0 - self.time));
        let ie = self.internal + bias;
        if let Some(suffix) = name.strip_prefix("TIME HISTORY OF SOLIDS ELEMENTS 1 TH-BRICK: 1 ~") {
            return match suffix.parse::<usize>().ok()? {
                1 => Some(1.0),
                i @ 2..=7 => Some(self.stress[i - 2]),
                8 => Some(ie),
                9 => Some(MASS / self.volume),
                // LAW21 DPLA uses sqrt(J2)/(3G), versus standard equivalent
                // plastic strain sqrt(J2)/(sqrt(3)G). Observation only.
                10 => Some(self.equivalent_plastic_strain / 3.0_f64.sqrt()),
                11 => Some(0.0),
                _ => None,
            };
        }
        if let Some(suffix) = name.strip_prefix("TIME HISTORY OF NODES ") {
            let (identity, component) = suffix.rsplit_once(" ~")?;
            let number = identity.split_whitespace().next()?.parse::<usize>().ok()?;
            if !(1..=4).contains(&number) || identity != format!("{number} TH-NODE: {number}") {
                return None;
            }
            let node = [0, 1, 3, 2][number - 1];
            return match component.parse::<usize>().ok()? {
                i @ 1..=3 => Some(self.position[node][i - 1] - INITIAL[node][i - 1]),
                i @ 4..=6 => Some(self.velocity[node][i - 4]),
                _ => None,
            };
        }
        match name {
            "INTERNAL ENERGY" | "SOLID PID 1 IE" => Some(ie),
            "EXTERNAL WORK" => Some(self.work),
            "NO NAME" => Some(self.balance() + bias),
            "PLASTIC WORK" => Some(self.plastic_work / 3.0_f64.sqrt()),
            "KINETIC ENERGY" | "SOLID PID 1 KE" => Some(self.kinetic()),
            "MASS" | "SOLID PID 1 MASS" => Some(MASS),
            "X-MOMENTUM" | "SOLID PID 1 XMOM" => Some(self.momentum(0)),
            "Y-MOMENTUM" | "SOLID PID 1 YMOM" => Some(self.momentum(1)),
            "Z-MOMENTUM" | "SOLID PID 1 ZMOM" => Some(self.momentum(2)),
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
            | "SOLID PID 1 ERODED"
            | "SOLID PID 1 HE"
            | "SOLID PID 1 HEAT" => Some(0.0),
            _ => None,
        }
    }
}

fn geometry(x: &[[f64; 3]; 8]) -> Result<(f64, [[f64; 3]; 8]), String> {
    let derivatives = hex_shape_derivatives(&[0.0; 3]);
    let (_, det, inv) = hex_jacobian(x, &derivatives);
    if !det.is_finite() || det <= 0.0 {
        return Err("invalid native brick volume".into());
    }
    Ok((8.0 * det, physical_gradients(&inv, &derivatives)))
}
fn forces(x: &[[f64; 3]; 8], s: [f64; 6]) -> Result<[[f64; 3]; 8], String> {
    let (v, grad) = geometry(x)?;
    let sigma = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
    Ok(std::array::from_fn(|a| {
        std::array::from_fn(|i| -v * (0..3).map(|j| sigma[i][j] * grad[a][j]).sum::<f64>())
    }))
}
fn material() -> Result<CompactionSoil, String> {
    Ok(CompactionSoil {
        shear: 15.5e9,
        pressure_curve: Funct1D::new(vec![0.0, 0.0099999998, 0.1, 2.0], vec![0.0, 1e8, 2e8, 1e10])?,
        pressure_scale: 1.0,
        unloading_bulk: [1e10; 2],
        compaction_limit: 1e20,
        minimum_pressure: -1e20,
        yield_coefficients: [0.0, 0.0, 3.0],
        maximum_j2: 1e20,
        yield_pressure_shift: 0.0,
        strength_cutoff: 0.0,
    })
}

pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite() || dt <= 0.0 || dt > 1e-4 {
        return Err("invalid native timestep".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (0.0001 / dt).round() as usize;
    if (steps as f64 * dt - END).abs() > 1e-12
        || stride == 0
        || (stride as f64 * dt - 0.0001).abs() > 1e-12
    {
        return Err("native timestep must divide end and output interval".into());
    }
    let law = material()?;
    let mut state = CompactionSoilState::default();
    let mut sample = Sample {
        time: 0.0,
        position: INITIAL,
        velocity: [[0.0; 3]; 8],
        stress: [0.0; 6],
        volume: 1.0,
        internal: 0.0,
        work: 0.0,
        plastic_work: 0.0,
        equivalent_plastic_strain: 0.0,
        hourglass_mode: 0.0,
    };
    let mut output = vec![sample];
    // Enforce original axial velocity step; account for its impulsive work.
    for a in 0..4 {
        sample.velocity[a][0] = 1.0;
    }
    sample.work = sample.kinetic();
    let mut force = [[0.0; 3]; 8];
    for step in 0..steps {
        let time = (step + 1) as f64 * dt;
        let old = sample;
        let mut half = old.velocity;
        let mut next = old.position;
        for a in 0..8 {
            next[a][0] = if a < 4 { time } else { 1.0 };
            for i in 1..3 {
                half[a][i] += 0.5 * dt * force[a][i] / (MASS / 8.0);
                next[a][i] += dt * half[a][i];
            }
        }
        let middle = std::array::from_fn(|a| {
            std::array::from_fn(|i| 0.5 * (next[a][i] + old.position[a][i]))
        });
        let (mid_volume, grad) = geometry(&middle)?;
        let (volume, _) = geometry(&next)?;
        let du: [[f64; 3]; 8] =
            std::array::from_fn(|a| std::array::from_fn(|i| next[a][i] - old.position[a][i]));
        let gradient: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..8).map(|a| du[a][i] * grad[a][j]).sum())
        });
        // The original symmetric loading has no spin. Check the invariant
        // instead of silently dropping a finite objective stress rotation.
        for i in 0..3 {
            for j in 0..3 {
                if (gradient[i][j] - gradient[j][i]).abs() > 1e-10 * dt {
                    return Err("native trajectory developed finite spin".into());
                }
            }
        }
        let de = [
            gradient[0][0],
            gradient[1][1],
            gradient[2][2],
            gradient[0][1] + gradient[1][0],
            gradient[1][2] + gradient[2][1],
            gradient[2][0] + gradient[0][2],
        ];
        let updated = law.update(&state, 1.0 / volume, de)?;
        let stress = updated.stress();
        let next_force = forces(&next, stress)?;
        for a in 0..8 {
            sample.position[a] = next[a];
            for i in 1..3 {
                sample.velocity[a][i] = half[a][i] + 0.5 * dt * next_force[a][i] / (MASS / 8.0);
            }
            sample.work -= 0.5 * (force[a][0] + next_force[a][0]) * du[a][0];
        }
        sample.internal += mid_volume
            * (0..6)
                .map(|i| 0.5 * (old.stress[i] + stress[i]) * de[i])
                .sum::<f64>();
        let q = |s: [f64; 6]| {
            (0.5 * ((s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2))
                + 3.0 * s[3..].iter().map(|s| s * s).sum::<f64>())
            .sqrt()
        };
        sample.plastic_work += mid_volume
            * 0.5
            * (q(old.stress) + q(stress))
            * (updated.equivalent_plastic_strain - state.equivalent_plastic_strain);
        sample.equivalent_plastic_strain = updated.equivalent_plastic_strain;
        sample.stress = stress;
        sample.volume = volume;
        sample.time = time;
        state = updated;
        force = next_force;
        if (step + 1) % stride == 0 {
            let (gammas, _, _) = hex8_hourglass_gammas(&next);
            for gamma in gammas {
                for i in 0..3 {
                    let mode = (0..8)
                        .map(|a| gamma[a] * sample.velocity[a][i])
                        .sum::<f64>()
                        .abs();
                    sample.hourglass_mode = sample.hourglass_mode.max(mode);
                }
            }
            // Original hourglass coefficient and artificial viscosity are
            // inactive on the affine mode. Fail if that domain is left.
            if sample.hourglass_mode > 1e-10 {
                return Err("active hourglass mode requires stabilization".into());
            }
            output.push(sample);
        }
    }
    Ok(output)
}

pub fn at(run: &[Sample], time: f64, name: &str, dt: f64) -> Result<f64, String> {
    if run.is_empty()
        || run.first().is_some_and(|s| s.time != 0.0)
        || run.last().is_some_and(|s| s.time != END)
        || !time.is_finite()
        || !(0.0..=END).contains(&time)
        || !dt.is_finite()
        || dt <= 0.0
    {
        return Err("invalid observation epoch".into());
    }
    let j = run.partition_point(|s| s.time < time).min(run.len() - 1);
    let i = j.saturating_sub(1);
    let span = run[j].time - run[i].time;
    let w = if span > 0.0 {
        (time - run[i].time) / span
    } else {
        0.0
    };
    let a = run[i]
        .channel(name, dt)
        .ok_or_else(|| format!("unsupported history {name}"))?;
    let b = run[j]
        .channel(name, dt)
        .ok_or_else(|| format!("unsupported history {name}"))?;
    Ok(a + w * (b - a))
}
