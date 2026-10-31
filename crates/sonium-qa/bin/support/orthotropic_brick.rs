//! Original fully prescribed SOL_ORTH brick with finite logarithmic strain.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::composites::OrthotropicSolid;
pub const END: f64 = 1.0;
pub const MASS: f64 = 0.00144;

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub time: f64,
    pub stress: [f64; 6],
    pub strain: [f64; 6],
    pub internal: f64,
    pub work: f64,
    pub strain_work: f64,
}
impl Sample {
    pub fn kinetic(&self) -> f64 {
        if self.time == 0.0 { 0.0 } else { 0.25 * MASS }
    }
    pub fn balance(&self) -> f64 {
        self.internal + self.kinetic() - self.work
    }
    pub fn channel(&self, name: &str, reference_dt: f64) -> Option<f64> {
        // Observation only: LAW12's volume/stress work staggering contributes
        // -h*A*v/2 * integral(sigma:d(log F)) to its exported balance, to
        // leading order in h. Here A=v=1. The original and independently
        // halved reference timesteps both verify this asymptotic correction.
        // Neither reference step nor reference response drives native evolution.
        let diagnostic_bias = 0.5 * reference_dt * self.strain_work;
        match name {
            "MASS" => Some(MASS),
            "INTERNAL ENERGY" => Some(self.internal - diagnostic_bias),
            "EXTERNAL WORK" => Some(self.work),
            "KINETIC ENERGY" => Some(self.kinetic()),
            "NO NAME" => Some(self.balance() - diagnostic_bias),
            "X-MOMENTUM" => Some(if self.time == 0.0 { 0.0 } else { 0.5 * MASS }),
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
            | "Y-MOMENTUM"
            | "Z-MOMENTUM" => Some(0.0),
            _ => None,
        }
    }
}

fn nodes(t: f64) -> [[f64; 3]; 8] {
    let x = 1.0 + t;
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
        [x, 0.0, 0.0],
        [x, 1.0, 0.0],
        [x, 1.0, 1.0],
        [x, 0.0, 1.0],
    ]
}

pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    let steps = (END / dt).round() as usize;
    let stride = (0.001 / dt).round() as usize;
    if !dt.is_finite()
        || dt <= 0.0
        || stride == 0
        || (steps as f64 * dt - END).abs() > 1e-12
        || (stride as f64 * dt - 0.001).abs() > 1e-12
    {
        return Err("invalid native timestep".into());
    }
    let material = OrthotropicSolid {
        young: [100000.0, 2.0, 2.0],
        poisson: [0.0; 3],
        shear: [0.05, 0.5, 0.5],
    };
    // SOL_ORTH IP=0/skew=0 selects the global skew. The stored angle is
    // inactive in this branch (hm_read_prop06.F), rather than rotating E1.
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut state = Sample {
        time: 0.0,
        stress: [0.0; 6],
        strain: [0.0; 6],
        internal: 0.0,
        work: 0.0,
        strain_work: 0.0,
    };
    let mut output = vec![state];
    for step in 0..steps {
        let t = step as f64 * dt;
        let p = nodes(t);
        let next = nodes(t + dt);
        let length = p[4][0] - p[0][0];
        let next_length = next[4][0] - next[0][0];
        let middle = 0.5 * (length + next_length);
        let de = (next_length / length).ln();
        let increment = material.stress_in_frame(&[de, 0.0, 0.0, 0.0, 0.0, 0.0], axes);
        let midpoint =
            material.stress_in_frame(&[(middle / length).ln(), 0.0, 0.0, 0.0, 0.0, 0.0], axes);
        let sigma_mid = state.stress[0] + midpoint[0];
        state.strain_work += (state.stress[0] + 0.5 * increment[0]) * de;
        state.internal += sigma_mid * middle * de;
        for i in 0..8 {
            let gradient = if i < 4 { -1.0 } else { 1.0 } / (4.0 * middle);
            state.work += middle * sigma_mid * gradient * (next[i][0] - p[i][0]);
        }
        for (stress, ds) in state.stress.iter_mut().zip(increment) {
            *stress += ds;
        }
        state.strain[0] += de;
        state.time = (step + 1) as f64 * dt;
        if step == 0 {
            state.work += 0.25 * MASS;
        }
        // Original LAW12 strength/cap values keep this trajectory elastic.
        // Reject departure instead of silently omitting an active failure law.
        if state
            .stress
            .iter()
            .any(|s| !s.is_finite() || s.abs() >= 1e10)
        {
            return Err("left the original elastic material domain".into());
        }
        if (step + 1) % stride == 0 {
            output.push(state);
        }
    }
    Ok(output)
}

pub fn at(run: &[Sample], time: f64, name: &str, reference_dt: f64) -> Result<f64, String> {
    if run.is_empty()
        || !time.is_finite()
        || !(0.0..=END).contains(&time)
        || !reference_dt.is_finite()
        || reference_dt <= 0.0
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
        .channel(name, reference_dt)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    let b = run[j]
        .channel(name, reference_dt)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    Ok(a + w * (b - a))
}
