//! Original KJOINT2 rigid blocks and spherical penalty joint.
//!
//! Both rigid blocks retain their original corner masses and reference centers.
//! Body one is fixed; body two has all six generalized degrees of freedom.
//! The three initial angular-velocity cards overwrite one another, leaving Z.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::joints::{Bushing, FiniteRigidBody};
use sonium_solvers::{
    CsrMatrix, NewmarkConfig, NewmarkInitial, time_integration::try_newmark_integrate,
};

pub const END: f64 = 20.01;
pub const ORIGINAL_DT: f64 = 0.001475;
pub const LOAD: f64 = 100000.0;
pub const MASS: f64 = 0.00779999979 * 50.0 * 20.0 * 20.0;
// Eight equal corner masses about the forced center at the origin. ISPHER=1
// replaces the tensor by one third of its trace, not its largest eigenvalue.
pub const INERTIA: f64 = MASS * (6250.0 + 200.0) * 2.0 / 3.0;

pub fn penalty() -> f64 {
    // Original automatic penalty: limiting fixed-body principal inertia is
    // Ixx=200*m and the connection is 75 units from its center. This original
    // model parameter stays fixed when the native integration step changes.
    0.8 * (200.0 * MASS) / (4.1 * ORIGINAL_DT.powi(2) * 75.0_f64.powi(2))
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub time: f64,
    pub q: [f64; 6],
    pub v: [f64; 6],
    pub dissipated: f64,
    pub impulse: [f64; 6],
    pub rigid_defect: f64,
}

impl Sample {
    pub fn elastic(&self) -> f64 {
        0.5 * (penalty() * self.q[..3].iter().map(|q| q * q).sum::<f64>()
            + self.q[3..].iter().map(|q| q * q).sum::<f64>())
    }
    pub fn kinetic(&self) -> f64 {
        0.5 * MASS * self.v[..3].iter().map(|v| v * v).sum::<f64>()
    }
    pub fn rotation(&self) -> f64 {
        0.5 * INERTIA * self.v[3..].iter().map(|v| v * v).sum::<f64>()
    }
    pub fn energy_residual(&self) -> f64 {
        self.elastic() + self.dissipated + self.kinetic() + self.rotation()
            - LOAD * self.q[2]
            - 0.5 * INERTIA * 0.01_f64.powi(2)
    }
}

pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    let steps = (END / dt).round() as usize;
    if !dt.is_finite() || dt <= 0.0 || (steps as f64 * dt - END).abs() > 1e-10 {
        return Err("invalid native timestep".into());
    }
    let damping = 0.01 * (penalty() * MASS / 2.0).sqrt();
    let joint = Bushing::diagonal(
        [0, 1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10, 11],
        [penalty(), penalty(), penalty(), 1.0, 1.0, 1.0],
        [damping, damping, damping, 0.0, 0.0, 0.0],
    );
    // Eliminate the fixed body's six DOFs from the assembled bushing block.
    let stiffness = CsrMatrix::from_triplets(
        6,
        6,
        (0..6).map(|i| (i, i, joint.stiffness[7 * i])).collect(),
    );
    let damping_matrix =
        CsrMatrix::from_triplets(6, 6, (0..6).map(|i| (i, i, joint.damping[7 * i])).collect());
    let masses = [MASS, MASS, MASS, INERTIA, INERTIA, INERTIA];
    let effective: [f64; 6] = std::array::from_fn(|i| {
        masses[i] + 0.5 * dt * joint.damping[7 * i] + 0.25 * dt * dt * joint.stiffness[7 * i]
    });
    let initial = NewmarkInitial {
        displacement: vec![0.0; 6],
        velocity: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.01],
        acceleration: vec![0.0, 0.0, LOAD / MASS, 0.0, 0.0, 0.0],
    };
    let result = try_newmark_integrate(
        Some(&damping_matrix),
        &stiffness,
        |_| vec![0.0, 0.0, LOAD, 0.0, 0.0, 0.0],
        &initial,
        |rhs| rhs.iter().zip(effective).map(|(r, m)| r / m).collect(),
        &NewmarkConfig::average_acceleration(dt, steps).with_history(),
    )
    .map_err(|e| e.to_string())?;
    let q = result
        .displacement_history
        .ok_or("missing displacement history")?;
    let v = result.velocity_history.ok_or("missing velocity history")?;
    let mut dissipated = 0.0;
    let mut impulse = [0.0; 6];
    let mut output = Vec::new();
    let stride = (0.0005 / dt).round().max(1.0) as usize;
    for step in 0..q.len() {
        if step > 0 {
            for (i, j) in impulse.iter_mut().enumerate() {
                let vm = 0.5 * (v[step][i] + v[step - 1][i]);
                dissipated += dt * joint.damping[7 * i] * vm * vm;
                *j += dt
                    * (joint.stiffness[7 * i] * 0.5 * (q[step][i] + q[step - 1][i])
                        + joint.damping[7 * i] * vm);
            }
        }
        if step % stride != 0 && step != steps {
            continue;
        }
        let q: [f64; 6] = q[step]
            .as_slice()
            .try_into()
            .map_err(|_| "wrong state dimension")?;
        let v: [f64; 6] = v[step]
            .as_slice()
            .try_into()
            .map_err(|_| "wrong velocity dimension")?;
        if q[3].abs() + q[4].abs() > 1e-14 {
            return Err("departure from original invariant Z-rotation motion".into());
        }
        let mut positions = vec![[0.0; 3]];
        for x in [50.0, 100.0] {
            for y in [-10.0, 10.0] {
                for z in [-10.0, 10.0] {
                    positions.push([x, y, z]);
                }
            }
        }
        let mut body = FiniteRigidBody::new(0, (1..9).collect(), positions.clone())
            .with_angular_velocity([0.0, 0.0, q[5]]);
        body.advance_rotation(1.0);
        let center = [q[0], q[1], q[2]];
        let mut defect = (body.determinant() - 1.0).abs();
        for (node, reference) in positions.iter().enumerate().skip(1) {
            let p = body.slave_position(node, center);
            let r2 = reference.iter().map(|x| x * x).sum::<f64>();
            let actual = (0..3).map(|i| (p[i] - center[i]).powi(2)).sum::<f64>();
            defect = defect.max((actual - r2).abs() / r2);
        }
        output.push(Sample {
            time: step as f64 * dt,
            q,
            v,
            dissipated,
            impulse,
            rigid_defect: defect,
        });
    }
    Ok(output)
}

pub fn at(samples: &[Sample], time: f64) -> Result<Sample, String> {
    if samples.is_empty() || !time.is_finite() || time < 0.0 || time > END {
        return Err("observation outside native trajectory".into());
    }
    let j = samples
        .partition_point(|s| s.time < time)
        .min(samples.len() - 1);
    let i = j.saturating_sub(1);
    let h = samples[j].time - samples[i].time;
    let w = if h > 0.0 {
        (time - samples[i].time) / h
    } else {
        0.0
    };
    let a = samples[i];
    let b = samples[j];
    let lerp = |x: f64, y: f64| x + w * (y - x);
    Ok(Sample {
        time,
        q: std::array::from_fn(|k| lerp(a.q[k], b.q[k])),
        v: std::array::from_fn(|k| lerp(a.v[k], b.v[k])),
        dissipated: lerp(a.dissipated, b.dissipated),
        impulse: std::array::from_fn(|k| lerp(a.impulse[k], b.impulse[k])),
        rigid_defect: a.rigid_defect.max(b.rigid_defect),
    })
}
