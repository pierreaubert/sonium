//! QBAT observation predictor, separate from the native physical trajectory.
// Rust guideline compliant 2026-02-21
use super::native;
pub fn local_shear(s: &native::Sample) -> f64 {
    let p = &s.position;
    let r = [
        p[1][0] + p[2][0] - p[0][0] - p[3][0],
        p[1][1] + p[2][1] - p[0][1] - p[3][1],
    ];
    let q = [
        p[2][0] + p[3][0] - p[0][0] - p[1][0],
        p[2][1] + p[3][1] - p[0][1] - p[1][1],
    ];
    let angle = 0.5 * (r[1].atan2(r[0]) + (-q[0]).atan2(q[1]));
    let (sine, cosine) = angle.sin_cos();
    sine * cosine * (s.stress[1] - s.stress[0]) + (cosine * cosine - sine * sine) * s.stress[2]
}

pub struct Observation {
    pub physical: Vec<native::Sample>,
    shear_slope: Vec<f64>,
}
impl Observation {
    pub fn solve(dt: f64, epsilon: f64) -> Result<Self, String> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("invalid observation probe".into());
        }
        let physical = native::solve(dt)?;
        let plus = native::solve_quadrature_probe(dt, epsilon)?;
        let minus = native::solve_quadrature_probe(dt, -epsilon)?;
        let shear_slope = plus
            .iter()
            .zip(&minus)
            .map(|(a, b)| (local_shear(a) - local_shear(b)) / (2.0 * epsilon))
            .collect();
        Ok(Self {
            physical,
            shear_slope,
        })
    }
    pub fn at(&self, t: f64, name: &str, h: f64) -> Result<f64, String> {
        let value = native::at(&self.physical, t, name, h)?;
        if name != "shell 1 FLEXPURSD00_th_3Dsolid ~3" {
            return Ok(value);
        }
        let run = &self.physical;
        let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
        let i = j.saturating_sub(1);
        let w = if i == j {
            0.0
        } else {
            (t - run[i].time) / (run[j].time - run[i].time)
        };
        Ok(value + h * (self.shear_slope[i] * (1.0 - w) + self.shear_slope[j] * w))
    }
}
