//! Diagnostic quadrature-order shear sensitivity, not a parity gate.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/viscoelastic_shell.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
fn local_shear(s: &native::Sample) -> f64 {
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
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected reference JSON path")?;
    let epsilon = args
        .next()
        .map(|s| s.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(1e-9);
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("invalid probe size".into());
    }
    let dt = args
        .next()
        .map(|s| s.parse::<f64>())
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or(1e-8);
    let g: Golden =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let plus = native::solve_quadrature_probe(dt, epsilon)?;
    let minus = native::solve_quadrature_probe(dt, -epsilon)?;
    let baseline = native::solve(dt)?;
    let key = "shell 1 FLEXPURSD00_th_3Dsolid ~3";
    let local = |run: &[native::Sample], t: f64| {
        let j = run.partition_point(|s| s.time < t).min(run.len() - 1);
        let i = j.saturating_sub(1);
        let w = if i == j {
            0.0
        } else {
            (t - run[i].time) / (run[j].time - run[i].time)
        };
        local_shear(&run[i]) * (1.0 - w) + local_shear(&run[j]) * w
    };
    let mut error = [0.0; 2];
    let mut norm = 0.0;
    let mut last = [0.0; 3];
    for (i, &t) in g.time.iter().enumerate() {
        let h = g.channels["TIME STEP"].values[i];
        let predictions = [
            (native::at(&plus, t, key, h)? - native::at(&minus, t, key, h)?) * h / (2.0 * epsilon),
            (local(&plus, t) - local(&minus, t)) * h / (2.0 * epsilon),
        ];
        let reference = g.channels[key].values[i];
        let w =
            0.5 * (g.time.get(i + 1).copied().unwrap_or(t) - if i > 0 { g.time[i - 1] } else { t });
        for a in 0..2 {
            error[a] += w * (predictions[a] - reference).powi(2);
        }
        norm += w * reference.powi(2);
        last = [predictions[0], predictions[1], reference];
    }
    let work = baseline.last().unwrap().work;
    let balance = baseline
        .iter()
        .map(|s| s.balance().abs() / work)
        .fold(0.0_f64, f64::max);
    println!(
        "{}",
        serde_json::json!({"verified":false,"epsilon":epsilon,"native_physical_balance":balance,
        "global_shear_budget":error[0].sqrt()/(0.01*norm.sqrt()+1e-8*g.time.last().unwrap().sqrt()),
        "local_shear_budget":error[1].sqrt()/(0.01*norm.sqrt()+1e-8*g.time.last().unwrap().sqrt()),
        "final_global_local_reference":last})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quadrature_sensitivity_converges_in_probe_size_and_native_step() {
        let derivative = |dt: f64, epsilon: f64| {
            let plus = native::solve_quadrature_probe(dt, epsilon).unwrap();
            let minus = native::solve_quadrature_probe(dt, -epsilon).unwrap();
            plus.iter()
                .zip(&minus)
                .map(|(a, b)| (local_shear(a) - local_shear(b)) / (2.0 * epsilon))
                .collect::<Vec<_>>()
        };
        let original = derivative(1e-8, 1e-9);
        let smaller_probe = derivative(1e-8, 5e-10);
        let smaller_step = derivative(5e-9, 1e-9);
        let norm = original.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(norm > 0.0);
        for candidate in [smaller_probe, smaller_step] {
            let error = original
                .iter()
                .zip(candidate)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                error / norm < 1e-3,
                "sensitivity did not converge: {}",
                error / norm
            );
        }
        assert!(native::solve_quadrature_probe(1e-8, f64::NAN).is_err());
    }
}
