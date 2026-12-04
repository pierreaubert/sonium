//! CZCORC1 second-order velocity correction for explicit QEPH steps.
//!
//! End-step local coordinates accompany half-step velocities. Only relative
//! translational velocities change; their mean and all angular velocities remain.

// Rust guideline compliant 2026-02-21
/// Corrects relative velocities before the original rotation projection.
///
/// # Errors
/// Rejects invalid geometry, negative/nonfinite timestep, or nonfinite velocities.
pub fn correct(local: [[f64; 3]; 4], velocity: [f64; 24], dt: f64) -> Result<[f64; 24], String> {
    let area = super::qeph::Operators::area(local)?;
    if !dt.is_finite() || dt < 0. || velocity.iter().any(|v| !v.is_finite()) {
        return Err("invalid QEPH finite-step correction".into());
    }
    if dt == 0. {
        return Ok(velocity);
    }
    let x13 = 0.5 * (local[0][0] - local[2][0]);
    let x24 = 0.5 * (local[1][0] - local[3][0]);
    let y13 = 0.5 * (local[0][1] - local[2][1]);
    let y24 = 0.5 * (local[1][1] - local[3][1]);
    let mut v13: [f64; 3] = std::array::from_fn(|d| velocity[d] - velocity[12 + d]);
    let mut v24: [f64; 3] = std::array::from_fn(|d| velocity[6 + d] - velocity[18 + d]);
    let mut vhi: [f64; 3] = std::array::from_fn(|d| {
        velocity[d] - velocity[6 + d] + velocity[12 + d] - velocity[18 + d]
    });
    let dy = 0.5 * dt * (y24 * v13[2] - y13 * v24[2]) / area;
    let dx = 0.5 * dt * (-x24 * v13[2] + x13 * v24[2]) / area;
    let dz1 = if (x13 - x24).abs() < 1e-10 {
        0.
    } else {
        0.25 * dt * (v13[1] - v24[1]) / (x13 - x24)
    };
    let dz2 = if (y13 + y24).abs() < 1e-10 {
        0.
    } else {
        0.25 * dt * (v13[0] + v24[0]) / (y13 + y24)
    };
    for v in [&mut v13, &mut v24, &mut vhi] {
        let old_x = v[0];
        v[0] -= dy * v[2] + dz1 * v[1];
        v[1] -= dx * v[2] + dz2 * old_x;
    }
    let mut result = velocity;
    for d in 0..3 {
        let mean = (0..4).map(|i| velocity[6 * i + d]).sum::<f64>() * 0.25;
        result[d] = mean + 0.5 * v13[d] + 0.25 * vhi[d];
        result[12 + d] = mean - 0.5 * v13[d] + 0.25 * vhi[d];
        result[6 + d] = mean + 0.5 * v24[d] - 0.25 * vhi[d];
        result[18 + d] = mean - 0.5 * v24[d] - 0.25 * vhi[d];
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite corrected QEPH velocity".into());
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    const LOCAL: [[f64; 3]; 4] = [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]];
    #[test]
    fn corrected_differences_match_original_fortran() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_step_reference.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let local = serde_json::from_value(case["local"].clone()).unwrap();
            let velocity = serde_json::from_value(case["velocity"].clone()).unwrap();
            let v = correct(local, velocity, case["dt"].as_f64().unwrap()).unwrap();
            for (name, actual) in [
                ("v13", std::array::from_fn::<_, 3, _>(|d| v[d] - v[12 + d])),
                ("v24", std::array::from_fn(|d| v[6 + d] - v[18 + d])),
                (
                    "vhi",
                    std::array::from_fn(|d| v[d] - v[6 + d] + v[12 + d] - v[18 + d]),
                ),
            ] {
                let expected: [f64; 3] = serde_json::from_value(case[name].clone()).unwrap();
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 1e-12 * b.abs().max(1.),
                        "{name}: {a} != {b}"
                    );
                }
            }
        }
    }
    #[test]
    fn preserves_translation_mean_and_angular_velocities() {
        let v = std::array::from_fn(|i| (i as f64 * 0.7).sin());
        let corrected = correct(LOCAL, v, 1e-4).unwrap();
        for d in 0..3 {
            assert!(
                ((0..4)
                    .map(|i| corrected[6 * i + d] - v[6 * i + d])
                    .sum::<f64>())
                .abs()
                    < 1e-14
            );
            for i in 0..4 {
                assert_eq!(corrected[6 * i + 3 + d], v[6 * i + 3 + d]);
            }
        }
        assert_eq!(correct(LOCAL, v, 0.).unwrap(), v);
        assert!(correct(LOCAL, v, -1.).is_err());
        assert!(correct(LOCAL, [f64::NAN; 24], 1e-7).is_err());
    }
    #[test]
    fn finite_rigid_rotation_strain_error_scales_cubically() {
        let error = |dt: f64| {
            let mut v = [0.; 24];
            let (sin, cos) = dt.sin_cos();
            for i in 0..4 {
                let [x, y, _] = LOCAL[i];
                v[6 * i] = ((1. - cos) * x - sin * y) / dt;
                v[6 * i + 1] = (sin * x + (1. - cos) * y) / dt;
                v[6 * i + 5] = 1.;
            }
            let op = super::super::kinematics::Operators::new(LOCAL).unwrap();
            let original = op.rates(v).unwrap()[0].abs();
            let corrected = op.rates(correct(LOCAL, v, dt).unwrap()).unwrap()[0].abs();
            (original, corrected)
        };
        let a = error(0.02);
        let b = error(0.01);
        assert!((a.0 / b.0 - 2.).abs() < 0.001);
        assert!((a.1 / b.1 - 8.).abs() < 0.01);
        assert!(a.1 < a.0 * 0.001);
    }
}
