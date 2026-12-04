//! Original ACTIV Hallquist hourglass forces and separate dissipated work.

// Rust guideline compliant 2026-02-21
#[derive(Debug, serde::Serialize)]
pub struct Hourglass {
    pub residual: [[f64; 2]; 4],
    /// Added to global EHOUR and PARTSAV(8), not material internal energy.
    pub work: f64,
    /// Original animation increment, normalized by density times area.
    pub animation_energy: f64,
}

/// Evaluates QHVIS2 with the original nonfluid Hallquist property defaults.
///
/// The original starter reports QH=0.1 for all three properties. QGRTAILS
/// selects JHBE=0 for ordinary axisymmetric quads. This unprojected mode can
/// damp affine velocity on distorted quads, matching the original routine.
///
/// # Errors
/// Rejects nonfinite input, invalid density/area/timestep, or negative wave speed.
pub fn evaluate(
    velocity: [[f64; 2]; 4],
    density: f64,
    area: f64,
    sound_speed: f64,
    dt: f64,
    active: bool,
) -> Result<Hourglass, String> {
    if velocity.iter().flatten().any(|v| !v.is_finite())
        || [density, area, sound_speed, dt]
            .iter()
            .any(|v| !v.is_finite())
        || density <= 0.
        || area <= 0.
        || dt <= 0.
        || sound_speed < 0.
    {
        return Err("invalid ACTIV hourglass input".into());
    }
    // HM_READ_PROP14's QH default and QHVIS2's original quadratic multiplier.
    let coefficient = 0.1;
    let base = density * area.max(1e-20).sqrt();
    let linear = coefficient * base * sound_speed * f64::from(active);
    let quadratic = coefficient * base * coefficient * 100. * f64::from(active);
    let modal: [f64; 2] = std::array::from_fn(|d| {
        0.5 * (velocity[0][d] - velocity[1][d] + velocity[2][d] - velocity[3][d])
    });
    let force = modal.map(|v| v * (linear + v.abs() * quadratic));
    let residual = [force, force.map(|v| -v), force, force.map(|v| -v)];
    let work = 2. * dt * (force[0] * modal[0] + force[1] * modal[1]);
    // QHVIS2 protects the animation denominator with EM30.
    let animation_energy = work / (density * area).max(1e-30);
    if residual.iter().flatten().any(|v| !v.is_finite())
        || !work.is_finite()
        || !animation_energy.is_finite()
    {
        return Err("nonfinite ACTIV hourglass response".into());
    }
    Ok(Hourglass {
        residual,
        work,
        animation_energy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forces_and_all_energy_destinations_match_original_qhvis2() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/hourglass_reference.json"
        ))
        .unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-14 + 2e-12 * b.abs(), "{a} != {b}");
        for record in reference["records"].as_array().unwrap() {
            let number = |key: &str| record[key].as_f64().unwrap();
            let velocity = serde_json::from_value(record["velocity"].clone()).unwrap();
            let actual = evaluate(
                velocity,
                number("density"),
                number("area"),
                number("sound_speed"),
                number("dt"),
                record["active"].as_bool().unwrap(),
            )
            .unwrap();
            let expected = &record["expected"];
            let forces: [[f64; 2]; 4] =
                serde_json::from_value(expected["residual"].clone()).unwrap();
            for (a, b) in actual
                .residual
                .iter()
                .flatten()
                .zip(forces.iter().flatten())
            {
                close(*a, *b);
            }
            for key in ["work", "global_work", "part_work"] {
                close(actual.work, expected[key].as_f64().unwrap());
            }
            close(
                actual.animation_energy,
                expected["animation_energy"].as_f64().unwrap(),
            );
            let nodal_work = number("dt")
                * actual
                    .residual
                    .iter()
                    .zip(velocity)
                    .map(|(f, v)| f[0] * v[0] + f[1] * v[1])
                    .sum::<f64>();
            close(actual.work, nodal_work);
            assert!(actual.work >= 0.);
        }
    }
    #[test]
    fn rigid_translation_and_inactive_modes_do_no_work() {
        assert_eq!(
            evaluate([[0., -0.25]; 4], 2.77, 0.01, 0.61, 0.001, true)
                .unwrap()
                .work,
            0.
        );
        let velocity = [[1., 2.], [-1., -2.], [1., 2.], [-1., -2.]];
        let off = evaluate(velocity, 2.77, 1., 0.61, 0.001, false).unwrap();
        assert_eq!(off.work, 0.);
        assert_eq!(off.residual, [[0.; 2]; 4]);
        assert!(evaluate(velocity, 2.77, 0., 0.61, 0.001, true).is_err());
    }
}
