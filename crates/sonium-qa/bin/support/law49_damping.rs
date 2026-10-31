//! Original bulk viscosity and Hallquist viscous hourglass terms.
//!
//! The fixture uses QA=1.1, QB=.05 and QH=.1. MQVISCB squares QA in
//! the quadratic pressure. QHVIS2 records animation hourglass energy for ALE,
//! but adds to global EHOUR only for Lagrangian elements.

// Rust guideline compliant 2026-02-21
use super::element::Geometry;

#[derive(Debug, serde::Serialize)]
pub struct Damping {
    pub bulk_pressure: f64,
    pub hourglass_residual: [[f64; 2]; 4],
    /// Area-based dissipative power; global ALE EHOUR does not accumulate this.
    pub hourglass_power: f64,
}

/// Evaluates active original solid-cell damping at the current state.
///
/// Material physical viscosity is zero in both original laws. The nonfluid
/// QGRTAILS initializes QUAD2D JHBE=0 for this property, selecting QHVIS2's
/// Hallquist pattern and linear/quadratic modal damping. The 3D solid property's
/// Isolid=2 does not select projected hourglass control for these QUAD2D cells.
///
/// # Errors
/// Rejects invalid geometry, density, wave speed, rates, or velocities.
pub fn evaluate(
    position: [[f64; 2]; 4],
    velocity: [[f64; 2]; 4],
    strain_rate: [f64; 6],
    density: f64,
    sound_speed: f64,
) -> Result<Damping, String> {
    if !density.is_finite()
        || density <= 0.
        || !sound_speed.is_finite()
        || sound_speed <= 0.
        || velocity
            .iter()
            .flatten()
            .chain(&strain_rate)
            .any(|v| !v.is_finite())
    {
        return Err("invalid damping state".into());
    }
    let g = Geometry::new(position)?;
    let compression = (-strain_rate[..3].iter().sum::<f64>()).max(0.);
    let length = g.area.sqrt();
    let bulk_pressure =
        density * compression * length * (1.1 * 1.1 * compression * length + 0.05 * sound_speed);
    // QGRTAILS only imports solid formulations 17/22; ordinary QUAD2D keeps 0.
    let gamma = [1., -1., 1., -1.];
    let modal: [f64; 2] =
        std::array::from_fn(|d| 0.5 * (0..4).map(|i| gamma[i] * velocity[i][d]).sum::<f64>());
    let linear = 0.1 * density * length * sound_speed;
    let quadratic = 100. * 0.1 * 0.1 * density * length;
    let force = modal.map(|v| v * (linear + v.abs() * quadratic));
    let hourglass_residual = gamma.map(|a| force.map(|f| a * f));
    let hourglass_power = 2. * (force[0] * modal[0] + force[1] * modal[1]);
    if !bulk_pressure.is_finite() || !hourglass_power.is_finite() {
        return Err("nonfinite damping result".into());
    }
    Ok(Damping {
        bulk_pressure,
        hourglass_residual,
        hourglass_power,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: [[f64; 2]; 4] = [[1., 0.], [3., 0.], [2., 1.], [1., 1.]];
    #[test]
    fn original_quad2d_keeps_hallquist_mode_on_distorted_geometry() {
        // The radial affine field has alternating sum -1 on this trapezoid.
        // Hallquist therefore damps it; projected control would erase it.
        let v = X.map(|x| [x[0], 0.]);
        let d = evaluate(X, v, [0.; 6], 2., 3.).unwrap();
        let amplitude = 0.8 * 1.5_f64.sqrt();
        for (i, f) in d.hourglass_residual.iter().enumerate() {
            let expected = if i % 2 == 0 { -amplitude } else { amplitude };
            assert!((f[0] - expected).abs() < 1e-14);
            assert_eq!(f[1], 0.);
        }
        assert!((d.hourglass_power - amplitude).abs() < 1e-14);
    }
    #[test]
    fn modal_work_is_nonnegative_and_equals_nodal_power() {
        let v = [[1., -2.], [-1., 2.], [1., -2.], [-1., 2.]];
        let d = evaluate(X, v, [0.; 6], 2., 3.).unwrap();
        let work: f64 = d
            .hourglass_residual
            .iter()
            .zip(v)
            .map(|(f, v)| f[0] * v[0] + f[1] * v[1])
            .sum();
        assert!(work > 0.);
        assert!((work - d.hourglass_power).abs() < 1e-12);
        for axis in 0..2 {
            assert!(
                d.hourglass_residual
                    .iter()
                    .map(|f| f[axis])
                    .sum::<f64>()
                    .abs()
                    < 1e-14
            );
        }
    }
    #[test]
    fn bulk_viscosity_is_compressive_and_squares_qa() {
        let x = [[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
        let d = evaluate(x, [[0.; 2]; 4], [-0.2, -0.3, 0., 0., 0., 0.], 2., 3.).unwrap();
        assert!((d.bulk_pressure - (1.21 * 0.5 + 0.15)).abs() < 1e-14);
        assert_eq!(
            evaluate(x, [[0.; 2]; 4], [0.2, 0.3, 0., 0., 0., 0.], 2., 3.)
                .unwrap()
                .bulk_pressure,
            0.
        );
    }
}
