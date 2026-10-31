//! Rate-independent principal-strain foam with linear tension and tabulated compression.
//!
//! This is the uncoupled total-strain branch needed by DMAFNLIN's LAW38
//! fixture. Loading and unloading follow the same compression curve. It does
//! not implement hysteresis, rate tables, gas pressure, failure, Poisson
//! coupling, or a finite-strain stress conversion. Callers supply the selected
//! total strain measure in engineering C1 order `[xx, yy, zz, xy, yz, zx]`.

// Rust guideline compliant 2026-02-21

use super::law_foams::jacobi_eigen_c1;

/// Passive spectral foam potential with a monotone compression curve.
#[derive(Clone, Debug)]
pub struct PrincipalFoamCurve {
    tensile_modulus: f64,
    compression: Vec<(f64, f64)>,
}

/// Work-conjugate stress and stored energy of the spectral foam potential.
#[derive(Clone, Copy, Debug)]
pub struct PrincipalFoamResponse {
    /// Tensor shear and normal stresses, in C1 order.
    pub stress: [f64; 6],
    /// Recoverable energy per unit reference volume.
    pub stored_energy: f64,
}

impl PrincipalFoamCurve {
    /// Construct from tensile modulus and positive-compression strain/stress pairs.
    ///
    /// The first pair must be `(0,0)`. Compression outside the supplied range
    /// is rejected, so an unrequested extrapolation cannot conceal collapse.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite tensile modulus, fewer than two points,
    /// nonfinite pairs, unordered strains, or decreasing/negative stresses.
    pub fn new(tensile_modulus: f64, compression: Vec<(f64, f64)>) -> Result<Self, String> {
        if !tensile_modulus.is_finite()
            || tensile_modulus <= 0.0
            || compression.len() < 2
            || compression.first() != Some(&(0.0, 0.0))
            || !compression
                .iter()
                .all(|(x, y)| x.is_finite() && y.is_finite() && *y >= 0.0)
            || compression
                .windows(2)
                .any(|w| w[1].0 <= w[0].0 || w[1].1 < w[0].1)
        {
            return Err("invalid principal foam compression curve".into());
        }
        Ok(Self {
            tensile_modulus,
            compression,
        })
    }

    fn principal_response(&self, strain: f64) -> Result<(f64, f64), String> {
        if strain >= 0.0 {
            return Ok((
                self.tensile_modulus * strain,
                0.5 * self.tensile_modulus * strain * strain,
            ));
        }
        let compression = -strain;
        if compression > self.compression.last().expect("validated curve").0 {
            return Err("principal compression exceeds the supplied curve".into());
        }
        let mut energy = 0.0;
        for pair in self.compression.windows(2) {
            let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
            let width = compression.min(x1) - x0;
            let stress = y0 + (y1 - y0) * width / (x1 - x0);
            energy += 0.5 * width * (y0 + stress);
            if compression <= x1 {
                return Ok((-stress, energy));
            }
        }
        unreachable!("validated compression lies inside a curve segment")
    }

    /// Evaluate total-strain stress and its spectral stored-energy potential.
    ///
    /// The tensor strain uses half the supplied engineering shear. No state
    /// is advanced, so loading and unloading retrace the same potential.
    ///
    /// # Errors
    /// Rejects nonfinite strains, out-of-range principal compression, and overflow.
    pub fn response(&self, strain: [f64; 6]) -> Result<PrincipalFoamResponse, String> {
        if !strain.iter().all(|v| v.is_finite()) {
            return Err("nonfinite principal foam strain".into());
        }
        let tensor = std::array::from_fn(|i| strain[i] * if i < 3 { 1.0 } else { 0.5 });
        let (values, axes) = jacobi_eigen_c1(&tensor, 12);
        if !values
            .iter()
            .chain(axes.iter().flatten())
            .all(|v| v.is_finite())
        {
            return Err("principal foam eigensystem overflow".into());
        }
        let mut principal = [0.0; 3];
        let mut stored_energy = 0.0;
        for i in 0..3 {
            let (stress, energy) = self.principal_response(values[i])?;
            principal[i] = stress;
            stored_energy += energy;
        }
        let indices = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
        let stress = indices.map(|(i, j)| {
            (0..3)
                .map(|a| axes[i][a] * axes[j][a] * principal[a])
                .sum::<f64>()
        });
        if !stress.iter().all(|v| v.is_finite()) || !stored_energy.is_finite() {
            return Err("principal foam response overflow".into());
        }
        Ok(PrincipalFoamResponse {
            stress,
            stored_energy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn material() -> PrincipalFoamCurve {
        PrincipalFoamCurve::new(
            200.0,
            vec![(0.0, 0.0), (0.1, 20.0), (0.9, 21.6), (1.0, 200.0)],
        )
        .unwrap()
    }
    #[test]
    fn original_curve_has_linear_tension_and_soft_compression_plateau() {
        let law = material();
        let r = law.response([-0.5, 0.2, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(r.stress, [-20.8, 40.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((r.stored_energy - (1.0 + 0.4 * 20.4 + 4.0)).abs() < 1e-13);
        assert_eq!(law.response([0.0; 6]).unwrap().stored_energy, 0.0);
    }
    #[test]
    fn pure_shear_uses_tensor_eigenvalues_and_generates_normal_stress() {
        let r = material().response([0.0, 0.0, 0.0, 0.6, 0.0, 0.0]).unwrap();
        // Eigenstrains +/-0.3 give principal stresses +60 and -20.4.
        for (actual, expected) in r.stress.iter().zip([19.8, 19.8, 0.0, 40.2, 0.0, 0.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    #[test]
    fn stress_is_the_gradient_of_energy_in_engineering_components() {
        let law = material();
        let strain = [-0.4, 0.15, -0.2, 0.12, -0.08, 0.06];
        let r = law.response(strain).unwrap();
        for i in 0..6 {
            let mut plus = strain;
            let mut minus = strain;
            plus[i] += 1e-6;
            minus[i] -= 1e-6;
            let derivative = (law.response(plus).unwrap().stored_energy
                - law.response(minus).unwrap().stored_energy)
                / 2e-6;
            assert!((derivative - r.stress[i]).abs() < 1e-7, "component {i}");
        }
    }
    #[test]
    fn hydrostatic_degeneracy_and_invalid_domain_are_handled() {
        let law = material();
        assert_eq!(
            law.response([-0.5, -0.5, -0.5, 0.0, 0.0, 0.0])
                .unwrap()
                .stress,
            [-20.8, -20.8, -20.8, 0.0, 0.0, 0.0]
        );
        assert!(law.response([-1.01, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
        assert!(law.response([f64::NAN; 6]).is_err());
        assert!(law.response([f64::MAX; 6]).is_err());
        assert!(PrincipalFoamCurve::new(200.0, vec![(0.0, 1.0), (1.0, 2.0)]).is_err());
        assert!(PrincipalFoamCurve::new(200.0, vec![(0.0, 0.0), (1.0, -1.0)]).is_err());
    }
}
