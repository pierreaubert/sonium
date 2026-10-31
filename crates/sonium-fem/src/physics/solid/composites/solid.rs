//! Three-dimensional orthotropic elasticity in material coordinates.

// Rust guideline compliant 2026-02-21

/// Reciprocal orthotropic elastic constants for a three-dimensional solid.
#[derive(Debug, Clone, Copy)]
pub struct OrthotropicSolid {
    /// Young's moduli along material axes 1, 2, and 3.
    pub young: [f64; 3],
    /// Major Poisson ratios nu12, nu23, and nu31.
    ///
    /// `nu12` is minus transverse strain 2 divided by axial strain 1
    /// under uniaxial stress 1; reciprocal ratios follow from symmetry.
    pub poisson: [f64; 3],
    /// Nonnegative shear moduli G12, G23, and G31.
    ///
    /// Zero permits a semidefinite material with no resistance in that shear
    /// mode. Callers must account for the resulting unconstrained modes.
    pub shear: [f64; 3],
}

impl OrthotropicSolid {
    /// Return the local stiffness in C1 engineering-strain order.
    ///
    /// Order is `[xx, yy, zz, xy, yz, zx]`. The symmetric normal compliance
    /// is inverted exactly; engineering shear entries use the shear moduli.
    ///
    /// # Panics
    /// Panics for nonfinite constants, nonpositive Young's moduli, negative
    /// shear moduli, or a normal
    /// compliance that is not positive definite.
    pub fn stiffness(&self) -> [[f64; 6]; 6] {
        assert!(self.young.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(self.shear.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(self.poisson.iter().all(|v| v.is_finite()));
        let [e1, e2, e3] = self.young;
        let [n12, n23, n31] = self.poisson;
        let [a, b, c] = [1.0 / e1, 1.0 / e2, 1.0 / e3];
        let [d, e, f] = [-n12 / e1, -n23 / e2, -n31 / e3];
        let determinant = a * b * c + 2.0 * d * e * f - a * e * e - b * f * f - c * d * d;
        assert!(a * b - d * d > 0.0 && determinant.is_finite() && determinant > 0.0);
        let normal = [
            [
                (b * c - e * e) / determinant,
                (e * f - c * d) / determinant,
                (d * e - b * f) / determinant,
            ],
            [
                (e * f - c * d) / determinant,
                (a * c - f * f) / determinant,
                (d * f - a * e) / determinant,
            ],
            [
                (d * e - b * f) / determinant,
                (d * f - a * e) / determinant,
                (a * b - d * d) / determinant,
            ],
        ];
        let mut result = [[0.0; 6]; 6];
        for (i, row) in normal.iter().enumerate() {
            result[i][..3].copy_from_slice(row);
        }
        for (i, &g) in self.shear.iter().enumerate() {
            result[i + 3][i + 3] = g;
        }
        result
    }

    /// Apply local elasticity to an engineering strain or strain increment.
    ///
    /// # Panics
    /// Panics for invalid material constants, as described by [`Self::stiffness`].
    pub fn stress(&self, strain: &[f64; 6]) -> [f64; 6] {
        let stiffness = self.stiffness();
        std::array::from_fn(|i| stiffness[i].iter().zip(strain).map(|(c, e)| c * e).sum())
    }

    /// Apply elasticity in a rotated, right-handed material frame.
    ///
    /// `axes` contains the three material unit axes as rows in global
    /// coordinates. Input is global engineering strain; output is global
    /// Cauchy stress. This is a tensor rotation, not a Voigt-vector rotation.
    ///
    /// # Panics
    /// Panics for a non-orthonormal frame or invalid material constants.
    pub fn stress_in_frame(&self, strain: &[f64; 6], axes: [[f64; 3]; 3]) -> [f64; 6] {
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| axes[i][k] * axes[j][k]).sum();
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
            }
        }
        let det = axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1])
            - axes[0][1] * (axes[1][0] * axes[2][2] - axes[1][2] * axes[2][0])
            + axes[0][2] * (axes[1][0] * axes[2][1] - axes[1][1] * axes[2][0]);
        assert!((det - 1.0).abs() < 1e-10);
        let tensor = [
            [strain[0], 0.5 * strain[3], 0.5 * strain[5]],
            [0.5 * strain[3], strain[1], 0.5 * strain[4]],
            [0.5 * strain[5], 0.5 * strain[4], strain[2]],
        ];
        let local: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .flat_map(|a| (0..3).map(move |b| axes[i][a] * tensor[a][b] * axes[j][b]))
                    .sum()
            })
        });
        let s = self.stress(&[
            local[0][0],
            local[1][1],
            local[2][2],
            2.0 * local[0][1],
            2.0 * local[1][2],
            2.0 * local[2][0],
        ]);
        let local = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
        let global: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .flat_map(|a| (0..3).map(move |b| axes[a][i] * local[a][b] * axes[b][j]))
                    .sum()
            })
        });
        [
            global[0][0],
            global[1][1],
            global[2][2],
            global[0][1],
            global[1][2],
            global[2][0],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::OrthotropicSolid;

    #[test]
    fn zero_shear_preserves_normal_response_and_rotated_energy() {
        let material = OrthotropicSolid {
            young: [10.0, 100.0, 1.0],
            poisson: [0.0; 3],
            shear: [0.0; 3],
        };
        assert_eq!(material.stress(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]), [0.0; 6]);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let stress = material.stress_in_frame(
            &[0.0, 0.0, 0.0, 0.02, 0.0, 0.0],
            [[c, c, 0.0], [-c, c, 0.0], [0.0, 0.0, 1.0]],
        );
        // Global shear becomes opposite normal strains in the material frame.
        let expected_energy = 0.5 * (10.0 + 100.0) * 0.01_f64.powi(2);
        assert!((0.5 * stress[3] * 0.02 - expected_energy).abs() < 1e-15);
    }

    #[test]
    #[should_panic]
    fn negative_shear_is_not_a_semidefinite_material() {
        OrthotropicSolid {
            young: [10.0; 3],
            poisson: [0.0; 3],
            shear: [-1.0, 0.0, 0.0],
        }
        .stiffness();
    }

    #[test]
    fn isotropic_limit_recovers_lame_stress() {
        let e = 200.0;
        let nu = 0.3;
        let shear = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let material = OrthotropicSolid {
            young: [e; 3],
            poisson: [nu; 3],
            shear: [shear; 3],
        };
        let strain = [0.01, -0.02, 0.03, 0.04, -0.05, 0.06];
        let stress = material.stress(&strain);
        for i in 0..3 {
            assert!((stress[i] - lambda * 0.02 - 2.0 * shear * strain[i]).abs() < 1e-12);
        }
        for i in 3..6 {
            assert!((stress[i] - shear * strain[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn reciprocal_poisson_ratios_recover_uniaxial_stress() {
        let material = OrthotropicSolid {
            young: [100.0, 20.0, 10.0],
            poisson: [0.2, 0.1, 0.03],
            shear: [4.0, 3.0, 2.0],
        };
        let strain = [1.0 / 100.0, -0.2 / 100.0, -0.03 / 10.0, 0.0, 0.0, 0.0];
        let stress = material.stress(&strain);
        assert!((stress[0] - 1.0).abs() < 1e-14);
        assert!(stress[1..].iter().all(|s| s.abs() < 1e-14));
    }

    #[test]
    fn rotated_fiber_changes_axial_response_and_preserves_work() {
        let material = OrthotropicSolid {
            young: [100000.0, 2.0, 2.0],
            poisson: [0.0; 3],
            shear: [0.05, 0.5, 0.5],
        };
        let axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let stress = material.stress_in_frame(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], axes);
        assert!((stress[0] - 0.2).abs() < 1e-12);
        let stress = material.stress_in_frame(&[0.0, 0.1, 0.0, 0.0, 0.0, 0.0], axes);
        assert!((stress[1] - 10000.0).abs() < 1e-10);
        let shear = material.stress_in_frame(&[0.0, 0.0, 0.0, 0.2, 0.0, 0.0], axes);
        assert!((shear[3] - 0.01).abs() < 1e-14);
    }
    #[test]
    fn oblique_frame_preserves_tensor_shear_factors() {
        let material = OrthotropicSolid {
            young: [100.0, 20.0, 10.0],
            poisson: [0.0; 3],
            shear: [5.0, 3.0, 2.0],
        };
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let stress = material.stress_in_frame(
            &[0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
            [[c, c, 0.0], [-c, c, 0.0], [0.0, 0.0, 1.0]],
        );
        assert!((stress[0] - 0.35).abs() < 1e-14);
        assert!((stress[1] - 0.25).abs() < 1e-14);
        assert!((stress[3] - 0.20).abs() < 1e-14);
        let local_work = 0.5 * (0.5 * 0.005 + 0.1 * 0.005 + (-0.05) * (-0.01));
        assert!((0.5 * stress[0] * 0.01 - local_work).abs() < 1e-16);
    }
}
