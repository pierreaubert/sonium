//! Isoparametric Reissner–Mindlin geometry with MITC4 covariant shear tying.
//!
//! The reference map is x(xi,eta,z) = sum N_i (x_i + z n_i), with nodal
//! directors obtained from the bilinear surface tangents. All 24 translational
//! and rotational coordinates enter the three-dimensional strain operator.
//! This kernel is an independent native formulation, not a QBAT equivalence claim.

// Rust guideline compliant 2026-02-21
use super::ShellSection;
use super::crash::CrashError;

const SIGNS: [[f64; 2]; 4] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
type Operator = [[f64; 24]; 6];
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: [f64; 3]) -> Result<[f64; 3], CrashError> {
    let length = dot(a, a).sqrt();
    if !length.is_finite() || length <= 0. {
        return Err(CrashError::new("degenerate curved-shell direction"));
    }
    Ok(a.map(|v| v / length))
}
fn shapes(xi: f64, eta: f64) -> [[f64; 4]; 3] {
    [
        SIGNS.map(|[a, b]| 0.25 * (1. + a * xi) * (1. + b * eta)),
        SIGNS.map(|[a, b]| 0.25 * a * (1. + b * eta)),
        SIGNS.map(|[a, b]| 0.25 * b * (1. + a * xi)),
    ]
}

/// Interpolation of midsurface engineering shear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MembraneShear {
    /// Use the compatible bilinear displacement gradient at every integration point.
    #[default]
    Compatible,
    /// Use center shear throughout the surface, retaining through-thickness variation.
    ///
    /// This assumed strain removes parasitic membrane shear in in-plane bending.
    /// Components are measured in each point's tangent frame; this is not a
    /// complete implementation of any vendor's shell formulation.
    ElementConstant,
}

/// Reference curved quadrilateral and its four unit nodal directors.
#[derive(Debug, Clone)]
pub struct CurvedMitc4 {
    corners: [[f64; 3]; 4],
    directors: [[f64; 3]; 4],
    membrane_shear: MembraneShear,
}
impl CurvedMitc4 {
    /// Construct the full bilinear reference surface and nodal normals.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates and degenerate nodal surface tangents.
    pub fn new(corners: [[f64; 3]; 4]) -> Result<Self, CrashError> {
        if !corners.iter().flatten().all(|v| v.is_finite()) {
            return Err(CrashError::new("nonfinite curved-shell coordinates"));
        }
        // Differentiation uses differences, preserving world-origin invariance.
        let corners = corners.map(|p| std::array::from_fn(|i| p[i] - corners[0][i]));
        let mut directors = [[0.; 3]; 4];
        for (i, [xi, eta]) in SIGNS.into_iter().enumerate() {
            let shape = shapes(xi, eta);
            let a = std::array::from_fn(|d| (0..4).map(|n| shape[1][n] * corners[n][d]).sum());
            let b = std::array::from_fn(|d| (0..4).map(|n| shape[2][n] * corners[n][d]).sum());
            directors[i] = unit(cross(a, b))?;
        }
        Ok(Self {
            corners,
            directors,
            membrane_shear: MembraneShear::Compatible,
        })
    }

    /// Select midsurface shear interpolation without changing normal or transverse strains.
    #[must_use]
    pub fn with_membrane_shear(mut self, mode: MembraneShear) -> Self {
        self.membrane_shear = mode;
        self
    }

    // Covariant strain ordering: 11,22,33,12,23,31; shear entries are engineering strains.
    fn covariant(&self, xi: f64, eta: f64, z: f64) -> ([[f64; 3]; 3], Operator) {
        let [shape, dx, dy] = shapes(xi, eta);
        let bases = [
            std::array::from_fn(|d| {
                (0..4)
                    .map(|n| dx[n] * (self.corners[n][d] + z * self.directors[n][d]))
                    .sum()
            }),
            std::array::from_fn(|d| {
                (0..4)
                    .map(|n| dy[n] * (self.corners[n][d] + z * self.directors[n][d]))
                    .sum()
            }),
            std::array::from_fn(|d| (0..4).map(|n| shape[n] * self.directors[n][d]).sum()),
        ];
        let columns = std::array::from_fn::<_, 24, _>(|column| {
            let n = column / 6;
            let component = column % 6;
            let mut direction = [0.; 3];
            direction[component % 3] = 1.;
            let derivatives = if component < 3 {
                [
                    direction.map(|v| v * dx[n]),
                    direction.map(|v| v * dy[n]),
                    [0.; 3],
                ]
            } else {
                let change = cross(direction, self.directors[n]);
                [
                    change.map(|v| v * z * dx[n]),
                    change.map(|v| v * z * dy[n]),
                    change.map(|v| v * shape[n]),
                ]
            };
            std::array::from_fn::<_, 6, _>(|row| {
                if row < 3 {
                    dot(bases[row], derivatives[row])
                } else {
                    let (a, b) = [(0, 1), (1, 2), (2, 0)][row - 3];
                    dot(bases[a], derivatives[b]) + dot(bases[b], derivatives[a])
                }
            })
        });
        let result = std::array::from_fn(|row| std::array::from_fn(|column| columns[column][row]));
        (bases, result)
    }

    fn operator(&self, xi: f64, eta: f64, z: f64) -> Result<([[f64; 24]; 5], f64), CrashError> {
        let (mut b, det) = self.compatible_operator(xi, eta, z)?;
        if self.membrane_shear == MembraneShear::ElementConstant {
            let (center, _) = self.compatible_operator(0., 0., 0.)?;
            let (surface, _) = self.compatible_operator(xi, eta, 0.)?;
            for i in 0..24 {
                b[2][i] += center[2][i] - surface[2][i];
            }
        }
        Ok((b, det))
    }

    fn compatible_operator(
        &self,
        xi: f64,
        eta: f64,
        z: f64,
    ) -> Result<([[f64; 24]; 5], f64), CrashError> {
        if !xi.is_finite() || !eta.is_finite() || !z.is_finite() || xi.abs() > 1. || eta.abs() > 1.
        {
            return Err(CrashError::new(
                "invalid curved-shell evaluation coordinates",
            ));
        }
        let (g, mut b) = self.covariant(xi, eta, z);
        let bottom = self.covariant(0., -1., z).1;
        let top = self.covariant(0., 1., z).1;
        let left = self.covariant(-1., 0., z).1;
        let right = self.covariant(1., 0., z).1;
        for i in 0..24 {
            b[5][i] = 0.5 * ((1. - eta) * bottom[5][i] + (1. + eta) * top[5][i]);
            b[4][i] = 0.5 * ((1. - xi) * left[4][i] + (1. + xi) * right[4][i]);
        }
        let det = dot(g[0], cross(g[1], g[2]));
        if !det.is_finite() || det <= 0. {
            return Err(CrashError::new("inverted curved-shell thickness map"));
        }
        let inverse =
            [cross(g[1], g[2]), cross(g[2], g[0]), cross(g[0], g[1])].map(|v| v.map(|x| x / det));
        let normal = unit(cross(g[0], g[1]))?;
        let t1 = unit(g[0])?;
        let t2 = cross(normal, t1);
        let natural = [t1, t2, normal].map(|axis| inverse.map(|row| dot(row, axis)));
        let contract = |a: [f64; 3], c: [f64; 3], column: usize| {
            let mut value = (0..3).map(|i| a[i] * c[i] * b[i][column]).sum::<f64>();
            for (row, (i, j)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
                value += 0.5 * (a[i] * c[j] + a[j] * c[i]) * b[row + 3][column];
            }
            value
        };
        let result = std::array::from_fn(|row| {
            std::array::from_fn(|column| match row {
                0 => contract(natural[0], natural[0], column),
                1 => contract(natural[1], natural[1], column),
                2 => 2. * contract(natural[0], natural[1], column),
                3 => 2. * contract(natural[0], natural[2], column),
                _ => 2. * contract(natural[1], natural[2], column),
            })
        });
        Ok((result, det))
    }

    /// Evaluate two normal and three engineering shear strains at a material point.
    ///
    /// The order is xx, yy, xy, xz, yz in the local tangent frame. The 24
    /// displacement/rotation entries use the coordinate system of the input corners.
    ///
    /// # Errors
    /// Rejects nonfinite DOFs, invalid natural coordinates, or an inverted thickness map.
    pub fn strain(
        &self,
        dofs: &[f64; 24],
        xi: f64,
        eta: f64,
        z: f64,
    ) -> Result<[f64; 5], CrashError> {
        if !dofs.iter().all(|x| x.is_finite()) {
            return Err(CrashError::new("nonfinite shell displacement"));
        }
        let (b, _) = self.operator(xi, eta, z)?;
        Ok(b.map(|row| (0..24).map(|i| row[i] * dofs[i]).sum()))
    }

    /// Integrate isotropic plane-stress elasticity with two points through thickness.
    ///
    /// Uses 2x2 surface quadrature, nodal-director rotations, and covariant MITC4
    /// shear interpolation. Drilling rotations receive no artificial stiffness.
    /// The returned 24x24 matrix is row-major and expressed in the input axes.
    ///
    /// # Errors
    /// Rejects invalid material constants, nonpositive shear correction, and inverted geometry.
    pub fn stiffness(
        &self,
        section: ShellSection,
        shear_correction: f64,
    ) -> Result<Vec<f64>, CrashError> {
        let e = section.youngs_modulus;
        let nu = section.poisson_ratio;
        let thickness = section.thickness;
        if !e.is_finite()
            || e <= 0.
            || !nu.is_finite()
            || nu <= -1.
            || nu >= 0.5
            || !thickness.is_finite()
            || thickness <= 0.
            || !shear_correction.is_finite()
            || shear_correction <= 0.
        {
            return Err(CrashError::new("invalid curved-shell material"));
        }
        let plane = e / (1. - nu * nu);
        let shear = e / (2. * (1. + nu));
        let mut k = vec![0.; 24 * 24];
        let gauss = 1. / 3_f64.sqrt();
        for xi in [-gauss, gauss] {
            for eta in [-gauss, gauss] {
                for z in [-gauss, gauss] {
                    let (b, det) = self.operator(xi, eta, z * thickness / 2.)?;
                    let weight = det * thickness / 2.;
                    for i in 0..24 {
                        for j in 0..=i {
                            let value = plane
                                * (b[0][i] * b[0][j]
                                    + b[1][i] * b[1][j]
                                    + nu * (b[0][i] * b[1][j] + b[1][i] * b[0][j]))
                                + shear * b[2][i] * b[2][j]
                                + shear
                                    * shear_correction
                                    * (b[3][i] * b[3][j] + b[4][i] * b[4][j]);
                            k[24 * i + j] += weight * value;
                        }
                    }
                }
            }
        }
        for i in 0..24 {
            for j in 0..i {
                k[24 * j + i] = k[24 * i + j];
            }
        }
        if !k.iter().all(|x| x.is_finite()) {
            return Err(CrashError::new("nonfinite curved-shell stiffness"));
        }
        Ok(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn energy(k: &[f64], u: &[f64; 24]) -> f64 {
        (0..24)
            .map(|i| {
                (0..24)
                    .map(|j| 0.5 * u[i] * k[24 * i + j] * u[j])
                    .sum::<f64>()
            })
            .sum()
    }
    fn section() -> ShellSection {
        ShellSection::new(2.1e5, 0.3, 0.04, 1.)
    }
    fn flat() -> [[f64; 3]; 4] {
        [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]
    }
    #[test]
    fn constant_membrane_shear_removes_parasitic_in_plane_bending_energy() {
        let points = flat();
        let compatible = CurvedMitc4::new(points).unwrap();
        let assumed = compatible
            .clone()
            .with_membrane_shear(MembraneShear::ElementConstant);
        let curvature = 0.02;
        let mut u = [0.; 24];
        for (i, p) in points.iter().enumerate() {
            u[6 * i] = -curvature * p[0] * p[1];
            u[6 * i + 1] = 0.5 * curvature * p[0].powi(2);
        }
        let s = section();
        let expected = 0.5 * (4. / 3.) * s.youngs_modulus / (1. - s.poisson_ratio.powi(2))
            * s.thickness
            * curvature.powi(2);
        let reduced = energy(&assumed.stiffness(s, 5. / 6.).unwrap(), &u);
        let full = energy(&compatible.stiffness(s, 5. / 6.).unwrap(), &u);
        assert!((reduced / expected - 1.).abs() < 1e-12);
        let parasitic = 0.5 * (4. / 3.) * s.shear_modulus() * s.thickness * curvature.powi(2);
        assert!(((full - reduced) / parasitic - 1.).abs() < 1e-12);
    }
    #[test]
    fn flat_membrane_and_pure_bending_match_analytical_energy() {
        for mode in [MembraneShear::Compatible, MembraneShear::ElementConstant] {
            let points = flat();
            let g = CurvedMitc4::new(points).unwrap().with_membrane_shear(mode);
            let s = section();
            let k = g.stiffness(s, 5. / 6.).unwrap();
            let strain = [0.01, -0.02, 0.03];
            let mut u = [0.; 24];
            for (i, p) in points.iter().enumerate() {
                u[6 * i] = strain[0] * p[0] + 0.5 * strain[2] * p[1];
                u[6 * i + 1] = strain[1] * p[1] + 0.5 * strain[2] * p[0];
            }
            let plane = s.youngs_modulus / (1. - s.poisson_ratio.powi(2));
            let expected = 0.5
                * 4.
                * s.thickness
                * (plane
                    * (strain[0].powi(2)
                        + strain[1].powi(2)
                        + 2. * s.poisson_ratio * strain[0] * strain[1])
                    + s.shear_modulus() * strain[2].powi(2));
            assert!((energy(&k, &u) / expected - 1.).abs() < 1e-12);
            u.fill(0.);
            let curvature = 0.02;
            for (i, p) in points.iter().enumerate() {
                u[6 * i + 2] = 0.5 * curvature * p[0] * p[0];
                u[6 * i + 4] = -curvature * p[0];
            }
            let expected = 0.5 * 4. * plane * s.thickness.powi(3) / 12. * curvature * curvature;
            assert!((energy(&k, &u) / expected - 1.).abs() < 1e-10);
            assert!(
                g.strain(&u, 0.2, -0.3, 0.)
                    .unwrap()
                    .iter()
                    .all(|v| v.abs() < 1e-14)
            );
        }
    }
    #[test]
    fn warped_rigid_motion_has_zero_strain_and_coordinate_rotation_preserves_energy() {
        for mode in [MembraneShear::Compatible, MembraneShear::ElementConstant] {
            let p = [
                [-1., -1., -0.2],
                [1., -1., 0.15],
                [1., 1., -0.1],
                [-1., 1., 0.25],
            ];
            let g = CurvedMitc4::new(p).unwrap().with_membrane_shear(mode);
            let omega = [0.03, -0.04, 0.02];
            let mut u = [0.; 24];
            for i in 0..4 {
                let movement = cross(omega, p[i]);
                for d in 0..3 {
                    u[6 * i + d] = movement[d] + [0.5, -0.7, 0.2][d];
                    u[6 * i + d + 3] = omega[d];
                }
            }
            for xi in [-0.7, 0., 0.8] {
                for eta in [-0.6, 0.3] {
                    for z in [-0.02, 0., 0.02] {
                        assert!(
                            g.strain(&u, xi, eta, z)
                                .unwrap()
                                .iter()
                                .all(|v| v.abs() < 1e-14)
                        );
                    }
                }
            }
            let k = g.stiffness(section(), 5. / 6.).unwrap();
            assert!(energy(&k, &u).abs() < 1e-10);
            let rotate = |v: [f64; 3]| [v[2], v[0], v[1]];
            let moved = p.map(|v| {
                let r = rotate(v);
                [r[0] + 8., r[1] - 3., r[2] + 2.]
            });
            let rotated = CurvedMitc4::new(moved)
                .unwrap()
                .with_membrane_shear(mode)
                .stiffness(section(), 5. / 6.)
                .unwrap();
            let trial = std::array::from_fn(|i| 0.01 * (i as f64 + 0.7).sin());
            let transformed = std::array::from_fn(|i| {
                let base = 3 * (i / 3);
                rotate([trial[base], trial[base + 1], trial[base + 2]])[i % 3]
            });
            assert!(energy(&k, &trial) > 0.);
            assert!((energy(&rotated, &transformed) / energy(&k, &trial) - 1.).abs() < 1e-12);
        }
    }
    #[test]
    fn invalid_geometry_and_material_are_rejected() {
        assert!(CurvedMitc4::new([[0.; 3]; 4]).is_err());
        let g = CurvedMitc4::new(flat()).unwrap();
        let mut invalid = section();
        invalid.thickness = 0.;
        assert!(g.stiffness(invalid, 1.).is_err());
        for nu in [-1., 0.5, f64::NAN] {
            let mut invalid = section();
            invalid.poisson_ratio = nu;
            assert!(g.stiffness(invalid, 1.).is_err());
        }
        assert!(g.stiffness(section(), f64::NAN).is_err());
        assert!(g.strain(&[0.; 24], 2., 0., 0.).is_err());
    }
}
