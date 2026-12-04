//! QEPH constant-strain and hourglass operators after local rotation projection.
//!
//! Inputs are local translational and projected tangential angular velocities.
//! CZCORP5 rotation projection, finite-step velocity correction, drilling terms,
//! and the physical hourglass constitutive update remain separate stages.
//! The transpose maps generalized resultants to work-conjugate local forces.

// Rust guideline compliant 2026-02-21
#[derive(Debug, Clone)]
pub struct Operators {
    pub area: f64,
    /// XX, YY, engineering XY, XZ, YZ, kXX, kYY, kXY.
    pub constant: [[f64; 24]; 8],
    pub hourglass: [[f64; 24]; 6],
}
#[derive(Debug, serde::Serialize)]
pub struct Rates {
    pub constant: [f64; 8],
    pub hourglass: [f64; 6],
}
#[derive(Debug)]
struct Geometry {
    area: f64,
    x13: f64,
    x24: f64,
    y13: f64,
    y24: f64,
    mx13: f64,
    mx23: f64,
    mx34: f64,
    my13: f64,
    my23: f64,
    my34: f64,
    warp: f64,
}
impl Geometry {
    fn new(local: [[f64; 3]; 4]) -> Result<Self, String> {
        if local.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH geometry".into());
        }
        let center: [f64; 3] =
            std::array::from_fn(|d| local.iter().map(|p| p[d]).sum::<f64>() / 4.);
        let p = local.map(|p| std::array::from_fn::<_, 3, _>(|d| p[d] - center[d]));
        let scale = p.iter().flatten().fold(1_f64, |s, x| s.max(x.abs()));
        let x13 = 0.5 * (p[0][0] - p[2][0]);
        let x24 = 0.5 * (p[1][0] - p[3][0]);
        let y13 = 0.5 * (p[0][1] - p[2][1]);
        let y24 = 0.5 * (p[1][1] - p[3][1]);
        let area = 2. * (x13 * y24 - x24 * y13);
        if !area.is_finite()
            || area <= 0.
            || p.iter()
                .zip([1., -1., 1., -1.])
                .any(|(p, s)| (p[2] - s * local[0][2] + s * center[2]).abs() > 1e-10 * scale)
        {
            return Err("invalid QEPH local plane or orientation".into());
        }
        let g = Self {
            area,
            x13,
            x24,
            y13,
            y24,
            mx13: 0.5 * (p[0][0] + p[2][0]),
            mx23: 0.5 * (p[1][0] + p[2][0]),
            mx34: 0.5 * (p[2][0] + p[3][0]),
            my13: 0.5 * (p[0][1] + p[2][1]),
            my23: 0.5 * (p[1][1] + p[2][1]),
            my34: 0.5 * (p[2][1] + p[3][1]),
            warp: p[0][2],
        };
        Ok(g)
    }

    fn evaluate(&self, v: &[f64; 24]) -> Rates {
        let a = 1. / self.area;
        let v13: [f64; 3] = std::array::from_fn(|d| (v[d] - v[12 + d]) * a);
        let v24: [f64; 3] = std::array::from_fn(|d| (v[6 + d] - v[18 + d]) * a);
        let vhi: [f64; 3] =
            std::array::from_fn(|d| (v[d] - v[6 + d] + v[12 + d] - v[18 + d]) * 0.25);
        let r13: [f64; 2] = std::array::from_fn(|d| (v[3 + d] - v[15 + d]) * a);
        let r24: [f64; 2] = std::array::from_fn(|d| (v[9 + d] - v[21 + d]) * a);
        let sum: [f64; 2] =
            std::array::from_fn(|d| (v[3 + d] + v[9 + d] + v[15 + d] + v[21 + d]) * a);
        let rhi: [f64; 2] =
            std::array::from_fn(|d| (v[3 + d] - v[9 + d] + v[15 + d] - v[21 + d]) * 0.25);
        let bxv2 = self.y24 * v13[1] - self.y13 * v24[1];
        let byv1 = -self.x24 * v13[0] + self.x13 * v24[0];
        let bxr1 = self.y13 * r24[0] - self.y24 * r13[0];
        let byr2 = -self.x24 * r13[1] + self.x13 * r24[1];
        let bc1 = v13[2] - self.my13 * r13[0] + self.mx13 * r13[1];
        let bc2 = v24[2] + self.my13 * r24[0] - self.mx13 * r24[1];
        let mut c = [
            self.y24 * v13[0] - self.y13 * v24[0],
            -self.x24 * v13[1] + self.x13 * v24[1],
            bxv2 + byv1,
            self.y24 * bc1 - self.y13 * bc2 + self.area * 0.25 * sum[1],
            self.x13 * bc2 - self.x24 * bc1 - self.area * 0.25 * sum[0],
            self.y24 * r13[1] - self.y13 * r24[1],
            self.x24 * r13[0] - self.x13 * r24[0],
            bxr1 + byr2,
        ];
        let h = [
            vhi[0] - self.mx13 * c[0] - self.my13 * byv1
                + (self.y24 * v13[2] - self.y13 * v24[2]) * self.warp,
            vhi[1] - self.mx13 * bxv2 - self.my13 * c[1]
                + (-self.x24 * v13[2] + self.x13 * v24[2]) * self.warp,
            rhi[1] - self.mx13 * c[5] - self.my13 * byr2,
            -rhi[0] - self.mx13 * bxr1 - self.my13 * c[6],
            4. * (4. * vhi[2]
                - (self.my13 * sum[0] - self.my23 * (r13[0] + r24[0])
                    + self.mx23 * (r13[1] + r24[1])
                    - self.mx13 * sum[1])
                    * self.area),
            4. * (4. * vhi[2]
                - (self.my13 * sum[0] - self.my34 * (r13[0] - r24[0])
                    + self.mx34 * (r13[1] - r24[1])
                    - self.mx13 * sum[1])
                    * self.area),
        ];
        let warp = 4. * a * self.warp;
        c[5] += (self.x13 * v13[0] - self.x24 * v24[0]) * warp;
        c[6] += (self.y13 * v13[1] - self.y24 * v24[1]) * warp;
        c[7] +=
            (self.x13 * v13[1] - self.x24 * v24[1] + self.y13 * v13[0] - self.y24 * v24[0]) * warp;
        Rates {
            constant: c,
            hourglass: h,
        }
    }
}
impl Operators {
    /// Validates local geometry without constructing the strain matrices.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed or nonalternating local geometry.
    pub fn area(local: [[f64; 3]; 4]) -> Result<f64, String> {
        Ok(Geometry::new(local)?.area)
    }

    /// Builds the original base operators from centered, local shell coordinates.
    ///
    /// # Errors
    /// Rejects invalid local coordinates, nonpositive area, and nonalternating warp.
    pub fn new(local: [[f64; 3]; 4]) -> Result<Self, String> {
        let g = Geometry::new(local)?;
        let area = g.area;
        let mut out = Self {
            area,
            constant: [[0.; 24]; 8],
            hourglass: [[0.; 24]; 6],
        };
        for dof in 0..24 {
            let mut basis = [0.; 24];
            basis[dof] = 1.;
            let r = g.evaluate(&basis);
            for (row, value) in out.constant.iter_mut().zip(r.constant) {
                row[dof] = value;
            }
            for (row, value) in out.hourglass.iter_mut().zip(r.hourglass) {
                row[dof] = value;
            }
        }
        if out
            .constant
            .iter()
            .flatten()
            .chain(out.hourglass.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH operators".into());
        }
        Ok(out)
    }
    /// Evaluates all base strain and hourglass rates.
    ///
    /// # Errors
    /// Rejects nonfinite projected velocities or rates.
    pub fn rates(&self, velocity: [f64; 24]) -> Result<Rates, String> {
        if velocity.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite projected shell velocity".into());
        }
        let dot = |row: &[f64; 24]| row.iter().zip(velocity).map(|(b, v)| b * v).sum();
        let rates = Rates {
            constant: self.constant.each_ref().map(dot),
            hourglass: self.hourglass.each_ref().map(dot),
        };
        if rates
            .constant
            .iter()
            .chain(&rates.hourglass)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH strain rate".into());
        }
        Ok(rates)
    }
    /// Maps constant resultants and integrated hourglass forces by virtual work.
    ///
    /// Constant membrane/shear forces and bending moments are per unit length;
    /// hourglass generalized forces already include their geometry integration.
    ///
    /// # Errors
    /// Rejects nonfinite generalized or nodal forces.
    pub fn forces(&self, constant: [f64; 8], hourglass: [f64; 6]) -> Result<[f64; 24], String> {
        if constant.iter().chain(&hourglass).any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH generalized force".into());
        }
        let forces = std::array::from_fn(|d| {
            self.area
                * self
                    .constant
                    .iter()
                    .zip(constant)
                    .map(|(b, s)| b[d] * s)
                    .sum::<f64>()
                + self
                    .hourglass
                    .iter()
                    .zip(hourglass)
                    .map(|(b, s)| b[d] * s)
                    .sum::<f64>()
        });
        if forces.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH nodal force".into());
        }
        Ok(forces)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base_operators_match_original_fortran_component_probes() {
        let data: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_base_operator_reference.json"
        ))
        .unwrap();
        let cases = data["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 50);
        for case in cases {
            let local = serde_json::from_value(case["local"].clone()).unwrap();
            let velocity = serde_json::from_value(case["velocity"].clone()).unwrap();
            let reference_constant: [f64; 8] =
                serde_json::from_value(case["constant"].clone()).unwrap();
            let reference_hourglass: [f64; 6] =
                serde_json::from_value(case["hourglass"].clone()).unwrap();
            let actual = Operators::new(local).unwrap().rates(velocity).unwrap();
            for (value, expected) in actual
                .constant
                .into_iter()
                .chain(actual.hourglass)
                .zip(reference_constant.into_iter().chain(reference_hourglass))
            {
                assert!((value - expected).abs() < 1e-12 * expected.abs().max(1.));
            }
        }
    }

    #[test]
    fn invalid_geometry_and_kinematics_fail_closed() {
        assert!(Operators::new([[0.; 3]; 4]).is_err());
        let mut p = rectangle();
        p[0][2] = 1.;
        assert!(Operators::new(p).is_err());
        let op = Operators::new(rectangle()).unwrap();
        assert!(op.rates([f64::NAN; 24]).is_err());
        assert!(op.forces([f64::INFINITY; 8], [0.; 6]).is_err());
    }
    fn rectangle() -> [[f64; 3]; 4] {
        [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]]
    }
    #[test]
    fn flat_rigid_translation_and_rotation_have_no_base_strain() {
        let p = rectangle();
        let op = Operators::new(p).unwrap();
        for axis in 0..3 {
            let mut v = [0.; 24];
            let mut spin = [0.; 3];
            spin[axis] = 1.;
            for n in 0..4 {
                let translation = [
                    spin[1] * p[n][2] - spin[2] * p[n][1],
                    spin[2] * p[n][0] - spin[0] * p[n][2],
                    spin[0] * p[n][1] - spin[1] * p[n][0],
                ];
                for d in 0..3 {
                    v[6 * n + d] = translation[d] + 3.;
                    v[6 * n + 3 + d] = spin[d];
                }
            }
            let r = op.rates(v).unwrap();
            assert!(
                r.constant
                    .iter()
                    .chain(&r.hourglass)
                    .all(|x| x.abs() < 1e-12)
            );
        }
    }
    #[test]
    fn affine_membrane_and_curvature_patches() {
        let p = rectangle();
        let op = Operators::new(p).unwrap();
        let mut v = [0.; 24];
        for n in 0..4 {
            let [x, y, _] = p[n];
            v[6 * n] = 2. * x + 3. * y;
            v[6 * n + 1] = 5. * x + 7. * y;
            v[6 * n + 3] = -11. * y;
            v[6 * n + 4] = 13. * x;
        }
        let r = op.rates(v).unwrap();
        assert_eq!(r.constant, [2., 7., 8., 0., 0., 13., 11., 0.]);
        assert!(r.hourglass.iter().all(|x| x.abs() < 1e-12));
    }
    #[test]
    fn warped_operator_preserves_virtual_work_and_balances_translation() {
        let p = [
            [-2., -1., 0.3],
            [2.4, -1.2, -0.3],
            [1.9, 1.3, 0.3],
            [-2.3, 0.9, -0.3],
        ];
        let op = Operators::new(p).unwrap();
        let v = std::array::from_fn(|i| (i as f64 * 0.7).sin());
        let c = [2., 3., 5., 7., 11., 13., 17., 19.];
        let h = [23., 29., 31., 37., 41., 43.];
        let r = op.rates(v).unwrap();
        let f = op.forces(c, h).unwrap();
        let work: f64 = f.iter().zip(v).map(|(f, v)| f * v).sum();
        let generalized = op.area
            * r.constant
                .into_iter()
                .zip(c)
                .map(|(r, s)| r * s)
                .sum::<f64>()
            + r.hourglass
                .into_iter()
                .zip(h)
                .map(|(r, s)| r * s)
                .sum::<f64>();
        assert!((work - generalized).abs() < 1e-10);
        for d in 0..3 {
            assert!((0..4).map(|n| f[6 * n + d]).sum::<f64>().abs() < 1e-11);
        }
    }
    #[test]
    fn original_mesh_base_geometry_is_admitted() {
        use super::super::Model;
        use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;
        let model = Model::original().unwrap();
        let mut area = 0.;
        for nodes in model.shells.values() {
            let g = Q4CrashGeom::from_corners(nodes.map(|n| model.nodes[&n]), 3.).unwrap();
            let op = Operators::new(std::array::from_fn(|i| {
                [g.local[i].0, g.local[i].1, g.warp[i]]
            }))
            .unwrap();
            area += op.area;
            assert!(
                op.rates([0.; 24])
                    .unwrap()
                    .constant
                    .iter()
                    .all(|x| *x == 0.)
            );
        }
        assert!((area * 3. * 7.8e-9 - model.total_mass).abs() < 1e-16);
    }
}
