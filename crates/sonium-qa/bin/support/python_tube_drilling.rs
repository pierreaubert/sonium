//! QEPH drilling strain and hourglass operators with the CBPATCH correction.
//!
//! Consumes the projected local velocities and area-scaled drilling rates.
//! Constitutive stabilization and drilling forces are separate stages.

// Rust guideline compliant 2026-02-21
#[derive(Debug)]
pub struct Operators {
    pub constant: [[f64; 4]; 4],
    pub ksi: [[f64; 4]; 4],
    pub eta: [[f64; 4]; 4],
    area: f64,
    x13: f64,
    x24: f64,
    y13: f64,
    y24: f64,
    mx23: f64,
    my23: f64,
    mx34: f64,
    my34: f64,
}
#[derive(Debug)]
pub struct Rates {
    pub membrane: [f64; 3],
    pub spin: f64,
    pub ksi: [f64; 5],
    pub eta: [f64; 5],
}
impl Operators {
    /// Builds the original patch-corrected drilling operators.
    ///
    /// # Errors
    /// Rejects invalid local shell geometry or nonfinite operators.
    pub fn new(local: [[f64; 3]; 4]) -> Result<Self, String> {
        let area = super::qeph::Operators::area(local)?;
        let center: [f64; 3] =
            std::array::from_fn(|d| local.iter().map(|p| p[d]).sum::<f64>() / 4.);
        let p = local.map(|p| std::array::from_fn::<_, 3, _>(|d| p[d] - center[d]));
        let x13 = (p[0][0] - p[2][0]) * 0.5;
        let x24 = (p[1][0] - p[3][0]) * 0.5;
        let y13 = (p[0][1] - p[2][1]) * 0.5;
        let y24 = (p[1][1] - p[3][1]) * 0.5;
        let mx13 = (p[0][0] + p[2][0]) * 0.5;
        let mx23 = (p[1][0] + p[2][0]) * 0.5;
        let mx34 = (p[2][0] + p[3][0]) * 0.5;
        let my13 = (p[0][1] + p[2][1]) * 0.5;
        let my23 = (p[1][1] + p[2][1]) * 0.5;
        let my34 = (p[2][1] + p[3][1]) * 0.5;
        let xij = [
            (mx13 - mx34) * 0.5,
            (x13 + mx23 - mx13) * 0.5,
            -(x13 + mx23 - mx13) * 0.5,
            -(mx13 - mx34) * 0.5,
        ];
        let yij = [
            (my13 - my34) * 0.5,
            (y13 + my23 - my13) * 0.5,
            -(y13 + my23 - my13) * 0.5,
            -(my13 - my34) * 0.5,
        ];
        let xil = [
            (mx13 - mx23) * 0.5,
            -(mx13 - mx23) * 0.5,
            (mx13 - mx34 - x13) * 0.5,
            -(mx13 - mx34 - x13) * 0.5,
        ];
        let yil = [
            (my13 - my23) * 0.5,
            -(my13 - my23) * 0.5,
            (my13 - my34 - y13) * 0.5,
            -(my13 - my34 - y13) * 0.5,
        ];
        let sk = [-1., 1., 1., -1.];
        let se = [1., 1., -1., -1.];
        let mut ksi = [[0.; 4]; 4];
        let mut eta = [[0.; 4]; 4];
        for i in 0..4 {
            for (row, (m13, m23, m34, ij, il, sign)) in [
                (my13, my23, my34, yij[i], yil[i], 1.),
                (mx13, mx23, mx34, xij[i], xil[i], 1.),
                (mx13, mx23, mx34, yij[i], yil[i], -1.),
                (my13, my23, my34, xij[i], xil[i], -1.),
            ]
            .into_iter()
            .enumerate()
            {
                ksi[row][i] = sign * (sk[i] * m13 * ij - 2. * m34 * il);
                eta[row][i] = sign * (se[i] * m13 * il + 2. * m23 * ij);
            }
        }
        // CBPATCH uses the analytic Jacobian-weighted mean of both hourglass
        // operators. The uncorrected constant operator is entirely replaced.
        let jk = 4. / 3. * (mx23 * my13 - mx13 * my23) / area;
        let je = 4. / 3. * (mx13 * my34 - mx34 * my13) / area;
        let mut constant: [[f64; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|i| -ksi[r][i] * jk - eta[r][i] * je));
        for (matrix, signs) in [
            (&mut constant, [1.; 4]),
            (&mut ksi, sk),
            (&mut eta, se.map(|s| -s)),
        ] {
            for i in 0..4 {
                let nxy = matrix[2][i];
                let nyx = matrix[3][i];
                matrix[2][i] = nxy + nyx;
                matrix[3][i] = -nxy + nyx - area * 0.5 * signs[i];
            }
        }
        if constant
            .iter()
            .chain(&ksi)
            .chain(&eta)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH drilling operators".into());
        }
        Ok(Self {
            constant,
            ksi,
            eta,
            area,
            x13,
            x24,
            y13,
            y24,
            mx23,
            my23,
            mx34,
            my34,
        })
    }

    /// Evaluates drilling additions from projected velocities and base hourglass rates.
    ///
    /// # Errors
    /// Rejects nonfinite input or output rates.
    pub fn rates(
        &self,
        velocity: [f64; 24],
        drilling: [f64; 4],
        hourglass: [f64; 6],
    ) -> Result<Rates, String> {
        if velocity
            .iter()
            .chain(&drilling)
            .chain(&hourglass)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH drilling input".into());
        }
        let multiply = |row: &[f64; 4]| row.iter().zip(drilling).map(|(a, b)| a * b).sum::<f64>();
        let membrane = std::array::from_fn(|i| multiply(&self.constant[i]));
        let v13: [f64; 3] = std::array::from_fn(|d| (velocity[d] - velocity[12 + d]) / self.area);
        let v24: [f64; 3] =
            std::array::from_fn(|d| (velocity[6 + d] - velocity[18 + d]) / self.area);
        let spin = 0.5
            * (self.y24 * v13[1] - self.y13 * v24[1] + self.x24 * v13[0] - self.x13 * v24[0]
                + multiply(&self.constant[3]));
        let mut ksi = [0.; 5];
        let mut eta = [0.; 5];
        for i in 0..4 {
            ksi[i] = multiply(&self.ksi[i]);
            eta[i] = multiply(&self.eta[i]);
        }
        eta[4] = eta[3] + 4. / self.area * (self.mx34 * hourglass[0] + self.my34 * hourglass[1]);
        ksi[4] = ksi[3] - 4. / self.area * (self.mx23 * hourglass[0] + self.my23 * hourglass[1]);
        if membrane
            .iter()
            .chain(&ksi)
            .chain(&eta)
            .chain(std::iter::once(&spin))
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH drilling rates".into());
        }
        Ok(Rates {
            membrane,
            spin,
            ksi,
            eta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FLAT: [[f64; 3]; 4] = [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]];
    #[test]
    fn drilling_matches_original_fortran_with_patch_correction() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_drilling_reference.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let local: [[f64; 3]; 4] = serde_json::from_value(case["local"].clone()).unwrap();
            let v: [f64; 24] = serde_json::from_value(case["velocity"].clone()).unwrap();
            let op = Operators::new(local).unwrap();
            let base = super::super::qeph::Operators::new(local)
                .unwrap()
                .rates(v)
                .unwrap();
            let r = op
                .rates(
                    v,
                    std::array::from_fn(|i| v[6 * i + 5] / op.area),
                    base.hourglass,
                )
                .unwrap();
            for (name, actual) in [
                (
                    "membrane",
                    (0..3)
                        .map(|i| base.constant[i] + r.membrane[i])
                        .collect::<Vec<_>>(),
                ),
                ("ksi", r.ksi.to_vec()),
                ("eta", r.eta.to_vec()),
            ] {
                let expected: Vec<f64> = serde_json::from_value(case[name].clone()).unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 1e-12 * b.abs().max(1.),
                        "{name}: {a} != {b}"
                    );
                }
            }
            assert!((r.spin - case["spin"].as_f64().unwrap()).abs() < 1e-12);
        }
    }
    #[test]
    fn rigid_rotation_has_zero_drilling_strain() {
        let op = Operators::new(FLAT).unwrap();
        let mut v = [0.; 24];
        for i in 0..4 {
            v[6 * i] = -FLAT[i][1];
            v[6 * i + 1] = FLAT[i][0];
            v[6 * i + 5] = 1.;
        }
        let base = super::super::qeph::Operators::new(FLAT)
            .unwrap()
            .rates(v)
            .unwrap();
        let r = op.rates(v, [1. / 8.; 4], base.hourglass).unwrap();
        assert!(r.spin.abs() < 1e-14);
        assert!(
            r.membrane
                .iter()
                .chain(&r.ksi)
                .chain(&r.eta)
                .all(|v| v.abs() < 1e-14)
        );
    }
    #[test]
    fn pure_nodal_drilling_is_detected_and_bad_input_rejected() {
        let op = Operators::new(FLAT).unwrap();
        let r = op.rates([0.; 24], [1. / 8.; 4], [0.; 6]).unwrap();
        assert!((r.spin + 1.).abs() < 1e-14);
        assert!(op.rates([f64::NAN; 24], [0.; 4], [0.; 6]).is_err());
        assert!(Operators::new([[0.; 3]; 4]).is_err());
    }
}
