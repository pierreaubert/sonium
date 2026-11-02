//! ISMSTR=11 QBAT reference shape with an evolving global frame.

// Rust guideline compliant 2026-02-21
use super::*;

impl Geometry {
    /// Builds the frozen flat reference shape in the current symmetric frame.
    ///
    /// `reference` contains the processed SMSTR corner coordinates, with the
    /// first corner at zero. This implements CBACOOR's active ISMSTR=11 branch.
    /// It forces ZL1 to zero even when the physical current corners are warped.
    ///
    /// # Errors
    /// Rejects invalid coordinates, a collapsed current frame, or nonpositive
    /// reference area/Jacobians.
    pub fn from_small_strain_reference(
        current: [Vector; 4],
        reference: [[f64; 2]; 4],
    ) -> Result<Self, String> {
        if current
            .iter()
            .flatten()
            .chain(reference.iter().flatten())
            .any(|v| !v.is_finite())
            || reference[0] != [0.; 2]
        {
            return Err("invalid QBAT small-strain reference coordinates".into());
        }
        let r = sub(add(current[1], current[2]), add(current[0], current[3]));
        let s = sub(add(current[2], current[3]), add(current[0], current[1]));
        let current_area = norm(cross(r, s));
        if !current_area.is_finite() || current_area <= 1e-20 {
            return Err("collapsed QBAT current small-strain frame".into());
        }
        let frame = symmetric_frame(r, s);
        let area = 0.5
            * ((reference[1][0] - reference[3][0]) * reference[2][1]
                - reference[2][0] * (reference[1][1] - reference[3][1]));
        if !area.is_finite() || area <= 1e-20 {
            return Err("nonpositive QBAT small-strain reference area".into());
        }
        let center: [f64; 2] =
            std::array::from_fn(|i| reference.iter().map(|p| p[i]).sum::<f64>() * 0.25);
        let local = reference.map(|p| [p[0] - center[0], p[1] - center[1], 0.]);
        let x13 = 0.5 * (local[0][0] - local[2][0]);
        let x24 = 0.5 * (local[1][0] - local[3][0]);
        let y13 = 0.5 * (local[0][1] - local[2][1]);
        let y24 = 0.5 * (local[1][1] - local[3][1]);
        let m13 = scale(add(local[0], local[2]), 0.5);
        let m23 = scale(add(local[1], local[2]), 0.5);
        let m34 = scale(add(local[2], local[3]), 0.5);
        let gamma1 = -m13[0] * y24 + m13[1] * x24;
        let gamma2 = m13[0] * y13 - m13[1] * x13;
        let j1 = (m23[0] * m13[1] - m13[0] * m23[1]) * GAUSS;
        let j2 = -(m13[0] * m34[1] - m34[0] * m13[1]) * GAUSS;
        let j0 = area / 4.;
        let jacobian = [j0 + j2 - j1, j0 + j2 + j1, j0 - j2 + j1, j0 - j2 - j1].map(f64::abs);
        if jacobian.iter().any(|v| !v.is_finite() || *v <= 1e-20) {
            return Err("nonpositive QBAT small-strain reference Jacobian".into());
        }
        let hx1 = (m23[1] - m34[1]) * GAUSS;
        let hx2 = -(m23[1] + m34[1]) * GAUSS;
        let hy1 = (m34[0] - m23[0]) * GAUSS;
        let hy2 = (m34[0] + m23[0]) * GAUSS;
        Ok(Self {
            flat: true,
            area,
            frame,
            local,
            jacobian,
            nodal_frames: [[[0.; 3]; 3]; 4],
            gauss_frames: [[[0.; 3]; 3]; 4],
            inverse_jacobian: [[[0.; 3]; 2]; 4],
            normals: [[0.; 3]; 4],
            assumed_terms: [[0.; 4]; 4],
            hx: std::array::from_fn(|i| [hx1, hx2, -hx1, -hx2][i] / jacobian[i]),
            hy: std::array::from_fn(|i| [hy1, hy2, -hy1, -hy2][i] / jacobian[i]),
            diagonals: [x13, x24, y13, y24].map(|v| v / area),
            packed: [
                y24 / area,
                -y13 / area,
                -x24 / area,
                x13 / area,
                gamma1 / area,
                gamma2 / area,
                m23[0],
                m23[1],
                m34[0],
                m34[1],
                m13[0],
                m13[1],
            ],
        })
    }

    /// Recomputes ISMSTR=11 membrane total strain from the current displacement.
    ///
    /// The normal components use the assumed Gauss operators. The shear uses
    /// the constant element operator, matching CBASTRA3 with ISROT=0.
    ///
    /// # Errors
    /// Rejects warped operator geometry, invalid Gauss points or nonfinite corners.
    pub fn small_strain_membrane(
        &self,
        gauss: usize,
        current: [Vector; 4],
    ) -> Result<[f64; 3], String> {
        if !self.flat || gauss >= 4 || current.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid QBAT small-strain membrane input".into());
        }
        let u: [[f64; 2]; 4] = std::array::from_fn(|node| {
            let relative = sub(current[node], current[0]);
            std::array::from_fn(|axis| {
                dot(self.frame[axis], relative) - (self.local[node][axis] - self.local[0][axis])
            })
        });
        let u13 = std::array::from_fn::<_, 2, _>(|i| u[0][i] - u[2][i]);
        let u24 = std::array::from_fn::<_, 2, _>(|i| u[1][i] - u[3][i]);
        let uhi = std::array::from_fn::<_, 2, _>(|i| u[0][i] - u[1][i] + u[2][i] - u[3][i]);
        let v = self.packed;
        let hx = self.hx[gauss];
        let hy = self.hy[gauss];
        let [x13, x24, y13, y24] = self.diagonals;
        let strain = [
            (v[0] + hx * v[4]) * u13[0] + (v[1] + hx * v[5]) * u24[0] + hx / 4. * uhi[0],
            (v[2] + hy * v[4]) * u13[1] + (v[3] + hy * v[5]) * u24[1] + hy / 4. * uhi[1],
            y24 * u13[1] - y13 * u24[1] - x24 * u13[0] + x13 * u24[0],
        ];
        if strain.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QBAT small-strain total strain".into());
        }
        Ok(strain)
    }
}
