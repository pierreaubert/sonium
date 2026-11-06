//! Active legacy-frame TR3 geometry, deformation and internal-force operators.
//!
//! Supports ISH3N2/IFRAM_OLD1 frozen ISMSTR11 and current ISMSTR4 geometry.
//! Constitutive history, original numerical stabilization, initial-equilibration
//! forces, deletion, pressure and contact belong to the caller.

// Rust guideline compliant 2026-10-09

type Vector = [f64; 3];
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub(crate) frame: [Vector; 3],
    finite_strain: bool,
    pub(crate) local: [f64; 3],
    pub(crate) coefficient: [f64; 3],
    pub(crate) area: f64,
    pub(crate) characteristic_length: f64,
    /// `[UX2,UX3,UY3]`, evaluated before restoring the reference shape.
    pub(crate) displacement: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Kinematics {
    /// Area-scaled rates `[xx,yy,xy,yz,zx,kxx,kyy,kxy]`.
    pub(crate) raw: [f64; 8],
    /// Corrected local differences `[VX13,VX23,VY12]` retained by C3DEFO3.
    pub(crate) velocity_modes: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Strains {
    pub(crate) increment: [f64; 8],
    pub(crate) total: [f64; 8],
}

impl Geometry {
    pub(crate) fn from_corners(
        corners: [Vector; 3],
        reference_local: [f64; 3],
    ) -> Result<Self, String> {
        Self::build(corners, reference_local, false)
    }

    /// Builds the selected finite-strain triangle from current coordinates.
    ///
    /// # Errors
    /// Rejects nonfinite or collapsed geometry and overflowing frame data.
    pub(crate) fn from_current(corners: [Vector; 3]) -> Result<Self, String> {
        Self::build(corners, [0.; 3], true)
    }

    fn build(
        corners: [Vector; 3],
        reference_local: [f64; 3],
        finite_strain: bool,
    ) -> Result<Self, String> {
        if corners
            .iter()
            .flatten()
            .chain(&reference_local)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite TR3 geometry".into());
        }
        let r = sub(corners[1], corners[0]);
        let s = sub(corners[2], corners[0]);
        let last = sub(corners[2], corners[1]);
        let length = dot(r, r).sqrt();
        let normal = cross(s, last);
        let determinant = dot(normal, normal).sqrt();
        if !length.is_finite()
            || length <= 1e-20
            || !determinant.is_finite()
            || determinant <= 1e-20
        {
            return Err("collapsed TR3 current frame".into());
        }
        let e1 = r.map(|v| v / length);
        let e3 = normal.map(|v| v / determinant);
        let e2 = cross(e3, e1);
        let length = dot(e2, e2).sqrt();
        if !length.is_finite() || length <= 1e-20 {
            return Err("collapsed TR3 second axis".into());
        }
        let e2 = e2.map(|v| v / length);
        let frame = [e1, e2, e3];
        let x2 = dot(e1, r);
        let x3 = dot(e1, s);
        let y3 = dot(e2, s);
        let reference_local = if finite_strain {
            [x2, x3, y3]
        } else {
            reference_local
        };
        let displacement = [
            x2 - reference_local[0],
            x3 - reference_local[1],
            y3 - reference_local[2],
        ];
        let [x2, x3, raw_y3] = reference_local;
        let area = if finite_strain {
            0.5 * determinant
        } else {
            0.5 * x2 * raw_y3
        };
        if !area.is_finite() || area <= 1e-20 {
            return Err("collapsed TR3 reference area".into());
        }
        // C3DERI3 floors Y3 after establishing the reference area.
        let y3 = raw_y3.abs().max(1e-15).copysign(raw_y3);
        let coefficient = [-0.5 * y3, 0.5 * (x3 - x2), -0.5 * x3];
        let l1 = x2 * x2;
        let l2 = (x3 - x2) * (x3 - x2) + y3 * y3;
        let l3 = x3 * x3 + y3 * y3;
        let characteristic_length = 2. * area / l1.max(l2).max(l3).sqrt();
        Ok(Self {
            frame,
            finite_strain,
            local: [x2, x3, y3],
            coefficient,
            area,
            characteristic_length,
            displacement,
        })
    }

    pub(crate) fn kinematics(
        &self,
        velocity: [Vector; 3],
        angular: [Vector; 3],
        dt: f64,
    ) -> Result<Kinematics, String> {
        if !dt.is_finite()
            || dt < 0.
            || velocity
                .iter()
                .chain(&angular)
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("invalid TR3 velocities or timestep".into());
        }
        let [px, py1, py2] = self.coefficient;
        // Preserve absolute velocity projections; C3DEFO3 applies corrections
        // before taking differences, including the original cancellation order.
        let mut vx = velocity.map(|v| dot(self.frame[0], v));
        let mut vy = velocity.map(|v| dot(self.frame[1], v));
        let vz = velocity.map(|v| dot(self.frame[2], v));
        let vz12 = vz[0] - vz[1];
        let vz13 = vz[0] - vz[2];
        let vz23 = vz[1] - vz[2];
        let quarter = 0.25 * dt;
        let tmp1 = quarter * vz12 / (py1 + py2);
        let tmp2 = (py1 * vz[0] + py2 * vz[1]) / (py1 + py2);
        let tmp2 = quarter * (tmp2 - vz[2]) / px;
        let vy12 = vy[0] - vy[1];
        let tmp11 = quarter * vy12 / (py1 + py2);
        let tmp22 = (py1 * vx[0] + py2 * vx[1]) / (py1 + py2);
        let tmp22 = quarter * (tmp22 - vx[2]) / px;
        let old_vx = vx;
        for i in 0..3 {
            vx[i] = vx[i] - vz[i] * tmp1 - vy[i] * tmp11;
            vy[i] = vy[i] - vz[i] * tmp2 - old_vx[i] * tmp22;
        }
        let vx12 = vx[0] - vx[1];
        let vy12 = vy[0] - vy[1];
        let vx13 = vx[0] - vx[2];
        let vy13 = vy[0] - vy[2];
        let vx23 = vx[1] - vx[2];
        let vy23 = vy[1] - vy[2];
        let xx = px * vx12;
        let yy = py1 * vy13 + py2 * vy23;
        let xy = py1 * vx13 + py2 * vx23 + px * vy12;
        let mut yz = py1 * vz13 + py2 * vz23;
        let mut zx = px * vz12;
        let rx = angular.map(|v| dot(self.frame[0], v));
        let ry = angular.map(|v| dot(self.frame[1], v));
        let rx12 = rx[0] - rx[1];
        let rx13 = rx[0] - rx[2];
        let rx23 = rx[1] - rx[2];
        let kyy = -py1 * rx13 - py2 * rx23;
        let kxy = px * rx12;
        let ry12 = ry[0] - ry[1];
        let ry13 = ry[0] - ry[2];
        let ry23 = ry[1] - ry[2];
        let kxx = px * ry12;
        let kxy = py1 * ry13 + py2 * ry23 - kxy;
        let ry_avg = px
            * (px * (-rx[0] + rx[1])
                + (2. * py1 + 3. * py2) * ry[0]
                + (3. * py1 + 2. * py2) * ry[1]
                + (py1 + py2) * ry[2]);
        let rx_avg = -px
            * ((2. * py1 + py2) * rx[0] + (py1 + 2. * py2) * rx[1] + 3. * (py1 + py2) * rx[2])
            + py1 * (py1 + 2. * py2) * ry[0]
            - py2 * (2. * py1 + py2) * ry[1]
            + (py2.powi(2) - py1.powi(2)) * ry[2];
        zx += ry_avg * (1. / 3.);
        yz += rx_avg * (1. / 3.);
        let raw = [xx, yy, xy, yz, zx, kxx, kyy, kxy];
        let velocity_modes = [vx13, vx23, vy12];
        if raw.iter().chain(&velocity_modes).any(|v| !v.is_finite()) {
            return Err("overflowing TR3 deformation".into());
        }
        Ok(Kinematics {
            raw,
            velocity_modes,
        })
    }

    pub(crate) fn strains(
        &self,
        k: &Kinematics,
        initial: [f64; 8],
        dt: f64,
    ) -> Result<Strains, String> {
        if !dt.is_finite() || dt < 0. || initial.iter().chain(&k.raw).any(|v| !v.is_finite()) {
            return Err("invalid TR3 strain state".into());
        }
        let factor = dt / self.area;
        let increment = k.raw.map(|v| v * factor);
        let [px, py1, py2] = self.coefficient;
        let [ux2, ux3, uy3] = self.displacement;
        let inverse = 1. / self.area;
        let ux12 = 0. - ux2;
        let ux13 = 0. - ux3;
        let ux23 = ux2 - ux3;
        let uy13 = 0. - uy3;
        let uy23 = 0. - uy3;
        let mut total = initial;
        if self.finite_strain {
            for i in 0..3 {
                total[i] += increment[i];
            }
        } else {
            total[0] = px * ux12 * inverse;
            total[1] = (py1 * uy13 + py2 * uy23) * inverse;
            total[2] = (py1 * ux13 + py2 * ux23) * inverse;
        }
        for i in 3..8 {
            total[i] += increment[i];
        }
        if increment.iter().chain(&total).any(|v| !v.is_finite()) {
            return Err("overflowing TR3 strain update".into());
        }
        Ok(Strains { increment, total })
    }

    pub(crate) fn internal_force(
        &self,
        stress: [f64; 5],
        moment: [f64; 3],
        thickness: f64,
    ) -> Result<[f64; 18], String> {
        if !thickness.is_finite()
            || thickness <= 0.
            || stress.iter().chain(&moment).any(|v| !v.is_finite())
        {
            return Err("invalid TR3 force input".into());
        }
        let [px, py1, py2] = self.coefficient;
        let f1 = stress[0] * thickness;
        let f3 = stress[2] * thickness;
        let fx1 = f1 * px + f3 * py1;
        let fx2 = -f1 * px + f3 * py2;
        let fx3 = -fx1 - fx2;
        let f2 = stress[1] * thickness;
        let fy1 = f2 * py1 + f3 * px;
        let fy2 = f2 * py2 - f3 * px;
        let fy3 = -fy1 - fy2;
        let f4 = stress[3] * thickness;
        let f5 = stress[4] * thickness;
        let fz1 = f5 * px + f4 * py1;
        let fz2 = -f5 * px + f4 * py2;
        let fz3 = -fz1 - fz2;
        let th2 = thickness * thickness;
        let m2 = moment[1] * th2;
        let m3 = moment[2] * th2;
        let mut mx1 = -m2 * py1 - m3 * px;
        let mut mx2 = -m2 * py2 + m3 * px;
        let mut mx3 = -mx1 - mx2;
        let m1 = moment[0] * th2;
        let mut my1 = m1 * px + m3 * py1;
        let mut my2 = -m1 * px + m3 * py2;
        let mut my3 = -my1 - my2;
        let m4 = f4 * (1. / 3.);
        let m5 = f5 * (1. / 3.);
        let m5 = m5 * px;
        my1 = my1 + m5 * (2. * py1 + 3. * py2) + m4 * py1 * (py1 + 2. * py2);
        my2 = my2 + m5 * (3. * py1 + 2. * py2) - m4 * py2 * (2. * py1 + py2);
        my3 = my3 + m5 * (py1 + py2) + m4 * (py2.powi(2) - py1.powi(2));
        let m5 = m5 * px;
        let m4 = m4 * px;
        mx1 = mx1 - m5 - m4 * (2. * py1 + py2);
        mx2 = mx2 + m5 - m4 * (py1 + 2. * py2);
        mx3 -= m4 * 3. * (py1 + py2);
        let local_force = [[fx1, fy1, fz1], [fx2, fy2, fz2], [fx3, fy3, fz3]];
        let local_moment = [[mx1, my1], [mx2, my2], [mx3, my3]];
        let mut result = [0.; 18];
        for i in 0..3 {
            for axis in 0..3 {
                result[6 * i + axis] = self.frame[0][axis] * local_force[i][0]
                    + self.frame[1][axis] * local_force[i][1]
                    + self.frame[2][axis] * local_force[i][2];
                result[6 * i + 3 + axis] = self.frame[0][axis] * local_moment[i][0]
                    + self.frame[1][axis] * local_moment[i][1];
            }
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("overflowing TR3 nodal force".into());
        }
        Ok(result)
    }
}
