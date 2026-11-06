//! Selected ordinary IHBE4 quad geometry, kinematics, strain and force operators.
//!
//! Supports ISMSTR11 frozen-reference and ISMSTR4 current-geometry branches.
//! Material and MHVIS3 histories, timestep limits and nodal dynamics belong
//! to the caller. Equilibrating initial-force and deletion branches are excluded.

// Rust guideline compliant 2026-10-09

type Vector = [f64; 3];
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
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
    warping: f64,
    /// Active `[x2,y2,x3,y3,x4,y4]` relative to corner zero.
    pub(crate) local: [f64; 6],
    /// Area-scaled `[PX1,PX2,PY1,PY2]`.
    pub(crate) coefficient: [f64; 4],
    pub(crate) area: f64,
    pub(crate) hourglass: [f64; 2],
    /// Current projected displacement arrays `[UX1..UX4,UY1..UY4]`.
    pub(crate) displacement: [[f64; 4]; 2],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Kinematics {
    /// Area-scaled `[xx,yy,xy,yz,zx,kxx,kyy,kxy]`.
    pub(crate) raw: [f64; 8],
    /// Corrected local nodal velocities retained for MHVIS3, one axis per row.
    pub(crate) velocity: [[f64; 4]; 3],
    /// Local nodal angular velocities about shell x and y, one axis per row.
    pub(crate) rotation: [[f64; 4]; 2],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Strains {
    pub(crate) increment: [f64; 8],
    pub(crate) total: [f64; 8],
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HourglassLoads {
    /// Local translation forces at the first three nodes, one axis per row.
    pub(crate) force: [[f64; 3]; 3],
    /// Local x/y moments at every node, one axis per row.
    pub(crate) moment: [[f64; 4]; 2],
}

impl Geometry {
    /// Builds the selected CNVEC3 symmetric frame and CDERI3 reference shape.
    ///
    /// # Errors
    /// Rejects nonfinite/collapsed current geometry and invalid reference area.
    pub(crate) fn from_corners(current: [Vector; 4], reference: [f64; 6]) -> Result<Self, String> {
        Self::build(current, reference, false, false)
    }

    /// Builds ISMSTR4 geometry from the current corners, retaining shell warping.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed or overflowing current geometry.
    pub(crate) fn from_current(current: [Vector; 4]) -> Result<Self, String> {
        Self::build(current, [0.; 6], true, false)
    }

    /// Builds the ordinary starter's frozen CINIT3 reference coordinates.
    ///
    /// CINIT3 first translates every corner, then adds its edge vectors in a
    /// different order from runtime CNVEC3. Retain that rounding sequence.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed or overflowing reference geometry.
    pub(crate) fn from_reference(reference: [Vector; 4]) -> Result<Self, String> {
        let translated = reference.map(|corner| sub(corner, reference[0]));
        Self::build(translated, [0.; 6], true, true)
    }

    /// Builds CEVECI's unshifted starter frame for defined material directions.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed or overflowing starter geometry.
    pub(crate) fn starter_frame(corners: [Vector; 4]) -> Result<[Vector; 3], String> {
        Ok(Self::build(corners, [0.; 6], true, true)?.frame)
    }

    /// Returns CEVECI's diagonal-cross area used before reference preloading.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed or overflowing reference geometry.
    pub(crate) fn starter_area(corners: [Vector; 4]) -> Result<f64, String> {
        let diagonal = sub(corners[2], corners[0]);
        let opposite = sub(corners[3], corners[1]);
        let normal = cross(diagonal, opposite);
        let area = 0.5 * dot(normal, normal).sqrt();
        if !area.is_finite() || area <= 1e-20 {
            return Err("invalid ordinary starter mass area".into());
        }
        Ok(area)
    }

    fn build(
        current: [Vector; 4],
        reference: [f64; 6],
        finite_strain: bool,
        starter: bool,
    ) -> Result<Self, String> {
        if current
            .iter()
            .flatten()
            .chain(&reference)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite ordinary quad geometry".into());
        }
        let (r, s) = if starter {
            (
                sub(sub(add(current[1], current[2]), current[0]), current[3]),
                sub(sub(add(current[2], current[3]), current[0]), current[1]),
            )
        } else {
            (
                add(sub(current[1], current[0]), sub(current[2], current[3])),
                add(sub(current[2], current[1]), sub(current[3], current[0])),
            )
        };
        let normal = cross(r, s);
        let n2 = dot(normal, normal);
        let r2 = dot(r, r);
        let s2 = dot(s, s);
        if [n2, r2, s2].iter().any(|v| !v.is_finite() || *v <= 1e-40) {
            return Err("collapsed ordinary quad frame".into());
        }
        let inverse = 1. / n2.sqrt().max(1e-20);
        let e3 = normal.map(|v| v * inverse);
        let ratio = (r2 / s2).sqrt();
        let perpendicular = cross(s, e3);
        let e1: Vector = std::array::from_fn(|i| r[i] + perpendicular[i] * ratio);
        let inverse = 1. / dot(e1, e1).sqrt().max(1e-20);
        let e1 = e1.map(|v| v * inverse);
        let e2 = cross(e3, e1);
        let frame = [e1, e2, e3];
        if frame.iter().flatten().any(|v| !v.is_finite()) {
            return Err("overflowing ordinary quad frame".into());
        }
        let projected: [f64; 6] =
            std::array::from_fn(|i| dot(frame[i % 2], sub(current[1 + i / 2], current[0])));
        let reference = if finite_strain { projected } else { reference };
        let warping = if finite_strain {
            dot(e3, sub(current[1], current[0]))
        } else {
            0.
        };
        let [x2, y2, x3, y3, x4, y4] = reference;
        let px1 = 0.5 * (y2 - y4);
        let py1 = 0.5 * (x4 - x2);
        let px2 = 0.5 * y3;
        let py2 = -0.5 * x3;
        let area = 2. * (py2 * px1 - py1 * px2);
        if !area.is_finite() || area <= 1e-20 {
            return Err("invalid ordinary quad reference area".into());
        }
        let mut displacement = [[0.; 4]; 2];
        for node in 1..4 {
            let relative = sub(current[node], current[0]);
            displacement[0][node] = if finite_strain {
                0.
            } else {
                dot(e1, relative) - reference[2 * (node - 1)]
            };
            displacement[1][node] = if finite_strain {
                0.
            } else {
                dot(e2, relative) - reference[2 * (node - 1) + 1]
            };
        }
        let hourglass = [(-x2 + x3 - x4) / area, (-y2 + y3 - y4) / area];
        if displacement
            .iter()
            .flatten()
            .chain(&hourglass)
            .chain([&warping])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing ordinary quad reference operators".into());
        }
        Ok(Self {
            frame,
            finite_strain,
            warping,
            local: reference,
            coefficient: [px1, px2, py1, py2],
            area,
            hourglass,
            displacement,
        })
    }

    /// Evaluates CDEFO3's IHBE4 finite-step correction and CCURV3 curvature/shear.
    ///
    /// # Errors
    /// Rejects nonfinite velocities, negative timesteps and overflowing results.
    pub(crate) fn kinematics(
        &self,
        velocity: [Vector; 4],
        angular: [Vector; 4],
        dt: f64,
    ) -> Result<Kinematics, String> {
        self.kinematics_mode(velocity, angular, dt, false)
    }

    /// Evaluates the IHBE3 stabilized multilayer quad velocity correction.
    ///
    /// # Errors
    /// Rejects nonfinite velocities, invalid intervals and overflowing rates.
    pub(crate) fn stabilized_kinematics(
        &self,
        velocity: [Vector; 4],
        angular: [Vector; 4],
        dt: f64,
    ) -> Result<Kinematics, String> {
        self.kinematics_mode(velocity, angular, dt, true)
    }

    fn kinematics_mode(
        &self,
        velocity: [Vector; 4],
        angular: [Vector; 4],
        dt: f64,
        stabilized: bool,
    ) -> Result<Kinematics, String> {
        if !dt.is_finite()
            || dt < 0.
            || velocity
                .iter()
                .chain(&angular)
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("invalid ordinary quad kinematics".into());
        }
        let [px1, px2, py1, py2] = self.coefficient;
        let mut v: [[f64; 4]; 3] =
            std::array::from_fn(|axis| velocity.map(|v| dot(self.frame[axis], v)));
        let vz13 = v[2][0] - v[2][2];
        let vz24 = v[2][1] - v[2][3];
        let mut yz = py1 * vz13 + py2 * vz24;
        let mut zx = px1 * vz13 + px2 * vz24;
        let gx = zx / self.area;
        let gy = yz / self.area;
        if stabilized {
            // CDEFO3 IHBE2/3 removes rigid transverse motion and retains the
            // full warped-corner correction before taking membrane differences.
            let [x2, y2, x3, y3, x4, y4] = self.local;
            let x = [0., x2, x3, x4];
            let y = [0., y2, y3, y4];
            let qx = gx * gx * (0.5 * dt);
            let qy = gy * gy * (0.5 * dt);
            let origin = [v[0][0], v[1][0], v[2][0]];
            for node in 1..4 {
                let warp = if node == 2 { 0. } else { self.warping };
                v[0][node] = v[0][node] + gx * warp - qx * x[node] - origin[0];
                v[1][node] = v[1][node] + gy * warp - qy * y[node] - origin[1];
                v[2][node] =
                    v[2][node] - gy * y[node] - gx * x[node] - (qx + qy) * warp - origin[2];
            }
            for row in &mut v {
                row[0] = 0.;
            }
        } else {
            // CDERI3 zeroes Z2 only in the frozen-reference branch.
            let warp_x = gx * (0.5 * self.warping);
            let warp_y = gy * (0.5 * self.warping);
            let qx = gx * gx * (0.5 * dt);
            let qy = gy * gy * (0.5 * dt);
            let qxpy2 = qx * py2;
            let qxpy1 = qx * py1;
            v[0][0] = v[0][0] - warp_x - qxpy2;
            v[0][2] = v[0][2] - warp_x + qxpy2;
            v[0][1] = v[0][1] + warp_x + qxpy1;
            v[0][3] = v[0][3] + warp_x - qxpy1;
            let qypx2 = qy * px2;
            let qypx1 = qy * px1;
            v[1][0] = v[1][0] - warp_y + qypx2;
            v[1][2] = v[1][2] - warp_y - qypx2;
            v[1][1] = v[1][1] + warp_y - qypx1;
            v[1][3] = v[1][3] + warp_y + qypx1;
        }
        let vx13 = v[0][0] - v[0][2];
        let vx24 = v[0][1] - v[0][3];
        let vy13 = v[1][0] - v[1][2];
        let vy24 = v[1][1] - v[1][3];
        let xx = px1 * vx13 + px2 * vx24;
        let mut xy = py1 * vx13 + py2 * vx24;
        xy = xy + px1 * vy13 + px2 * vy24;
        let yy = py1 * vy13 + py2 * vy24;
        let rotation: [[f64; 4]; 2] =
            std::array::from_fn(|axis| angular.map(|v| dot(self.frame[axis], v)));
        let [rx, ry] = rotation;
        let rx13 = rx[0] - rx[2];
        let rx24 = rx[1] - rx[3];
        let ry13 = ry[0] - ry[2];
        let ry24 = ry[1] - ry[3];
        let kyy = -py1 * rx13 - py2 * rx24;
        let kxy = px1 * rx13 + px2 * rx24;
        let kxx = px1 * ry13 + px2 * ry24;
        let kxy = py1 * ry13 + py2 * ry24 - kxy;
        let rxsum = rx[0] + rx[1] + rx[2] + rx[3];
        let rysum = ry[0] + ry[1] + ry[2] + ry[3];
        zx += rysum * (0.25 * self.area);
        yz -= rxsum * (0.25 * self.area);
        let raw = [xx, yy, xy, yz, zx, kxx, kyy, kxy];
        if raw
            .iter()
            .chain(v.iter().flatten())
            .chain(rotation.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("overflowing ordinary quad rates".into());
        }
        Ok(Kinematics {
            raw,
            velocity: v,
            rotation,
        })
    }

    /// Applies CSTRA3 increment scaling and displacement-based membrane totals.
    ///
    /// # Errors
    /// Rejects nonfinite old state, negative timesteps and overflowing strains.
    pub(crate) fn strains(
        &self,
        k: &Kinematics,
        old: [f64; 8],
        dt: f64,
    ) -> Result<Strains, String> {
        if !dt.is_finite() || dt < 0. || old.iter().chain(&k.raw).any(|v| !v.is_finite()) {
            return Err("invalid ordinary quad strain inputs".into());
        }
        let factor = dt / self.area;
        let increment = k.raw.map(|v| v * factor);
        let mut total = std::array::from_fn(|i| old[i] + increment[i]);
        let [ux, uy] = self.displacement;
        let [px1, px2, py1, py2] = self.coefficient;
        let ux13 = ux[0] - ux[2];
        let ux24 = ux[1] - ux[3];
        let uy13 = uy[0] - uy[2];
        let uy24 = uy[1] - uy[3];
        let inverse = 1. / self.area;
        if !self.finite_strain {
            total[0] = (px1 * ux13 + px2 * ux24) * inverse;
            total[1] = (py1 * uy13 + py2 * uy24) * inverse;
            total[2] = (py1 * ux13 + py2 * ux24 + px1 * uy13 + px2 * uy24) * inverse;
        }
        if increment.iter().chain(&total).any(|v| !v.is_finite()) {
            return Err("overflowing ordinary quad strains".into());
        }
        Ok(Strains { increment, total })
    }

    /// Evaluates CFINT3's material and supplied hourglass forces in global coordinates.
    ///
    /// # Errors
    /// Rejects nonfinite loads, nonpositive thickness and overflowing forces.
    pub(crate) fn internal_force(
        &self,
        stress: [f64; 5],
        moment: [f64; 3],
        thickness: f64,
        h: HourglassLoads,
    ) -> Result<[f64; 24], String> {
        self.force_mode(stress, moment, thickness, h, false)
    }

    /// Includes CFINT3's multilayer warped-hourglass coupling in section moments.
    ///
    /// # Errors
    /// Rejects nonfinite loads, invalid thickness and overflowing forces.
    pub(crate) fn multilayer_force(
        &self,
        stress: [f64; 5],
        moment: [f64; 3],
        thickness: f64,
        h: HourglassLoads,
    ) -> Result<[f64; 24], String> {
        self.force_mode(stress, moment, thickness, h, true)
    }

    fn force_mode(
        &self,
        stress: [f64; 5],
        moment: [f64; 3],
        thickness: f64,
        h: HourglassLoads,
        multilayer: bool,
    ) -> Result<[f64; 24], String> {
        if !thickness.is_finite()
            || thickness <= 0.
            || stress
                .iter()
                .chain(&moment)
                .chain(h.force.iter().flatten())
                .chain(h.moment.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("invalid ordinary quad force inputs".into());
        }
        let [px1, px2, py1, py2] = self.coefficient;
        let [sxx, syy, sxy, syz, szx] = stress.map(|s| s * thickness);
        let f1 = [
            sxx * px1 + sxy * py1,
            syy * py1 + sxy * px1,
            szx * px1 + syz * py1,
        ];
        let f2 = [
            sxx * px2 + sxy * py2,
            syy * py2 + sxy * px2,
            szx * px2 + syz * py2,
        ];
        let local: [Vector; 3] = std::array::from_fn(|node| {
            std::array::from_fn(|axis| match node {
                0 => f1[axis] + h.force[axis][0],
                1 => f2[axis] + h.force[axis][1],
                _ => h.force[axis][2] - f1[axis],
            })
        });
        let mut force = [0.; 24];
        for node in 0..3 {
            for axis in 0..3 {
                force[node * 6 + axis] = self.frame[0][axis] * local[node][0]
                    + self.frame[1][axis] * local[node][1]
                    + self.frame[2][axis] * local[node][2];
            }
        }
        for axis in 0..3 {
            force[18 + axis] = -force[axis] - force[6 + axis] - force[12 + axis];
        }
        let (m4, m5) = if multilayer {
            (
                (syz * self.area + (h.force[1][0] + h.force[1][2]) * self.warping) * 0.25,
                (szx * self.area + (h.force[0][0] + h.force[0][2]) * self.warping) * 0.25,
            )
        } else {
            (syz * self.area * 0.25, szx * self.area * 0.25)
        };
        let t2 = thickness * thickness;
        let [mx, my, mxy] = moment.map(|m| m * t2);
        let x1 = -my * py1 - mxy * px1;
        let x2 = -my * py2 - mxy * px2;
        let y1 = mx * px1 + mxy * py1;
        let y2 = mx * px2 + mxy * py2;
        let local_x = [
            x1 - m4 + h.moment[0][0],
            x2 - m4 + h.moment[0][1],
            -x1 - m4 + h.moment[0][2],
            -x2 - m4 + h.moment[0][3],
        ];
        let local_y = [
            y1 + m5 + h.moment[1][0],
            y2 + m5 + h.moment[1][1],
            -y1 + m5 + h.moment[1][2],
            -y2 + m5 + h.moment[1][3],
        ];
        for node in 0..4 {
            for axis in 0..3 {
                force[node * 6 + axis + 3] =
                    self.frame[0][axis] * local_x[node] + self.frame[1][axis] * local_y[node];
            }
        }
        if force.iter().any(|v| !v.is_finite()) {
            return Err("overflowing ordinary quad force".into());
        }
        Ok(force)
    }
}
