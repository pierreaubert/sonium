//! Explicit DKT shell operators checked with extracted triangle geometries.
//!
//! Geometry follows CDKCOOR3/CLSKEW3, including finite-step velocity corrections.
//! This module supplies operators, without material histories, damping or dynamics.
//! Original LEAK uses ISH3N=2 (TR3), so these are not its active triangle operators.

// Rust guideline compliant 2026-02-21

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
    pub(crate) local: [[f64; 2]; 2],
    pub(crate) area: f64,
    pub(crate) determinant: f64,
    pub(crate) integration_area: f64,
    pub(crate) gradient: [f64; 4],
    px: [f64; 3],
    py: [f64; 3],
    pxy: [f64; 3],
    pyy: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Kinematics {
    pub(crate) x: [f64; 2],
    pub(crate) y: [f64; 2],
    pub(crate) z: [f64; 2],
    pub(crate) rx: [f64; 3],
    pub(crate) ry: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bending {
    pub(crate) z: [[f64; 2]; 3],
    pub(crate) rx: [[f64; 3]; 3],
    pub(crate) ry: [[f64; 3]; 3],
}

/// Original unsuffixed A_HAMMER literals are rounded to default Fortran REAL first.
pub(crate) fn gauss_points() -> [[f64; 2]; 3] {
    let a = 0.166_666_67_f32 as f64;
    let b = 0.666_666_7_f32 as f64;
    [[a, a], [b, a], [a, b]]
}

impl Geometry {
    /// `frozen` implements ISMSTR1 with OFFG2. ISMSTR11 uses current coordinates.
    pub(crate) fn new(corners: [Vector; 3], frozen: Option<[[f64; 2]; 2]>) -> Result<Self, String> {
        if corners.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite DKT coordinates".into());
        }
        let r = sub(corners[1], corners[0]);
        let s = sub(corners[2], corners[0]);
        let normal = cross(r, s);
        let determinant = dot(normal, normal).sqrt();
        if !determinant.is_finite() || determinant <= 1e-20 {
            return Err("collapsed DKT frame".into());
        }
        let normal = normal.map(|v| v * (1. / determinant));
        // Engine CLSKEW3 uses the ratio of squared edge norms, unlike starter CDKEVEC3.
        let scale = (dot(s, s) / dot(r, r).max(1e-20)).sqrt();
        let perpendicular = cross(s, normal);
        let tangent: Vector = std::array::from_fn(|i| r[i] * scale + perpendicular[i]);
        let length = dot(tangent, tangent).sqrt();
        if !length.is_finite() || length <= 1e-20 {
            return Err("collapsed DKT tangent".into());
        }
        let tangent = tangent.map(|v| v * (1. / length));
        let frame = [tangent, cross(normal, tangent), normal];
        let local = frozen.unwrap_or([
            [dot(frame[0], r), dot(frame[1], r)],
            [dot(frame[0], s), dot(frame[1], s)],
        ]);
        if local.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite DKT shape coordinates".into());
        }
        let area2 = if frozen.is_some() {
            local[0][0] * local[1][1] - local[1][0] * local[0][1]
        } else {
            determinant
        };
        if !area2.is_finite()
            || area2 <= 1e-20
            || local[0][0].abs() <= 1e-20
            || local[1][1].abs() <= 1e-20
        {
            return Err("collapsed DKT shape coordinates".into());
        }
        let inv = 1. / area2;
        let [[x2, y2], [x3, y3]] = local;
        let edges = [[x3 - x2, y3 - y2], [-x3, -y3], [x2, y2]];
        let mut px = [0.; 3];
        let mut py = [0.; 3];
        let mut pxy = [0.; 3];
        let mut pyy = [0.; 3];
        for (i, [x, y]) in edges.into_iter().enumerate() {
            let factor = 3. / (x * x + y * y).max(1e-20);
            pxy[i] = x * y * factor;
            pyy[i] = y * y * factor;
            px[i] = x * (2. * factor);
            py[i] = y * (2. * factor);
        }
        // CDET is established before the frozen-shape override in CDKCOOR3.
        Ok(Self {
            frame,
            local,
            area: 0.5 * area2,
            determinant: area2,
            integration_area: (1. / 3.) * (0.5 * determinant),
            gradient: [y3 * inv, -x3 * inv, -y2 * inv, x2 * inv],
            px,
            py,
            pxy,
            pyy,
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
            return Err("invalid DKT velocities or timestep".into());
        }
        let relative = [sub(velocity[1], velocity[0]), sub(velocity[2], velocity[0])];
        let mut k = Kinematics {
            x: relative.map(|v| dot(self.frame[0], v)),
            y: relative.map(|v| dot(self.frame[1], v)),
            z: relative.map(|v| dot(self.frame[2], v)),
            rx: angular.map(|v| dot(self.frame[0], v)),
            ry: angular.map(|v| dot(self.frame[1], v)),
        };
        let [[x2, y2], [x3, y3]] = self.local;
        let exz = y3 * k.z[0] - y2 * k.z[1];
        let eyz = -x3 * k.z[0] + x2 * k.z[1];
        let ddry = (0.5 * dt) * exz / self.determinant;
        let ddrx = (0.5 * dt) * eyz / self.determinant;
        let oldx = k.x;
        let oldy = k.y;
        let ddrz1 = (0.5 * dt) * oldy[0] / x2;
        let ddrz2 = (0.5 * dt) * oldx[1] / y3;
        for i in 0..2 {
            k.x[i] = oldx[i] - ddry * k.z[i] - ddrz1 * oldy[i];
            k.y[i] = oldy[i] - ddrx * k.z[i] - ddrz2 * oldx[i];
        }
        if k.x
            .iter()
            .chain(&k.y)
            .chain(&k.z)
            .chain(&k.rx)
            .chain(&k.ry)
            .any(|v| !v.is_finite())
        {
            return Err("overflowing DKT kinematics".into());
        }
        Ok(k)
    }

    pub(crate) fn membrane_increment(&self, k: &Kinematics, dt: f64) -> [f64; 3] {
        let [px2, py2, px3, py3] = self.gradient;
        [
            (px2 * k.x[0] + px3 * k.x[1]) * dt,
            (py2 * k.y[0] + py3 * k.y[1]) * dt,
            (px2 * k.y[0] + px3 * k.y[1] + py2 * k.x[0] + py3 * k.x[1]) * dt,
        ]
    }

    pub(crate) fn characteristic_length(&self, thickness: f64, nu: f64) -> f64 {
        let [[x2, y2], [x3, y3]] = self.local;
        let lengths = [
            (x3 - x2).powi(2) + (y3 - y2).powi(2),
            x3 * x3 + y3 * y3,
            x2 * x2 + y2 * y2,
        ];
        let min = lengths.into_iter().fold(f64::INFINITY, f64::min);
        let max = lengths.into_iter().fold(0., f64::max);
        let factor = 1. + (0.6_f32 as f64) * (1. + nu) * (thickness * thickness) / min;
        self.determinant / (max * factor).sqrt()
    }

    pub(crate) fn bending(&self, ksi: f64, eta: f64) -> Bending {
        let [px2, py2, px3, py3] = self.gradient;
        let x2y = 1. - 2. * ksi - eta;
        let y2x = 1. - 2. * eta - ksi;
        let x6 = 6. * ksi - 1.;
        let y6 = 6. * eta - 1.;
        let xy6 = x6 + y6 - 3.;
        let [xr1, xr2, xr3] = [self.px[2] * x2y, self.px[1] * eta, self.px[0] * eta];
        let [xs1, xs2, xs3] = [-self.px[1] * y2x, -self.px[2] * ksi, -self.px[0] * ksi];
        let [yr1, yr2, yr3] = [self.py[2] * x2y, self.py[1] * eta, self.py[0] * eta];
        let [ys1, ys2, ys3] = [-self.py[1] * y2x, -self.py[2] * ksi, -self.py[0] * ksi];
        let z = [
            [
                px2 * (-xr1 + xr3) - px3 * (xs3 + xs2),
                -px2 * (xr2 + xr3) + px3 * (-xs1 + xs3),
            ],
            [
                py2 * (-yr1 + yr3) - py3 * (ys3 + ys2),
                -py2 * (yr2 + yr3) + py3 * (-ys1 + ys3),
            ],
            [
                px2 * (-yr1 + yr3) - px3 * (ys3 + ys2) + py2 * (-xr1 + xr3) - py3 * (xs3 + xs2),
                -px2 * (yr2 + yr3) + px3 * (-ys1 + ys3) - py2 * (xr2 + xr3) + py3 * (-xs1 + xs3),
            ],
        ];
        let [xr1, xr2, xr3] = [self.pxy[2] * x2y, -self.pxy[1] * eta, self.pxy[0] * eta];
        let [xs1, xs2, xs3] = [self.pxy[1] * y2x, -self.pxy[2] * ksi, self.pxy[0] * ksi];
        let [yr1, yr2, yr3] = [
            self.pyy[2] * x2y,
            1. - self.pyy[1] * eta,
            self.pyy[0] * eta - 1.,
        ];
        let [ys1, ys2, ys3] = [
            self.pyy[1] * y2x,
            1. - self.pyy[2] * ksi,
            self.pyy[0] * ksi - 1.,
        ];
        let rx0 = [
            px2 * (xr1 + xr2) + px3 * (xs1 + xs2),
            px2 * (xr1 + xr3) + px3 * (xs3 + xs2),
            px2 * (xr2 + xr3) + px3 * (xs1 + xs3),
        ];
        let rx1 = [
            py2 * (yr1 + yr2) + py3 * (ys1 + ys2),
            py2 * (yr1 + yr3) + py3 * (ys3 + ys2),
            py2 * (yr2 + yr3) + py3 * (ys1 + ys3),
        ];
        let rxy1 = [
            px2 * (yr1 + yr2) + px3 * (ys1 + ys2),
            px2 * (yr1 + yr3) + px3 * (ys3 + ys2),
            px2 * (yr2 + yr3) + px3 * (ys1 + ys3),
        ];
        let rxy2 = [
            py2 * (xr1 + xr2) + py3 * (xs1 + xs2),
            py2 * (xr1 + xr3) + py3 * (xs3 + xs2),
            py2 * (xr2 + xr3) + py3 * (xs1 + xs3),
        ];
        let rx2 = std::array::from_fn(|i| rxy1[i] + rxy2[i]);
        let ry0 = [
            rxy1[0] + (px2 + px3) * xy6,
            rxy1[1] + px2 * x6,
            rxy1[2] + px3 * y6,
        ];
        let ry1 = rxy2.map(|v| -v);
        let ry2 = [
            (py2 + py3) * xy6 + rx1[0] - rx0[0],
            py2 * x6 + rx1[1] - rx0[1],
            py3 * y6 + rx1[2] - rx0[2],
        ];
        Bending {
            z,
            rx: [rx0, rx1, rx2],
            ry: [ry0, ry1, ry2],
        }
    }

    pub(crate) fn internal_force(
        &self,
        stress: [f64; 3],
        moment: [f64; 3],
        thickness: f64,
    ) -> [f64; 18] {
        let [px2, py2, px3, py3] = self.gradient;
        let vol = (1. / 3.) * (self.area * thickness);
        let mut f = [[0.; 3]; 3];
        let mut m = [[0.; 2]; 3];
        for [ksi, eta] in gauss_points() {
            let b = self.bending(ksi, eta);
            f[1][0] += vol * (px2 * stress[0] + py2 * stress[2]);
            f[1][1] += vol * (py2 * stress[1] + px2 * stress[2]);
            f[2][0] += vol * (px3 * stress[0] + py3 * stress[2]);
            f[2][1] += vol * (py3 * stress[1] + px3 * stress[2]);
            let c = vol * thickness;
            for i in 0..2 {
                f[i + 1][2] +=
                    c * (b.z[0][i] * moment[0] + b.z[1][i] * moment[1] + b.z[2][i] * moment[2]);
            }
            for (i, m) in m.iter_mut().enumerate() {
                m[0] +=
                    c * (b.rx[0][i] * moment[0] + b.rx[1][i] * moment[1] + b.rx[2][i] * moment[2]);
                m[1] +=
                    c * (b.ry[0][i] * moment[0] + b.ry[1][i] * moment[1] + b.ry[2][i] * moment[2]);
            }
        }
        let mut output = [0.; 18];
        for i in 1..3 {
            for axis in 0..3 {
                output[6 * i + axis] = self.frame[0][axis] * f[i][0]
                    + self.frame[1][axis] * f[i][1]
                    + self.frame[2][axis] * f[i][2];
            }
        }
        for axis in 0..3 {
            output[axis] = -output[6 + axis] - output[12 + axis];
        }
        for i in 0..3 {
            for axis in 0..3 {
                output[6 * i + 3 + axis] =
                    self.frame[0][axis] * m[i][0] + self.frame[1][axis] * m[i][1];
            }
        }
        output
    }
}

impl Bending {
    pub(crate) fn curvature(&self, k: &Kinematics) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.z[i][0] * k.z[0]
                + self.z[i][1] * k.z[1]
                + self.rx[i][0] * k.rx[0]
                + self.rx[i][1] * k.rx[1]
                + self.rx[i][2] * k.rx[2]
                + self.ry[i][0] * k.ry[0]
                + self.ry[i][1] * k.ry[1]
                + self.ry[i][2] * k.ry[2]
        })
    }
}
