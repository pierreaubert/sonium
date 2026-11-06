//! Native undrilled QBAT geometry for full-deck SMOKE_TEST and LEAK development.
//!
//! The generic path evolves coordinates and directors. ISMSTR11 keeps its
//! reference shape while following the current element frame. Constitutive
//! history, nodal dynamics and full-case qualification belong to the callers.

// Rust guideline compliant 2026-02-21
use std::collections::BTreeMap;

#[path = "qbat_small_strain.rs"]
mod small_strain;

#[path = "qbat_flat_velocity.rs"]
pub mod flat_velocity;

type Vector = [f64; 3];
type Frame = [Vector; 3];
// The reference QBAT routines promote this single-precision Gauss literal.
const GAUSS: f64 = 0.577_350_26_f32 as f64;
const NATURAL: [[f64; 2]; 4] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];

fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn scale(a: Vector, s: f64) -> Vector {
    a.map(|v| v * s)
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
fn norm(a: Vector) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: Vector) -> Vector {
    scale(a, 1. / norm(a).max(1e-20))
}
fn symmetric_frame(r: Vector, s: Vector) -> Frame {
    let normal = unit(cross(r, s));
    let tangent = unit(add(
        scale(r, norm(s) / norm(r).max(1e-20)),
        cross(s, normal),
    ));
    [tangent, cross(normal, tangent), normal]
}

/// Geometric data of one undrilled QBAT quadrilateral.
#[derive(Debug, Clone)]
pub struct Geometry {
    flat: bool,
    area: f64,
    frame: Frame,
    local: [Vector; 4],
    jacobian: [f64; 4],
    nodal_frames: [Frame; 4],
    gauss_frames: [Frame; 4],
    inverse_jacobian: [[Vector; 2]; 4],
    normals: [Vector; 4],
    assumed_terms: [[f64; 4]; 4],
    hx: [f64; 4],
    hy: [f64; 4],
    diagonals: [f64; 4],
    packed: [f64; 12],
}

/// Assumed strain operators in packed flat/warped element coordinates.
#[derive(Debug, Clone)]
pub struct Operators {
    membrane: [f64; 36],
    curvature_translation: [f64; 36],
    curvature_rotation: [f64; 24],
    transverse_shear: [f64; 40],
    tc: [[f64; 2]; 2],
    bzz: [f64; 8],
}

impl Operators {
    /// Export packed fields solely for independent operator comparison.
    pub fn reference_fields(&self) -> BTreeMap<&'static str, Vec<f64>> {
        BTreeMap::from([
            ("membrane", self.membrane.to_vec()),
            ("curvature_translation", self.curvature_translation.to_vec()),
            ("curvature_rotation", self.curvature_rotation.to_vec()),
            ("transverse_shear", self.transverse_shear.to_vec()),
            (
                "tc",
                vec![self.tc[0][0], self.tc[1][0], self.tc[0][1], self.tc[1][1]],
            ),
            ("bzz", self.bzz.to_vec()),
            ("brz", vec![0.; 16]),
        ])
    }
}

impl Geometry {
    /// Construct geometry from four current global corner positions.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates, collapsed frames and nonpositive Jacobians.
    pub fn from_corners(corners: [Vector; 4]) -> Result<Self, String> {
        if corners.iter().flatten().any(|x| !x.is_finite()) {
            return Err("nonfinite QBAT corner".into());
        }
        let r = sub(add(corners[1], corners[2]), add(corners[0], corners[3]));
        let s = sub(add(corners[2], corners[3]), add(corners[0], corners[1]));
        let projected_area = norm(cross(r, s)) / 4.;
        if projected_area <= 1e-20 {
            return Err("collapsed QBAT element frame".into());
        }
        let frame = symmetric_frame(r, s);
        // Form differences before subtracting the in-plane centroid, as in the
        // reference geometry, to avoid cancellation under global translation.
        let relative = corners.map(|p| {
            let delta = sub(p, corners[0]);
            frame.map(|axis| dot(axis, delta))
        });
        let center = scale(relative.into_iter().fold([0.; 3], add), 0.25);
        let mut local = relative.map(|p| sub(p, center));
        let z = local[0][2];
        let x13 = 0.5 * (local[0][0] - local[2][0]);
        let x24 = 0.5 * (local[1][0] - local[3][0]);
        let y13 = 0.5 * (local[0][1] - local[2][1]);
        let y24 = 0.5 * (local[1][1] - local[3][1]);
        // The same scale-dependent flat/warped classification used for IDRIL=0.
        let flat = z * z < 1e-12 * (x13 * x13 + y13 * y13).max(x24 * x24 + y24 * y24);
        for (i, p) in local.iter_mut().enumerate() {
            p[2] = if flat {
                0.
            } else if i % 2 == 0 {
                z
            } else {
                -z
            };
        }
        let m13 = scale(add(local[0], local[2]), 0.5);
        let m23 = scale(add(local[1], local[2]), 0.5);
        let m34 = scale(add(local[2], local[3]), 0.5);
        let gamma1 = -m13[0] * y24 + m13[1] * x24;
        let gamma2 = m13[0] * y13 - m13[1] * x13;
        let mut geometry = Self {
            flat,
            area: projected_area,
            frame,
            local,
            jacobian: [0.; 4],
            nodal_frames: [[[0.; 3]; 3]; 4],
            gauss_frames: [[[0.; 3]; 3]; 4],
            inverse_jacobian: [[[0.; 3]; 2]; 4],
            normals: [[0.; 3]; 4],
            assumed_terms: [[0.; 4]; 4],
            hx: [0.; 4],
            hy: [0.; 4],
            diagonals: [x13, x24, y13, y24].map(|v| v / projected_area),
            packed: [0.; 12],
        };
        if flat {
            geometry.packed = [
                y24 / projected_area,
                -y13 / projected_area,
                -x24 / projected_area,
                x13 / projected_area,
                gamma1 / projected_area,
                gamma2 / projected_area,
                m23[0],
                m23[1],
                m34[0],
                m34[1],
                m13[0],
                m13[1],
            ];
            let j1 = (m23[0] * m13[1] - m13[0] * m23[1]) * GAUSS;
            let j2 = -(m13[0] * m34[1] - m34[0] * m13[1]) * GAUSS;
            let j0 = projected_area / 4.;
            geometry.jacobian =
                [j0 + j2 - j1, j0 + j2 + j1, j0 - j2 + j1, j0 - j2 - j1].map(f64::abs);
            let hx1 = (m23[1] - m34[1]) * GAUSS;
            let hx2 = -(m23[1] + m34[1]) * GAUSS;
            let hy1 = (m34[0] - m23[0]) * GAUSS;
            let hy2 = (m34[0] + m23[0]) * GAUSS;
            geometry.hx = std::array::from_fn(|i| [hx1, hx2, -hx1, -hx2][i] / geometry.jacobian[i]);
            geometry.hy = std::array::from_fn(|i| [hy1, hy2, -hy1, -hy2][i] / geometry.jacobian[i]);
        } else {
            geometry.packed = std::array::from_fn(|i| local[i / 3][i % 3]);
            for (i, [xi, eta]) in NATURAL.into_iter().enumerate() {
                let [g1, g2] = geometry.tangents(xi, eta);
                let normal = unit(cross(g1, g2));
                let tangent = unit(g1);
                geometry.nodal_frames[i] = [tangent, cross(normal, tangent), normal];
                let [g1, g2] = geometry.tangents(xi * GAUSS, eta * GAUSS);
                let jacobian = norm(cross(g1, g2));
                let frame = symmetric_frame(g1, g2);
                geometry.jacobian[i] = jacobian;
                geometry.gauss_frames[i] = frame;
                geometry.inverse_jacobian[i] = [
                    scale(cross(g2, frame[2]), 1. / jacobian),
                    scale(cross(frame[2], g1), 1. / jacobian),
                ];
            }
            for (side, (i, j)) in [(0, 1), (3, 2), (0, 3), (1, 2)].into_iter().enumerate() {
                geometry.normals[side] = unit(add(
                    geometry.nodal_frames[i][2],
                    geometry.nodal_frames[j][2],
                ));
                let tangent = scale(sub(local[j], local[i]), 0.5);
                for (end, node) in [i, j].into_iter().enumerate() {
                    geometry.assumed_terms[side][2 * end] =
                        -dot(tangent, geometry.nodal_frames[node][1]);
                    geometry.assumed_terms[side][2 * end + 1] =
                        dot(tangent, geometry.nodal_frames[node][0]);
                }
                if side < 2 {
                    // Edges along xi use the edge direction as nodal first axis.
                    let length = norm(tangent);
                    geometry.assumed_terms[side] = [0., length, 0., length];
                }
            }
            geometry.area = geometry.jacobian.iter().sum();
        }
        if geometry
            .jacobian
            .iter()
            .any(|j| !j.is_finite() || *j <= 1e-20)
        {
            return Err("nonpositive QBAT Jacobian".into());
        }
        Ok(geometry)
    }

    fn tangents(&self, xi: f64, eta: f64) -> [Vector; 2] {
        let mut result = [[0.; 3]; 2];
        for (corner, [sx, sy]) in self.local.into_iter().zip(NATURAL) {
            result[0] = add(result[0], scale(corner, 0.25 * sx * (1. + sy * eta)));
            result[1] = add(result[1], scale(corner, 0.25 * sy * (1. + sx * xi)));
        }
        result
    }

    /// Construct assumed strain operators at one of four Gauss points.
    ///
    /// Operators use the reference's packed flat/warped conventions. Warped
    /// rotations are resolved into each node's two tangent directions.
    ///
    /// # Errors
    /// Rejects a Gauss point index outside 0..4.
    pub fn operators(&self, gauss: usize) -> Result<Operators, String> {
        let natural = NATURAL.get(gauss).ok_or("invalid QBAT Gauss index")?;
        let [xi, eta] = natural.map(|v| v * GAUSS);
        let dxi = NATURAL.map(|[sx, sy]| 0.25 * sx * (1. + sy * eta));
        let deta = NATURAL.map(|[sx, sy]| 0.25 * sy * (1. + sx * xi));
        let mut bm = [0.; 36];
        let mut bmf = [0.; 36];
        let mut bf = [0.; 24];
        let mut bc = [0.; 40];
        let mut tc = [[0.; 2]; 2];
        let mut bzz = [0.; 8];
        if self.flat {
            let v = self.packed;
            let hx = self.hx[gauss];
            let hy = self.hy[gauss];
            let bx = [v[0] + hx * v[4], v[1] + hx * v[5]];
            let by = [v[2] + hy * v[4], v[3] + hy * v[5]];
            bm[..8].copy_from_slice(&[
                bx[0] + hx / 4.,
                bx[1] - hx / 4.,
                -bx[0] + hx / 4.,
                -bx[1] - hx / 4.,
                by[0] + hy / 4.,
                by[1] - hy / 4.,
                -by[0] + hy / 4.,
                -by[1] - hy / 4.,
            ]);
            let inverse = 1. / self.jacobian[gauss];
            let c11 = (v[9] + v[11] * xi) * inverse;
            let c12 = -(v[7] + v[11] * eta) * inverse;
            let c21 = -(v[8] + v[10] * xi) * inverse;
            let c22 = (v[6] + v[10] * eta) * inverse;
            for node in 0..4 {
                bzz[2 * node] = c11 * dxi[node] + c12 * deta[node];
                bzz[2 * node + 1] = c21 * dxi[node] + c22 * deta[node];
            }
            let [c11, c12, c21, c22] = [c11, c12, c21, c22].map(|c| c / 4.);
            let beta1 = v[7] + v[11] * eta;
            let ksi1 = v[9] + v[11] * xi;
            let beta2 = v[6] + v[10] * eta;
            let ksi2 = v[8] + v[10] * xi;
            let symmetric = [
                c11 * eta + c12 * xi,
                c21 * eta + c22 * xi,
                -beta1 * c11 - ksi1 * c12,
                -beta1 * c21 - ksi1 * c22,
                c11 * beta2 + c12 * ksi2,
                c21 * beta2 + c22 * ksi2,
            ];
            let beta1 = v[11] + v[7] * eta;
            let ksi1 = v[11] + v[9] * xi;
            let beta2 = v[10] + v[6] * eta;
            let ksi2 = v[10] + v[8] * xi;
            bc[..6].copy_from_slice(&[
                -c11 - c12 + symmetric[0],
                -c21 - c22 + symmetric[1],
                beta1 * c11 + ksi1 * c12 + symmetric[2],
                beta1 * c21 + ksi1 * c22 + symmetric[3],
                -beta2 * c11 - ksi2 * c12 + symmetric[4],
                -beta2 * c21 - ksi2 * c22 + symmetric[5],
            ]);
            bc[6..12].copy_from_slice(&[
                c11 - c12 - symmetric[0],
                c21 - c22 - symmetric[1],
                beta1 * c11 - ksi1 * c12 + symmetric[2],
                beta1 * c21 - ksi1 * c22 + symmetric[3],
                -beta2 * c11 + ksi2 * c12 + symmetric[4],
                -beta2 * c21 + ksi2 * c22 + symmetric[5],
            ]);
            for i in 0..6 {
                bc[12 + i] = -bc[i] + 2. * symmetric[i];
                bc[18 + i] = -bc[6 + i] + 2. * symmetric[i] * if i < 2 { -1. } else { 1. };
            }
        } else {
            let frame = self.gauss_frames[gauss];
            let inverse = self.inverse_jacobian[gauss];
            let mut fnatural = [[0.; 3]; 2];
            for node in 0..4 {
                fnatural[0] = add(fnatural[0], scale(self.nodal_frames[node][2], dxi[node]));
                fnatural[1] = add(fnatural[1], scale(self.nodal_frames[node][2], deta[node]));
            }
            let tbi = [
                [dot(inverse[1], fnatural[1]), -dot(inverse[0], fnatural[1])],
                [-dot(inverse[1], fnatural[0]), dot(inverse[0], fnatural[0])],
            ];
            let curvature = -(tbi[0][0] + tbi[1][1]);
            for i in 0..2 {
                for (j, axis) in frame.iter().take(2).enumerate() {
                    tc[i][j] = dot(inverse[i], *axis);
                }
            }
            let tbc: [[f64; 2]; 2] = std::array::from_fn(|i| {
                std::array::from_fn(|j| tbi[i][0] * tc[0][j] + tbi[i][1] * tc[1][j])
            });
            let [x13, x24, y13, y24] = self.diagonals;
            let constant_shear = [
                [-x24, y24, 0.],
                [x13, -y13, 0.],
                [x24, -y24, 0.],
                [-x13, y13, 0.],
            ];
            for node in 0..4 {
                let c1 = dxi[node] * tc[0][0] + deta[node] * tc[1][0];
                let c2 = dxi[node] * tc[0][1] + deta[node] * tc[1][1];
                let bc1 = dxi[node] * tbc[0][0] + deta[node] * tbc[1][0];
                let bc2 = dxi[node] * tbc[0][1] + deta[node] * tbc[1][1];
                bzz[2 * node] = c1;
                bzz[2 * node + 1] = c2;
                for axis in 0..3 {
                    let k = node * 9 + axis * 3;
                    bm[k] = frame[0][axis] * c1;
                    bm[k + 1] = frame[1][axis] * c2;
                    bm[k + 2] = constant_shear[node][axis];
                    bmf[k] = curvature * bm[k] + frame[0][axis] * bc1;
                    bmf[k + 1] = curvature * bm[k + 1] + frame[1][axis] * bc2;
                    bmf[k + 2] =
                        curvature * bm[k + 2] + frame[0][axis] * bc2 + frame[1][axis] * bc1;
                }
                for beta in 0..2 {
                    let axis = if beta == 0 {
                        scale(self.nodal_frames[node][1], -1.)
                    } else {
                        self.nodal_frames[node][0]
                    };
                    let v1 = dot(frame[0], axis);
                    let v2 = dot(frame[1], axis);
                    let k = node * 6 + beta * 3;
                    bf[k] = v1 * c1;
                    bf[k + 1] = v2 * c2;
                    bf[k + 2] = v1 * c2 + v2 * c1;
                }
            }
            let weights = [dxi[1], dxi[2], deta[3], deta[2]];
            for (side, (i, j)) in [(0, 1), (3, 2), (0, 3), (1, 2)].into_iter().enumerate() {
                let component = usize::from(side >= 2);
                for axis in 0..3 {
                    let value = weights[side] * self.normals[side][axis];
                    bc[i * 10 + axis * 2 + component] = -value;
                    bc[j * 10 + axis * 2 + component] = value;
                }
                for (end, node) in [i, j].into_iter().enumerate() {
                    for beta in 0..2 {
                        bc[node * 10 + (3 + beta) * 2 + component] =
                            weights[side] * self.assumed_terms[side][end * 2 + beta];
                    }
                }
            }
        }
        Ok(Operators {
            membrane: bm,
            curvature_translation: bmf,
            curvature_rotation: bf,
            transverse_shear: bc,
            tc,
            bzz,
        })
    }

    /// Evaluate generalized rates from global nodal velocities at zero timestep.
    ///
    /// The eight outputs are membrane xx/yy/xy, transverse xz/yz, then
    /// curvature xx/yy/xy. Warped elements remove their six rigid modes through
    /// the same least-squares translation/rotation projection as QBAT.
    ///
    /// # Errors
    /// Rejects nonfinite velocities or an invalid Gauss point index.
    pub fn strain_rates(
        &self,
        gauss: usize,
        velocities: [Vector; 4],
        angular_velocities: [Vector; 4],
    ) -> Result<[f64; 8], String> {
        if velocities
            .iter()
            .chain(&angular_velocities)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QBAT velocity".into());
        }
        let mut velocity = velocities.map(|v| self.frame.map(|axis| dot(axis, v)));
        let mut angular = angular_velocities.map(|v| self.frame.map(|axis| dot(axis, v)));
        if !self.flat {
            let center = scale(velocity.into_iter().fold([0.; 3], add), 0.25);
            let mut rhs = [0.; 3];
            for node in 0..4 {
                rhs = add(
                    rhs,
                    add(cross(self.local[node], velocity[node]), angular[node]),
                );
            }
            let spin = self.projection_spin(rhs);
            for node in 0..4 {
                velocity[node] = sub(sub(velocity[node], center), cross(spin, self.local[node]));
                angular[node] = sub(angular[node], spin);
            }
        }
        let fields = self.operators(gauss)?;
        let bm = &fields.membrane;
        let bmf = &fields.curvature_translation;
        let bf = &fields.curvature_rotation;
        let bc = &fields.transverse_shear;
        let mut rate = [0.; 8];
        if self.flat {
            let [x13, x24, y13, y24] = self.diagonals;
            let sx = [-x24, x13, x24, -x13];
            let sy = [y24, -y13, -y24, y13];
            for node in 0..4 {
                let [u, v, w] = velocity[node];
                let [rx, ry, _] = angular[node];
                let dx = bm[node];
                let dy = bm[node + 4];
                rate[0] += dx * u;
                rate[1] += dy * v;
                rate[2] += sx[node] * u + sy[node] * v;
                rate[3] += bc[node * 6] * w + bc[node * 6 + 2] * rx + bc[node * 6 + 4] * ry;
                rate[4] += bc[node * 6 + 1] * w + bc[node * 6 + 3] * rx + bc[node * 6 + 5] * ry;
                rate[5] += dx * ry;
                rate[6] -= dy * rx;
                rate[7] += -dx * rx + dy * ry;
            }
        } else {
            let mut shear = [0.; 2];
            for node in 0..4 {
                for axis in 0..3 {
                    for component in 0..3 {
                        rate[component] +=
                            bm[node * 9 + axis * 3 + component] * velocity[node][axis];
                        rate[component + 5] +=
                            bmf[node * 9 + axis * 3 + component] * velocity[node][axis];
                    }
                }
                let beta = [
                    dot(self.nodal_frames[node][0], angular[node]),
                    dot(self.nodal_frames[node][1], angular[node]),
                ];
                for (axis, &value) in beta.iter().enumerate() {
                    for component in 0..3 {
                        rate[component + 5] += bf[node * 6 + axis * 3 + component] * value;
                    }
                }
                for (component, value) in shear.iter_mut().enumerate() {
                    for axis in 0..3 {
                        *value += bc[node * 10 + axis * 2 + component] * velocity[node][axis];
                    }
                    for (axis, &value_beta) in beta.iter().enumerate() {
                        *value += bc[node * 10 + (axis + 3) * 2 + component] * value_beta;
                    }
                }
            }
            let tc = fields.tc;
            rate[3] = tc[0][0] * shear[0] + tc[1][0] * shear[1];
            rate[4] = tc[0][1] * shear[0] + tc[1][1] * shear[1];
        }
        Ok(rate)
    }

    /// Assemble current global internal forces from four generalized stress states.
    ///
    /// Stress order matches `strain_rates`: membrane xx/yy/xy, shear xz/yz,
    /// then the plane-stress modulus applied to curvature xx/yy/xy. The latter
    /// receives the physical thickness cubed over twelve bending weight.
    ///
    /// # Errors
    /// Rejects nonpositive thickness or nonfinite stress data.
    pub fn internal_force(
        &self,
        stress: [[f64; 8]; 4],
        thickness: f64,
    ) -> Result<[f64; 24], String> {
        if !thickness.is_finite()
            || thickness <= 0.
            || stress.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid QBAT stress or thickness".into());
        }
        let mut force = [[0.; 3]; 4];
        let mut moment = [[0.; 3]; 4];
        let mut beta_moment = [[0.; 2]; 4];
        for (gauss, sigma) in stress.iter().enumerate() {
            let op = self.operators(gauss)?;
            let volume = thickness * self.jacobian[gauss];
            let bending = thickness.powi(3) * self.jacobian[gauss] / 12.;
            if self.flat {
                for node in 0..4 {
                    let dx = op.membrane[node];
                    let dy = op.membrane[node + 4];
                    force[node][0] += volume * dx * sigma[0];
                    force[node][1] += volume * dy * sigma[1];
                    force[node][2] += volume
                        * (op.transverse_shear[node * 6] * sigma[3]
                            + op.transverse_shear[node * 6 + 1] * sigma[4]);
                    moment[node][0] += volume
                        * (op.transverse_shear[node * 6 + 2] * sigma[3]
                            + op.transverse_shear[node * 6 + 3] * sigma[4])
                        - bending * (dy * sigma[6] + dx * sigma[7]);
                    moment[node][1] += volume
                        * (op.transverse_shear[node * 6 + 4] * sigma[3]
                            + op.transverse_shear[node * 6 + 5] * sigma[4])
                        + bending * (dx * sigma[5] + dy * sigma[7]);
                }
            } else {
                let shear = [
                    op.tc[0][0] * sigma[3] + op.tc[0][1] * sigma[4],
                    op.tc[1][0] * sigma[3] + op.tc[1][1] * sigma[4],
                ];
                for node in 0..4 {
                    for axis in 0..3 {
                        let k = node * 9 + axis * 3;
                        force[node][axis] += volume
                            * (op.membrane[k] * sigma[0]
                                + op.membrane[k + 1] * sigma[1]
                                + op.transverse_shear[node * 10 + axis * 2] * shear[0]
                                + op.transverse_shear[node * 10 + axis * 2 + 1] * shear[1])
                            + bending
                                * (op.curvature_translation[k] * sigma[5]
                                    + op.curvature_translation[k + 1] * sigma[6]
                                    + op.curvature_translation[k + 2] * sigma[7]);
                    }
                    for beta in 0..2 {
                        let k = node * 6 + beta * 3;
                        beta_moment[node][beta] += volume
                            * (op.transverse_shear[node * 10 + (3 + beta) * 2] * shear[0]
                                + op.transverse_shear[node * 10 + (3 + beta) * 2 + 1] * shear[1])
                            + bending
                                * (op.curvature_rotation[k] * sigma[5]
                                    + op.curvature_rotation[k + 1] * sigma[6]
                                    + op.curvature_rotation[k + 2] * sigma[7]);
                    }
                }
            }
        }
        // QBAT's constant membrane shear uses the unweighted Gauss stress
        // average and the whole element volume, independently of other terms.
        let shear = thickness * self.area * stress.iter().map(|s| s[2]).sum::<f64>() / 4.;
        let [x13, x24, y13, y24] = self.diagonals;
        let sx = [-x24, x13, x24, -x13];
        let sy = [y24, -y13, -y24, y13];
        for node in 0..4 {
            force[node][0] += shear * sx[node];
            force[node][1] += shear * sy[node];
            if !self.flat {
                moment[node] = add(
                    scale(self.nodal_frames[node][0], beta_moment[node][0]),
                    scale(self.nodal_frames[node][1], beta_moment[node][1]),
                );
            }
        }
        if !self.flat {
            let mut torque = [0.; 3];
            for node in 0..4 {
                torque = add(
                    torque,
                    add(cross(self.local[node], force[node]), moment[node]),
                );
            }
            let spin = self.projection_spin(torque);
            for node in 0..4 {
                force[node] = sub(force[node], cross(spin, self.local[node]));
                moment[node] = sub(moment[node], spin);
            }
        }
        Ok(std::array::from_fn(|i| {
            let local = if i % 6 < 3 {
                force[i / 6]
            } else {
                moment[i / 6]
            };
            (0..3)
                .map(|axis| self.frame[axis][i % 3] * local[axis])
                .sum()
        }))
    }

    fn projection_spin(&self, rhs: Vector) -> Vector {
        let mut d = [[0.; 3]; 3];
        for r in self.local {
            for (i, row) in d.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    // Unit weights on all four independent nodal rotations
                    // supply the same +4 diagonal term as the reference.
                    *value += if i == j { dot(r, r) + 1. } else { 0. } - r[i] * r[j];
                }
            }
        }
        let determinant = dot(d[0], cross(d[1], d[2]));
        [
            dot(cross(d[1], d[2]), rhs) / determinant,
            dot(cross(d[2], d[0]), rhs) / determinant,
            dot(cross(d[0], d[1]), rhs) / determinant,
        ]
    }

    /// Evaluate instantaneous QBAT numerical stress without changing material memory.
    ///
    /// The damping coefficient is the effective DN after starter defaults.
    /// Normalized bending stresses use the same convention as `internal_force`.
    ///
    /// # Errors
    /// Rejects an invalid point, material parameters, coefficient or nonfinite rates.
    pub fn numerical_stress(
        &self,
        gauss: usize,
        rate: [f64; 8],
        density: f64,
        sound_speed: f64,
        poisson: f64,
        damping: f64,
    ) -> Result<[f64; 8], String> {
        let jacobian = *self.jacobian.get(gauss).ok_or("invalid QBAT Gauss index")?;
        if !density.is_finite()
            || density <= 0.
            || !sound_speed.is_finite()
            || sound_speed <= 0.
            || !poisson.is_finite()
            || poisson <= -1.
            || poisson >= 0.5
            || !damping.is_finite()
            || damping < 0.
            || rate.iter().any(|r| !r.is_finite())
        {
            return Err("invalid QBAT numerical viscosity parameters".into());
        }
        // CBAVISC uses the literal 1.414 and a 0.3*t bending factor.
        // Dividing its moment by t/12 gives the normalized factor 3.6.
        let visc = 1.414 * damping * density * sound_speed * jacobian.sqrt();
        let shear = 0.5 / (1. + poisson);
        Ok([
            visc * (rate[0] + poisson * rate[1]),
            visc * (rate[1] + poisson * rate[0]),
            visc * shear * rate[2],
            0.,
            0.,
            3.6 * visc * (rate[5] + poisson * rate[6]),
            3.6 * visc * (rate[6] + poisson * rate[5]),
            3.6 * visc * shear * rate[7],
        ])
    }

    /// Return material work quadrature weights for a Gauss point.
    ///
    /// # Errors
    /// Rejects invalid thickness or a Gauss index outside 0..4.
    pub fn work_weights(&self, gauss: usize, thickness: f64) -> Result<[f64; 8], String> {
        let jacobian = *self.jacobian.get(gauss).ok_or("invalid QBAT Gauss index")?;
        if !thickness.is_finite() || thickness <= 0. {
            return Err("invalid QBAT thickness".into());
        }
        let volume = thickness * jacobian;
        let bending = thickness.powi(3) * jacobian / 12.;
        Ok([
            volume,
            volume,
            thickness * self.area / 4.,
            volume,
            volume,
            bending,
            bending,
            bending,
        ])
    }

    /// Return whether the undrilled flat branch applies.
    pub fn is_flat(&self) -> bool {
        self.flat
    }

    /// Export packed operator fields for independent element-level comparison.
    pub fn reference_fields(&self) -> BTreeMap<&'static str, Vec<f64>> {
        BTreeMap::from([
            ("area", vec![self.area]),
            ("jacobian", self.jacobian.to_vec()),
            ("vcore", self.packed.to_vec()),
            (
                "nodal_frames",
                self.nodal_frames
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect(),
            ),
            (
                "gauss_frames",
                self.gauss_frames
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect(),
            ),
            (
                "element_frame",
                self.frame.iter().flatten().copied().collect(),
            ),
            (
                "inverse_jacobian",
                self.inverse_jacobian
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect(),
            ),
            ("normals", self.normals.iter().flatten().copied().collect()),
            (
                "assumed_terms",
                self.assumed_terms.iter().flatten().copied().collect(),
            ),
            ("hx", self.hx.to_vec()),
            ("hy", self.hy.to_vec()),
            ("diagonals", self.diagonals.to_vec()),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapsed_and_nonfinite_geometry_are_rejected() {
        assert!(Geometry::from_corners([[0.; 3]; 4]).is_err());
        assert!(Geometry::from_corners([[f64::NAN; 3]; 4]).is_err());
    }

    #[test]
    fn planar_rectangle_has_exact_projected_area() {
        let geometry =
            Geometry::from_corners([[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.]])
                .unwrap();
        assert!(geometry.is_flat());
        assert_eq!(geometry.area, 2.);
        assert_eq!(geometry.jacobian, [0.5; 4]);
    }
}
