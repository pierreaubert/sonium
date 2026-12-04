//! Explicit QEPH rigid-rotation and drilling projection from CZCORP5.
//!
//! This stage consumes centered local coordinates and local nodal velocities.
//! Finite-step velocity correction and drilling strain operators are separate.

// Rust guideline compliant 2026-10-09
use super::{cross, dot};

#[derive(Debug)]
pub struct Projection {
    pub warped: bool,
    pub normal: [[f64; 3]; 4],
    pub velocity: [f64; 24],
    /// Local drilling rates divided by current area, as consumed by CZDEFRZ.
    pub drilling: [f64; 4],
}

#[derive(Debug)]
struct System {
    cofactor: [[f64; 3]; 3],
    determinant: f64,
}
impl System {
    fn new(a: [[f64; 3]; 3]) -> Result<Self, String> {
        let cofactor = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
        let determinant = dot(a[0], cofactor[0]);
        if !determinant.is_finite() || determinant <= 1e-20 {
            return Err("singular QEPH rotation projection".into());
        }
        Ok(Self {
            cofactor,
            determinant,
        })
    }
    fn solve(&self, b: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| {
            (0..3).map(|j| self.cofactor[j][i] * b[j]).sum::<f64>() / self.determinant
        })
    }
}

/// Caches current geometry for repeated projections on one physical element.
#[derive(Debug)]
pub struct Projector {
    area: f64,
    position: [[f64; 3]; 4],
    normal: [[f64; 3]; 4],
    systems: Option<[System; 2]>,
}
impl Projector {
    /// Prepares the original explicit, five-point CZCORP5 projection geometry.
    ///
    /// # Errors
    /// Rejects invalid geometry, normals, or singular projection systems.
    pub fn new(local: [[f64; 3]; 4]) -> Result<Self, String> {
        let area = super::qeph::Operators::area(local)?;
        let center: [f64; 3] =
            std::array::from_fn(|d| local.iter().map(|p| p[d]).sum::<f64>() / 4.);
        let p = local.map(|p| std::array::from_fn::<_, 3, _>(|d| p[d] - center[d]));
        let x13 = (p[0][0] - p[2][0]) * 0.5;
        let x24 = (p[1][0] - p[3][0]) * 0.5;
        let y13 = (p[0][1] - p[2][1]) * 0.5;
        let y24 = (p[1][1] - p[3][1]) * 0.5;
        let mx = (p[0][0] + p[2][0]) * 0.5;
        let my = (p[0][1] + p[2][1]) * 0.5;
        let z = p[0][2];
        // Preserve the pinned double-precision warp threshold.
        let warped = z * z >= (x13 * x13 + y13 * y13).max(x24 * x24 + y24 * y24) * 1e-8;
        let mut out = Self {
            area,
            position: p,
            normal: [[0., 0., 1.]; 4],
            systems: None,
        };
        if !warped {
            return Ok(out);
        }
        for (i, (x, y, s)) in [
            (x24, y24, 1.),
            (x13, y13, 1.),
            (x24, y24, -1.),
            (x13, y13, -1.),
        ]
        .into_iter()
        .enumerate()
        {
            let n = [-s * z * y, s * z * x, area * 0.25 + s * (mx * y - my * x)];
            let norm = dot(n, n).sqrt();
            if !norm.is_finite() || norm <= 0. {
                return Err("invalid QEPH nodal normal".into());
            }
            out.normal[i] = n.map(|v| v / norm);
        }
        // Geometry-only sums keep their original operation order. The same
        // two systems serve all24 velocity basis vectors on this element.
        let mut d = [[0.; 3]; 3];
        let mut unprojected_d = [[0.; 3]; 3];
        for (i, p) in p.iter().enumerate() {
            let n = out.normal[i];
            for j in 0..3 {
                for k in 0..3 {
                    let a = if j == k { dot(*p, *p) + 1. } else { 0. } - p[j] * p[k];
                    unprojected_d[j][k] += a;
                    d[j][k] += a - n[j] * n[k];
                }
            }
        }
        out.systems = Some([System::new(d)?, System::new(unprojected_d)?]);
        Ok(out)
    }
    /// Projects velocities using the retained current-element geometry.
    ///
    /// # Errors
    /// Rejects nonfinite velocity input.
    pub fn apply(&self, velocity: [f64; 24]) -> Result<Projection, String> {
        if velocity.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH projection velocity".into());
        }
        let mut out = Projection {
            warped: self.systems.is_some(),
            normal: self.normal,
            velocity,
            drilling: std::array::from_fn(|i| velocity[6 * i + 5] / self.area),
        };
        let Some(systems) = &self.systems else {
            return Ok(out);
        };
        let mut rhs = [0.; 3];
        let mut unprojected_rhs = [0.; 3];
        for i in 0..4 {
            let v = std::array::from_fn(|j| velocity[6 * i + j]);
            let r = std::array::from_fn(|j| velocity[6 * i + 3 + j]);
            let n = self.normal[i];
            let angular = cross(self.position[i], v);
            for j in 0..3 {
                unprojected_rhs[j] += angular[j] + r[j];
                rhs[j] += angular[j] + r[j] - n[j] * dot(n, r);
            }
        }
        let omega = systems[0].solve(rhs);
        let drilling_omega = systems[1].solve(unprojected_rhs)[2];
        for i in 0..4 {
            let rotation_velocity = cross(omega, self.position[i]);
            let r: [f64; 3] = std::array::from_fn(|j| velocity[6 * i + 3 + j] - omega[j]);
            let drilling = dot(out.normal[i], r);
            for j in 0..3 {
                out.velocity[6 * i + j] -= rotation_velocity[j];
                out.velocity[6 * i + 3 + j] = r[j] - out.normal[i][j] * drilling;
            }
            out.drilling[i] -= drilling_omega / self.area;
        }
        Ok(out)
    }
}

/// Projects warped-shell velocities onto the deformational tangent space.
///
/// The returned translational mean is preserved; only rigid rotation and nodal
/// drilling are removed. Flat elements retain their original velocities.
///
/// # Errors
/// Rejects invalid geometry, nonfinite velocity, and singular projection systems.
pub fn project(local: [[f64; 3]; 4], velocity: [f64; 24]) -> Result<Projection, String> {
    Projector::new(local)?.apply(velocity)
}

#[cfg(test)]
mod tests {
    use super::*;
    const WARPED: [[f64; 3]; 4] = [
        [-2., -1., 0.3],
        [2.4, -1.2, -0.3],
        [1.9, 1.3, 0.3],
        [-2.3, 0.9, -0.3],
    ];
    #[test]
    fn matches_original_fortran_projection() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_projection_reference.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let local: [[f64; 3]; 4] = serde_json::from_value(case["local"].clone()).unwrap();
            let velocity: [f64; 24] = serde_json::from_value(case["velocity"].clone()).unwrap();
            let result = project(local, velocity).unwrap();
            for (name, actual) in [
                (
                    "v13",
                    (0..3)
                        .map(|d| result.velocity[d] - result.velocity[12 + d])
                        .collect::<Vec<_>>(),
                ),
                (
                    "v24",
                    (0..3)
                        .map(|d| result.velocity[6 + d] - result.velocity[18 + d])
                        .collect(),
                ),
                (
                    "vhi",
                    (0..3)
                        .map(|d| {
                            result.velocity[d] - result.velocity[6 + d] + result.velocity[12 + d]
                                - result.velocity[18 + d]
                        })
                        .collect(),
                ),
                (
                    "tangent_rotation",
                    (0..4)
                        .flat_map(|i| [result.velocity[6 * i + 3], result.velocity[6 * i + 4]])
                        .collect(),
                ),
                ("drilling", result.drilling.to_vec()),
            ] {
                let expected: Vec<f64> = serde_json::from_value(case[name].clone()).unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 1e-12 * b.abs().max(1.),
                        "{name}: {a} != {b}"
                    );
                }
            }
        }
    }
    #[test]
    fn all_rigid_rotations_are_removed() {
        for axis in 0..3 {
            let omega = std::array::from_fn(|j| f64::from(j == axis));
            let mut v = [0.; 24];
            for i in 0..4 {
                v[6 * i..6 * i + 3].copy_from_slice(&cross(omega, WARPED[i]));
                v[6 * i + 3..6 * i + 6].copy_from_slice(&omega);
            }
            let result = project(WARPED, v).unwrap();
            assert!(result.warped);
            assert!(result.velocity.iter().all(|v| v.abs() < 1e-13));
            assert!(result.drilling.iter().all(|v| v.abs() < 1e-13));
        }
    }
    #[test]
    fn independent_nodal_drilling_has_no_deformational_velocity() {
        let geometry = project(WARPED, [0.; 24]).unwrap();
        for node in 0..4 {
            let mut v = [0.; 24];
            v[node * 6 + 3..node * 6 + 6].copy_from_slice(&geometry.normal[node]);
            let result = project(WARPED, v).unwrap();
            assert!(result.velocity.iter().all(|v| v.abs() < 1e-13));
        }
    }
    #[test]
    fn projection_is_idempotent_and_keeps_translation() {
        let v = std::array::from_fn(|i| (i as f64 * 0.7).sin());
        let a = project(WARPED, v).unwrap();
        let b = project(WARPED, a.velocity).unwrap();
        for j in 0..24 {
            assert!((a.velocity[j] - b.velocity[j]).abs() < 1e-13);
        }
        for j in 0..3 {
            let change: f64 = (0..4).map(|i| a.velocity[6 * i + j] - v[6 * i + j]).sum();
            assert!(change.abs() < 1e-13);
        }
    }
    #[test]
    fn flat_path_preserves_original_inputs_and_invalid_input_is_rejected() {
        let flat = WARPED.map(|p| [p[0], p[1], 0.]);
        let v = std::array::from_fn(|i| i as f64);
        let result = project(flat, v).unwrap();
        assert!(!result.warped);
        assert_eq!(result.velocity, v);
        assert!(project(flat, [f64::NAN; 24]).is_err());
        assert!(project([[0.; 3]; 4], v).is_err());
    }
}
