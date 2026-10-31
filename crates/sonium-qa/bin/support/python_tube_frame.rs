//! Original CLSKEW3 QEPH frame (IREP=0) and work-conjugate coordinate maps.

// Rust guideline compliant 2026-02-21
use super::{cross, dot};
#[derive(Debug, Clone)]
pub struct Frame {
    pub center: [f64; 3],
    /// Local X, Y, Z axes expressed in global coordinates.
    pub axes: [[f64; 3]; 3],
    pub local: [[f64; 3]; 4],
    pub area: f64,
}
impl Frame {
    /// Constructs the original QEPH bisector frame from current corners.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed, or invalid shell geometry.
    pub fn new(corners: [[f64; 3]; 4]) -> Result<Self, String> {
        if corners.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite tube frame corners".into());
        }
        let center = std::array::from_fn(|d| corners.iter().map(|p| p[d]).sum::<f64>() * 0.25);
        let r =
            std::array::from_fn(|d| corners[1][d] + corners[2][d] - corners[0][d] - corners[3][d]);
        let s =
            std::array::from_fn(|d| corners[2][d] + corners[3][d] - corners[0][d] - corners[1][d]);
        let normal = cross(r, s);
        let det = dot(normal, normal).sqrt();
        if !det.is_finite() || det < 1e-20 {
            return Err("collapsed tube frame".into());
        }
        let z = normal.map(|v| v / det);
        let ratio = (dot(s, s) / dot(r, r).max(1e-20)).sqrt();
        let sz = cross(s, z);
        let x: [f64; 3] = std::array::from_fn(|d| r[d] * ratio + sz[d]);
        let length = dot(x, x).sqrt();
        if !length.is_finite() || length < 1e-20 {
            return Err("invalid tube frame axis".into());
        }
        let x = x.map(|v| v / length);
        let y = cross(z, x);
        let axes = [x, y, z];
        let local = corners.map(|p| {
            let offset = std::array::from_fn(|d| p[d] - center[d]);
            axes.map(|e| dot(e, offset))
        });
        super::qeph::Operators::area(local)?;
        Ok(Self {
            center,
            axes,
            local,
            area: det * 0.25,
        })
    }
    pub fn local_vector(&self, v: [f64; 3]) -> [f64; 3] {
        self.axes.map(|axis| dot(axis, v))
    }
    pub fn global_vector(&self, v: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|d| (0..3).map(|i| self.axes[i][d] * v[i]).sum())
    }
    /// Maps nodal translations and angular velocities into the local frame.
    pub fn local_dofs(&self, v: [f64; 24]) -> [f64; 24] {
        let mut result = [0.; 24];
        for i in 0..8 {
            let transformed = self.local_vector(std::array::from_fn(|d| v[3 * i + d]));
            result[3 * i..3 * i + 3].copy_from_slice(&transformed);
        }
        result
    }
    /// Maps local nodal forces and moments into global coordinates.
    pub fn global_dofs(&self, v: [f64; 24]) -> [f64; 24] {
        let mut result = [0.; 24];
        for i in 0..8 {
            let transformed = self.global_vector(std::array::from_fn(|d| v[3 * i + d]));
            result[3 * i..3 * i + 3].copy_from_slice(&transformed);
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const LOCAL: [[f64; 3]; 4] = [
        [-2., -1., 0.3],
        [2.4, -1.2, -0.3],
        [1.9, 1.3, 0.3],
        [-2.3, 0.9, -0.3],
    ];
    #[test]
    fn frame_is_orthonormal_and_preserves_nodal_work() {
        let f = Frame::new(LOCAL).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((dot(f.axes[i], f.axes[j]) - f64::from(i == j)).abs() < 1e-14);
            }
        }
        let v = std::array::from_fn(|i| (i as f64 * 0.3).sin());
        let force = std::array::from_fn(|i| (i as f64 * 0.7).cos());
        let local = f.local_dofs(v);
        let global = f.global_dofs(force);
        let a: f64 = local.iter().zip(force).map(|(v, f)| v * f).sum();
        let b: f64 = v.iter().zip(global).map(|(v, f)| v * f).sum();
        assert!((a - b).abs() < 1e-13);
        for (a, b) in f.global_dofs(local).into_iter().zip(v) {
            assert!((a - b).abs() < 1e-14);
        }
    }
    #[test]
    fn rigid_transform_preserves_local_geometry() {
        let rotation = |p: [f64; 3]| [p[2], p[0], p[1]];
        let f = Frame::new(LOCAL).unwrap();
        let g = Frame::new(LOCAL.map(|p| {
            let p = rotation(p);
            [p[0] + 10., p[1] - 20., p[2] + 30.]
        }))
        .unwrap();
        for (a, b) in f.local.iter().flatten().zip(g.local.iter().flatten()) {
            assert!((a - b).abs() < 1e-13);
        }
        assert!((f.area - g.area).abs() < 1e-13);
        assert!(Frame::new([[0.; 3]; 4]).is_err());
    }
    #[test]
    fn every_original_shell_has_valid_qeph_frame() {
        let model = super::super::Model::original().unwrap();
        let mut area = 0.;
        for nodes in model.shells.values() {
            let f = Frame::new(nodes.map(|n| model.nodes[&n])).unwrap();
            area += f.area;
            for p in f.local {
                assert!(p[2].abs() < 1e-12);
            }
            assert!(f.center.iter().all(|v| v.is_finite()));
        }
        assert!((area * 3. * 7.8e-9 - model.total_mass).abs() < 1e-16);
    }
}
