//! HA8 element frame from the current centroid covariant directions.
//!
//! SREPISO3 orders the input directions eta, zeta, xi. SORTHO3 applies three
//! symmetric cross-product iterations and a final orthogonalization; SRCOOR3
//! then permutes its outputs to the HA8 xi, eta, zeta frame.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::nonlinear_solid::{hex_jacobian, hex_shape_derivatives};

/// Orthonormal element axes expressed in global coordinates.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub axes: [[f64; 3]; 3],
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalized(v: [f64; 3]) -> Result<[f64; 3], &'static str> {
    let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() || length <= 0. {
        return Err("degenerate HA8 frame direction");
    }
    Ok(v.map(|x| x / length))
}

impl Frame {
    /// Constructs the original HA8 convected frame.
    ///
    /// # Errors
    /// Rejects nonfinite, inverted, or degenerate centroid geometry.
    pub fn new(coordinates: &[[f64; 3]; 8]) -> Result<Self, &'static str> {
        if coordinates.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 frame coordinates");
        }
        let (jacobian, det, _) = hex_jacobian(coordinates, &hex_shape_derivatives(&[0.; 3]));
        if !det.is_finite() || det <= 0. {
            return Err("nonpositive HA8 frame Jacobian");
        }
        let direction = |j: usize| [jacobian[j], jacobian[3 + j], jacobian[6 + j]];
        let mut u = normalized(direction(1))?;
        let mut v = normalized(direction(2))?;
        let mut w = normalized(direction(0))?;
        // Source SORTHO3 fixes NITER=3; this is not a convergence tolerance.
        for _ in 0..3 {
            let next_u = cross(v, w);
            let next_v = cross(w, u);
            let next_w = cross(u, v);
            let a = normalized(std::array::from_fn(|i| next_u[i] + u[i]))?;
            let b = normalized(std::array::from_fn(|i| next_v[i] + v[i]))?;
            let c = normalized(std::array::from_fn(|i| next_w[i] + w[i]))?;
            (u, v, w) = (a, b, c);
        }
        w = normalized(cross(u, v))?;
        v = cross(w, u);
        Ok(Self { axes: [w, u, v] })
    }

    /// Projects a global vector into element-local coordinates.
    pub fn local(&self, global: [f64; 3]) -> [f64; 3] {
        self.axes
            .map(|axis| axis.iter().zip(global).map(|(a, b)| a * b).sum())
    }

    /// Projects a local vector into global coordinates.
    pub fn global(&self, local: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| self.axes[j][i] * local[j]).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::nonlinear_solid::HEX_NODES;

    #[test]
    fn frames_match_compiled_pinned_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_frame_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 123);
        for record in records {
            let coordinates: [[f64; 3]; 8] =
                serde_json::from_value(record["coordinates"].clone()).unwrap();
            let expected: [[f64; 3]; 3] = serde_json::from_value(record["axes"].clone()).unwrap();
            let frame = Frame::new(&coordinates).unwrap();
            for (actual, expected) in frame.axes.iter().flatten().zip(expected.iter().flatten()) {
                assert!((actual - expected).abs() < 1e-14, "{}", record["case"]);
            }
        }
    }

    #[test]
    fn source_axis_order_is_preserved() {
        let frame = Frame::new(&HEX_NODES).unwrap();
        assert_eq!(frame.axes, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    }

    #[test]
    fn skew_frame_is_orthonormal_and_rotation_covariant() {
        let x = HEX_NODES.map(|[r, s, t]| [2. * r + 0.3 * s, 3. * s - 0.4 * t, 4. * t + 0.2 * r]);
        let (s, c) = 0.7_f64.sin_cos();
        let rotate = |[x, y, z]: [f64; 3]| [c * x - s * y, s * x + c * y, z];
        let frame = Frame::new(&x).unwrap();
        let rotated = Frame::new(&x.map(|x| rotate(x).map(|v| v + 17.))).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = frame.axes[i]
                    .iter()
                    .zip(frame.axes[j])
                    .map(|(a, b)| a * b)
                    .sum();
                assert!((dot - f64::from(i == j)).abs() < 1e-14);
                assert!((rotated.axes[i][j] - rotate(frame.axes[i])[j]).abs() < 1e-14);
            }
        }
        let original = [0.7, -0.3, 1.2];
        let restored = frame.global(frame.local(original));
        assert!(
            original
                .iter()
                .zip(restored)
                .all(|(a, b)| (a - b).abs() < 1e-14)
        );
    }

    #[test]
    fn bad_frames_fail_closed() {
        assert!(Frame::new(&[[0.; 3]; 8]).is_err());
        assert!(Frame::new(&HEX_NODES.map(|[r, s, t]| [-r, s, t])).is_err());
        assert!(Frame::new(&[[f64::NAN; 3]; 8]).is_err());
    }
}
