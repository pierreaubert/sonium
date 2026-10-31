//! Explicit large-strain tetrahedral kinematics matching S4DEFO3's ISMSTR=2 branch.

// Rust guideline compliant 2026-02-21
use super::Tet4Geom;

/// Large-strain rate and rotation terms before volumetric smoothing.
#[derive(Debug, Clone, Copy)]
pub struct TetExplicitKinematics {
    /// Corrected strain rate in xx, yy, zz, xy, yz, zx engineering order.
    pub strain_rate: [f64; 6],
    /// Source WXX, WYY, WZZ increments consumed by the explicit stress rotation.
    ///
    /// These retain S4DEFO3's component-specific second-order corrections;
    /// they are not a generic axis-angle rotation vector.
    pub rotation_increment: [f64; 3],
}

impl TetExplicitKinematics {
    /// Rotates old Cauchy stress with the explicit SROTA3 solid update.
    ///
    /// Uses first-order stress transport, not an exact finite rotation. Stress
    /// order is xx, yy, zz, xy, yz, zx. Retain the unrotated old stress for the
    /// separate trapezoidal internal-work update, as the source does.
    ///
    /// # Errors
    /// Rejects nonfinite stress, rotation terms or rotated outputs.
    pub fn rotate_stress(&self, old: [f64; 6]) -> Result<[f64; 6], &'static str> {
        if !old
            .iter()
            .chain(&self.rotation_increment)
            .all(|v| v.is_finite())
        {
            return Err("invalid explicit stress rotation input");
        }
        let [x, y, z] = self.rotation_increment;
        let q1 = 2. * old[3] * z;
        let q2 = 2. * old[5] * y;
        let q3 = 2. * old[4] * x;
        let rotated = [
            old[0] - q1 + q2,
            old[1] + q1 - q3,
            old[2] - q2 + q3,
            old[3] + z * (old[0] - old[1]) + y * old[4] - x * old[5],
            old[4] + x * (old[1] - old[2]) + z * old[5] - y * old[3],
            old[5] + y * (old[2] - old[0]) + x * old[3] - z * old[4],
        ];
        if !rotated.iter().all(|v| v.is_finite()) {
            return Err("overflow in explicit stress rotation");
        }
        Ok(rotated)
    }
}

/// Evaluates the original explicit tetrahedral large-strain kinematics.
///
/// Uses current-configuration gradients and nodal velocities. The Euler-Almansi
/// rate correction is `sym(L) - dt L^T L / 2`. Volumetric smoothing can replace
/// its trace afterward; objective stress rotation remains the caller's task.
///
/// # Errors
/// Rejects nonfinite geometry/velocities, nonpositive timestep, and nonfinite
/// intermediate or output values. Geometry must describe a valid tetrahedron.
pub fn tet4_large_strain_kinematics(
    geom: &Tet4Geom,
    velocities: &[[f64; 3]; 4],
    dt: f64,
) -> Result<TetExplicitKinematics, &'static str> {
    if !dt.is_finite()
        || dt <= 0.
        || !geom.volume.is_finite()
        || geom.volume <= 0.
        || !geom.b_matrix.iter().all(|v| v.is_finite())
        || !velocities.iter().flatten().all(|v| v.is_finite())
    {
        return Err("invalid explicit tetrahedral kinematics input");
    }
    let mut gradient = [[0.; 3]; 3];
    for (n, velocity) in velocities.iter().enumerate() {
        let grad = [
            geom.b_matrix[3 * n],
            geom.b_matrix[12 + 3 * n + 1],
            geom.b_matrix[24 + 3 * n + 2],
        ];
        for (row, &v) in gradient.iter_mut().zip(velocity) {
            for (entry, &g) in row.iter_mut().zip(&grad) {
                *entry += v * g;
            }
        }
    }
    let product = |i: usize, j: usize| -> f64 { gradient.iter().map(|r| r[i] * r[j]).sum() };
    let mut strain_rate = [0.; 6];
    for i in 0..3 {
        strain_rate[i] = gradient[i][i] - 0.5 * dt * product(i, i);
    }
    for (slot, (i, j)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
        strain_rate[3 + slot] = gradient[i][j] + gradient[j][i] - dt * product(i, j);
    }
    // Preserve S4DEFO3's WXX/WYY/WZZ association with CCC/BBB/AAA.
    let rotation_increment = [
        dt * (0.5 * (gradient[2][1] - gradient[1][2]) - 0.5 * dt * product(2, 0)),
        dt * (0.5 * (gradient[0][2] - gradient[2][0]) - 0.5 * dt * product(1, 2)),
        dt * (0.5 * (gradient[1][0] - gradient[0][1]) - 0.5 * dt * product(0, 1)),
    ];
    if !gradient
        .iter()
        .flatten()
        .chain(strain_rate.iter())
        .chain(rotation_increment.iter())
        .all(|v| v.is_finite())
    {
        return Err("overflow in explicit tetrahedral kinematics");
    }
    Ok(TetExplicitKinematics {
        strain_rate,
        rotation_increment,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_is_quiet_and_affine_extension_has_almansi_correction() {
        let coords = [[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [0., 0., 4.]];
        let geom = Tet4Geom::new(coords).unwrap();
        let translation = tet4_large_strain_kinematics(&geom, &[[2., -3., 4.]; 4], 0.01).unwrap();
        assert_eq!(translation.strain_rate, [0.; 6]);
        assert_eq!(translation.rotation_increment, [0.; 3]);
        let velocities = coords.map(|p| [2. * p[0], -p[1], 3. * p[2]]);
        let out = tet4_large_strain_kinematics(&geom, &velocities, 0.01).unwrap();
        assert_eq!(out.strain_rate, [1.98, -1.005, 2.955, 0., 0., 0.]);
        assert_eq!(out.rotation_increment, [0.; 3]);
        assert!(tet4_large_strain_kinematics(&geom, &velocities, f64::INFINITY).is_err());
    }
}
