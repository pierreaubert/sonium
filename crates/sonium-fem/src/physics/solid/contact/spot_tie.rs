//! Four-node spot connections with work-conjugate force and velocity transfer.
//!
//! The secondary translation and rotation follow a least-squares rigid motion
//! of the master node translations. Master director rotations are not involved.
//! Geometry is instantaneous: rebuild after the master nodes move. The mass
//! transfer implements the four-node TYPE2 Spotflag=1 lumping convention and
//! reports its added mass explicitly.

// Rust guideline compliant 2026-02-21

/// Instantaneous rigid-motion interpolation for a four-node spot connection.
#[derive(Clone, Copy, Debug)]
pub struct QuadSpotTie {
    arms: [[f64; 3]; 4],
    offset: [f64; 3],
    inverse: [[f64; 3]; 3],
}

/// Mass transferred from one secondary node to its four masters.
#[derive(Clone, Copy, Debug)]
pub struct SpotMassTransfer {
    /// Translational mass added to each master node.
    pub per_master: f64,
    /// Total transferred mass minus the original secondary mass.
    pub added_mass: f64,
}

impl QuadSpotTie {
    /// Build the connection from current master and secondary coordinates.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates and rank-deficient master configurations.
    pub fn new(master: [[f64; 3]; 4], secondary: [f64; 3]) -> Result<Self, String> {
        if !master
            .iter()
            .flatten()
            .chain(secondary.iter())
            .all(|x| x.is_finite())
        {
            return Err("nonfinite spot-tie geometry".into());
        }
        let center: [f64; 3] = std::array::from_fn(|d| master.iter().map(|p| 0.25 * p[d]).sum());
        let arms = master.map(|p| sub(p, center));
        let offset = sub(secondary, center);
        let mut inertia = [[0.; 3]; 3];
        for arm in arms {
            let norm = dot(arm, arm);
            for i in 0..3 {
                for j in 0..3 {
                    inertia[i][j] += if i == j { norm } else { 0. } - arm[i] * arm[j];
                }
            }
        }
        let [a, b, c] = inertia;
        let cofactor = [cross(b, c), cross(c, a), cross(a, b)];
        let det = dot(a, cofactor[0]);
        let scale = inertia[0][0] * inertia[1][1] * inertia[2][2];
        if !det.is_finite()
            || !scale.is_finite()
            || det <= 64. * f64::EPSILON * scale
            || scale <= 0.
        {
            return Err("rank-deficient spot-tie master geometry".into());
        }
        let inverse = std::array::from_fn(|i| std::array::from_fn(|j| cofactor[j][i] / det));
        Ok(Self {
            arms,
            offset,
            inverse,
        })
    }

    /// Recover secondary translation and angular velocity from master translations.
    ///
    /// # Errors
    /// Rejects nonfinite velocities or an overflowing result.
    pub fn recover_velocity(&self, master: [[f64; 3]; 4]) -> Result<[f64; 6], String> {
        if !master.iter().flatten().all(|v| v.is_finite()) {
            return Err("nonfinite spot-tie velocity".into());
        }
        let mean: [f64; 3] = std::array::from_fn(|d| master.iter().map(|v| 0.25 * v[d]).sum());
        let mut angular_rhs = [0.; 3];
        for (arm, velocity) in self.arms.iter().zip(master) {
            let term = cross(*arm, sub(velocity, mean));
            for d in 0..3 {
                angular_rhs[d] += term[d];
            }
        }
        let omega = matvec(self.inverse, angular_rhs);
        let motion = cross(omega, self.offset);
        let result = [
            mean[0] + motion[0],
            mean[1] + motion[1],
            mean[2] + motion[2],
            omega[0],
            omega[1],
            omega[2],
        ];
        if !result.iter().all(|x| x.is_finite()) {
            return Err("spot-tie velocity overflow".into());
        }
        Ok(result)
    }

    /// Distribute a secondary force and moment as master translational forces.
    ///
    /// This is the transpose of the velocity interpolation, preserving nodal
    /// power, total force and total moment about any origin.
    ///
    /// # Errors
    /// Rejects nonfinite loading or an overflowing result.
    pub fn transfer_force(
        &self,
        force: [f64; 3],
        moment: [f64; 3],
    ) -> Result<[[f64; 3]; 4], String> {
        if !force.iter().chain(moment.iter()).all(|v| v.is_finite()) {
            return Err("nonfinite spot-tie loading".into());
        }
        let lever = cross(self.offset, force);
        let rotation = matvec(self.inverse, std::array::from_fn(|d| moment[d] + lever[d]));
        let result = self.arms.map(|arm| {
            let couple = cross(rotation, arm);
            std::array::from_fn(|d| 0.25 * force[d] + couple[d])
        });
        if !result.iter().flatten().all(|x| x.is_finite()) {
            return Err("spot-tie force overflow".into());
        }
        Ok(result)
    }

    /// Convert secondary mass and isotropic inertia to source-compatible nodal masses.
    ///
    /// Uses the four-node Spotflag=1 sum rule, not the max rule for Spotflag=3.
    /// The maximum row sum of the inverse geometry inertia is intentional;
    /// this legacy lumping rule is not a rotation-invariant spectral bound.
    ///
    /// # Errors
    /// Rejects negative or nonfinite mass/inertia and overflowing results.
    pub fn lumped_mass(&self, mass: f64, inertia: f64) -> Result<SpotMassTransfer, String> {
        if !mass.is_finite() || !inertia.is_finite() || mass < 0. || inertia < 0. {
            return Err("invalid spot-tie mass or inertia".into());
        }
        let bound = self
            .inverse
            .iter()
            .map(|r| r.iter().sum::<f64>())
            .fold(f64::NEG_INFINITY, f64::max);
        let rotational = (inertia + mass * dot(self.offset, self.offset)) * bound;
        let per_master = 0.25 * mass + rotational;
        let added_mass = 4. * rotational;
        if !per_master.is_finite() || !added_mass.is_finite() || rotational < 0. {
            return Err("spot-tie mass transfer overflow".into());
        }
        Ok(SpotMassTransfer {
            per_master,
            added_mass,
        })
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| a[d] - b[d])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|d| a[d] * b[d]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn matvec(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    a.map(|row| dot(row, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    const MASTER: [[f64; 3]; 4] = [
        [30., 30., 0.],
        [70., 30., 0.],
        [70., 70., 0.],
        [30., 70., 0.],
    ];

    #[test]
    fn original_spot_inertia_explains_reported_added_mass() {
        let tie = QuadSpotTie::new(MASTER, [50., 50., 0.]).unwrap();
        let transfer = tie.lumped_mass(0.0005, 0.0005).unwrap();
        assert!((2. * transfer.added_mass - 2.5e-6).abs() < 1e-20);
        assert!((4. * transfer.per_master - 0.0005 - transfer.added_mass).abs() < 1e-19);
    }

    #[test]
    fn spot_transfer_preserves_force_moment_and_power_with_offset() {
        let secondary = [51., 49., 3.];
        let tie = QuadSpotTie::new(MASTER, secondary).unwrap();
        let velocity = [[1., 2., 3.], [-2., 1., 4.], [0., -1., 2.], [3., 2., -4.]];
        let force = [2., -4., 7.];
        let moment = [-3., 5., 11.];
        let out = tie.transfer_force(force, moment).unwrap();
        let slave = tie.recover_velocity(velocity).unwrap();
        let mut resultant = [0.; 3];
        let mut torque = [0.; 3];
        let mut power = 0.;
        for n in 0..4 {
            let arm_moment = cross(MASTER[n], out[n]);
            for d in 0..3 {
                resultant[d] += out[n][d];
                torque[d] += arm_moment[d];
            }
            power += dot(out[n], velocity[n]);
        }
        let lever = cross(secondary, force);
        for d in 0..3 {
            assert!((resultant[d] - force[d]).abs() < 1e-12);
            assert!((torque[d] - moment[d] - lever[d]).abs() < 1e-11);
        }
        let expected = dot(force, slave[..3].try_into().unwrap())
            + dot(moment, slave[3..].try_into().unwrap());
        assert!((power - expected).abs() < 1e-12);
    }

    #[test]
    fn spot_recovers_rigid_motion_and_rejects_collinear_masters() {
        // A warped, skewed patch exercises the off-diagonal inverse entries.
        let master = [
            [30., 30., -2.],
            [72., 29., 3.],
            [69., 70., 1.],
            [31., 73., -1.],
        ];
        let secondary = [51., 49., 3.];
        let omega = [0.3, -0.7, 1.2];
        let base = [2., 3., -1.];
        let motion = |p| {
            let rot = cross(omega, p);
            std::array::from_fn(|d| base[d] + rot[d])
        };
        let tie = QuadSpotTie::new(master, secondary).unwrap();
        let recovered = tie.recover_velocity(master.map(motion)).unwrap();
        let expected = motion(secondary);
        for d in 0..3 {
            assert!((recovered[d] - expected[d]).abs() < 1e-12);
            assert!((recovered[d + 3] - omega[d]).abs() < 1e-12);
        }
        assert!(
            QuadSpotTie::new([[0.; 3], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]], [0.; 3]).is_err()
        );
        assert!(tie.lumped_mass(-1., 0.).is_err());
        assert!(tie.recover_velocity([[f64::NAN; 3]; 4]).is_err());
    }
}
