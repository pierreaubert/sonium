//! Explicit finite-timestep flat QBAT velocity correction and NPT1 stabilization.

// Rust guideline compliant 2026-02-21
use super::*;

/// Source VXYZ/RXYZ combinations in the current flat element frame.
#[derive(Debug, Clone, Copy)]
pub struct FlatKinematics {
    velocity: [Vector; 3],
    rotation: [[f64; 4]; 2],
}

impl FlatKinematics {
    /// Exports source-packed VXYZ and RXYZ for independent comparison.
    pub fn reference_fields(&self) -> [f64; 20] {
        std::array::from_fn(|i| {
            if i < 9 {
                self.velocity[i / 3][i % 3]
            } else if i < 12 {
                0.
            } else {
                self.rotation[(i - 12) % 2][(i - 12) / 2]
            }
        })
    }
}

/// Processed numerical parameters for an active single-through-thickness QBAT shell.
#[derive(Debug, Clone, Copy)]
pub struct Npt1Parameters {
    /// Processed shell density in the deck's unit system.
    pub density: f64,
    /// Processed shear modulus used by CBAVISNP1.
    pub shear_modulus: f64,
    /// Source elastic wave speed for primary numerical viscosity.
    pub sound_speed: f64,
    /// Effective Poisson ratio for the primary numerical normal coupling.
    pub poisson: f64,
    /// Positive physical shell thickness.
    pub thickness: f64,
    /// Source AMU coefficient passed to CBAVISC and CBAVISNP1.
    pub damping: f64,
}

/// Numerical forces and separate source/constitutive work observations.
#[derive(Debug, Clone, Copy)]
pub struct Npt1Response {
    /// Global numerical force/moment vector, six entries per corner.
    pub force: [f64; 24],
    /// Primary numerical stress, with zero transverse-shear and bending slots for NPT1.
    pub stress: [[f64; 8]; 4],
    /// Source EVIS work: primary normal terms plus CBAVISNP1's modal term.
    pub reported_work: f64,
    /// Primary constitutive stress/rate integral, including membrane shear.
    pub primary_constitutive_work: f64,
    /// Separate source-reported CBAVISNP1 modal work.
    pub stabilization_work: f64,
}

impl Geometry {
    /// Evaluates source explicit finite-step VXYZ corrections for a flat shape.
    ///
    /// This uses the CBACOOR IMPL_S=0 branch. Its velocity correction is
    /// quadratic in translation velocities and linear in the timestep.
    ///
    /// # Errors
    /// Rejects warped geometry, nonfinite input, negative timestep or overflow.
    pub fn flat_kinematics(
        &self,
        velocities: [Vector; 4],
        angular: [Vector; 4],
        dt: f64,
    ) -> Result<FlatKinematics, String> {
        if !self.flat
            || !dt.is_finite()
            || dt < 0.
            || velocities
                .iter()
                .chain(&angular)
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("invalid flat QBAT finite-step kinematics".into());
        }
        let differences = [
            sub(velocities[0], velocities[2]),
            sub(velocities[1], velocities[3]),
            sub(
                add(sub(velocities[0], velocities[1]), velocities[2]),
                velocities[3],
            ),
        ];
        let mut velocity = differences.map(|v| self.frame.map(|axis| dot(axis, v)));
        let x13 = 0.5 * (self.local[0][0] - self.local[2][0]);
        let x24 = 0.5 * (self.local[1][0] - self.local[3][0]);
        let y13 = 0.5 * (self.local[0][1] - self.local[2][1]);
        let y24 = 0.5 * (self.local[1][1] - self.local[3][1]);
        let exz = y24 * velocity[0][2] - y13 * velocity[1][2];
        let eyz = -x24 * velocity[0][2] + x13 * velocity[1][2];
        let ddry = 0.5 * dt * exz * (1. / self.area);
        let ddrx = 0.5 * dt * eyz * (1. / self.area);
        // The original routine overwrites the quotient with zero when its
        // denominator is below EM10; avoid the discarded division by zero.
        let ddrz1 = if (x13 - x24).abs() < 1e-10 {
            0.
        } else {
            0.25 * dt * (velocity[0][1] - velocity[1][1]) / (x13 - x24)
        };
        let ddrz2 = if (y13 + y24).abs() < 1e-10 {
            0.
        } else {
            0.25 * dt * (velocity[0][0] + velocity[1][0]) / (y13 + y24)
        };
        for v in &mut velocity {
            let [x, y, z] = *v;
            v[0] = x - ddry * z - ddrz1 * y;
            v[1] = y - ddrx * z - ddrz2 * x;
        }
        let local = angular.map(|v| [dot(self.frame[0], v), dot(self.frame[1], v)]);
        let rotation = std::array::from_fn(|axis| {
            [
                local[0][axis] - local[2][axis],
                local[1][axis] - local[3][axis],
                local[0][axis] - local[1][axis] + local[2][axis] - local[3][axis],
                local[0][axis] + local[1][axis] + local[2][axis] + local[3][axis],
            ]
        });
        if velocity
            .iter()
            .flatten()
            .chain(rotation.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("overflowing flat QBAT finite-step kinematics".into());
        }
        Ok(FlatKinematics { velocity, rotation })
    }

    /// Evaluates one Gauss rate from the source-packed finite-step kinematics.
    ///
    /// # Errors
    /// Rejects warped geometry, invalid Gauss index or overflowing rates.
    pub fn flat_strain_rates(
        &self,
        gauss: usize,
        kinematics: &FlatKinematics,
    ) -> Result<[f64; 8], String> {
        if !self.flat {
            return Err("flat QBAT rate requested for warped geometry".into());
        }
        let op = self.operators(gauss)?;
        let [v13, v24, vhi] = kinematics.velocity;
        let [rx, ry] = kinematics.rotation;
        let v = self.packed;
        let hx = self.hx[gauss];
        let hy = self.hy[gauss];
        let bx = [v[0] + hx * v[4], v[1] + hx * v[5], hx / 4.];
        let by = [v[2] + hy * v[4], v[3] + hy * v[5], hy / 4.];
        let [x13, x24, y13, y24] = self.diagonals;
        let mut rate = [0.; 8];
        rate[0] = bx[0] * v13[0] + bx[1] * v24[0] + bx[2] * vhi[0];
        rate[1] = by[0] * v13[1] + by[1] * v24[1] + by[2] * vhi[1];
        rate[2] = y24 * v13[1] - y13 * v24[1] - x24 * v13[0] + x13 * v24[0];
        rate[5] = bx[0] * ry[0] + bx[1] * ry[1] + bx[2] * ry[2];
        rate[6] = -by[0] * rx[0] - by[1] * rx[1] - by[2] * rx[2];
        rate[7] = -bx[0] * rx[0] - bx[1] * rx[1] - bx[2] * rx[2]
            + by[0] * ry[0]
            + by[1] * ry[1]
            + by[2] * ry[2];
        let vz = [
            0.5 * v13[2] + 0.25 * vhi[2],
            0.5 * v24[2] - 0.25 * vhi[2],
            -0.5 * v13[2] + 0.25 * vhi[2],
            -0.5 * v24[2] - 0.25 * vhi[2],
        ];
        let rotations: [[f64; 4]; 2] = [rx, ry].map(|r| {
            [
                0.25 * r[3] + 0.5 * r[0] + 0.25 * r[2],
                0.25 * r[3] + 0.5 * r[1] - 0.25 * r[2],
                0.25 * r[3] - 0.5 * r[0] + 0.25 * r[2],
                0.25 * r[3] - 0.5 * r[1] - 0.25 * r[2],
            ]
        });
        for (node, z) in vz.into_iter().enumerate() {
            let [rx, ry] = rotations.map(|r| r[node]);
            rate[3] += op.transverse_shear[node * 6] * z
                + op.transverse_shear[node * 6 + 2] * rx
                + op.transverse_shear[node * 6 + 4] * ry;
            rate[4] += op.transverse_shear[node * 6 + 1] * z
                + op.transverse_shear[node * 6 + 3] * rx
                + op.transverse_shear[node * 6 + 5] * ry;
        }
        if rate.iter().any(|v| !v.is_finite()) {
            return Err("overflowing flat QBAT rate".into());
        }
        Ok(rate)
    }

    /// Evaluates primary NPT1 viscosity and the separate CBAVISNP1 stabilization.
    ///
    /// Primary viscosity has no NPT1 bending moments. Source EVIS excludes its
    /// membrane-shear work, so that observation is kept separate from the full
    /// primary constitutive integral. Neither observation certifies physical
    /// force/work conservation for the finite-step corotational scheme.
    ///
    /// # Errors
    /// Rejects invalid parameters, warped geometry, negative timestep or overflow.
    pub fn npt1_numerical_response(
        &self,
        k: &FlatKinematics,
        p: Npt1Parameters,
        dt: f64,
    ) -> Result<Npt1Response, String> {
        if !self.flat
            || !dt.is_finite()
            || dt < 0.
            || !p.shear_modulus.is_finite()
            || p.shear_modulus <= 0.
        {
            return Err("invalid QBAT NPT1 stabilization parameters".into());
        }
        let mut stress = [[0.; 8]; 4];
        let mut reported_work = 0.;
        let mut primary_constitutive_work = 0.;
        for (gauss, sigma) in stress.iter_mut().enumerate() {
            let rate = self.flat_strain_rates(gauss, k)?;
            *sigma =
                self.numerical_stress(gauss, rate, p.density, p.sound_speed, p.poisson, p.damping)?;
            sigma[5..].fill(0.); // CBAVISC skips its moment branch for NPT=1.
            let weights = self.work_weights(gauss, p.thickness)?;
            reported_work += (sigma[0] * rate[0] + sigma[1] * rate[1]) * weights[0] * dt;
            for component in 0..3 {
                primary_constitutive_work +=
                    weights[component] * sigma[component] * rate[component] * dt;
            }
        }
        let mut force = self.internal_force(stress, p.thickness)?;
        let [rx, ry] = k.rotation;
        let v = self.packed;
        let my13r = v[11] * rx[3];
        let mx13r = v[10] * ry[3];
        let vhxz = k.velocity[2][2]
            - 0.25 * (my13r - v[7] * (rx[0] + rx[1]) - mx13r + v[6] * (ry[0] + ry[1]));
        let vhyz = k.velocity[2][2]
            - 0.25 * (my13r - v[9] * (rx[0] - rx[1]) - mx13r + v[8] * (ry[0] - ry[1]));
        let c2 = (1. / 12.) * p.shear_modulus * p.density * self.area;
        // Original CBAVISNP1 uses TWO1000, not the primary 1.414 coefficient.
        let hvl = 2000. * p.damping * c2.sqrt();
        let cxz = (v[9] * v[9] + v[8] * v[8]) * hvl;
        let cyz = (v[7] * v[7] + v[6] * v[6]) * hvl;
        let sc5 = cxz * vhxz * (p.thickness / self.area);
        let sc6 = cyz * vhyz * (p.thickness / self.area);
        let ss3 = sc5 + sc6;
        for node in 0..4 {
            let sign = if node % 2 == 0 { 1. } else { -1. };
            for axis in 0..3 {
                force[node * 6 + axis] += sign * ss3 * self.frame[2][axis];
            }
        }
        let stabilization_work = (sc5 * vhxz + sc6 * vhyz) * dt;
        reported_work += stabilization_work;
        if force.iter().any(|v| !v.is_finite())
            || !reported_work.is_finite()
            || !primary_constitutive_work.is_finite()
        {
            return Err("overflowing QBAT NPT1 response".into());
        }
        Ok(Npt1Response {
            force,
            stress,
            reported_work,
            primary_constitutive_work,
            stabilization_work,
        })
    }
}
