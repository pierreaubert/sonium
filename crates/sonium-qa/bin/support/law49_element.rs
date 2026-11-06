//! Original axisymmetric QUAD kinematics, rotation, and internal force assembly.
//!
//! QDEFO2 evaluates rates at the previous half-step grid position. QFINT2 and
//! QCUMU2 use area-based force equations with explicit hoop corrections; QMASS2
//! acceleration mass differs from QMASSREAL2 physical ring mass.

// Rust guideline compliant 2026-02-21
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Geometry {
    pub area: f64,
    pub volume: f64,
    pub derivative: [[f64; 2]; 4],
    pub radius: f64,
}

impl Geometry {
    /// Evaluates QVOLU2 and current-coordinate force derivatives.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates, negative radius, or inverted geometry.
    pub fn new(x: [[f64; 2]; 4]) -> Result<Self, String> {
        if x.iter().flatten().any(|v| !v.is_finite()) || x.iter().any(|p| p[0] < 0.) {
            return Err("invalid axisymmetric geometry".into());
        }
        let area = 0.5
            * (0..4)
                .map(|i| x[i][0] * x[(i + 1) % 4][1] - x[(i + 1) % 4][0] * x[i][1])
                .sum::<f64>();
        let volume = (0..4)
            .map(|i| {
                let j = (i + 1) % 4;
                (x[i][0] + x[j][0]) * (x[i][0] * x[j][1] - x[j][0] * x[i][1]) / 6.
            })
            .sum::<f64>();
        if area <= 0. || volume <= 0. || !area.is_finite() || !volume.is_finite() {
            return Err("inverted axisymmetric element".into());
        }
        let derivative = std::array::from_fn(|i| {
            let n = (i + 1) % 4;
            let p = (i + 3) % 4;
            [0.5 * (x[n][1] - x[p][1]), 0.5 * (x[p][0] - x[n][0])]
        });
        Ok(Self {
            area,
            volume,
            derivative,
            radius: x.iter().map(|p| p[0]).sum::<f64>() / 4.,
        })
    }

    /// Returns per-node acceleration and physical masses, in that order.
    ///
    /// # Errors
    /// Rejects nonpositive or nonfinite density.
    pub fn nodal_masses(&self, density: f64) -> Result<[f64; 2], String> {
        if !density.is_finite() || density <= 0. {
            return Err("invalid element density".into());
        }
        Ok([density * self.area / 4., density * self.volume / 4.])
    }

    /// Returns the positive internal residual before acceleration assembly.
    ///
    /// Stress order is rr, zz, hoop, rz, z-hoop, hoop-r. `bulk_pressure` is
    /// the compressive QVIS scalar; deviatoric viscosity is supplied separately.
    /// SUPG/hourglass residuals are added by the driver before applying a minus.
    ///
    /// # Errors
    /// Rejects nonfinite stresses and invalid bulk pressure.
    pub fn residual(
        &self,
        stress: [f64; 6],
        viscous: [f64; 6],
        bulk_pressure: f64,
    ) -> Result<[[f64; 2]; 4], String> {
        if stress.iter().chain(&viscous).any(|s| !s.is_finite())
            || !bulk_pressure.is_finite()
            || bulk_pressure < 0.
        {
            return Err("invalid internal force state".into());
        }
        let s: [f64; 6] = std::array::from_fn(|d| stress[d] + viscous[d]);
        let fac = self.area * self.area / (4. * self.volume);
        let radial = (s[2] - s[0]) * fac;
        let axial = s[3] * fac;
        Ok(self.derivative.map(|g| {
            [
                (s[0] - bulk_pressure) * g[0] + s[3] * g[1] + radial,
                (s[1] - bulk_pressure) * g[1] + s[3] * g[0] - axial,
            ]
        }))
    }

    /// Returns the physical ring-force dual of the centroid strain operator.
    ///
    /// This weak-form candidate uses physical ring masses. Unlike QFINT2's
    /// area-normalized strong form, its axial internal forces sum to zero.
    /// It remains separate until full-model parity and work checks pass.
    ///
    /// # Errors
    /// Rejects nonfinite stress or negative bulk pressure.
    pub fn compatible_residual(
        &self,
        stress: [f64; 6],
        bulk_pressure: f64,
    ) -> Result<[[f64; 2]; 4], String> {
        if stress.iter().any(|s| !s.is_finite()) || !bulk_pressure.is_finite() || bulk_pressure < 0.
        {
            return Err("invalid compatible force state".into());
        }
        let radial = stress[0] - bulk_pressure;
        let axial = stress[1] - bulk_pressure;
        let hoop = stress[2] - bulk_pressure;
        Ok(self.derivative.map(|g| {
            [
                self.volume
                    * ((radial * g[0] + stress[3] * g[1]) / self.area + hoop / (4. * self.radius)),
                self.volume * (axial * g[1] + stress[3] * g[0]) / self.area,
            ]
        }))
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Kinematics {
    pub strain_increment: [f64; 6],
    /// QROTA2's signed WYZ increment.
    pub rotation_increment: f64,
    pub midpoint_area: f64,
}

/// Evaluates material rates on the half-step mesh, using grid velocity for rollback.
///
/// # Errors
/// Rejects invalid timesteps, states, or midpoint geometry.
pub fn kinematics(
    position: [[f64; 2]; 4],
    material: [[f64; 2]; 4],
    grid: [[f64; 2]; 4],
    dt: f64,
) -> Result<Kinematics, String> {
    if !dt.is_finite()
        || dt <= 0.
        || material
            .iter()
            .chain(&grid)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid kinematic state".into());
    }
    let middle =
        std::array::from_fn(|i| std::array::from_fn(|d| position[i][d] - 0.5 * dt * grid[i][d]));
    let g = Geometry::new(middle)?;
    let gradient: [[f64; 2]; 2] = std::array::from_fn(|d| {
        std::array::from_fn(|a| {
            (0..4)
                .map(|i| material[i][d] * g.derivative[i][a] / g.area)
                .sum()
        })
    });
    let hoop = material.iter().map(|v| v[0]).sum::<f64>() / (4. * g.radius);
    Ok(Kinematics {
        strain_increment: [
            dt * gradient[0][0],
            dt * gradient[1][1],
            dt * hoop,
            dt * (gradient[0][1] + gradient[1][0]),
            0.,
            0.,
        ],
        rotation_increment: 0.5 * dt * (gradient[1][0] - gradient[0][1]),
        midpoint_area: g.area,
    })
}

/// Applies the original QROTA2 stress predictor for the isotropic ALE branch.
///
/// # Errors
/// Rejects nonfinite inputs or outputs.
pub fn rotate_stress(old: [f64; 6], increment: f64) -> Result<[f64; 6], String> {
    if old.iter().any(|s| !s.is_finite()) || !increment.is_finite() {
        return Err("invalid stress rotation".into());
    }
    let mut result = old;
    result[0] += 2. * old[3] * increment;
    result[1] -= 2. * old[3] * increment;
    result[3] += increment * (old[1] - old[0]);
    if result.iter().any(|s| !s.is_finite()) {
        return Err("nonfinite stress rotation".into());
    }
    Ok(result)
}

/// Integrates MEINT/EOSPOLYNO stress and bulk work over the material volume change.
///
/// Returns extensive stress work (deviatoric plus pressure) and bulk work.
/// ALE material-volume change includes relative face flux, unlike grid motion.
///
/// # Errors
/// Rejects nonfinite inputs, nonpositive midpoint volume, or negative viscosity.
pub fn internal_work(
    old: [f64; 6],
    new: [f64; 6],
    strain: [f64; 6],
    bulk: [f64; 2],
    new_volume: f64,
    material_volume_change: f64,
) -> Result<[f64; 2], String> {
    let midpoint_volume = new_volume - 0.5 * material_volume_change;
    if old
        .iter()
        .chain(&new)
        .chain(&strain)
        .chain(&bulk)
        .any(|v| !v.is_finite())
        || !new_volume.is_finite()
        || new_volume <= 0.
        || !material_volume_change.is_finite()
        || !midpoint_volume.is_finite()
        || midpoint_volume <= 0.
        || bulk.iter().any(|v| *v < 0.)
    {
        return Err("invalid material work state".into());
    }
    let old_mean = old[..3].iter().sum::<f64>() / 3.;
    let new_mean = new[..3].iter().sum::<f64>() / 3.;
    let deviator_work: f64 = (0..6)
        .map(|d| {
            let mean = if d < 3 { old_mean + new_mean } else { 0. };
            0.5 * (old[d] + new[d] - mean) * strain[d]
        })
        .sum();
    let stress =
        midpoint_volume * deviator_work + 0.5 * (old_mean + new_mean) * material_volume_change;
    let viscous = -0.5 * (bulk[0] + bulk[1]) * material_volume_change;
    if !stress.is_finite() || !viscous.is_finite() {
        return Err("nonfinite material work".into());
    }
    Ok([stress, viscous])
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: [[f64; 2]; 4] = [[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
    #[test]
    fn compatible_ring_force_obeys_virtual_work_and_axial_translation_invariance() {
        let x = [[1., 0.], [3., 0.], [2., 1.], [1., 1.]];
        let g = Geometry::new(x).unwrap();
        let stress = [2., -3., 4., 1.5, 0., 0.];
        let velocity = [[0.2, -0.1], [0.7, 0.5], [-0.4, 0.8], [0.1, -0.3]];
        let k = kinematics(x, velocity, [[0.; 2]; 4], 1.).unwrap();
        let forces = g.compatible_residual(stress, 0.6).unwrap();
        let force_work: f64 = forces
            .iter()
            .zip(velocity)
            .map(|(f, v)| f[0] * v[0] + f[1] * v[1])
            .sum();
        let strain_work: f64 = g.volume
            * (0..6)
                .map(|i| (stress[i] - if i < 3 { 0.6 } else { 0. }) * k.strain_increment[i])
                .sum::<f64>();
        assert!((force_work - strain_work).abs() < 1e-13);
        assert!(forces.iter().map(|f| f[1]).sum::<f64>().abs() < 1e-13);
        // Preserve evidence of the source formulation's incompatibility; do
        // not conceal it in an energy accounting correction.
        let source = g.residual(stress, [0.; 6], 0.6).unwrap();
        assert!(source.iter().map(|f| f[1]).sum::<f64>().abs() > 0.1);
    }
    #[test]
    fn source_force_work_defect_is_the_ax_centroid_translation_term() {
        // QFINT2/QCUMU2 apply the AX1 hoop and AX2 shear corrections to
        // every node, so they do net work against centroid translation;
        // QDEFO2's strain work has no counterpart for the sigma_rr and
        // sigma_rz parts of that term. With the QMASSREAL2/QMASS2
        // kinetic weight (volume/area for one element), the pairing
        // defect of the source scheme on an affine field is therefore
        // A * (sigma_rr * mean_v_r + sigma_rz * mean_v_z) per unit time
        // (plus the hoop radius-ratio term, zero on this rectangle
        // where V/A equals the mean nodal radius). It is a spatial
        // property of the vendor formulation, not a timestep error:
        // it vanishes only when the centroid itself does not translate.
        let g = Geometry::new(X).unwrap();
        let stress = [2., -3., 4., 1.5, 0., 0.];
        let dt = 1e-6;
        let velocity = X.map(|p| {
            [
                0.2 * p[0] + 0.1 * p[1] + 0.3,
                -0.05 * p[0] + 0.15 * p[1] + 0.2,
            ]
        });
        let k = kinematics(X, velocity, velocity, dt).unwrap();
        let trace: f64 = k.strain_increment[..3].iter().sum();
        let dv = g.volume * trace;
        let [internal, _] = internal_work(
            stress,
            stress,
            k.strain_increment,
            [0.; 2],
            g.volume + dv,
            dv,
        )
        .unwrap();
        let forces = g.residual(stress, [0.; 6], 0.).unwrap();
        let force_work: f64 = forces
            .iter()
            .zip(velocity)
            .map(|(f, v)| f[0] * v[0] + f[1] * v[1])
            .sum();
        let kinetic = -dt * (g.volume / g.area) * force_work;
        let mean_v = [
            velocity.iter().map(|v| v[0]).sum::<f64>() / 4.,
            velocity.iter().map(|v| v[1]).sum::<f64>() / 4.,
        ];
        let predicted = dt * g.area * (stress[0] * mean_v[0] + stress[3] * mean_v[1]);
        assert!(
            (internal + kinetic - predicted).abs() < 1e-10,
            "defect {} vs predicted {predicted}",
            internal + kinetic
        );
        // Without centroid translation the same pairing closes.
        let centered = X.map(|p| [0.2 * (p[0] - 1.5), 0.15 * (p[1] - 0.5)]);
        let k = kinematics(X, centered, centered, dt).unwrap();
        let trace: f64 = k.strain_increment[..3].iter().sum();
        let dv = g.volume * trace;
        let [internal, _] = internal_work(
            stress,
            stress,
            k.strain_increment,
            [0.; 2],
            g.volume + dv,
            dv,
        )
        .unwrap();
        let force_work: f64 = forces
            .iter()
            .zip(centered)
            .map(|(f, v)| f[0] * v[0] + f[1] * v[1])
            .sum();
        let kinetic = -dt * (g.volume / g.area) * force_work;
        assert!((internal + kinetic).abs() < 1e-12, "{}", internal + kinetic);
    }

    #[test]
    fn hydrostatic_work_uses_material_volume_change_instead_of_strain_trace() {
        let w = internal_work(
            [-2., -2., -2., 0., 0., 0.],
            [-4., -4., -4., 0., 0., 0.],
            [0.; 6],
            [1., 3.],
            2.,
            -0.2,
        )
        .unwrap();
        assert!((w[0] - 0.6).abs() < 1e-14);
        assert!((w[1] - 0.4).abs() < 1e-14);
    }
    #[test]
    fn deviatoric_work_uses_material_midpoint_volume() {
        let w = internal_work(
            [0., 0., 0., 2., 0., 0.],
            [0., 0., 0., 4., 0., 0.],
            [0., 0., 0., 0.1, 0., 0.],
            [0.; 2],
            2.,
            -0.2,
        )
        .unwrap();
        assert!((w[0] - 0.63).abs() < 1e-14);
        assert_eq!(w[1], 0.);
        assert!(internal_work([0.; 6], [0.; 6], [0.; 6], [0.; 2], 1., 3.).is_err());
    }
    #[test]
    fn physical_ring_mass_differs_from_acceleration_mass() {
        let g = Geometry::new(X).unwrap();
        assert_eq!(g.area, 1.);
        assert_eq!(g.volume, 1.5);
        assert_eq!(g.nodal_masses(4.).unwrap(), [1., 1.5]);
    }
    #[test]
    fn affine_axisymmetric_strain_is_exact_on_fixed_grid() {
        let v = X.map(|p| [0.2 * p[0], -0.1 * p[1]]);
        let k = kinematics(X, v, [[0.; 2]; 4], 0.01).unwrap();
        for (a, b) in k
            .strain_increment
            .into_iter()
            .zip([0.002, -0.001, 0.002, 0., 0., 0.])
        {
            assert!((a - b).abs() < 1e-14);
        }
        assert!(k.rotation_increment.abs() < 1e-14);
    }
    #[test]
    fn midpoint_uses_grid_velocity_not_material_velocity() {
        let v = X.map(|p| [p[0], 0.]);
        let dt = 0.1;
        let current = X.map(|p| [p[0] * 1.05, p[1]]);
        let k = kinematics(current, v, v, dt).unwrap();
        assert!((k.strain_increment[0] - 0.1).abs() < 1e-14);
        assert!((k.strain_increment[2] - 0.1).abs() < 1e-14);
    }
    #[test]
    fn hoop_and_shear_corrections_match_axisymmetric_balance() {
        let g = Geometry::new(X).unwrap();
        let hoop = g.residual([0., 0., 6., 0., 0., 0.], [0.; 6], 0.).unwrap();
        assert_eq!(hoop, [[1., 0.]; 4]);
        let shear = g.residual([0., 0., 0., 3., 0., 0.], [0.; 6], 0.).unwrap();
        assert!((shear.iter().map(|f| f[1]).sum::<f64>() + 2.).abs() < 1e-14);
        let pressure = g
            .residual([-2., -2., -2., 0., 0., 0.], [0.; 6], 0.)
            .unwrap();
        assert!(pressure.iter().map(|f| f[0]).sum::<f64>().abs() < 1e-14);
        assert!(pressure.iter().map(|f| f[1]).sum::<f64>().abs() < 1e-14);
    }
    #[test]
    fn source_rotation_preserves_trace_and_has_first_order_consistency() {
        let s = [2., 5., 7., 3., 0., 0.];
        let r = rotate_stress(s, 0.01).unwrap();
        assert!((r[0] - 2.06).abs() < 1e-14);
        assert!((r[1] - 4.94).abs() < 1e-14);
        assert!((r[3] - 3.03).abs() < 1e-14);
        assert_eq!(r[0] + r[1] + r[2], 14.);
        assert!(kinematics(X, [[0.; 2]; 4], [[0.; 2]; 4], 0.).is_err());
    }
}
