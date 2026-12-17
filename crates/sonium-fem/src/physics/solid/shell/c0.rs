//! C0 triangular shell membrane, curvature, and assumed transverse shear.
//!
//! Linear rotations give constant curvature. Transverse shear is reconstructed
//! from integrated edge shear using barycentric edge fields at the centroid.
//! This reproduces zero shear for quadratic Kirchhoff bending without replacing
//! the C0 curvature operator by a DKT operator. Layer updates reuse the shared
//! plane-stress material contract. Callers select the material and thickness
//! quadrature and transport states between finite-rotation frames.

// Rust guideline compliant 2026-02-21
use super::crash::{
    CrashError, DefShell, DrillingFlag, LayerStates, ShellResultants, ShellThicknessFlag,
    T3ForceOut, ThickShellHook, plane_stress_step,
};
use crate::physics::solid::plasticity::StressUpdateModel;

/// Local C0 triangle operators over six degrees of freedom per node.
///
/// Nodal order is `[u, v, w, theta_x, theta_y, theta_z]`. Generalized strain
/// order is `[exx, eyy, gamma_xy, kxx, kyy, kxy, gamma_xz, gamma_yz]`.
/// Curvature is `[theta_y,x, -theta_x,y, theta_y,y - theta_x,x]`.
#[derive(Debug, Clone)]
pub struct C0Triangle {
    area: f64,
    b: [[f64; 18]; 8],
}

impl C0Triangle {
    /// Constructs the operators from three local planar coordinates.
    ///
    /// Both vertex orientations are supported. Coordinates must be finite and
    /// the triangle must have a finite, nonzero signed area.
    ///
    /// # Errors
    /// Returns an error for nonfinite coordinates, degenerate geometry, or
    /// geometry whose strain coefficients cannot be represented finitely.
    pub fn from_local(points: [[f64; 2]; 3]) -> Result<Self, CrashError> {
        if !points.iter().flatten().all(|x| x.is_finite()) {
            return Err(CrashError::new("C0 triangle coordinates must be finite"));
        }
        let dx = points[1][0] - points[0][0];
        let dy = points[1][1] - points[0][1];
        let twice_area = dx * (points[2][1] - points[0][1]) - dy * (points[2][0] - points[0][0]);
        if !twice_area.is_finite() || twice_area == 0.0 {
            return Err(CrashError::new("C0 triangle must have nonzero finite area"));
        }
        let gradient: [[f64; 2]; 3] = std::array::from_fn(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            [
                (points[j][1] - points[k][1]) / twice_area,
                (points[k][0] - points[j][0]) / twice_area,
            ]
        });
        let mut b = [[0.0; 18]; 8];
        for (i, &[gx, gy]) in gradient.iter().enumerate() {
            let q = 6 * i;
            b[0][q] = gx;
            b[1][q + 1] = gy;
            b[2][q] = gy;
            b[2][q + 1] = gx;
            b[3][q + 4] = gx;
            b[4][q + 3] = -gy;
            b[5][q + 4] = gy;
            b[5][q + 3] = -gx;
        }
        // Edge shear integral:
        // w_j-w_i + (theta_y_i+theta_y_j) dx/2
        //           - (theta_x_i+theta_x_j) dy/2.
        // Whitney edge field at the centroid is (grad N_j-grad N_i)/3.
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let edge = [points[j][0] - points[i][0], points[j][1] - points[i][1]];
            for axis in 0..2 {
                let weight = (gradient[j][axis] - gradient[i][axis]) / 3.0;
                let row = &mut b[6 + axis];
                row[6 * i + 2] -= weight;
                row[6 * j + 2] += weight;
                for node in [i, j] {
                    row[6 * node + 3] -= 0.5 * edge[1] * weight;
                    row[6 * node + 4] += 0.5 * edge[0] * weight;
                }
            }
        }
        if !b.iter().flatten().all(|x| x.is_finite()) {
            return Err(CrashError::new("C0 triangle strain operator overflow"));
        }
        Ok(Self {
            area: 0.5 * twice_area.abs(),
            b,
        })
    }

    /// Returns positive triangle area.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.area
    }

    /// Evaluates membrane strain, curvature, and transverse shear.
    ///
    /// Passing nodal velocities instead gives the corresponding rates. Inputs
    /// and outputs use the same local orthonormal frame.
    #[must_use]
    pub fn strains(&self, nodal: &[f64; 18]) -> [f64; 8] {
        std::array::from_fn(|row| self.b[row].iter().zip(nodal).map(|(a, b)| a * b).sum())
    }

    /// Maps work-conjugate resultants to local internal forces and moments.
    ///
    /// Resultant order matches [`Self::strains`]. Membrane and shear resultants
    /// are thickness-integrated stresses; moments are their first thickness
    /// moments. The area factor is included exactly once.
    #[must_use]
    pub fn forces(&self, resultants: &[f64; 8]) -> [f64; 18] {
        std::array::from_fn(|i| {
            self.area
                * self
                    .b
                    .iter()
                    .zip(resultants)
                    .map(|(row, r)| row[i] * r)
                    .sum::<f64>()
        })
    }

    /// Advances material layers and returns C0 internal forces.
    ///
    /// Velocities and stored stresses must share the current local frame.
    /// The caller transports states between changing frames. Transverse shear
    /// accumulates in the layer state; the hook supplies its constitutive law.
    /// Thickness changes use the mean layer thickness-strain increment, matching
    /// the existing explicit shell contract. No drilling stabilization is added.
    /// State changes are committed only when the complete element step succeeds.
    ///
    /// Advances through-thickness shell layers using a caller-owned state scratch buffer.
    ///
    /// Reuses `scratch` across elements and steps to avoid per-call heap allocations
    /// while preserving atomic rollback on any validation or material error.
    ///
    /// # Errors
    /// Returns an error for invalid timestep, velocities, layers, shell flags,
    /// material updates, shear resultants, or nonpositive updated thickness.
    pub fn advance_layers_with_scratch<
        M: StressUpdateModel<StrainIncrement = [f64; 6]>,
        H: ThickShellHook,
    >(
        &self,
        layers: &mut LayerStates<M::State>,
        material: &M,
        shear: &H,
        flags: &DefShell,
        velocity: &[f64; 18],
        dt: f64,
        scratch: &mut Vec<M::State>,
    ) -> Result<T3ForceOut, CrashError> {
        flags.validate()?;
        if !flags.tri.is_centroid() {
            return Err(CrashError::new(
                "C0 layer update requires triangle flag 1 or 2",
            ));
        }
        if flags.drilling != DrillingFlag::No {
            return Err(CrashError::new(
                "C0 layer update does not implement drilling stabilization",
            ));
        }
        if !dt.is_finite() || dt <= 0.0 || !velocity.iter().all(|x| x.is_finite()) {
            return Err(CrashError::new(
                "C0 update needs finite velocity and positive finite dt",
            ));
        }
        if layers.points.is_empty()
            || layers.points.len() != layers.states.len()
            || !layers.thickness_scale.is_finite()
            || layers.thickness_scale <= 0.0
            || !layers.transverse_shear.iter().all(|x| x.is_finite())
            || !layers.points.iter().all(|p| {
                p.z.is_finite()
                    && p.weight.is_finite()
                    && p.weight > 0.0
                    && p.moment_weight.is_finite()
            })
        {
            return Err(CrashError::new(
                "invalid C0 layer state or thickness quadrature",
            ));
        }
        let increments = self.strains(velocity).map(|v| v * dt);
        let membrane = [increments[0], increments[1], increments[2]];
        let curvature = [increments[3], increments[4], increments[5]];
        let thickness_scale = layers.thickness_scale;
        let thickness_scale_sq = thickness_scale * thickness_scale;
        scratch.clone_from(&layers.states);
        let mut resultants = ShellResultants::default();
        let mut thickness_strain = 0.0;
        let mut plastic_work_rate = 0.0;
        for (state, point) in scratch.iter_mut().zip(&layers.points) {
            let (update, dezz) = plane_stress_step(
                material,
                state,
                &membrane,
                &curvature,
                point.z * thickness_scale,
                dt,
                flags.plasticity,
            )?;
            if !update.stress.iter().all(|x| x.is_finite())
                || !dezz.is_finite()
                || !update.delta_equiv_plastic_strain.is_finite()
                || update.delta_equiv_plastic_strain < 0.0
            {
                return Err(CrashError::new("nonfinite C0 material update"));
            }
            material.commit(state, &update);
            for (axis, index) in [0, 1, 3].into_iter().enumerate() {
                resultants.membrane[axis] += point.weight * thickness_scale * update.stress[index];
                resultants.bending[axis] +=
                    point.moment_weight * thickness_scale_sq * update.stress[index];
            }
            let [sx, sy, _, sxy, _, _] = update.stress;
            let equivalent = (sx * sx + sy * sy - sx * sy + 3.0 * sxy * sxy).sqrt();
            plastic_work_rate += point.weight
                * thickness_scale
                * equivalent
                * update.delta_equiv_plastic_strain
                / dt;
            thickness_strain += dezz;
        }
        let next_shear = [
            layers.transverse_shear[0] + increments[6],
            layers.transverse_shear[1] + increments[7],
        ];
        let thickness = layers.points.iter().map(|p| p.weight).sum::<f64>() * thickness_scale;
        resultants.shear = shear.shear_forces(&next_shear, thickness);
        let generalized = [
            resultants.membrane[0],
            resultants.membrane[1],
            resultants.membrane[2],
            resultants.bending[0],
            resultants.bending[1],
            resultants.bending[2],
            resultants.shear[0],
            resultants.shear[1],
        ];
        let forces = self.forces(&generalized);
        let next_thickness_scale = if flags.thickness == ShellThicknessFlag::Update {
            thickness_scale * (1.0 + thickness_strain / layers.points.len() as f64)
        } else {
            thickness_scale
        };
        if !forces.iter().all(|x| x.is_finite())
            || !plastic_work_rate.is_finite()
            || !next_thickness_scale.is_finite()
            || next_thickness_scale <= 0.0
        {
            return Err(CrashError::new("invalid C0 response or updated thickness"));
        }
        std::mem::swap(&mut layers.states, scratch);
        layers.transverse_shear = next_shear;
        layers.thickness_scale = next_thickness_scale;
        Ok(T3ForceOut {
            forces,
            resultants,
            plastic_work_rate: self.area * plastic_work_rate,
        })
    }

    /// # Errors
    /// Returns an error for invalid timestep, velocities, layers, shell flags,
    /// material updates, shear resultants, or nonpositive updated thickness.
    pub fn advance_layers<M: StressUpdateModel<StrainIncrement = [f64; 6]>, H: ThickShellHook>(
        &self,
        layers: &mut LayerStates<M::State>,
        material: &M,
        shear: &H,
        flags: &DefShell,
        velocity: &[f64; 18],
        dt: f64,
    ) -> Result<T3ForceOut, CrashError> {
        let mut scratch = Vec::with_capacity(layers.states.len());
        self.advance_layers_with_scratch(layers, material, shear, flags, velocity, dt, &mut scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POINTS: [[f64; 2]; 3] = [[-0.7, 0.4], [2.3, -0.2], [0.2, 1.8]];

    #[test]
    fn rigid_motion_has_no_membrane_curvature_or_shear() {
        let geometry = C0Triangle::from_local(POINTS).unwrap();
        let mut q = [0.0; 18];
        let rotation = [0.3, -0.4, 0.8];
        for (i, &[x, y]) in POINTS.iter().enumerate() {
            q[6 * i] = 1.1 - rotation[2] * y;
            q[6 * i + 1] = -0.7 + rotation[2] * x;
            q[6 * i + 2] = 0.2 + rotation[0] * y - rotation[1] * x;
            q[6 * i + 3..6 * i + 6].copy_from_slice(&rotation);
        }
        assert!(geometry.strains(&q).iter().all(|s| s.abs() < 1e-14));
    }

    #[test]
    fn quadratic_bending_patch_has_exact_curvature_and_zero_shear() {
        let geometry = C0Triangle::from_local(POINTS).unwrap();
        let mut q = [0.0; 18];
        for (i, &[x, y]) in POINTS.iter().enumerate() {
            q[6 * i + 2] = 0.5 * (0.7 * x * x - 0.4 * y * y) + 0.2 * x * y;
            q[6 * i + 3] = -0.4 * y + 0.2 * x;
            q[6 * i + 4] = -0.7 * x - 0.2 * y;
        }
        let expected = [0.0, 0.0, 0.0, -0.7, 0.4, -0.4, 0.0, 0.0];
        for (actual, expected) in geometry.strains(&q).iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} != {expected}");
        }
    }

    #[test]
    fn affine_membrane_and_shear_are_exact() {
        let geometry = C0Triangle::from_local(POINTS).unwrap();
        let mut q = [0.0; 18];
        for (i, &[x, y]) in POINTS.iter().enumerate() {
            q[6 * i] = 0.2 * x + 0.7 * y;
            q[6 * i + 1] = -0.1 * x + 0.3 * y;
            q[6 * i + 2] = 0.6 * x - 0.2 * y;
            q[6 * i + 3] = -0.3;
            q[6 * i + 4] = 0.5;
        }
        let expected = [0.2, 0.3, 0.6, 0.0, 0.0, 0.0, 1.1, 0.1];
        for (actual, expected) in geometry.strains(&q).iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn forces_preserve_virtual_work_and_vertex_permutations() {
        let geometry = C0Triangle::from_local(POINTS).unwrap();
        let q = std::array::from_fn(|i| (i as f64 + 0.3).sin());
        let resultants = [0.7, -0.1, 1.2, 0.3, -0.7, 1.5, 0.9, -0.2];
        let forces = geometry.forces(&resultants);
        let work: f64 = q.iter().zip(forces).map(|(a, b)| a * b).sum();
        let continuum: f64 = geometry.area()
            * geometry
                .strains(&q)
                .iter()
                .zip(resultants)
                .map(|(a, b)| a * b)
                .sum::<f64>();
        assert!((work - continuum).abs() < 1e-14);
        for permutation in [[1, 2, 0], [0, 2, 1]] {
            let other = C0Triangle::from_local(permutation.map(|i| POINTS[i])).unwrap();
            let v = std::array::from_fn(|i| q[6 * permutation[i / 6] + i % 6]);
            for (a, b) in other.strains(&v).iter().zip(geometry.strains(&q)) {
                assert!((a - b).abs() < 1e-14);
            }
            for (i, f) in other.forces(&resultants).iter().enumerate() {
                assert!((f - forces[6 * permutation[i / 6] + i % 6]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn invalid_geometry_is_rejected() {
        assert!(C0Triangle::from_local([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]).is_err());
        let mut p = POINTS;
        p[1][0] = f64::NAN;
        assert!(C0Triangle::from_local(p).is_err());
    }

    #[test]
    fn layer_response_retains_shear_and_has_analytical_bending_stiffness() {
        use super::super::crash::{ElasticShearHook, TriShellFormulation};
        use crate::physics::solid::plasticity::{HardeningLaw, J2Material, PlasticState};
        let geometry = C0Triangle::from_local(POINTS).unwrap();
        let material = J2Material::new(200e9, 0.3, 1e15, HardeningLaw::Perfect);
        let mut layers = LayerStates::new(PlasticState::new_3d(), 5, 0.02).unwrap();
        let mut flags = DefShell::explicit_defaults();
        flags.tri = TriShellFormulation::C0;
        let hook = ElasticShearHook::new(material.shear_modulus());
        let mut velocity = [0.0; 18];
        for (i, &[x, _]) in POINTS.iter().enumerate() {
            // Constant curvature kxx=0.01, with superposed xz shear 0.02.
            velocity[6 * i + 2] = -0.005 * x * x + 0.02 * x;
            velocity[6 * i + 4] = 0.01 * x;
        }
        let first = geometry
            .advance_layers(&mut layers, &material, &hook, &flags, &velocity, 1.0)
            .unwrap();
        let d = material.youngs_modulus * 0.02_f64.powi(3) / (12.0 * (1.0 - 0.3_f64.powi(2)));
        assert!((first.resultants.bending[0] / (d * 0.01) - 1.0).abs() < 1e-10);
        assert!((first.resultants.bending[1] / (d * 0.003) - 1.0).abs() < 1e-10);
        let expected = (5.0 / 6.0) * material.shear_modulus() * 0.02 * 0.02;
        assert!((first.resultants.shear[0] / expected - 1.0).abs() < 1e-12);
        let held = geometry
            .advance_layers(&mut layers, &material, &hook, &flags, &[0.0; 18], 1.0)
            .unwrap();
        for (a, b) in first.forces.iter().zip(held.forces) {
            assert!((a - b).abs() < 1e-8);
        }
        assert_eq!(first.plastic_work_rate, 0.0);
        let saved = layers.states[0].stress.clone();
        assert!(
            geometry
                .advance_layers(
                    &mut layers,
                    &material,
                    &hook,
                    &flags,
                    &velocity,
                    f64::INFINITY
                )
                .is_err()
        );
        assert_eq!(layers.states[0].stress, saved);
        #[derive(Debug)]
        struct InvalidShear;
        impl ThickShellHook for InvalidShear {
            fn shear_forces(&self, _: &[f64; 2], _: f64) -> [f64; 2] {
                [f64::NAN; 2]
            }
        }
        let saved_shear = layers.transverse_shear;
        assert!(
            geometry
                .advance_layers(
                    &mut layers,
                    &material,
                    &InvalidShear,
                    &flags,
                    &velocity,
                    1.0
                )
                .is_err()
        );
        assert_eq!(layers.states[0].stress, saved);
        assert_eq!(layers.transverse_shear, saved_shear);
    }
}
