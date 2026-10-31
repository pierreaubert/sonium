//! Five-point membrane and bending integration for the original tube section.
//!
//! The original reference thickness sets layer positions and integration weights.
//! Thickness evolution is a separate state. Transverse shear stays elastic in
//! the original IPLAS=1 update; QEPH stabilization remains a separate component.

// Rust guideline compliant 2026-02-21
use super::{failure, material};
use sonium_fem::physics::solid::shell::crash::linear_thickness_points;

const THICKNESS: f64 = 3.;
const POINTS: usize = 5;
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Point {
    pub material: material::State,
    pub failure: failure::State,
    /// Undamaged transverse shear stress XZ, YZ.
    pub transverse: [f64; 2],
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct Section {
    pub points: [Point; POINTS],
    pub thickness: f64,
    pub membrane: [f64; 3],
    pub bending: [f64; 3],
    pub transverse: [f64; 2],
    /// LAW2/TYPE1 uses an arithmetic point mean, not thickness weights.
    pub yield_stress: f64,
    /// Mean ETSE for membrane and minimum ETSE for bending.
    pub plastic_factor: [f64; 2],
    pub work_per_area: f64,
    pub plastic_work_per_area: f64,
    pub failed_fraction: f64,
    pub deleted_at: Option<f64>,
}
impl Default for Section {
    fn default() -> Self {
        Self {
            points: std::array::from_fn(|_| Point::default()),
            thickness: THICKNESS,
            membrane: [0.; 3],
            bending: [0.; 3],
            transverse: [0.; 2],
            yield_stress: 400.,
            plastic_factor: [1.; 2],
            work_per_area: 0.,
            plastic_work_per_area: 0.,
            failed_fraction: 0.,
            deleted_at: None,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Increment {
    pub membrane: [f64; 3],
    pub curvature: [f64; 3],
    /// Engineering transverse shear strain increments XZ, YZ.
    pub transverse: [f64; 2],
    pub characteristic_length: f64,
    pub time: f64,
    pub dt: f64,
}
impl Section {
    /// Integrates all five independent material and failure states transactionally.
    ///
    /// # Errors
    /// Rejects invalid kinematics, material/failure updates, and nonpositive thickness.
    pub fn advance(
        &mut self,
        material: &material::Material,
        failure: &failure::Failure,
        input: Increment,
    ) -> Result<(), String> {
        if !input.dt.is_finite()
            || input.dt <= 0.
            || !input.time.is_finite()
            || input.time < 0.
            || !input.characteristic_length.is_finite()
            || input.characteristic_length <= 0.
            || input
                .membrane
                .iter()
                .chain(&input.curvature)
                .chain(&input.transverse)
                .any(|v| !v.is_finite())
            || !self.thickness.is_finite()
            || self.thickness <= 0.
        {
            return Err("invalid tube section increment".into());
        }
        if self.deleted_at.is_some() {
            return Ok(());
        }
        let quadrature = linear_thickness_points(POINTS, THICKNESS).map_err(|e| e.to_string())?;
        let rate = material::shell_rate(
            input.membrane.map(|x| x / input.dt),
            input.curvature.map(|x| x / input.dt),
            self.thickness,
        )?;
        let mut next = self.clone();
        next.membrane = [0.; 3];
        next.bending = [0.; 3];
        next.transverse = [0.; 2];
        next.failed_fraction = 0.;
        next.yield_stress = 0.;
        next.plastic_factor = [0., 1.];
        for (point, q) in next.points.iter_mut().zip(&quadrature) {
            let active = point.failure.failed_at.is_none();
            let de = std::array::from_fn(|d| input.membrane[d] + q.z * input.curvature[d]);
            let old_stress = point.material.stress;
            let update =
                material.update_with_activity(&mut point.material, de, rate, input.dt, active)?;
            // SIGEPS02C accumulates YLD/NPTT. MULAWC's LAW2 TYPE1 branch
            // uses arithmetic ETSE/NPT and its minimum, including inactive points.
            next.yield_stress += update.yield_stress / POINTS as f64;
            next.plastic_factor[0] += update.tangent_factor / POINTS as f64;
            next.plastic_factor[1] = next.plastic_factor[1].min(update.tangent_factor);
            if active {
                // MULAWC default plastic-work branch: trapezoidal von Mises
                // stress times equivalent plastic strain and layer thickness.
                let equivalent = |s: [f64; 3]| {
                    (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[2] * s[2]).sqrt()
                };
                next.plastic_work_per_area += 0.5
                    * (equivalent(old_stress) + equivalent(point.material.stress))
                    * update.plastic_increment
                    * q.weight;
                next.thickness += q.weight * update.thickness_increment;
                // CNCOEF3B: GS=G*SHF; original SHF=5/6. M2CPLR updates
                // transverse shear elastically and does not include it in J2.
                for (stress, increment) in point.transverse.iter_mut().zip(input.transverse) {
                    *stress += (210000. / (2. * 1.3)) * (5. / 6.) * increment;
                }
                let multiplier = failure.update(
                    &mut point.failure,
                    point.material.strain,
                    de.map(|x| x / input.dt),
                    input.characteristic_length,
                    input.time,
                    input.dt,
                )?;
                for d in 0..3 {
                    next.membrane[d] += q.weight * point.material.stress[d] * multiplier;
                    next.bending[d] += q.moment_weight * point.material.stress[d] * multiplier;
                }
                for d in 0..2 {
                    next.transverse[d] += q.weight * point.transverse[d] * multiplier;
                }
                // MULAWC keeps stresses through softening, but clears them when
                // the point switches off. Its irreversible failure remains.
                if point.failure.failed_at.is_some() {
                    point.material.stress = [0.; 3];
                    point.transverse = [0.; 2];
                }
            }
            if point.failure.failed_at.is_some() {
                point.material.stress = [0.; 3];
                point.transverse = [0.; 2];
                next.failed_fraction += q.weight / THICKNESS;
            }
        }
        // FAIL_SETOFF_NPG_C compares weighted thickness, not point count.
        if next.failed_fraction >= failure.thickness_fraction {
            next.deleted_at = Some(input.time);
            next.membrane = [0.; 3];
            next.bending = [0.; 3];
            next.transverse = [0.; 2];
        }
        next.work_per_area += (0..3)
            .map(|d| {
                0.5 * (self.membrane[d] + next.membrane[d]) * input.membrane[d]
                    + 0.5 * (self.bending[d] + next.bending[d]) * input.curvature[d]
            })
            .sum::<f64>();
        next.work_per_area += (0..2)
            .map(|d| 0.5 * (self.transverse[d] + next.transverse[d]) * input.transverse[d])
            .sum::<f64>();
        if next.transverse.iter().any(|v| !v.is_finite())
            || !next.thickness.is_finite()
            || next.thickness <= 0.
            || !next.work_per_area.is_finite()
            || !next.plastic_work_per_area.is_finite()
            || next
                .membrane
                .iter()
                .chain(&next.bending)
                .any(|x| !x.is_finite())
        {
            return Err("nonfinite or collapsed tube section".into());
        }
        *self = next;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::super::Model;
    use super::*;
    fn laws() -> (material::Material, failure::Failure) {
        let model = Model::original().unwrap();
        (
            material::Material::original(&model).unwrap(),
            failure::Failure::original(&model).unwrap(),
        )
    }
    fn input(membrane: [f64; 3], curvature: [f64; 3]) -> Increment {
        Increment {
            membrane,
            curvature,
            transverse: [0.; 2],
            characteristic_length: 5.,
            time: 1e-7,
            dt: 1e-7,
        }
    }
    #[test]
    fn plastic_work_accumulates_on_yield_and_stays_fixed_on_elastic_unload() {
        let (m, f) = laws();
        let mut s = Section::default();
        for step in 1..=100 {
            let mut increment = input([3e-5, -9e-6, 0.], [0.; 3]);
            increment.time *= step as f64;
            s.advance(&m, &f, increment).unwrap();
        }
        assert!(s.plastic_work_per_area > 0.);
        assert!(s.points.iter().all(|p| p.failure.failed_at.is_none()));
        let plastic_work = s.plastic_work_per_area;
        s.advance(&m, &f, input([-1e-5, 3e-6, 0.], [0.; 3]))
            .unwrap();
        assert_eq!(s.plastic_work_per_area, plastic_work);
        let mut elastic = Section::default();
        elastic
            .advance(&m, &f, input([1e-5, -3e-6, 0.], [0.; 3]))
            .unwrap();
        assert_eq!(elastic.plastic_work_per_area, 0.);
    }
    #[test]
    fn stabilization_uses_point_average_and_minimum_not_surface_weights() {
        let (m, f) = laws();
        let mut s = Section::default();
        for (i, p) in s.points.iter_mut().enumerate() {
            p.material.plastic_strain = (i as f64 + 1.) * 0.001;
        }
        let old = s.clone();
        let inc = input([0.; 3], [0.004, 0., 0.]);
        let quadrature = linear_thickness_points(5, 3.).unwrap();
        let rate = material::shell_rate([0.; 3], inc.curvature.map(|v| v / inc.dt), 3.).unwrap();
        let mut factors = Vec::new();
        let mut yields = Vec::new();
        for (mut point, q) in old.points.into_iter().zip(&quadrature) {
            let r = m
                .update(
                    &mut point.material,
                    inc.curvature.map(|v| v * q.z),
                    rate,
                    inc.dt,
                )
                .unwrap();
            factors.push(r.tangent_factor);
            yields.push(r.yield_stress);
        }
        s.advance(&m, &f, inc).unwrap();
        let mean = factors.iter().sum::<f64>() / 5.;
        let weighted = factors
            .iter()
            .zip(&quadrature)
            .map(|(f, q)| f * q.weight / 3.)
            .sum::<f64>();
        assert!((mean - weighted).abs() > 1e-3);
        assert!((s.plastic_factor[0] - mean).abs() < 1e-14);
        assert_eq!(s.plastic_factor[1], factors.into_iter().fold(1., f64::min));
        assert!((s.yield_stress - yields.iter().sum::<f64>() / 5.).abs() < 1e-12);
    }
    #[test]
    fn transverse_patch_and_elastic_unload_preserve_work() {
        let (m, f) = laws();
        let mut s = Section::default();
        let mut inc = input([0.; 3], [0.; 3]);
        inc.transverse = [1e-3, -2e-3];
        s.advance(&m, &f, inc).unwrap();
        let stiffness = 3. * 210000. / (2. * 1.3) * 5. / 6.;
        for d in 0..2 {
            assert!((s.transverse[d] - stiffness * inc.transverse[d]).abs() < 1e-12);
        }
        assert!(s.points.iter().all(|p| p.material.plastic_strain == 0.));
        assert!((s.work_per_area - 0.5 * stiffness * 5e-6).abs() < 1e-12);
        inc.transverse = inc.transverse.map(|v| -v);
        s.advance(&m, &f, inc).unwrap();
        assert!(s.transverse.iter().all(|v| v.abs() < 1e-12));
        assert!(s.work_per_area.abs() < 1e-12);
    }
    #[test]
    fn transverse_shear_uses_failure_multiplier_and_deletion() {
        let (m, f) = laws();
        let mut s = Section::default();
        for p in &mut s.points {
            p.failure.damage[0] = 0.5;
        }
        let mut inc = input([0.; 3], [0.; 3]);
        inc.transverse = [1e-3, 0.];
        s.advance(&m, &f, inc).unwrap();
        let expected = 0.5 * 3. * 210000. / (2. * 1.3) * 5. / 6. * 1e-3;
        assert!((s.transverse[0] - expected).abs() < 1e-12);
        inc.membrane = [0.5, 0., 0.];
        s.advance(&m, &f, inc).unwrap();
        assert!(s.deleted_at.is_some());
        assert_eq!(s.transverse, [0.; 2]);
        assert!(s.points.iter().all(|p| p.transverse == [0.; 2]));
    }
    #[test]
    fn membrane_patch_integrates_stress_and_thickness() {
        let (m, f) = laws();
        let mut s = Section::default();
        s.advance(&m, &f, input([1e-5, -3e-6, 0.], [0.; 3]))
            .unwrap();
        assert!((s.membrane[0] - 6.3).abs() < 1e-13);
        assert!(s.membrane[1].abs() < 1e-13);
        assert!(s.bending.iter().all(|v| v.abs() < 1e-13));
        assert!((s.thickness - (3. - 9e-6)).abs() < 1e-14);
        assert!((s.work_per_area - 0.5 * 6.3 * 1e-5).abs() < 1e-18);
    }
    #[test]
    fn bending_patch_recovers_exact_section_second_moment() {
        let (m, f) = laws();
        let mut s = Section::default();
        let k = 1e-5;
        s.advance(&m, &f, input([0.; 3], [k, -0.3 * k, 0.]))
            .unwrap();
        assert!((s.bending[0] - 210000. * 3_f64.powi(3) / 12. * k).abs() < 1e-13);
        assert!(s.bending[1].abs() < 1e-13);
        assert!(s.membrane.iter().all(|v| v.abs() < 1e-13));
        assert!((s.thickness - 3.).abs() < 1e-14);
        assert!((s.work_per_area - 0.5 * s.bending[0] * k).abs() < 1e-18);
    }
    #[test]
    fn deletion_uses_thickness_weights_not_failed_point_count() {
        let (m, f) = laws();
        let mut s = Section::default();
        // Four failed points including both surfaces represent only 75%.
        for i in [0, 1, 3, 4] {
            s.points[i].failure.failed_at = Some(0.);
            s.points[i].failure.damage[0] = 1.;
        }
        s.advance(&m, &f, input([0.; 3], [0.; 3])).unwrap();
        assert_eq!(s.failed_fraction, 0.75);
        assert!(s.deleted_at.is_none());
        s.points[2].failure.failed_at = Some(0.);
        s.points[2].failure.damage[0] = 1.;
        s.advance(&m, &f, input([0.; 3], [0.; 3])).unwrap();
        assert_eq!(s.failed_fraction, 1.);
        assert_eq!(s.deleted_at, Some(1e-7));
        assert_eq!(s.membrane, [0.; 3]);
    }
    #[test]
    fn full_original_mesh_allocates_and_updates_five_thousand_points() {
        let model = Model::original().unwrap();
        let (m, f) = laws();
        let mut sections = vec![Section::default(); model.shells.len()];
        for s in &mut sections {
            s.advance(&m, &f, input([0.; 3], [0.; 3])).unwrap();
            assert_eq!(s.work_per_area, 0.);
            assert_eq!(s.thickness, 3.);
            assert_eq!(s.failed_fraction, 0.);
        }
        assert_eq!(sections.iter().map(|s| s.points.len()).sum::<usize>(), 5000);
    }
    #[test]
    fn invalid_point_does_not_partially_commit_section() {
        let (m, f) = laws();
        let mut s = Section::default();
        s.points[4].material.stress[0] = f64::NAN;
        assert!(s.advance(&m, &f, input([1e-5, 0., 0.], [0.; 3])).is_err());
        assert_eq!(s.points[0].material.stress, [0.; 3]);
        assert_eq!(s.thickness, 3.);
    }
}
