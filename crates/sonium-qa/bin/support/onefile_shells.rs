//! Native full-mesh shell force assembly for the original onefile crash model.
//!
//! This supplies the internal force operation only. Contacts, rigid constraints,
//! integration, observation and full-deck parity remain driver responsibilities.

// Rust guideline compliant 2026-02-21
use super::{State, shell_hourglass};
use sonium_fem::mesh::Point;
use sonium_fem::physics::solid::shell::crash::{
    DefShell, ElasticShearHook, HourglassParams, Q4CrashGeom, q4_crash_forces,
};
use sonium_fem::physics::solid::shell::{QuadShellElement, ShellSection};
use std::collections::BTreeMap;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

// Original /SHFRA/V4 selects CNVEC3 ISHFRAM=2, not the default V5
// symmetric bisector. Use a*|b|^2 + b×(a×b) before normalization.
fn original_geometry(corners: [[f64; 3]; 4], section: ShellSection) -> Result<Q4CrashGeom, String> {
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let normalize = |v: [f64; 3]| -> Result<[f64; 3], String> {
        let length = dot(v, v).sqrt();
        if !length.is_finite() || length <= 0. {
            return Err("degenerate original V4 shell frame".into());
        }
        Ok(v.map(|x| x / length))
    };
    let a = std::array::from_fn(|d| corners[1][d] - corners[0][d] + corners[2][d] - corners[3][d]);
    let b = std::array::from_fn(|d| corners[2][d] - corners[1][d] + corners[3][d] - corners[0][d]);
    let normal = cross(a, b);
    let correction = cross(b, normal);
    let b_squared = dot(b, b);
    let ex = normalize(std::array::from_fn(|d| a[d] * b_squared + correction[d]))?;
    let ez = normalize(normal)?;
    let ey = normalize(cross(ez, ex))?;
    let points = corners.map(|p| Point::new_3d(p[0], p[1], p[2]));
    let mut quad = QuadShellElement::from_points_with_section(
        [0, 1, 2, 3],
        &points[0],
        &points[1],
        &points[2],
        &points[3],
        section,
    );
    quad.rotation = [
        ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2],
    ];
    for (n, p) in corners.iter().enumerate() {
        let delta = std::array::from_fn(|d| p[d] - quad.origin[d]);
        quad.local_coords[n] = (dot(delta, ex), dot(delta, ey));
        quad.warp[n] = dot(delta, ez);
    }
    Q4CrashGeom::from_quad(&quad).map_err(|e| e.to_string())
}

// CDEFO3, IHBE<=1: correct membrane velocity differences for the preceding
// transverse motion. This copy is used only for strain and internal work;
// hourglass forces and actual nodal velocities retain the original values.
fn membrane_velocity(geom: &Q4CrashGeom, velocity: &[f64; 24], dt: f64) -> [f64; 24] {
    let mut corrected = *velocity;
    let vz13 = velocity[2] - velocity[14];
    let vz24 = velocity[8] - velocity[20];
    let px1 = geom.area * geom.membrane_b[0];
    let px2 = geom.area * geom.membrane_b[2];
    let py1 = geom.area * geom.membrane_b[9];
    let py2 = geom.area * geom.membrane_b[11];
    // Match the source's signed denominator floor (EM20).
    let floor = |x: f64| x.abs().max(1e-20).copysign(x);
    let a = 0.25 * dt * (vz13 - vz24).powi(2) / floor(py2 + py1);
    let b = 0.25 * dt * (vz13 + vz24).powi(2) / floor(px2 - px1);
    for (node, (dx, dy)) in [(-a, b), (a, b), (a, -b), (-a, -b)].into_iter().enumerate() {
        corrected[6 * node] += 0.5 * dx;
        corrected[6 * node + 1] += 0.5 * dy;
    }
    corrected
}

impl State {
    /// Advances shell material histories and assembles global restoring forces.
    ///
    /// Original card hourglass coefficients are applied separately from the
    /// core shell integration. All 768 elements participate, including nodes
    /// whose forces will subsequently be transferred to the rigid master.
    ///
    /// # Errors
    /// Rejects invalid time increments, geometry or nonfinite results. An error
    /// aborts the evolution; this mutating constitutive step is not retryable.
    pub fn shell_forces(&mut self, dt: f64) -> Result<BTreeMap<usize, [f64; 6]>, String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid onefile shell timestep".into());
        }
        let mut force: BTreeMap<_, _> = self.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        self.section_force.values_mut().for_each(|f| *f = [0.; 6]);
        let def = DefShell::explicit_defaults();
        // All three original property/material cards have these values.
        let thickness = 1.5;
        let density = 0.0079;
        let no_hg = HourglassParams {
            membrane_viscous: 0.,
            membrane_stiffness: 0.,
            bending_viscous: 0.,
            bending_stiffness: 0.,
            drilling: 0.,
            ..HourglassParams::default()
        };
        for (index, q) in self.model.quads.iter().enumerate() {
            let material = &self.materials[q.part - 1];
            let g = original_geometry(
                q.nodes.map(|n| self.position[&n]),
                ShellSection::new(
                    material.youngs_modulus,
                    material.poisson_ratio,
                    thickness,
                    density,
                ),
            )?;
            let axes = [g.ex, g.ey, g.ez];
            let mut u = [0.; 24];
            let mut v = [0.; 24];
            for (slot, n) in q.nodes.iter().enumerate() {
                let speed = self.velocity[n];
                let displacement =
                    std::array::from_fn(|d| self.position[n][d] - self.model.nodes[n][d]);
                for d in 0..3 {
                    u[6 * slot + d] = dot(axes[d], displacement);
                    v[6 * slot + d] = dot(axes[d], [speed[0], speed[1], speed[2]]);
                    v[6 * slot + 3 + d] = dot(axes[d], [speed[3], speed[4], speed[5]]);
                }
            }
            let old_plastic: Vec<_> = self.layers[index]
                .states
                .iter()
                .map(|state| {
                    let s = state.stress;
                    let q = (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                    (state.equiv_plastic_strain, q)
                })
                .collect();
            let strain_velocity = membrane_velocity(&g, &v, dt);
            let out = q4_crash_forces(
                &g,
                &mut self.layers[index],
                material,
                &def,
                &u,
                &strain_velocity,
                dt,
                &no_hg,
                &ElasticShearHook::new(material.shear_modulus()),
            )
            .map_err(|e| e.to_string())?;
            let factor = (5. / (18. * (1. + material.poisson_ratio))).sqrt();
            let diagonal_norm = 0.25
                * ((g.local[2].0 - g.local[0].0).powi(2)
                    + (g.local[2].1 - g.local[0].1).powi(2)
                    + (g.local[3].0 - g.local[1].0).powi(2)
                    + (g.local[3].1 - g.local[1].1).powi(2));
            // Original Hm=Hf=.01, Hr=1e-5, HELAS=.5, HVLIN=0.
            let km = 0.5 * material.youngs_modulus * 0.01 * thickness / 4.;
            let kw = 0.5 * material.youngs_modulus * 0.01 * factor * factor * thickness.powi(3)
                / (4. * diagonal_norm);
            let qm = density * 100. * 0.5 * 0.01 * thickness * g.area.sqrt() / 4.;
            let qw = density * 100. * 0.5 * 0.01 * thickness * thickness * factor / 4.;
            let qr = shell_hourglass::rotational_quadratic(density, 1e-5, thickness, g.area);
            let hg = self.hourglass[index].advance(&g, &v, dt, [km, km, kw], [qm, qm, qw, qr, qr]);
            let mut membrane = [0.; 3];
            let mut curvature = [0.; 3];
            let mut shear = [0.; 2];
            for node in 0..4 {
                for row in 0..3 {
                    membrane[row] += g.membrane_b[row * 8 + 2 * node] * strain_velocity[6 * node]
                        + g.membrane_b[row * 8 + 2 * node + 1] * strain_velocity[6 * node + 1];
                    for d in 0..3 {
                        curvature[row] +=
                            g.bending_b[row * 12 + 3 * node + d] * v[6 * node + 2 + d];
                    }
                }
                for (row, total) in shear.iter_mut().enumerate() {
                    for d in 0..3 {
                        *total += g.shear_b[row * 12 + 3 * node + d] * v[6 * node + 2 + d];
                    }
                }
            }
            let old = self.previous[index];
            // THCOQ exports EINT(:,1)=membrane+shear, EINT(:,2)=bending.
            // Preserve the existing total-energy arithmetic below.
            self.bending_energy[index] += 0.5
                * g.area
                * dt
                * (0..3)
                    .map(|i| (old.bending[i] + out.resultants.bending[i]) * curvature[i])
                    .sum::<f64>();
            self.internal_energy[index] += 0.5
                * g.area
                * dt
                * ((0..3)
                    .map(|i| {
                        (old.membrane[i] + out.resultants.membrane[i]) * membrane[i]
                            + (old.bending[i] + out.resultants.bending[i]) * curvature[i]
                    })
                    .sum::<f64>()
                    + (0..2)
                        .map(|i| (old.shear[i] + out.resultants.shear[i]) * shear[i])
                        .sum::<f64>());
            // MULAWC's reported WPLA uses trapezoidal equivalent stress, not
            // the final-stress J2 dissipation returned by the generic kernel.
            for ((state, point), (old_strain, old_q)) in self.layers[index]
                .states
                .iter()
                .zip(&self.layers[index].points)
                .zip(old_plastic)
            {
                let s = state.stress;
                let q = (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                self.plastic_work[index] += 0.5
                    * (old_q + q)
                    * (state.equiv_plastic_strain - old_strain)
                    * point.weight
                    * self.layers[index].thickness_scale
                    * g.area;
            }
            self.hourglass_work[index] +=
                dt * hg.forces.iter().zip(v).map(|(f, v)| f * v).sum::<f64>();
            self.previous[index] = out.resultants;
            for (slot, n) in q.nodes.iter().enumerate() {
                for block in [0, 3] {
                    for d in 0..3 {
                        let element_force = (0..3)
                            .map(|a| {
                                axes[a][d]
                                    * (out.forces[6 * slot + block + a]
                                        + hg.forces[6 * slot + block + a])
                            })
                            .sum::<f64>();
                        force.get_mut(n).unwrap()[block + d] -= element_force;
                        if self.section_elements.contains(&q.id)
                            && let Some(cut) = self.section_force.get_mut(n)
                        {
                            cut[block + d] += element_force;
                        }
                    }
                }
            }
        }
        if force
            .values()
            .flatten()
            .chain(&self.internal_energy)
            .chain(&self.plastic_work)
            .chain(&self.hourglass_work)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite onefile shell response".into());
        }
        Ok(force)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_v4_frame_uses_the_nonsymmetric_skew_formula() {
        let section = ShellSection::new(199355., 0.3, 1.5, 0.0079);
        let g = original_geometry(
            [[0., 0., 0.], [2., 0., 0.], [4., 2., 0.], [2., 2., 0.]],
            section,
        )
        .unwrap();
        let norm = 10_f64.sqrt();
        for (actual, expected) in g.ex.into_iter().zip([3. / norm, -1. / norm, 0.]) {
            assert!((actual - expected).abs() < 1e-14);
        }
        assert!(dot(g.ex, g.ey).abs() < 1e-14);
        assert_eq!(g.ez, [0., 0., 1.]);
        assert!((g.area - 4.).abs() < 1e-13);
    }

    #[test]
    fn transverse_affine_motion_has_source_membrane_correction() {
        let corners = [[-2., -3., 0.], [2., -3., 0.], [2., 3., 0.], [-2., 3., 0.]];
        let g = original_geometry(corners, ShellSection::new(199355., 0.3, 1.5, 0.0079)).unwrap();
        let mut v = [0.; 24];
        for (node, p) in corners.iter().enumerate() {
            v[6 * node + 2] = 2. * p[0] + 3. * p[1] + 7.;
            v[6 * node + 3] = 0.4;
        }
        for dt in [1e-4, 5e-5] {
            let corrected = membrane_velocity(&g, &v, dt);
            let rate: [f64; 3] = std::array::from_fn(|row| {
                (0..4)
                    .map(|n| {
                        g.membrane_b[row * 8 + 2 * n] * corrected[6 * n]
                            + g.membrane_b[row * 8 + 2 * n + 1] * corrected[6 * n + 1]
                    })
                    .sum()
            });
            for (actual, expected) in rate.into_iter().zip([-4. * dt, -9. * dt, 0.]) {
                assert!((actual - expected).abs() < 1e-14);
            }
            for n in 0..4 {
                assert_eq!(corrected[6 * n + 2..6 * n + 6], v[6 * n + 2..6 * n + 6]);
            }
        }
        for n in 0..4 {
            v[6 * n + 2] = 7.;
        }
        assert_eq!(membrane_velocity(&g, &v, 1e-4), v);
    }

    #[test]
    fn first_biaxial_yield_reports_trapezoidal_plastic_work() {
        let mut s = State::original().unwrap();
        for (&n, v) in &mut s.velocity {
            for d in 0..3 {
                v[d] = 0.2 * s.position[&n][d];
            }
        }
        s.shell_forces(0.01).unwrap();
        // Biaxial plane-stress strain .002 gives q_trial=E*.002/(1-nu).
        // Original explicit LAW2 projects to A=185.4 and dep=(q_trial-A)/E.
        // Initial q=0, so MULAWC's trapezoidal work is A*dep/2 per volume.
        let e = 199355.;
        let a = 185.4;
        let dep = (e * 0.002 / (1. - 0.3) - a) / e;
        let volume = s.model.shell_nodal_mass.values().sum::<f64>() / 0.0079;
        let expected = 0.5 * a * dep * volume;
        let actual = s.plastic_work.iter().sum::<f64>();
        assert!((actual - expected).abs() < 1e-10 * expected);
    }
    #[test]
    fn full_original_mesh_is_force_free_at_rest_and_under_uniform_translation() {
        let mut s = State::original().unwrap();
        assert!(
            s.shell_forces(1e-4)
                .unwrap()
                .values()
                .flatten()
                .all(|f| *f == 0.)
        );
        for v in s.velocity.values_mut() {
            *v = [0.3, -0.2, 0.1, 0., 0., 0.];
        }
        let f = s.shell_forces(1e-4).unwrap();
        assert!(f.values().flatten().all(|v| v.abs() < 1e-7));
    }
    #[test]
    fn full_mesh_affine_expansion_balances_force_and_elastic_work() {
        let mut s = State::original().unwrap();
        for (&n, v) in &mut s.velocity {
            for d in 0..3 {
                v[d] = 1e-4 * s.position[&n][d];
            }
        }
        let dt = 1e-4;
        let f = s.shell_forces(dt).unwrap();
        for d in 0..3 {
            assert!(f.values().map(|v| v[d]).sum::<f64>().abs() < 1e-7);
        }
        let work = -0.5
            * dt
            * f.iter()
                .map(|(n, f)| f.iter().zip(s.velocity[n]).map(|(f, v)| f * v).sum::<f64>())
                .sum::<f64>();
        let energy = s.internal_energy.iter().sum::<f64>();
        assert!(energy > 0.);
        assert!((energy - work).abs() < 1e-8 * energy);
    }
}
