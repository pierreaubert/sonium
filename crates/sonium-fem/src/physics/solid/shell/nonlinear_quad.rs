//! Energy-consistent corotational MITC4 shell elements.
//!
//! Retains the existing reference membrane, bending, shear and drilling
//! matrix, including reference corner warp. Forces differentiate its elastic
//! potential through the position-dependent frame. This small-strain elastic
//! model uses the same incremental rotation measure as the triangular form.

// Rust guideline compliant 2026-02-21

use super::mitc4::QuadShellStrain;
use super::{CorotationalShellForm, QuadShellElement};
use crate::forms::NonlinearElementForm;
use crate::physics::solid::composites::LaminateStiffness;

struct PreparedQuad {
    element: QuadShellElement,
    reference: [[f64; 3]; 4],
    stiffness: Vec<f64>,
    center: Option<super::crash::Q4CrashGeom>,
    curved: Option<super::curved_mitc4::CurvedMitc4>,
}

/// Corotational quadrilateral shell forces derived from the MITC4 elastic potential.
///
/// Reference matrices are cached and immutable. The complete force includes
/// derivatives of the current frame; its numerical tangent preserves those
/// terms. Physical mass and boundary conditions remain the caller's responsibility.
pub struct CorotationalQuadShellForm {
    elements: Vec<PreparedQuad>,
    n_dofs: usize,
}

impl CorotationalQuadShellForm {
    /// Prepare reference quadrilateral geometry and elastic stiffness.
    ///
    /// # Panics
    /// Panics for nonfinite/degenerate reference geometry or stiffness, or
    /// element DOFs outside the declared global vector.
    pub fn new(elements: Vec<QuadShellElement>, n_dofs: usize) -> Self {
        let elements = elements
            .into_iter()
            .map(|element| {
                let stiffness = element.stiffness_local_combined();
                (element, stiffness)
            })
            .collect();
        Self::prepare(elements, n_dofs, false)
    }

    /// Prepare shells with full isoparametric surface and nodal-director geometry.
    ///
    /// Uses covariant MITC4 shear interpolation and two-point thickness
    /// integration. The reference elastic potential retains corner warp;
    /// forces include derivatives of the moving corotational frame.
    ///
    /// # Errors
    /// Rejects invalid element geometry, section constants, shear correction,
    /// nonfinite frames, or DOFs outside the declared global vector.
    pub fn new_curved(
        elements: Vec<QuadShellElement>,
        n_dofs: usize,
        shear_correction: f64,
    ) -> Result<Self, super::crash::CrashError> {
        Self::new_curved_with_membrane_shear(
            elements,
            n_dofs,
            shear_correction,
            super::curved_mitc4::MembraneShear::Compatible,
        )
    }

    /// Prepare curved shells with a selected midsurface shear interpolation.
    ///
    /// Energy, forces, and strain observations use the same assumed-strain operator.
    ///
    /// # Errors
    /// Rejects invalid geometry, material, shear correction, frames, or global DOFs.
    pub fn new_curved_with_membrane_shear(
        elements: Vec<QuadShellElement>,
        n_dofs: usize,
        shear_correction: f64,
        membrane_shear: super::curved_mitc4::MembraneShear,
    ) -> Result<Self, super::crash::CrashError> {
        let mut entries = Vec::with_capacity(elements.len());
        let mut geometries = Vec::with_capacity(elements.len());
        for element in elements {
            if !element.area.is_finite()
                || element.area <= 0.
                || !element.rotation.iter().all(|v| v.is_finite())
                || element.global_dofs().iter().any(|&d| d >= n_dofs)
            {
                return Err(super::crash::CrashError::new(
                    "invalid curved corotational element",
                ));
            }
            let geometry = super::curved_mitc4::CurvedMitc4::new(std::array::from_fn(|n| {
                [
                    element.local_coords[n].0,
                    element.local_coords[n].1,
                    element.warp[n],
                ]
            }))?
            .with_membrane_shear(membrane_shear);
            let stiffness = geometry.stiffness(element.section, shear_correction)?;
            geometries.push(geometry);
            entries.push((element, stiffness));
        }
        let mut form = Self::prepare(entries, n_dofs, false);
        for (data, geometry) in form.elements.iter_mut().zip(geometries) {
            data.curved = Some(geometry);
        }
        Ok(form)
    }

    /// Prepare shells with laminate ABD matrices expressed in each element's
    /// reference local axes and transverse shear stiffness per unit length.
    ///
    /// Each section entry corresponds to one element. Geometry and mass still
    /// come from the elements; the supplied matrices replace their isotropic
    /// elastic stiffness, including membrane/bending coupling.
    ///
    /// # Panics
    /// Panics for mismatched section counts, nonpositive/nonfinite shear
    /// stiffness, or invalid geometry, matrix entries, or global DOFs.
    pub fn new_layered(
        elements: Vec<QuadShellElement>,
        sections: &[(LaminateStiffness, f64)],
        n_dofs: usize,
    ) -> Self {
        assert_eq!(elements.len(), sections.len());
        let elements = elements
            .into_iter()
            .zip(sections)
            .map(|(element, (abd, shear))| {
                assert!(shear.is_finite() && *shear > 0.0);
                let a = std::array::from_fn(|i| abd.a[i / 3][i % 3]);
                let b = std::array::from_fn(|i| abd.b[i / 3][i % 3]);
                let d = std::array::from_fn(|i| abd.d[i / 3][i % 3]);
                let stiffness = element.stiffness_local_combined_general(&a, &b, &d, *shear);
                (element, stiffness)
            })
            .collect();
        Self::prepare(elements, n_dofs, false)
    }

    /// Prepare unstabilized one-point laminate shells for explicit integration.
    ///
    /// Uses the crash-shell center operators and retains their hourglass null
    /// modes. Callers must supply the chosen hourglass/drilling forces separately.
    /// Section matrices are expressed in each reference element's local axes.
    ///
    /// # Panics
    /// Panics for mismatched section counts, degenerate geometry, invalid global
    /// DOFs, nonfinite section entries, or nonpositive shear stiffness.
    pub fn new_one_point_layered(
        elements: Vec<QuadShellElement>,
        sections: &[(LaminateStiffness, f64)],
        n_dofs: usize,
    ) -> Self {
        assert_eq!(elements.len(), sections.len());
        let elements = elements
            .into_iter()
            .zip(sections)
            .map(|(element, (abd, shear))| {
                let geometry = super::crash::Q4CrashGeom::from_quad(&element)
                    .expect("one-point shell requires valid geometry");
                let stiffness = geometry.laminate_stiffness(abd, *shear);
                (element, stiffness)
            })
            .collect();
        Self::prepare(elements, n_dofs, true)
    }

    fn prepare(
        elements: Vec<(QuadShellElement, Vec<f64>)>,
        n_dofs: usize,
        one_point: bool,
    ) -> Self {
        let elements = elements
            .into_iter()
            .map(|(element, mut stiffness)| {
                assert!(element.global_dofs().iter().all(|&dof| dof < n_dofs));
                assert!(element.area.is_finite() && element.area > 0.0);
                let reference = std::array::from_fn(|node| {
                    let (x, y) = element.local_coords[node];
                    let z = element.warp[node];
                    std::array::from_fn(|i| {
                        element.rotation[3 * i] * x
                            + element.rotation[3 * i + 1] * y
                            + element.rotation[3 * i + 2] * z
                    })
                });
                assert!(reference.iter().flatten().all(|v| v.is_finite()));
                assert!(stiffness.iter().all(|v| v.is_finite()));
                // The potential depends only on the symmetric material matrix.
                for i in 0..24 {
                    for j in 0..i {
                        let v = 0.5 * (stiffness[24 * i + j] + stiffness[24 * j + i]);
                        stiffness[24 * i + j] = v;
                        stiffness[24 * j + i] = v;
                    }
                }
                let center = one_point.then(|| {
                    super::crash::Q4CrashGeom::from_quad(&element)
                        .expect("one-point shell requires valid geometry")
                });
                PreparedQuad {
                    center,
                    curved: None,
                    element,
                    reference,
                    stiffness,
                }
            })
            .collect();
        Self { elements, n_dofs }
    }

    fn current_points(data: &PreparedQuad, u: &[f64; 24]) -> [[f64; 3]; 4] {
        std::array::from_fn(|node| {
            std::array::from_fn(|i| data.reference[node][i] + (u[6 * node + i] - u[i]))
        })
    }

    // Opposite-edge midpoint differences match QuadShellElement's frame.
    fn frame_triangle(points: &[[f64; 3]; 4]) -> [[f64; 3]; 3] {
        [
            [0.0; 3],
            std::array::from_fn(|i| {
                0.5 * (points[1][i] + points[2][i] - points[0][i] - points[3][i])
            }),
            std::array::from_fn(|i| {
                0.5 * (points[2][i] + points[3][i] - points[0][i] - points[1][i])
            }),
        ]
    }

    fn coordinates(data: &PreparedQuad, u: &[f64; 24]) -> ([f64; 24], [[f64; 3]; 4], [f64; 9]) {
        let points = Self::current_points(data, u);
        let rotation = CorotationalShellForm::deformed_rotation(&Self::frame_triangle(&points));
        let center: [f64; 3] =
            std::array::from_fn(|i| points.iter().map(|p| p[i]).sum::<f64>() / 4.0);
        let reference_center: [f64; 3] =
            std::array::from_fn(|i| data.reference.iter().map(|p| p[i]).sum::<f64>() / 4.0);
        let rigid =
            CorotationalShellForm::relative_rotation_vector(&data.element.rotation, &rotation);
        let relative =
            std::array::from_fn(|node| std::array::from_fn(|i| points[node][i] - center[i]));
        let mut q = [0.0; 24];
        for node in 0..4 {
            let current = CorotationalShellForm::global_to_local(&rotation, relative[node]);
            let reference = CorotationalShellForm::global_to_local(
                &data.element.rotation,
                std::array::from_fn(|i| data.reference[node][i] - reference_center[i]),
            );
            let theta = CorotationalShellForm::global_to_local(
                &rotation,
                [u[6 * node + 3], u[6 * node + 4], u[6 * node + 5]],
            );
            for i in 0..3 {
                q[6 * node + i] = current[i] - reference[i];
                q[6 * node + 3 + i] = theta[i] - rigid[i];
            }
        }
        (q, relative, rotation)
    }

    fn force_array(data: &PreparedQuad, u: &[f64; 24]) -> [f64; 24] {
        let (q, relative, rotation) = Self::coordinates(data, u);
        let local: [f64; 24] =
            std::array::from_fn(|i| (0..24).map(|j| data.stiffness[24 * i + j] * q[j]).sum());
        let frame = Self::frame_triangle(&Self::current_points(data, u));
        let mut result = [0.0; 24];
        for component in 0..3 {
            let a =
                CorotationalShellForm::deformed_rotation_variation(&frame, &rotation, 1, component);
            let b =
                CorotationalShellForm::deformed_rotation_variation(&frame, &rotation, 2, component);
            for node in 0..4 {
                let ca = [-0.5, 0.5, 0.5, -0.5][node];
                let cb = [-0.5, -0.5, 0.5, 0.5][node];
                let variation = std::array::from_fn(|i| ca * a[i] + cb * b[i]);
                let rigid = CorotationalShellForm::relative_rotation_vector(
                    &data.element.rotation,
                    &variation,
                );
                for other in 0..4 {
                    let frame_motion =
                        CorotationalShellForm::global_to_local(&variation, relative[other]);
                    let mut motion = [0.0; 3];
                    motion[component] = f64::from(node == other) - 0.25;
                    let direct = CorotationalShellForm::global_to_local(&rotation, motion);
                    let theta = CorotationalShellForm::global_to_local(
                        &variation,
                        [u[6 * other + 3], u[6 * other + 4], u[6 * other + 5]],
                    );
                    for i in 0..3 {
                        result[6 * node + component] += local[6 * other + i]
                            * (frame_motion[i] + direct[i])
                            + local[6 * other + 3 + i] * (theta[i] - rigid[i]);
                    }
                }
                for i in 0..3 {
                    result[6 * node + 3 + component] +=
                        rotation[3 * component + i] * local[6 * node + 3 + i];
                }
            }
        }
        result
    }

    fn force(data: &PreparedQuad, u: &[f64; 24]) -> Vec<f64> {
        Self::force_array(data, u).to_vec()
    }

    /// Assembles global internal forces into `forces` without per-step heap allocations.
    ///
    /// Uses Rayon across elements when `self.elements.len() >= 256` and multiple
    /// threads are active, scattering in element order for bitwise determinism.
    ///
    /// # Panics
    /// Panics if `forces.len() < self.n_dofs` or `elem_scratch.len() < self.elements.len()`.
    pub fn assemble_forces_into(
        &self,
        state: &[f64],
        elem_scratch: &mut [[f64; 24]],
        forces: &mut [f64],
    ) {
        use rayon::prelude::*;

        forces[..self.n_dofs].fill(0.0);
        let n_elems = self.elements.len();
        if n_elems >= 256 && rayon::current_num_threads() > 1 {
            elem_scratch[..n_elems]
                .par_iter_mut()
                .zip(self.elements.par_iter())
                .for_each(|(out, data)| {
                    let dofs = data.element.global_dofs();
                    let u: [f64; 24] = std::array::from_fn(|i| state[dofs[i]]);
                    *out = Self::force_array(data, &u);
                });
            for (data, fe) in self.elements.iter().zip(elem_scratch[..n_elems].iter()) {
                let dofs = data.element.global_dofs();
                for (local, &global) in dofs.iter().enumerate() {
                    forces[global] += fe[local];
                }
            }
        } else {
            for data in &self.elements {
                let dofs = data.element.global_dofs();
                let u: [f64; 24] = std::array::from_fn(|i| state[dofs[i]]);
                let fe = Self::force_array(data, &u);
                for (local, &global) in dofs.iter().enumerate() {
                    forces[global] += fe[local];
                }
            }
        }
    }

    /// Evaluate the corotated reference elastic potential of one element.
    ///
    /// # Panics
    /// Panics for an invalid element index or an insufficient global vector.
    pub fn element_strain_energy(&self, index: usize, state: &[f64]) -> f64 {
        let data = &self.elements[index];
        let dofs = data.element.global_dofs();
        let u = std::array::from_fn(|i| state[dofs[i]]);
        let (q, _, _) = Self::coordinates(data, &u);
        (0..24)
            .map(|i| {
                (0..24)
                    .map(|j| 0.5 * q[i] * data.stiffness[24 * i + j] * q[j])
                    .sum::<f64>()
            })
            .sum()
    }

    /// Recover membrane strain, curvature and assumed shear in the current
    /// corotated element frame. These are the physical strains of the elastic
    /// potential; drilling stabilization is excluded. Curved elements report
    /// the linear fit through their two thickness-point strains in pointwise
    /// tangent frames. Their full energy still integrates those strains directly;
    /// this fit is an observation, not an exact ABD energy decomposition. One-point elements return
    /// their constant center strains throughout the natural-coordinate domain.
    ///
    /// # Panics
    /// Panics for an invalid element index, insufficient/nonfinite state,
    /// degenerate current geometry, or natural coordinates outside `[-1, 1]`.
    pub fn element_strain(
        &self,
        index: usize,
        state: &[f64],
        xi: f64,
        eta: f64,
    ) -> QuadShellStrain {
        let data = &self.elements[index];
        let dofs = data.element.global_dofs();
        let u = std::array::from_fn(|i| state[dofs[i]]);
        let (q, _, _) = Self::coordinates(data, &u);
        if let Some(geometry) = &data.curved {
            // Fit the two thickness-point strains used by the potential.
            // This is an observation; energy uses the full curved operators.
            let h = data.element.section.thickness / (2. * 3_f64.sqrt());
            let lower = geometry
                .strain(&q, xi, eta, -h)
                .expect("valid curved shell query");
            let upper = geometry
                .strain(&q, xi, eta, h)
                .expect("valid curved shell query");
            return QuadShellStrain {
                membrane: std::array::from_fn(|i| 0.5 * (lower[i] + upper[i])),
                curvature: std::array::from_fn(|i| (upper[i] - lower[i]) / (2. * h)),
                shear: std::array::from_fn(|i| 0.5 * (lower[i + 3] + upper[i + 3])),
            };
        }
        if let Some(geometry) = &data.center {
            assert!((-1.0..=1.0).contains(&xi) && (-1.0..=1.0).contains(&eta));
            assert!(q.iter().all(|value| value.is_finite()));
            let mut result = QuadShellStrain {
                membrane: [0.0; 3],
                curvature: [0.0; 3],
                shear: [0.0; 2],
            };
            for node in 0..4 {
                for row in 0..3 {
                    for component in 0..2 {
                        result.membrane[row] += geometry.membrane_b[8 * row + 2 * node + component]
                            * q[6 * node + component];
                    }
                    for component in 0..3 {
                        result.curvature[row] += geometry.bending_b
                            [12 * row + 3 * node + component]
                            * q[6 * node + 2 + component];
                    }
                }
                for row in 0..2 {
                    for component in 0..3 {
                        result.shear[row] += geometry.shear_b[12 * row + 3 * node + component]
                            * q[6 * node + 2 + component];
                    }
                }
            }
            result
        } else {
            data.element.strain_local(&q, xi, eta)
        }
    }
}

impl NonlinearElementForm<f64> for CorotationalQuadShellForm {
    fn num_elements(&self) -> usize {
        self.elements.len()
    }
    fn num_local_dofs(&self, _: usize) -> usize {
        24
    }
    fn num_global_dofs(&self) -> usize {
        self.n_dofs
    }
    fn local_to_global(&self, index: usize) -> Vec<usize> {
        self.elements[index].element.global_dofs().to_vec()
    }
    fn element_residual(&self, index: usize, state: &[f64]) -> Vec<f64> {
        let data = &self.elements[index];
        let dofs = data.element.global_dofs();
        Self::force(data, &std::array::from_fn(|i| state[dofs[i]]))
    }
    fn element_tangent(&self, index: usize, state: &[f64]) -> Vec<f64> {
        let data = &self.elements[index];
        let dofs = data.element.global_dofs();
        let u: [f64; 24] = std::array::from_fn(|i| state[dofs[i]]);
        let mut result = vec![0.0; 24 * 24];
        for column in 0..24 {
            let h = 1e-7 * (1.0 + u[column].abs());
            let mut plus = u;
            let mut minus = u;
            plus[column] += h;
            minus[column] -= h;
            let a = Self::force(data, &plus);
            let b = Self::force(data, &minus);
            for row in 0..24 {
                result[24 * row + column] = (a[row] - b[row]) / (2.0 * h);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::super::ShellSection;
    use super::*;
    use crate::mesh::Point;

    #[test]
    fn curved_warped_force_matches_potential_and_translation_invariant_strains() {
        use super::super::curved_mitc4::MembraneShear;
        for mode in [MembraneShear::Compatible, MembraneShear::ElementConstant] {
            let form = CorotationalQuadShellForm::new_curved_with_membrane_shear(
                vec![element(true)],
                24,
                5. / 6.,
                mode,
            )
            .unwrap();
            let u = std::array::from_fn::<_, 24, _>(|i| 0.002 * (i as f64 + 0.3).sin());
            let force = form.element_residual(0, &u);
            let mut error = 0.;
            for i in 0..24 {
                let mut plus = u;
                let mut minus = u;
                plus[i] += 1e-7;
                minus[i] -= 1e-7;
                let gradient = (form.element_strain_energy(0, &plus)
                    - form.element_strain_energy(0, &minus))
                    / 2e-7;
                error += (gradient - force[i]).powi(2);
            }
            assert!(error.sqrt() / force.iter().map(|v| v * v).sum::<f64>().sqrt() < 2e-6);
            let before = form.element_strain(0, &u, 0.2, -0.3);
            let mut translated = u;
            for n in 0..4 {
                for d in 0..3 {
                    translated[6 * n + d] += [0.2, -0.3, 0.7][d];
                }
            }
            let after = form.element_strain(0, &translated, 0.2, -0.3);
            for (a, b) in before
                .membrane
                .into_iter()
                .chain(before.curvature)
                .chain(before.shear)
                .zip(
                    after
                        .membrane
                        .into_iter()
                        .chain(after.curvature)
                        .chain(after.shear),
                )
            {
                assert!((a - b).abs() < 1e-11);
            }
            assert!(CorotationalQuadShellForm::new_curved(vec![element(true)], 23, 1.).is_err());
        }
    }

    fn element(warp: bool) -> QuadShellElement {
        let p = [
            Point::new_3d(0.0, 0.0, 0.0),
            Point::new_3d(1.0, 0.0, 0.0),
            Point::new_3d(1.0, 0.8, if warp { 0.08 } else { 0.0 }),
            Point::new_3d(0.0, 0.8, 0.0),
        ];
        QuadShellElement::from_points_with_section(
            [0, 1, 2, 3],
            &p[0],
            &p[1],
            &p[2],
            &p[3],
            ShellSection::new(200e9, 0.3, 0.002, 7800.0),
        )
    }

    #[test]
    fn one_point_laminate_patch_and_null_modes() {
        let elem = element(false);
        let abd = LaminateStiffness {
            a: [[10.0, 2.0, 0.0], [2.0, 7.0, 0.0], [0.0, 0.0, 3.0]],
            b: [[0.2, 0.04, 0.0], [0.04, 0.1, 0.0], [0.0, 0.0, 0.05]],
            d: [[1.0, 0.1, 0.0], [0.1, 0.8, 0.0], [0.0, 0.0, 0.4]],
        };
        let area = elem.area;
        let mut u = [0.0; 24];
        for (node, &(x, _)) in elem.local_coords.iter().enumerate() {
            u[6 * node] = 0.02 * x;
            u[6 * node + 4] = 0.03 * x;
        }
        let form = CorotationalQuadShellForm::new_one_point_layered(vec![elem], &[(abd, 2.0)], 24);
        // Center shear vanishes. Constant membrane strain and curvature give
        // an analytical energy including the unsymmetric laminate coupling.
        let expected =
            0.5 * area * (10.0 * 0.02_f64.powi(2) + 2.0 * 0.2 * 0.02 * 0.03 + 0.03_f64.powi(2));
        assert!((form.element_strain_energy(0, &u) - expected).abs() < 1e-12);
        let strain = form.element_strain(0, &u, 0.6, -0.4);
        assert!((strain.membrane[0] - 0.02).abs() < 1e-12);
        assert!((strain.curvature[0] - 0.03).abs() < 1e-12);
        assert!(strain.shear.iter().all(|v| v.abs() < 1e-12));
        let forces = form.element_residual(0, &u);
        for i in 0..24 {
            let mut plus = u;
            let mut minus = u;
            plus[i] += 1e-7;
            minus[i] -= 1e-7;
            let gradient = (form.element_strain_energy(0, &plus)
                - form.element_strain_energy(0, &minus))
                / 2e-7;
            assert!((forces[i] - gradient).abs() < 1e-8);
        }
        // The API does not silently add isotropic stabilization to a laminate.
        let mut hourglass = [0.0; 24];
        for (node, sign) in [1.0, -1.0, 1.0, -1.0].into_iter().enumerate() {
            hourglass[6 * node] = 0.001 * sign;
        }
        assert!(form.element_strain_energy(0, &hourglass).abs() < 1e-20);
    }

    #[test]
    fn layered_quad_preserves_linear_limit_and_energy_gradient() {
        use crate::physics::solid::composites::{Laminate, OrthotropicPly};
        let ply = OrthotropicPly {
            e1: 131563.0,
            e2: 10581.0,
            g12: 5466.0,
            nu12: 0.345,
            thickness: 0.001,
            angle_rad: 0.0,
        };
        // An unsymmetric layup exercises nonzero membrane/bending coupling.
        let abd = Laminate {
            plies: vec![
                ply,
                OrthotropicPly {
                    angle_rad: 0.7,
                    ..ply
                },
            ],
        }
        .stiffness_abd();
        assert!(abd.b.iter().flatten().any(|v| v.abs() > 1e-6));
        let shear = (5.0 / 6.0) * 5466.0 * 0.002;
        let elem = element(false);
        let flatten = |m: [[f64; 3]; 3]| std::array::from_fn(|i| m[i / 3][i % 3]);
        let linear =
            elem.stiffness_global_general(&flatten(abd.a), &flatten(abd.b), &flatten(abd.d), shear);
        let form = CorotationalQuadShellForm::new_layered(vec![elem], &[(abd, shear)], 24);
        let tangent = form.element_tangent(0, &[0.0; 24]);
        let relative = tangent
            .iter()
            .zip(&linear)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / linear.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(relative < 2e-7, "layered linear limit {relative:e}");
        let mut u = [0.0; 24];
        u[6] = 0.001;
        u[14] = 0.002;
        u[10] = -0.003;
        let force = form.element_residual(0, &u);
        let mut error = 0.0;
        for i in 0..24 {
            let mut plus = u;
            let mut minus = u;
            plus[i] += 1e-7;
            minus[i] -= 1e-7;
            let gradient = (form.element_strain_energy(0, &plus)
                - form.element_strain_energy(0, &minus))
                / 2e-7;
            error += (gradient - force[i]).powi(2);
        }
        assert!(error.sqrt() / force.iter().map(|v| v * v).sum::<f64>().sqrt() < 2e-6);
        let strain = form.element_strain(0, &u, 0.0, 0.0);
        // A common translation must not change any recovered physical strain.
        for node in 0..4 {
            u[6 * node] += 1.2;
            u[6 * node + 1] -= 0.3;
            u[6 * node + 2] += 2.1;
        }
        let translated = form.element_strain(0, &u, 0.0, 0.0);
        for (a, b) in strain
            .membrane
            .into_iter()
            .chain(strain.curvature)
            .chain(strain.shear)
            .zip(
                translated
                    .membrane
                    .into_iter()
                    .chain(translated.curvature)
                    .chain(translated.shear),
            )
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn zero_state_and_linear_tangent_match_native_mitc4() {
        let elem = element(false);
        let linear = elem.stiffness_global();
        let form = CorotationalQuadShellForm::new(vec![elem], 24);
        let u = [0.0; 24];
        assert!(form.element_residual(0, &u).iter().all(|v| v.abs() < 1e-6));
        let tangent = form.element_tangent(0, &u);
        let error = tangent
            .iter()
            .zip(&linear)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / linear.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(error < 2e-7, "linear-limit relative error {error:e}");
    }

    #[test]
    fn warped_quad_force_matches_energy_gradient_and_symmetric_tangent() {
        let form = CorotationalQuadShellForm::new(vec![element(true)], 24);
        let mut u = [0.0; 24];
        u[6] = 0.015;
        u[13] = -0.01;
        u[2] = 0.05;
        u[20] = -0.02;
        u[3] = 0.1;
        u[10] = -0.08;
        let force = form.element_residual(0, &u);
        let derivative = (0..24)
            .map(|i| {
                let mut a = u;
                let mut b = u;
                let h = 1e-7;
                a[i] += h;
                b[i] -= h;
                (form.element_strain_energy(0, &a) - form.element_strain_energy(0, &b)) / (2.0 * h)
            })
            .collect::<Vec<_>>();
        let error = force
            .iter()
            .zip(&derivative)
            .map(|(f, d)| (f - d).powi(2))
            .sum::<f64>()
            .sqrt()
            / derivative.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(error < 2e-7, "virtual-work error {error:e}");
        let tangent = form.element_tangent(0, &u);
        let skew = (0..24)
            .flat_map(|i| (0..24).map(move |j| (i, j)))
            .map(|(i, j)| (tangent[24 * i + j] - tangent[24 * j + i]).powi(2))
            .sum::<f64>()
            .sqrt()
            / tangent.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(skew < 2e-7, "tangent asymmetry {skew:e}");
    }

    #[test]
    fn world_origin_and_rigid_translation_preserve_warped_quad_forces() {
        let original = element(true);
        let mut distant = original.clone();
        distant.origin = [1e12, -1e12, 1e12];
        let reference = CorotationalQuadShellForm::new(vec![original], 24);
        let distant = CorotationalQuadShellForm::new(vec![distant], 24);
        let mut u = [0.0; 24];
        u[6] = 1.0 / 128.0;
        u[13] = -1.0 / 64.0;
        u[20] = 1.0 / 256.0;
        u[10] = 1.0 / 128.0;
        let force = reference.element_residual(0, &u);
        assert!(force.iter().any(|v| v.abs() > 1.0));
        assert_eq!(distant.element_residual(0, &u), force);
        for node in 0..4 {
            for component in 0..3 {
                u[6 * node + component] += 1e8;
            }
        }
        assert_eq!(reference.element_residual(0, &u), force);
        assert_eq!(distant.element_residual(0, &u), force);
    }
}
