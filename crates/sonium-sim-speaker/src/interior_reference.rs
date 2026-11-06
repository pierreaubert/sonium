//! Finite reference-effort condensation without a bare-cavity inverse.
//!
//! The augmented equations are A p + iωρ B Q = 0 and R Q − Bᵀp = h.
//! Q is outward flow; R is a declared positive reference. Physical network
//! closure cancels R exactly. A dark undamped mode can still make the complete
//! physical problem nonunique and is not repaired by damping or projection.

// Rust guideline compliant 2026-02-21

use crate::interior_load::{InteriorFlowSource, InteriorLoadDiagnostics, prepare_discretization};
use num_complex::Complex64;
use sonium_sim_speaker_modeling::ProductInteriorMesh;
use sonium_solvers::{direct::SparseLuFactorization, sparse::CsrMatrix};
use sonium_speaker_contract::passive_result::InteriorReferenceMobility;
use std::collections::BTreeMap;

/// Reference-effort mobility and matching coherent pressure basis.
#[derive(Debug, Clone)]
pub struct InteriorReferenceOperator {
    areas_m2: Vec<f64>,
    resistance: Vec<f64>,
    mobility: Vec<Vec<Complex64>>,
    pressure: Vec<Vec<Complex64>>,
    mean_pressure: Vec<Complex64>,
    diagnostics: InteriorLoadDiagnostics,
}
impl InteriorReferenceOperator {
    /// Factor the complete pressure/flow block on one connected cavity.
    ///
    /// A missing reference selects ρc divided by each actual patch area. Custom
    /// references permit exact reference-choice invariance checks. Same geometry,
    /// P1/P2 integration and sparse/fill bounds as the inward-flow operator apply.
    ///
    /// # Errors
    /// Rejects invalid geometry/references, singular augmented systems, bounds,
    /// or failed original-equation, continuity, reciprocity and energy gates.
    pub fn build(
        interior: &ProductInteriorMesh,
        sources: &[InteriorFlowSource],
        frequency_hz: f64,
        rho: f64,
        c: f64,
        reference: Option<&[f64]>,
    ) -> Result<Self, String> {
        let d = prepare_discretization(interior, sources, frequency_hz, rho, c)?;
        let n = d.n;
        let ns = sources.len();
        let total = n + ns;
        let resistance = reference
            .map(<[f64]>::to_vec)
            .unwrap_or_else(|| d.areas_m2.iter().map(|a| rho * c / a).collect());
        if resistance.len() != ns || resistance.iter().any(|r| !r.is_finite() || *r <= 0.) {
            return Err(
                "reference resistance must be finite, positive and cover every source".into(),
            );
        }
        let mut rows = Vec::with_capacity(total + 1);
        let mut columns = Vec::new();
        let mut values = Vec::new();
        rows.push(0);
        for i in 0..n {
            for k in d.csr.row_ptrs[i]..d.csr.row_ptrs[i + 1] {
                columns.push(d.csr.col_indices[k]);
                values.push(d.csr.values[k]);
            }
            for j in 0..ns {
                if d.weights[j][i] != 0. {
                    columns.push(n + j);
                    values.push(Complex64::new(0., d.omega * rho * d.weights[j][i]));
                }
            }
            rows.push(values.len());
        }
        for (j, &r) in resistance.iter().enumerate() {
            for i in 0..n {
                if d.weights[j][i] != 0. {
                    columns.push(i);
                    values.push(Complex64::new(-d.weights[j][i], 0.));
                }
            }
            columns.push(n + j);
            values.push(Complex64::new(r, 0.));
            rows.push(values.len());
        }
        if values.len() > 2_500_000 || values.iter().any(|z| !z.is_finite()) {
            return Err("reference augmented sparse nonzero/finite budget exceeded".into());
        }
        let matrix = CsrMatrix::try_from_raw_parts(total, total, rows, columns, values)
            .map_err(|e| e.to_string())?;
        let symbolic = SparseLuFactorization::analyze_supernodal_with_column_perm(
            &matrix,
            sonium_solvers::direct::sparse_lu::nd_ordering(&matrix),
        )
        .map_err(|e| format!("reference symbolic analysis: {e}"))?;
        let factors =
            SparseLuFactorization::factorize_supernodal_with_symbolic(&matrix, &symbolic, 1.0)
                .map_err(|e| format!("reference augmented factorization: {e}"))?;
        if factors.factor_nonzeros() > 50_000_000 {
            return Err("reference sparse factor fill exceeds 50 million entries".into());
        }
        let mut pressure = Vec::new();
        let mut mean_pressure = Vec::new();
        let mut mobility = vec![vec![Complex64::default(); ns]; ns];
        let mut maximum_residual = 0.0_f64;
        let mut maximum_continuity = 0.0_f64;
        let mut corrections = 0;
        for j in 0..ns {
            let mut rhs = vec![Complex64::default(); total];
            rhs[n + j] = Complex64::new(1., 0.);
            let solved = factors
                .solve_refined(&matrix, &rhs, 1e-11, 3)
                .map_err(|e| format!("reference augmented solve: {e}"))?;
            corrections = corrections.max(solved.iterations);
            if solved.x.iter().any(|z| !z.is_finite()) {
                return Err("nonfinite reference solution".into());
            }
            let action = matrix.matvec(&solved.x);
            let residual = action
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt();
            maximum_residual = maximum_residual.max(residual);
            let p = solved.x[..n].to_vec();
            let q = &solved.x[n..];
            let integral: Complex64 = p.iter().zip(&d.volume_weights).map(|(p, w)| p * w).sum();
            let continuity = (Complex64::new(0., d.omega / (rho * c * c)) * integral
                + q.iter().copied().sum::<Complex64>())
            .norm()
                / (q.iter().map(|v| v.norm()).sum::<f64>() + 1.0 / resistance[j]);
            maximum_continuity = maximum_continuity.max(continuity);
            mean_pressure.push(integral / d.volume);
            for i in 0..ns {
                mobility[i][j] = q[i];
            }
            pressure.push(p);
        }
        let response = InteriorReferenceMobility {
            resistance_pa_s_per_m3: resistance.clone(),
            outward_mobility_m3_per_pa_s: mobility
                .iter()
                .map(|r| r.iter().map(|z| [z.re, z.im]).collect())
                .collect(),
            chamber_mean_pressure_per_effort: BTreeMap::new(),
        };
        let energy = response.validate(&vec!["local".into(); ns])?;
        let reciprocity = (0..ns)
            .flat_map(|i| (0..ns).map(move |j| (i, j)))
            .map(|(i, j)| {
                2.0 * (mobility[i][j] - mobility[j][i]).norm()
                    * resistance[i].sqrt()
                    * resistance[j].sqrt()
            })
            .fold(0., f64::max);
        let normalization = d
            .weights
            .iter()
            .map(|w| (w.iter().sum::<f64>() - 1.).abs())
            .fold(0., f64::max);
        if !maximum_residual.is_finite()
            || !maximum_continuity.is_finite()
            || maximum_residual > 1e-8
            || maximum_continuity > 1e-8
            || reciprocity > 1e-8
            || normalization > 1e-8
        {
            return Err(format!(
                "reference equation/continuity/reciprocity/normalization gate failed: {maximum_residual}, {maximum_continuity}, {reciprocity}, {normalization}"
            ));
        }
        Ok(Self {
            areas_m2: d.areas_m2,
            resistance,
            mobility,
            pressure,
            mean_pressure,
            diagnostics: InteriorLoadDiagnostics {
                frequency_hz,
                pressure_dofs: n,
                pressure_degree: if d.node_count == 4 { 1 } else { 2 },
                basis_kind: "unit_reference_effort_pa".into(),
                maximum_reference_energy_identity_error: Some(energy),
                linear_solver:
                    "complex augmented supernodal LU, nested dissection, strict partial pivoting"
                        .into(),
                helmholtz_nonzeros: matrix.nnz(),
                factor_nonzeros: factors.factor_nonzeros(),
                maximum_refinement_iterations: corrections,
                fluid_volume_m3: d.volume,
                maximum_relative_residual: maximum_residual,
                maximum_flow_normalization_error: normalization,
                relative_reciprocity_defect: reciprocity,
                maximum_continuity_error: maximum_continuity,
            },
        })
    }
    /// Actual integrated source areas in local source order.
    pub fn areas_m2(&self) -> &[f64] {
        &self.areas_m2
    }
    /// Positive reference resistances, canceled during physical network closure.
    pub fn resistance(&self) -> &[f64] {
        &self.resistance
    }
    /// Outward volume flow per reference effort.
    pub fn mobility(&self) -> &[Vec<Complex64>] {
        &self.mobility
    }
    /// Volume-average pressure per unit reference effort.
    pub fn mean_pressure_per_effort(&self) -> &[Complex64] {
        &self.mean_pressure
    }
    /// Raw augmented-basis checks without repair or projection.
    pub fn diagnostics(&self) -> &InteriorLoadDiagnostics {
        &self.diagnostics
    }
    /// Reconstruct coherent RMS pressure from solved reference efforts.
    ///
    /// # Errors
    /// Rejects mismatched/nonfinite efforts or nonfinite reconstructed pressure.
    pub fn pressure(&self, effort: &[Complex64]) -> Result<Vec<Complex64>, String> {
        if effort.len() != self.pressure.len() || effort.iter().any(|z| !z.is_finite()) {
            return Err("invalid reference efforts".into());
        }
        let values: Vec<_> = (0..self.diagnostics.pressure_dofs)
            .map(|i| {
                self.pressure
                    .iter()
                    .zip(effort)
                    .map(|(p, h)| p[i] * h)
                    .sum::<Complex64>()
            })
            .collect();
        if values.iter().any(|z| !z.is_finite()) {
            return Err("nonfinite reference pressure reconstruction".into());
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::mesh::{ElementType, Mesh, Point};
    use sonium_sim_speaker_modeling::{
        InteriorWall, ProductInteriorMeshDiagnostics, ProductInteriorPatch,
        ProductInteriorPatchKind,
    };
    fn tetrahedron() -> (ProductInteriorMesh, Vec<InteriorFlowSource>) {
        let mut mesh = Mesh::new(3);
        for p in [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
            mesh.add_node(Point::new_3d(p[0], p[1], p[2]));
        }
        mesh.add_element(ElementType::Tetrahedron, vec![0, 1, 2, 3]);
        mesh.detect_boundaries();
        let mut patches = Vec::new();
        for (i, face) in mesh.boundaries.iter_mut().enumerate() {
            let mut nodes = face.nodes.clone();
            nodes.sort_unstable();
            let source = nodes == [1, 2, 3];
            let kind = if source {
                ProductInteriorPatchKind::DriverRear { driver_index: 0 }
            } else {
                ProductInteriorPatchKind::RigidWall(
                    [
                        InteriorWall::Left,
                        InteriorWall::Right,
                        InteriorWall::Bottom,
                        InteriorWall::Back,
                    ][i],
                )
            };
            face.marker = i as i32;
            patches.push(ProductInteriorPatch {
                kind,
                marker: i as i32,
                boundary_faces: vec![i],
                area_m2: if source { 3.0_f64.sqrt() / 2. } else { 0.5 },
                canonical_normal_m: None,
            });
        }
        (
            ProductInteriorMesh {
                diagnostics: ProductInteriorMeshDiagnostics {
                    node_count: 4,
                    tetrahedron_count: 1,
                    boundary_face_count: 4,
                    fluid_volume_m3: 1. / 6.,
                    expected_box_volume_m3: 1.,
                    patch_area_m2: BTreeMap::new(),
                },
                mesh,
                patches,
                geometry_fingerprint: "analytic unit tetrahedron".into(),
            },
            vec![InteriorFlowSource {
                id: "piston".into(),
                patch: ProductInteriorPatchKind::DriverRear { driver_index: 0 },
            }],
        )
    }
    #[test]
    fn threefold_observable_pole_keeps_zero_mobility_and_finite_independent_efforts() {
        let mut mesh = Mesh::new(3);
        for p in [[1., 1., 1.], [-1., 1., -1.], [1., -1., -1.], [-1., -1., 1.]] {
            mesh.add_node(Point::new_3d(p[0], p[1], p[2]));
        }
        mesh.add_element(ElementType::Tetrahedron, vec![0, 1, 2, 3]);
        mesh.detect_boundaries();
        let mut patches = Vec::new();
        for (i, face) in mesh.boundaries.iter_mut().enumerate() {
            let omitted = (0..4).find(|j| !face.nodes.contains(j)).unwrap();
            let kind = if omitted < 3 {
                ProductInteriorPatchKind::DriverRear {
                    driver_index: omitted,
                }
            } else {
                ProductInteriorPatchKind::RigidWall(InteriorWall::Back)
            };
            face.marker = i as i32;
            patches.push(ProductInteriorPatch {
                kind,
                marker: i as i32,
                boundary_faces: vec![i],
                area_m2: 2. * 3.0_f64.sqrt(),
                canonical_normal_m: None,
            });
        }
        let interior = ProductInteriorMesh {
            mesh,
            patches,
            geometry_fingerprint: "analytic regular tetrahedron".into(),
            diagnostics: ProductInteriorMeshDiagnostics {
                node_count: 4,
                tetrahedron_count: 1,
                boundary_face_count: 4,
                fluid_volume_m3: 8. / 3.,
                expected_box_volume_m3: 8.,
                patch_area_m2: BTreeMap::new(),
            },
        };
        let sources: Vec<_> = (0..3)
            .map(|i| InteriorFlowSource {
                id: format!("face-{i}"),
                patch: ProductInteriorPatchKind::DriverRear { driver_index: i },
            })
            .collect();
        // All three zero-sum P1 eigenmodes have k²=5. These three source
        // faces span that eigenspace, giving G=0 and a unique finite p.
        let op = InteriorReferenceOperator::build(
            &interior,
            &sources,
            343. * 5.0_f64.sqrt() / std::f64::consts::TAU,
            1.204,
            343.,
            Some(&[1000., 10000., 100000.]),
        )
        .unwrap();
        assert!(op.mobility().iter().flatten().all(|g| g.norm() < 1e-12));
        for i in 0..3 {
            let mut h = vec![Complex64::default(); 3];
            h[i] = Complex64::new(1., 0.5);
            let p = op.pressure(&h).unwrap();
            for (j, value) in p.iter().enumerate() {
                let target = if j == i {
                    3. * h[i]
                } else if j == 3 {
                    -3. * h[i]
                } else {
                    Complex64::default()
                };
                assert!((*value - target).norm() < 1e-8);
            }
        }
    }

    #[test]
    fn observable_discrete_cavity_pole_has_finite_pressure_and_reference_invariant_closure() {
        let (mesh, sources) = tetrahedron();
        let rho = 1.204;
        let c = 343.;
        // Exact P1 simplex eigenvalue k²=80, coupled to face 123. The finite
        // unit-effort solution is [3,-1,-1,-1] Pa and zero outward flow.
        for ratio in [0.999, 1., 1.001] {
            let k = 80.0_f64.sqrt() * ratio;
            let f = c * k / std::f64::consts::TAU;
            let mut previous: Option<(Complex64, Vec<Complex64>)> = None;
            for r in [100., 10000., 1000000.] {
                let op = InteriorReferenceOperator::build(&mesh, &sources, f, rho, c, Some(&[r]))
                    .unwrap();
                assert!(
                    op.diagnostics()
                        .maximum_reference_energy_identity_error
                        .unwrap()
                        < 1e-10
                );
                let mobility = op.mobility()[0][0];
                if ratio == 1. {
                    let p = op.pressure(&[Complex64::new(1., 0.)]).unwrap();
                    for (p, expected) in p.iter().zip([3., -1., -1., -1.]) {
                        assert!((*p - expected).norm() < 1e-9);
                    }
                    assert!(mobility.norm() < 1e-12);
                } else {
                    let z = Complex64::new(
                        0.,
                        (std::f64::consts::TAU * f) * rho * (-6. / (k * k) + 10. / (80. - k * k)),
                    );
                    assert!((mobility - 1. / (r + z)).norm() / mobility.norm() < 1e-8);
                }
                let physical = Complex64::new(20000., 7000.);
                let force = Complex64::new(1., 0.5);
                let flow = mobility * force / (1. + mobility * (physical - r));
                let h = force - (physical - r) * flow;
                let pressure = op.pressure(&[h]).unwrap();
                if let Some((q, p)) = previous {
                    assert!((q - flow).norm() < 1e-11);
                    assert!(p.iter().zip(&pressure).all(|(a, b)| (a - b).norm() < 1e-8));
                }
                previous = Some((flow, pressure));
            }
        }
    }
}
