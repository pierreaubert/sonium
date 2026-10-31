//! Discontinuous Galerkin assembly with interior facet integrals
//!
//! Combines cell integrals (from [`BilinearForm`]) and facet integrals
//! (from [`FacetBilinearForm`]) into a single global matrix suitable
//! for interior penalty and other DG methods.
//!
//! # Assembly structure
//!
//! ```text
//! A = Σ_K ∫_K (cell integrand) dx   +   Σ_F ∫_F (facet integrand) dS
//! ```
//!
//! The cell integrals are assembled via the standard element loop. The facet
//! integrals are assembled over interior facets, contributing to 2×2 blocks
//! coupling the DOFs of the two adjacent elements.

use crate::forms::{BilinearForm, FacetBilinearForm, LocalMatrix};
use crate::mesh::Mesh;
use crate::spaces::FunctionSpace;
use crate::spaces::dg::{InteriorFacet, build_interior_facets, element_diameter};

use super::triplet::TripletMatrix;

/// Assemble a DG system with cell + interior facet integrals.
///
/// - `cell_form`: [`BilinearForm`] for the cell (volume) integral Σ_K ∫_K ... dx
/// - `facet_form`: [`FacetBilinearForm`] for the interior facet integral Σ_F ∫_F ... dS
/// - `space`: a DG function space (element-local DOFs)
/// - `mesh`: the computational mesh
/// - `quad_order`: quadrature order for cell integrals
///
/// Interior facets are integrated with a Gauss rule whose
/// exactness degree is `max(2 * space_degree, quad_order)`, so
/// products of basis functions (penalty terms) and flux terms are
/// integrated exactly on affine facets at every polynomial degree.
/// The earlier single-point midpoint rule was exact only for
/// degree-1 integrands, silently under-integrating every facet
/// term of a P2+ (and most P1 flux) discretization. Facets that
/// are neither segments nor triangles keep the legacy centroid
/// rule; their `facet_area` is currently zero upstream, so they
/// contribute nothing either way.
pub fn assemble_dg<T, CF, FF, S>(
    cell_form: &CF,
    facet_form: &FF,
    space: &S,
    mesh: &Mesh,
    quad_order: usize,
) -> TripletMatrix<T>
where
    T: Copy + Default + std::ops::AddAssign + Send + Sync,
    CF: BilinearForm<T>,
    FF: FacetBilinearForm<T>,
    S: FunctionSpace,
{
    // 1. Cell integrals (standard element loop)
    let mut global = super::assemble_bilinear(cell_form, space, space, mesh, quad_order);

    // 2. Interior facet integrals
    let facets = build_interior_facets(mesh);
    let facet_exactness = (2 * space.polynomial_degree()).max(quad_order).max(1);

    for facet in &facets {
        assemble_single_facet(facet_form, space, mesh, facet, facet_exactness, &mut global);
    }

    global
}

/// Assemble the facet integral contribution for a single interior facet.
fn assemble_single_facet<T, FF, S>(
    form: &FF,
    space: &S,
    mesh: &Mesh,
    facet: &InteriorFacet,
    facet_exactness: usize,
    global: &mut TripletMatrix<T>,
) where
    T: Copy + Default + std::ops::AddAssign + Send + Sync,
    FF: FacetBilinearForm<T>,
    S: FunctionSpace,
{
    let dofs_plus = space.local_to_global(mesh, facet.elem_plus);
    let dofs_minus = space.local_to_global(mesh, facet.elem_minus);
    let n_plus = dofs_plus.len();
    let n_minus = dofs_minus.len();
    let n_max = n_plus.max(n_minus);

    // Compute h (average diameter of adjacent elements)
    let h =
        0.5 * (element_diameter(mesh, facet.elem_plus) + element_diameter(mesh, facet.elem_minus));

    // 2×2 block local matrices
    let mut block = [
        LocalMatrix::zeros(n_max), // (plus, plus)
        LocalMatrix::zeros(n_max), // (plus, minus)
        LocalMatrix::zeros(n_max), // (minus, plus)
        LocalMatrix::zeros(n_max), // (minus, minus)
    ];

    for (point, weight) in facet_quadrature_points(mesh, facet, facet_exactness) {
        let (xi_p, eta_p, zeta_p) =
            physical_to_reference(mesh, facet.elem_plus, point[0], point[1], point[2]);
        let (xi_m, eta_m, zeta_m) =
            physical_to_reference(mesh, facet.elem_minus, point[0], point[1], point[2]);

        let tab_plus = space.tabulate(mesh, facet.elem_plus, xi_p, eta_p, zeta_p);
        let tab_minus = space.tabulate(mesh, facet.elem_minus, xi_m, eta_m, zeta_m);

        form.integrate_facet(
            &tab_plus,
            &tab_plus,
            &tab_minus,
            &tab_minus,
            facet.normal,
            h,
            weight,
            &mut block,
        );
    }

    // Scatter blocks to global matrix
    // Block (plus, plus)
    for (i, &gi) in dofs_plus.iter().enumerate() {
        for (j, &gj) in dofs_plus.iter().enumerate() {
            let val = block[0].get(i, j);
            global.push(gi, gj, val);
        }
    }
    // Block (plus, minus)
    for (i, &gi) in dofs_plus.iter().enumerate() {
        for (j, &gj) in dofs_minus.iter().enumerate() {
            let val = block[1].get(i, j);
            global.push(gi, gj, val);
        }
    }
    // Block (minus, plus)
    for (i, &gi) in dofs_minus.iter().enumerate() {
        for (j, &gj) in dofs_plus.iter().enumerate() {
            let val = block[2].get(i, j);
            global.push(gi, gj, val);
        }
    }
    // Block (minus, minus)
    for (i, &gi) in dofs_minus.iter().enumerate() {
        for (j, &gj) in dofs_minus.iter().enumerate() {
            let val = block[3].get(i, j);
            global.push(gi, gj, val);
        }
    }
}

/// Physical-space quadrature points and weights for one facet.
///
/// - Segment facets (2 shared nodes): Gauss-Legendre with
///   `degree/2 + 1` points, exact for polynomials of degree
///   `>= exactness_degree` along the edge.
/// - Triangle facets (3 shared nodes): the Dunavant/Duffy rules
///   from [`crate::quadrature::gauss_triangle`] at the
///   requested exactness degree, mapped through the affine facet
///   parametrization (constant Jacobian ratio
///   `facet.area / reference area`).
/// - Anything else: the legacy single centroid point. These
///   facets currently carry zero area from `facet_area`, so the
///   fallback contributes nothing; it exists to keep the behaviour
///   explicit rather than silently dropping the facet.
fn facet_quadrature_points(
    mesh: &Mesh,
    facet: &InteriorFacet,
    exactness_degree: usize,
) -> Vec<([f64; 3], f64)> {
    match facet.shared_nodes.as_slice() {
        [a, b] => {
            let pa = &mesh.nodes[*a];
            let pb = &mesh.nodes[*b];
            let n_points = exactness_degree / 2 + 1;
            crate::quadrature::gauss_legendre_1d(n_points)
                .into_iter()
                .map(|point| {
                    let t = 0.5 * (point.xi() + 1.0);
                    (
                        [
                            pa.x + t * (pb.x - pa.x),
                            pa.y + t * (pb.y - pa.y),
                            pa.z + t * (pb.z - pa.z),
                        ],
                        facet.area * point.weight * 0.5,
                    )
                })
                .collect()
        }
        [a, b, c] => {
            let pa = &mesh.nodes[*a];
            let pb = &mesh.nodes[*b];
            let pc = &mesh.nodes[*c];
            crate::quadrature::gauss_triangle(exactness_degree)
                .into_iter()
                .map(|point| {
                    let (u, v) = (point.xi(), point.eta());
                    (
                        [
                            pa.x + u * (pb.x - pa.x) + v * (pc.x - pa.x),
                            pa.y + u * (pb.y - pa.y) + v * (pc.y - pa.y),
                            pa.z + u * (pb.z - pa.z) + v * (pc.z - pa.z),
                        ],
                        // Reference-triangle weights sum to its area
                        // 0.5; rescale onto the physical facet.
                        facet.area * point.weight * 2.0,
                    )
                })
                .collect()
        }
        _ => {
            let mut centroid = [0.0; 3];
            let n = facet.shared_nodes.len().max(1) as f64;
            for &node in &facet.shared_nodes {
                let p = &mesh.nodes[node];
                centroid[0] += p.x / n;
                centroid[1] += p.y / n;
                centroid[2] += p.z / n;
            }
            vec![(centroid, facet.area)]
        }
    }
}

/// Map a physical point to reference coordinates in an element.
///
/// Uses the inverse of the affine P1 map for simplices.
fn physical_to_reference(
    mesh: &Mesh,
    elem_idx: usize,
    px: f64,
    py: f64,
    pz: f64,
) -> (f64, f64, f64) {
    let elem = &mesh.elements[elem_idx];
    let verts = elem.vertices();

    match elem.element_type {
        crate::mesh::ElementType::Triangle => {
            let p0 = &mesh.nodes[verts[0]];
            let p1 = &mesh.nodes[verts[1]];
            let p2 = &mesh.nodes[verts[2]];

            // Solve: [p1-p0, p2-p0] [xi, eta]^T = p - p0
            let a = p1.x - p0.x;
            let b = p2.x - p0.x;
            let c = p1.y - p0.y;
            let d = p2.y - p0.y;
            let det = a * d - b * c;

            if det.abs() < 1e-30 {
                return (1.0 / 3.0, 1.0 / 3.0, 0.0); // degenerate, return centroid
            }

            let rx = px - p0.x;
            let ry = py - p0.y;
            let xi = (d * rx - b * ry) / det;
            let eta = (-c * rx + a * ry) / det;
            (xi, eta, 0.0)
        }
        crate::mesh::ElementType::Tetrahedron => {
            let p0 = &mesh.nodes[verts[0]];
            let p1 = &mesh.nodes[verts[1]];
            let p2 = &mesh.nodes[verts[2]];
            let p3 = &mesh.nodes[verts[3]];

            let t = [
                [p1.x - p0.x, p2.x - p0.x, p3.x - p0.x],
                [p1.y - p0.y, p2.y - p0.y, p3.y - p0.y],
                [p1.z - p0.z, p2.z - p0.z, p3.z - p0.z],
            ];
            let rhs = [px - p0.x, py - p0.y, pz - p0.z];

            let det = t[0][0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1])
                - t[0][1] * (t[1][0] * t[2][2] - t[1][2] * t[2][0])
                + t[0][2] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);

            if det.abs() < 1e-30 {
                return (0.25, 0.25, 0.25);
            }

            let inv = 1.0 / det;
            let xi = inv
                * (rhs[0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1])
                    - t[0][1] * (rhs[1] * t[2][2] - t[1][2] * rhs[2])
                    + t[0][2] * (rhs[1] * t[2][1] - t[1][1] * rhs[2]));
            let eta = inv
                * (t[0][0] * (rhs[1] * t[2][2] - t[1][2] * rhs[2])
                    - rhs[0] * (t[1][0] * t[2][2] - t[1][2] * t[2][0])
                    + t[0][2] * (t[1][0] * rhs[2] - rhs[1] * t[2][0]));
            let zeta = inv
                * (t[0][0] * (t[1][1] * rhs[2] - rhs[1] * t[2][1])
                    - t[0][1] * (t[1][0] * rhs[2] - rhs[1] * t[2][0])
                    + rhs[0] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]));
            (xi, eta, zeta)
        }
        _ => (0.5, 0.5, 0.0), // fallback for quads/hexes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forms::{LaplacianForm, LocalMatrix};
    use crate::spaces::BasisTabulation;

    /// Trivial facet form: penalty α/h × [[u]][[v]] (no averaging)
    struct PenaltyForm {
        alpha: f64,
    }

    impl FacetBilinearForm<f64> for PenaltyForm {
        fn integrate_facet(
            &self,
            test_plus: &BasisTabulation,
            _trial_plus: &BasisTabulation,
            test_minus: &BasisTabulation,
            _trial_minus: &BasisTabulation,
            _normal: [f64; 3],
            h: f64,
            weight: f64,
            block: &mut [LocalMatrix<f64>; 4],
        ) {
            let penalty = self.alpha / h * weight;
            let np = test_plus.n_dofs;
            let nm = test_minus.n_dofs;

            // [[u]][[v]] = (u⁺ - u⁻)(v⁺ - v⁻) produces 4 blocks:
            // (+,+) += penalty φ⁺_i φ⁺_j
            // (+,-) -= penalty φ⁺_i φ⁻_j
            // (-,+) -= penalty φ⁻_i φ⁺_j
            // (-,-) += penalty φ⁻_i φ⁻_j
            for i in 0..np {
                for j in 0..np {
                    block[0].add(i, j, penalty * test_plus.value(i) * test_plus.value(j));
                }
                for j in 0..nm {
                    block[1].add(i, j, -penalty * test_plus.value(i) * test_minus.value(j));
                }
            }
            for i in 0..nm {
                for j in 0..np {
                    block[2].add(i, j, -penalty * test_minus.value(i) * test_plus.value(j));
                }
                for j in 0..nm {
                    block[3].add(i, j, penalty * test_minus.value(i) * test_minus.value(j));
                }
            }
        }
    }

    #[test]
    fn test_assemble_dg_cell_only() {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;
        use crate::spaces::dg::DGSpace;

        let mesh = unit_square_triangles(2);
        let space = DGSpace::new(PolynomialDegree::P1);
        let n_dofs = space.num_global_dofs(&mesh);

        // Zero penalty → only cell integrals
        let result = assemble_dg(
            &LaplacianForm,
            &PenaltyForm { alpha: 0.0 },
            &space,
            &mesh,
            1,
        );
        assert_eq!(result.num_rows, n_dofs);
        assert!(result.nnz() > 0);
    }

    #[test]
    fn test_assemble_dg_with_penalty() {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;
        use crate::spaces::dg::DGSpace;

        let mesh = unit_square_triangles(2);
        let space = DGSpace::new(PolynomialDegree::P1);

        let cell_only = assemble_dg(
            &LaplacianForm,
            &PenaltyForm { alpha: 0.0 },
            &space,
            &mesh,
            1,
        );
        let with_pen = assemble_dg(
            &LaplacianForm,
            &PenaltyForm { alpha: 8.0 },
            &space,
            &mesh,
            1,
        );

        let cell_csr = cell_only.to_csr();
        let pen_csr = with_pen.to_csr();

        let cell_active = cell_csr.values.iter().filter(|&&v| v.abs() > 1e-12).count();
        let pen_active = pen_csr.values.iter().filter(|&&v| v.abs() > 1e-12).count();

        // Penalty adds more non-zero entries (off-diagonal coupling between elements)
        assert!(
            pen_active > cell_active,
            "Penalty should add active facet entries: {} vs {}",
            pen_active,
            cell_active
        );
    }

    struct ZeroCellForm;

    impl crate::forms::BilinearForm<f64> for ZeroCellForm {
        fn integrate_point(
            &self,
            _test: &BasisTabulation,
            _trial: &BasisTabulation,
            _weight: f64,
            _local_matrix: &mut LocalMatrix<f64>,
        ) {
        }
    }

    #[test]
    fn segment_facet_quadrature_integrates_monomials_exactly() {
        use crate::mesh::unit_square_triangles;
        use crate::spaces::dg::build_interior_facets;

        let mesh = unit_square_triangles(2);
        let facets = build_interior_facets(&mesh);
        let facet = facets
            .iter()
            .find(|facet| facet.shared_nodes.len() == 2)
            .expect("interior segment facet");
        let pa = &mesh.nodes[facet.shared_nodes[0]];
        let pb = &mesh.nodes[facet.shared_nodes[1]];
        let length_sq = (pb.x - pa.x).powi(2) + (pb.y - pa.y).powi(2) + (pb.z - pa.z).powi(2);

        // Exactness degree 5 must integrate t^k (k <= 5) along the
        // edge exactly, where t in [0, 1] parametrizes the segment.
        let points = facet_quadrature_points(&mesh, facet, 5);
        assert!(points.len() >= 3, "expected multi-point Gauss rule");
        for k in 0..=5 {
            let numeric: f64 = points
                .iter()
                .map(|(point, weight)| {
                    let t = ((point[0] - pa.x) * (pb.x - pa.x)
                        + (point[1] - pa.y) * (pb.y - pa.y)
                        + (point[2] - pa.z) * (pb.z - pa.z))
                        / length_sq;
                    weight * t.powi(k)
                })
                .sum();
            let analytic = facet.area / (k as f64 + 1.0);
            assert!(
                (numeric - analytic).abs() < 1e-12 * analytic.max(1.0),
                "monomial t^{k}: numeric {numeric} vs analytic {analytic}"
            );
        }
    }

    #[test]
    fn triangle_facet_quadrature_integrates_quadratics_exactly() {
        use crate::mesh::unit_cube_tetrahedra;
        use crate::spaces::dg::build_interior_facets;

        let mesh = unit_cube_tetrahedra(1);
        let facets = build_interior_facets(&mesh);
        let facet = facets
            .iter()
            .find(|facet| facet.shared_nodes.len() == 3)
            .expect("interior triangle facet");
        let xs: Vec<f64> = facet
            .shared_nodes
            .iter()
            .map(|&node| mesh.nodes[node].x)
            .collect();

        let points = facet_quadrature_points(&mesh, facet, 4);
        assert!(points.len() >= 6, "expected multi-point triangle rule");
        let total_weight: f64 = points.iter().map(|(_, weight)| weight).sum();
        assert!((total_weight - facet.area).abs() < 1e-12 * facet.area);

        // ∫_T x^2 dA = A/12 * (Σ x_i^2 + (Σ x_i)^2) for a triangle.
        let numeric: f64 = points
            .iter()
            .map(|(point, weight)| weight * point[0] * point[0])
            .sum();
        let analytic = facet.area / 12.0
            * (xs.iter().map(|x| x * x).sum::<f64>() + xs.iter().sum::<f64>().powi(2));
        assert!(
            (numeric - analytic).abs() < 1e-12 * analytic.max(1.0),
            "x^2 moment: numeric {numeric} vs analytic {analytic}"
        );
    }

    #[test]
    fn p2_penalty_energy_matches_overkill_quadrature() {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;
        use crate::spaces::dg::{DGSpace, build_interior_facets, element_diameter};

        // Regression: the legacy 1-point facet rule under-integrates
        // P2 penalty terms (integrand degree 4). The assembled
        // penalty energy of a discontinuous quadratic field must
        // match a 24-point overkill integration of the same jumps.
        let mesh = unit_square_triangles(2);
        let space = DGSpace::new(PolynomialDegree::P2);
        let alpha = 3.0;

        let assembled = assemble_dg(&ZeroCellForm, &PenaltyForm { alpha }, &space, &mesh, 1);
        let csr = assembled.to_csr();
        let n_dofs = space.num_global_dofs(&mesh);

        // Arbitrary deterministic coefficients: the jump integrand
        // is a degree-2p polynomial along each facet for *any*
        // coefficient vector, which is exactly what the legacy
        // 1-point rule could not integrate.
        let u: Vec<f64> = (0..n_dofs)
            .map(|dof| ((dof * 37 + 11) % 13) as f64 * 0.31 - 1.7)
            .collect();

        let mut energy = 0.0;
        for i in 0..n_dofs {
            let mut row_dot = 0.0;
            for j in csr.row_ptrs[i]..csr.row_ptrs[i + 1] {
                row_dot += csr.values[j] * u[csr.col_indices[j]];
            }
            energy += u[i] * row_dot;
        }

        // Overkill reference: alpha/h * sum_F int_F [[u]]^2 with a
        // 24-point Gauss-Legendre rule per segment facet.
        let overkill = crate::quadrature::gauss_legendre_1d(24);
        let mut reference = 0.0;
        for facet in build_interior_facets(&mesh) {
            let h = 0.5
                * (element_diameter(&mesh, facet.elem_plus)
                    + element_diameter(&mesh, facet.elem_minus));
            let pa = &mesh.nodes[facet.shared_nodes[0]];
            let pb = &mesh.nodes[facet.shared_nodes[1]];
            for point in &overkill {
                let t = 0.5 * (point.xi() + 1.0);
                let physical = [
                    pa.x + t * (pb.x - pa.x),
                    pa.y + t * (pb.y - pa.y),
                    pa.z + t * (pb.z - pa.z),
                ];
                let value = |elem_idx: usize| -> f64 {
                    let (xi, eta, zeta) = physical_to_reference(
                        &mesh,
                        elem_idx,
                        physical[0],
                        physical[1],
                        physical[2],
                    );
                    let tab = space.tabulate(&mesh, elem_idx, xi, eta, zeta);
                    space
                        .local_to_global(&mesh, elem_idx)
                        .iter()
                        .enumerate()
                        .map(|(local, &dof)| u[dof] * tab.value(local))
                        .sum()
                };
                let jump = value(facet.elem_plus) - value(facet.elem_minus);
                reference += alpha / h * (facet.area * point.weight * 0.5) * jump * jump;
            }
        }

        assert!(reference > 0.0, "field must actually jump somewhere");
        assert!(
            (energy - reference).abs() < 1e-9 * reference,
            "assembled penalty energy {energy} vs overkill {reference}"
        );
    }

    #[test]
    fn test_physical_to_reference_centroid() {
        use crate::mesh::unit_square_triangles;

        let mesh = unit_square_triangles(2);
        let verts = mesh.elements[0].vertices();
        let p0 = &mesh.nodes[verts[0]];
        let p1 = &mesh.nodes[verts[1]];
        let p2 = &mesh.nodes[verts[2]];

        // Physical centroid
        let cx = (p0.x + p1.x + p2.x) / 3.0;
        let cy = (p0.y + p1.y + p2.y) / 3.0;

        let (xi, eta, _) = physical_to_reference(&mesh, 0, cx, cy, 0.0);

        // Reference centroid of a triangle is (1/3, 1/3)
        assert!((xi - 1.0 / 3.0).abs() < 1e-10, "xi = {xi}");
        assert!((eta - 1.0 / 3.0).abs() < 1e-10, "eta = {eta}");
    }
}
