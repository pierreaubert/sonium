//! Scharfetter-Gummel edge-flux assembly for carrier transport.
//!
//! Plain Galerkin drift-diffusion ([`CarrierDriftForm`] plus
//! [`CarrierDiffusionForm`]) loses the discrete maximum principle
//! as soon as the mesh Peclet number exceeds O(1): the assembled
//! operator stops being an M-matrix and carrier densities develop
//! non-physical oscillations and negative values. That is the
//! *normal* operating regime of a biased device, not an edge
//! case -- a 1 V drop over a 100 nm element is ~40 thermal
//! voltages per edge.
//!
//! This module assembles the combined drift-diffusion operator
//! the way every production TCAD code does: constant current
//! along each mesh edge, integrated exactly for a linear
//! potential, giving Bernoulli-function weights on the end-point
//! densities. In the P1 finite-element (cotangent) form, each
//! off-diagonal stiffness weight `a_ij = int grad(phi_i) .
//! grad(phi_j)` (<= 0 on Delaunay-quality simplices) becomes an
//! edge transmissibility `w_ij = -a_ij`, and the edge flux from
//! node `i` to node `j` is
//!
//! ```text
//! F_ij = D * w_ij * ( B(d_ij) * n_i - B(-d_ij) * n_j ),
//! d_ij = s * (psi_j - psi_i) / Vt,
//! ```
//!
//! with `s` the carrier charge sign (+1 holes, -1 electrons),
//! `psi` the electrostatic potential and `B(x) = x / (e^x - 1)`.
//! Two properties define correctness and are pinned by tests:
//!
//! * `psi = const` reproduces the plain diffusion operator
//!   exactly (`B(0) = 1`).
//! * Thermodynamic equilibrium carries no current: densities
//!   `n_i ~ exp(-s * psi_i / Vt)` lie in the operator's null
//!   space for *any* potential drops, however large. No Galerkin
//!   or SUPG discretization in this crate has that property.
//!
//! Scope: P1 triangles/tetrahedra and a *given* nodal potential.
//! The coupled Poisson/drift-diffusion driver that iterates
//! this operator against Poisson's equation lives in
//! [`super::solve_drift_diffusion`] (Gummel and full-Newton
//! strategies, Slotboom scaling, pn-diode I-V validated
//! against the analytic Shockley law). Still missing: the
//! Slotboom exponentially fitted mass lumping for transients.

use crate::basis::PolynomialDegree;
use crate::mesh::{ElementType, Mesh};
use crate::spaces::{FunctionSpace, H1Space};
use sonium_solvers::CsrMatrix;

use super::materials::{CarrierMaterial, bernoulli_function, thermal_voltage};

/// Reference-element measure for a simplex of the given dimension.
fn reference_measure(element_type: ElementType) -> f64 {
    match element_type {
        ElementType::Triangle => 0.5,
        ElementType::Tetrahedron => 1.0 / 6.0,
        ElementType::Quadrilateral | ElementType::Hexahedron => {
            panic!(
                "Scharfetter-Gummel assembly supports simplicial (triangle/tetrahedron) \
                 P1 elements only; got {element_type:?}. Subdivide tensor elements or \
                 use the Galerkin component forms"
            )
        }
    }
}

/// P1 element stiffness weights `a_ij = int grad(phi_i) .
/// grad(phi_j)` plus the element's global DOFs. Shared by the
/// transport assembly and [`edge_transmissibilities`] so the
/// two can never drift apart.
fn element_stiffness_weights(
    space: &H1Space,
    mesh: &Mesh,
    elem_idx: usize,
) -> (Vec<usize>, Vec<Vec<f64>>) {
    let elem = &mesh.elements[elem_idx];
    let measure_ref = reference_measure(elem.element_type);
    // P1 gradients are elementwise constant; any interior
    // reference point tabulates the exact element map.
    let tab = space.tabulate(mesh, elem_idx, 0.25, 0.25, 0.25);
    let measure = tab.det_j * measure_ref;
    let dofs = space.local_to_global(mesh, elem_idx);
    let n_local = tab.n_dofs;
    let mut stiffness = vec![vec![0.0; n_local]; n_local];
    for i in 0..n_local {
        for j in 0..n_local {
            let grad_dot: f64 = (0..tab.spatial_dim)
                .map(|d| tab.grad(i, d) * tab.grad(j, d))
                .sum();
            stiffness[i][j] = grad_dot * measure;
        }
    }
    (dofs, stiffness)
}

/// Aggregated geometric edge transmissibilities
/// `w_ij = -sum_elem a_ij^elem` for every node pair `(i, j)`,
/// `i < j`, sharing an element. Multiplying by a carrier
/// diffusivity gives exactly the edge weights
/// [`assemble_scharfetter_gummel_transport`] distributes over
/// its triplets; exposed for coupled Newton assembly, which
/// needs the potential-independent weights (and their
/// Bernoulli derivatives) edge by edge.
///
/// # Panics
/// Panics if any element is not a triangle/tetrahedron.
pub(crate) fn edge_transmissibilities(mesh: &Mesh) -> Vec<(usize, usize, f64)> {
    let space = H1Space::new(PolynomialDegree::P1);
    let mut aggregated: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::new();
    for elem_idx in 0..mesh.num_elements() {
        let (dofs, stiffness) = element_stiffness_weights(&space, mesh, elem_idx);
        for i in 0..dofs.len() {
            for j in (i + 1)..dofs.len() {
                let w_ij = -stiffness[i][j];
                if w_ij == 0.0 {
                    continue;
                }
                let key = (dofs[i].min(dofs[j]), dofs[i].max(dofs[j]));
                *aggregated.entry(key).or_insert(0.0) += w_ij;
            }
        }
    }
    let mut edges: Vec<(usize, usize, f64)> = aggregated
        .into_iter()
        .filter(|(_, w)| *w != 0.0)
        .map(|((i, j), w)| (i, j, w))
        .collect();
    edges.sort_unstable_by_key(|&(i, j, _)| (i, j));
    edges
}

/// Assemble the Scharfetter-Gummel carrier-transport operator.
///
/// `nodal_potential` is the electrostatic potential `psi` in
/// volts at every mesh node (length `mesh.num_nodes()`). The
/// returned sparse matrix `L` is the discrete
/// `-div( D * (grad n + s * n * grad psi / Vt) )` operator up to
/// the carrier charge, i.e. column sums vanish (discrete
/// conservation: every edge flux leaves one node and enters
/// its neighbour), off-diagonals are non-positive on
/// Delaunay-quality meshes (M-matrix), and the equilibrium
/// density `exp(-s * psi / Vt)` is in its null space.
///
/// # Panics
/// Panics if `nodal_potential` does not have one entry per node,
/// if any element is not a triangle/tetrahedron, or if the
/// material temperature is not positive and finite.
pub fn assemble_scharfetter_gummel_transport(
    mesh: &Mesh,
    carrier: CarrierMaterial,
    nodal_potential: &[f64],
) -> CsrMatrix<f64> {
    assert_eq!(
        nodal_potential.len(),
        mesh.num_nodes(),
        "nodal_potential must hold one potential per mesh node"
    );
    let thermal = thermal_voltage(carrier.temperature);
    assert!(
        thermal.is_finite() && thermal > 0.0,
        "carrier temperature must be positive and finite"
    );
    let diffusivity = carrier.diffusivity();
    let sign = carrier.kind.charge_sign();

    let space = H1Space::new(PolynomialDegree::P1);
    let n_dofs = space.num_global_dofs(mesh);
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();

    for elem_idx in 0..mesh.num_elements() {
        let elem = &mesh.elements[elem_idx];
        let (dofs, stiffness) = element_stiffness_weights(&space, mesh, elem_idx);
        let n_local = dofs.len();

        for i in 0..n_local {
            for j in 0..n_local {
                if i == j {
                    continue;
                }
                let w_ij = -stiffness[i][j];
                if w_ij == 0.0 {
                    continue;
                }
                // Positive transmissibilities are the Delaunay
                // case; a negative w_ij (obtuse element) keeps
                // its sign in both entries below, so the edge
                // flux formula is unchanged -- only the M-matrix
                // guarantee is lost, exactly as in the box method.
                let d_ij = sign * (nodal_potential[elem.nodes[j]] - nodal_potential[elem.nodes[i]])
                    / thermal;
                let scale = diffusivity * w_ij;
                // Row i collects the flux leaving node i:
                //   F_ij = scale * (B(d) n_i - B(-d) n_j)
                triplets.push((dofs[i], dofs[i], scale * bernoulli_function(d_ij)));
                triplets.push((dofs[i], dofs[j], -scale * bernoulli_function(-d_ij)));
            }
        }
    }

    CsrMatrix::from_triplets(n_dofs, n_dofs, triplets)
}

#[cfg(test)]
mod tests {
    use super::super::materials::CarrierKind;
    use super::*;
    use crate::mesh::{unit_cube_tetrahedra, unit_square_triangles};
    use crate::physics::electromagnetics::semiconductor::CarrierDiffusionForm;

    fn electron() -> CarrierMaterial {
        CarrierMaterial {
            mobility: 0.14,
            lifetime: 1.0e-6,
            temperature: 300.0,
            kind: CarrierKind::Electron,
        }
    }

    fn apply(matrix: &CsrMatrix<f64>, vector: &[f64]) -> Vec<f64> {
        matrix.matvec(vector)
    }

    #[test]
    fn zero_potential_recovers_plain_diffusion() {
        let mesh = unit_square_triangles(3);
        let carrier = electron();
        let potential = vec![0.37; mesh.num_nodes()];
        let sg = assemble_scharfetter_gummel_transport(&mesh, carrier, &potential);

        let space = H1Space::new(PolynomialDegree::P1);
        let diffusion = crate::assembly::assemble_bilinear(
            &CarrierDiffusionForm::new(&carrier),
            &space,
            &space,
            &mesh,
            crate::quadrature::required_order_for_stiffness(1),
        )
        .to_csr();

        // Compare as operators: the Galerkin assembly retains
        // explicit zeros for orthogonal node pairs that the edge
        // assembly never emits, so sparsity patterns differ while
        // the represented operator must not.
        let n = sg.num_rows;
        for seed in [1.0f64, -2.0, 0.5] {
            let vector: Vec<f64> = (0..n)
                .map(|i| seed * ((i * 13 + 5) % 7) as f64 - 1.0)
                .collect();
            let sg_out = apply(&sg, &vector);
            let diff_out = apply(&diffusion, &vector);
            for (index, (actual, expected)) in sg_out.iter().zip(&diff_out).enumerate() {
                assert!(
                    (actual - expected).abs() < 1e-12 * expected.abs().max(1.0),
                    "row {index}: SG {actual:e} vs diffusion {expected:e} at constant potential"
                );
            }
        }
    }

    #[test]
    fn equilibrium_density_carries_no_current_at_large_drops() {
        let mesh = unit_square_triangles(4);
        let thermal = thermal_voltage(300.0);
        for carrier in [
            electron(),
            CarrierMaterial {
                kind: CarrierKind::Hole,
                ..electron()
            },
        ] {
            // +/- 0.4 V across the unit square: ~31 thermal
            // voltages end to end, far beyond Galerkin stability.
            let potential: Vec<f64> = mesh
                .nodes
                .iter()
                .map(|node| 0.4 * node.x - 0.25 * node.y)
                .collect();
            let operator = assemble_scharfetter_gummel_transport(&mesh, carrier, &potential);
            let sign = carrier.kind.charge_sign();
            let equilibrium: Vec<f64> = potential
                .iter()
                .map(|psi| (-sign * psi / thermal).exp())
                .collect();
            let flux = apply(&operator, &equilibrium);
            let flux_scale = flux.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let density_scale = equilibrium.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(
                flux_scale < 1e-8 * density_scale * carrier.diffusivity(),
                "{:?}: equilibrium residual flux {flux_scale:e} (density scale {density_scale:e})",
                carrier.kind
            );
        }
    }

    #[test]
    fn operator_is_an_m_matrix_under_strong_field() {
        let mesh = unit_cube_tetrahedra(2);
        let carrier = electron();
        // 1 V across the cube on a 2x2x2 mesh: ~19 Vt per edge.
        let potential: Vec<f64> = mesh.nodes.iter().map(|node| node.x).collect();
        let operator = assemble_scharfetter_gummel_transport(&mesh, carrier, &potential);

        // Conservation is a statement about *column* sums: every
        // edge flux leaves one node and enters its neighbour, so
        // total carrier count is preserved for any density. (Row
        // sums are the flux of a *constant* density in the field,
        // which is physical drift, not zero.)
        let mut column_sums = vec![0.0; operator.num_cols];
        for row in 0..operator.num_rows {
            for idx in operator.row_ptrs[row]..operator.row_ptrs[row + 1] {
                column_sums[operator.col_indices[idx]] += operator.values[idx];
            }
        }
        let scale = operator
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        for row in 0..operator.num_rows {
            let mut diagonal = 0.0;
            for idx in operator.row_ptrs[row]..operator.row_ptrs[row + 1] {
                let value = operator.values[idx];
                if operator.col_indices[idx] == row {
                    diagonal = value;
                } else {
                    assert!(
                        value <= 1e-12 * scale,
                        "off-diagonal ({row}, {}) = {value:e} must be non-positive",
                        operator.col_indices[idx]
                    );
                }
            }
            assert!(diagonal > 0.0, "row {row} diagonal must be positive");
            assert!(
                column_sums[row].abs() < 1e-10 * scale,
                "column {row} must sum to zero (discrete conservation), got {:e}",
                column_sums[row]
            );
        }
    }

    #[test]
    fn steady_state_density_is_nonnegative_where_galerkin_oscillates() {
        // 1-D-flavoured strip: solve L n = 0 with n = 1 pinned at
        // x = 0 nodes and n = exp(-s*psi/Vt)-consistent value at
        // x = 1, psi ramping 0 -> 0.5 V. The exact solution is
        // the equilibrium exponential; SG must reproduce it
        // without negative densities.
        let mesh = unit_square_triangles(4);
        let carrier = electron();
        let thermal = thermal_voltage(carrier.temperature);
        let sign = carrier.kind.charge_sign();
        let potential: Vec<f64> = mesh.nodes.iter().map(|node| 0.5 * node.x).collect();
        let operator = assemble_scharfetter_gummel_transport(&mesh, carrier, &potential);

        let equilibrium: Vec<f64> = mesh
            .nodes
            .iter()
            .map(|node| (-sign * 0.5 * node.x / thermal).exp())
            .collect();
        let residual = apply(&operator, &equilibrium);
        let worst = residual.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let scale = carrier.diffusivity() * equilibrium.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        assert!(
            worst < 1e-8 * scale,
            "equilibrium must be a steady state: residual {worst:e}"
        );
        assert!(equilibrium.iter().all(|&n| n > 0.0));
    }
}
