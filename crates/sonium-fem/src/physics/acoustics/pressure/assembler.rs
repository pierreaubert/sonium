//! Acoustics-specific assembler for efficient frequency sweeps
//!
//! Wraps [`PrebakedAssembler<2>`] with acoustics-oriented convenience methods.
//! Component 0 = stiffness (K), component 1 = mass (M).
//! Assembles the Helmholtz system `A = K - k^2 M` at O(nnz) per frequency.

use crate::assembly::TripletMatrix;
use crate::assembly::prebaked::PrebakedAssembler;
use crate::basis::PolynomialDegree;
use crate::forms::{LaplacianForm, MassForm};
use crate::mesh::{ElementType, Mesh, MeshTopology};
use crate::spaces::H1Space;
use num_complex::Complex64;
use sonium_solvers::CsrMatrix;
use std::collections::HashMap;

use super::viscothermal::EquivalentFluid;

/// Type alias for the acoustics pre-baked assembler (stiffness + mass).
pub type AcousticsAssembler = PrebakedAssembler<2>;

/// Build an [`AcousticsAssembler`] from a mesh and polynomial degree.
///
/// Assembles the stiffness and mass matrices using the generic assembler,
/// then pre-bakes them into a shared CSR sparsity pattern.
pub fn build_acoustics_assembler(mesh: &Mesh, degree: PolynomialDegree) -> AcousticsAssembler {
    let space = H1Space::new(degree);
    let quad_stiffness = crate::quadrature::required_order_for_stiffness(degree.degree());
    let quad_mass = crate::quadrature::required_order_for_mass(degree.degree());

    let stiffness: TripletMatrix<f64> =
        crate::assembly::assemble_bilinear(&LaplacianForm, &space, &space, mesh, quad_stiffness);
    let mass: TripletMatrix<f64> =
        crate::assembly::assemble_bilinear(&MassForm, &space, &space, mesh, quad_mass);

    PrebakedAssembler::from_triplets([stiffness, mass], &[])
}

/// Build an [`AcousticsAssembler`] with boundary mass matrices.
///
/// `boundary_tags` specifies which boundary markers to include.
/// Each boundary mass matrix integrates `integral_Gamma phi_i phi_j dGamma`
/// on the boundary faces with that marker.
pub fn build_acoustics_assembler_with_boundaries(
    mesh: &Mesh,
    degree: PolynomialDegree,
    boundary_tags: &[i32],
) -> AcousticsAssembler {
    let space = H1Space::new(degree);
    let quad_stiffness = crate::quadrature::required_order_for_stiffness(degree.degree());
    let quad_mass = crate::quadrature::required_order_for_mass(degree.degree());

    let stiffness =
        crate::assembly::assemble_bilinear(&LaplacianForm, &space, &space, mesh, quad_stiffness);
    let mass = crate::assembly::assemble_bilinear(&MassForm, &space, &space, mesh, quad_mass);

    let quadratic_tetrahedra = degree == PolynomialDegree::P2
        && mesh.elements.iter().all(|element| {
            element.element_type == ElementType::Tetrahedron && element.nodes.len() == 4
        });
    let quadratic_topology = quadratic_tetrahedra.then(|| MeshTopology::build(mesh));
    let mut boundary_triplets = Vec::new();
    for &tag in boundary_tags {
        if let Some(topology) = &quadratic_topology {
            let triplet = assemble_quadratic_tetrahedron_boundary_mass(mesh, topology, tag);
            if !triplet.values.is_empty() {
                boundary_triplets.push((tag as usize, triplet));
            }
        } else {
            // The legacy surface builder covers P1 traces.
            let b_mass = crate::assembly::assemble_boundary_mass(mesh, degree, tag);
            if b_mass.nnz() == 0 {
                continue;
            }
            let triplet = TripletMatrix {
                rows: b_mass.rows,
                cols: b_mass.cols,
                values: b_mass.values,
                num_rows: b_mass.dim,
                num_cols: b_mass.dim,
            };
            boundary_triplets.push((tag as usize, triplet));
        }
    }

    PrebakedAssembler::from_triplets([stiffness, mass], &boundary_triplets)
}

/// Assemble the exact six-node triangle mass matrix for affine P2 tetrahedra.
fn assemble_quadratic_tetrahedron_boundary_mass(
    mesh: &Mesh,
    topology: &MeshTopology,
    marker: i32,
) -> TripletMatrix<f64> {
    // Rows follow [vertices 0,1,2; edges 0-1,1-2,2-0].
    const MASS: [[f64; 6]; 6] = [
        [6.0, -1.0, -1.0, 0.0, -4.0, 0.0],
        [-1.0, 6.0, -1.0, 0.0, 0.0, -4.0],
        [-1.0, -1.0, 6.0, -4.0, 0.0, 0.0],
        [0.0, 0.0, -4.0, 32.0, 16.0, 16.0],
        [-4.0, 0.0, 0.0, 16.0, 32.0, 16.0],
        [0.0, -4.0, 0.0, 16.0, 16.0, 32.0],
    ];
    let n_dofs = mesh.num_nodes() + topology.num_edges();
    let mut matrix = TripletMatrix::new(n_dofs, n_dofs);
    for face in mesh.boundaries.iter().filter(|face| face.marker == marker) {
        let [a, b, c] = <[usize; 3]>::try_from(face.nodes.as_slice())
            .expect("quadratic tetrahedron boundary must be triangular");
        let edge_dof = |left: usize, right: usize| {
            let key = (left.min(right), left.max(right));
            mesh.num_nodes() + topology.edge_map[&key]
        };
        let dofs = [a, b, c, edge_dof(a, b), edge_dof(b, c), edge_dof(c, a)];
        let [pa, pb, pc] = [mesh.nodes[a], mesh.nodes[b], mesh.nodes[c]];
        let u = [pb.x - pa.x, pb.y - pa.y, pb.z - pa.z];
        let v = [pc.x - pa.x, pc.y - pa.y, pc.z - pa.z];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let area = 0.5 * cross.iter().map(|value| value * value).sum::<f64>().sqrt();
        for (local_row, &row) in dofs.iter().enumerate() {
            for (local_col, &col) in dofs.iter().enumerate() {
                if MASS[local_row][local_col] != 0.0 {
                    matrix.push(row, col, area * MASS[local_row][local_col] / 180.0);
                }
            }
        }
    }
    matrix
}

/// Extension methods for the acoustics assembler.
pub trait AcousticsAssemblerExt {
    /// Assemble the Helmholtz system `A = K - k^2 M` at the given wavenumber.
    fn assemble_helmholtz(
        &self,
        k: Complex64,
        boundary_coeffs: &HashMap<usize, Complex64>,
    ) -> CsrMatrix<Complex64>;

    /// Assemble the shifted-Laplacian preconditioner `P = K + (alpha + i*beta) M`.
    fn assemble_shifted_laplacian(&self, alpha: f64, beta: f64) -> CsrMatrix<Complex64>;

    /// Assemble a real-valued combination `result = k_coeff * K + m_coeff * M`.
    /// Used by WaveHoltz for time-stepping matrices.
    fn assemble_real_combination(&self, k_coeff: f64, m_coeff: f64) -> CsrMatrix<f64>;

    /// Assemble the viscothermal Helmholtz system using the equivalent fluid model.
    ///
    /// For spatially uniform fluid properties:
    /// `A = (1/ρ_eff(ω)) K − (ω²/K_eff(ω)) M + boundary terms`
    ///
    /// The boundary coefficients can include thermal BLI wall admittance
    /// (see [`thermal_wall_admittance`](super::thermal_wall_admittance)) or
    /// any other impedance condition.
    fn assemble_viscothermal(
        &self,
        equivalent_fluid: &EquivalentFluid,
        omega: f64,
        boundary_coeffs: &HashMap<usize, Complex64>,
    ) -> CsrMatrix<Complex64>;
}

impl AcousticsAssemblerExt for AcousticsAssembler {
    fn assemble_helmholtz(
        &self,
        k: Complex64,
        boundary_coeffs: &HashMap<usize, Complex64>,
    ) -> CsrMatrix<Complex64> {
        let k_sq = k * k;
        self.assemble_complex(&[Complex64::new(1.0, 0.0), -k_sq], boundary_coeffs)
    }

    fn assemble_shifted_laplacian(&self, alpha: f64, beta: f64) -> CsrMatrix<Complex64> {
        self.assemble_complex(
            &[Complex64::new(1.0, 0.0), Complex64::new(alpha, beta)],
            &HashMap::new(),
        )
    }

    fn assemble_real_combination(&self, k_coeff: f64, m_coeff: f64) -> CsrMatrix<f64> {
        self.assemble_real(&[k_coeff, m_coeff])
    }

    fn assemble_viscothermal(
        &self,
        equivalent_fluid: &EquivalentFluid,
        omega: f64,
        boundary_coeffs: &HashMap<usize, Complex64>,
    ) -> CsrMatrix<Complex64> {
        let coeffs = equivalent_fluid.prebaked_coefficients(omega);
        self.assemble_complex(&coeffs, boundary_coeffs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{unit_cube_tetrahedra, unit_square_triangles};

    #[test]
    fn test_build_acoustics_assembler() {
        let mesh = unit_square_triangles(4);
        let assembler = build_acoustics_assembler(&mesh, PolynomialDegree::P1);

        assert!(assembler.nnz() > 0);
        assert_eq!(assembler.num_rows, mesh.num_nodes());
    }

    #[test]
    fn test_assemble_helmholtz_at_k0_is_laplacian() {
        let mesh = unit_square_triangles(4);
        let assembler = build_acoustics_assembler(&mesh, PolynomialDegree::P1);

        let k = Complex64::new(0.0, 0.0);
        let csr = assembler.assemble_helmholtz(k, &HashMap::new());

        // At k=0: A = K. Row sums of Laplacian should be ~0.
        for i in 0..csr.num_rows {
            let row_sum: Complex64 = csr.row_entries(i).map(|(_, v)| v).sum();
            assert!(
                row_sum.norm() < 1e-10,
                "Row {i} sum = {row_sum}, expected ~0"
            );
        }
    }

    #[test]
    fn test_real_combination() {
        let mesh = unit_square_triangles(4);
        let assembler = build_acoustics_assembler(&mesh, PolynomialDegree::P1);

        // K + M (both positive, so diagonal should be positive)
        let csr = assembler.assemble_real_combination(1.0, 1.0);
        for i in 0..csr.num_rows {
            let diag = csr.row_entries(i).find(|(j, _)| *j == i).map(|(_, v)| v);
            assert!(
                diag.is_some_and(|v| v > 0.0),
                "Diagonal at {i} should be positive"
            );
        }
    }

    #[test]
    fn p2_tetrahedron_boundary_mass_preserves_constant_pressure() {
        let mesh = unit_cube_tetrahedra(1);
        let marker = mesh.boundaries[0].marker;
        let topology = MeshTopology::build(&mesh);
        let mass = assemble_quadratic_tetrahedron_boundary_mass(&mesh, &topology, marker);
        let selected_area = mesh
            .boundaries
            .iter()
            .filter(|face| face.marker == marker)
            .map(|face| {
                let [a, b, c] = [
                    mesh.nodes[face.nodes[0]],
                    mesh.nodes[face.nodes[1]],
                    mesh.nodes[face.nodes[2]],
                ];
                let u = [b.x - a.x, b.y - a.y, b.z - a.z];
                let v = [c.x - a.x, c.y - a.y, c.z - a.z];
                let cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                0.5 * cross.iter().map(|value| value * value).sum::<f64>().sqrt()
            })
            .sum::<f64>();
        assert!((mass.values.iter().sum::<f64>() - selected_area).abs() < 1.0e-12);
        let assembler =
            build_acoustics_assembler_with_boundaries(&mesh, PolynomialDegree::P2, &[marker]);
        assert_eq!(assembler.num_rows, mesh.num_nodes() + topology.num_edges());
        let with_boundary = assembler.assemble_helmholtz(
            Complex64::default(),
            &HashMap::from([(marker as usize, Complex64::new(1.0, 0.0))]),
        );
        let constant_action = (0..with_boundary.num_rows)
            .map(|row| {
                with_boundary
                    .row_entries(row)
                    .map(|(_, value)| value)
                    .sum::<Complex64>()
            })
            .sum::<Complex64>();
        assert!((constant_action.re - selected_area).abs() < 1.0e-11);
        assert!(constant_action.im.abs() < 1.0e-11);
    }

    #[test]
    fn p2_tetrahedron_boundary_mass_matches_quadratic_shape_quadrature() {
        let mut mesh = unit_cube_tetrahedra(1);
        for face in &mut mesh.boundaries {
            face.marker = 1;
        }
        mesh.boundaries[0].marker = 2;
        let topology = MeshTopology::build(&mesh);
        let matrix = assemble_quadratic_tetrahedron_boundary_mass(&mesh, &topology, 2);
        let [a, b, c] =
            <[usize; 3]>::try_from(mesh.boundaries[0].nodes.as_slice()).expect("triangular face");
        let edge = |left: usize, right: usize| {
            mesh.num_nodes() + topology.edge_map[&(left.min(right), left.max(right))]
        };
        let dofs = [a, b, c, edge(a, b), edge(b, c), edge(c, a)];
        let area = matrix.values.iter().sum::<f64>();
        let quadrature = crate::quadrature::gauss_triangle(4);
        for (&row, &col, &value) in matrix
            .rows
            .iter()
            .zip(&matrix.cols)
            .zip(&matrix.values)
            .map(|((row, col), value)| (row, col, value))
        {
            let local_row = dofs.iter().position(|&dof| dof == row).expect("local row");
            let local_col = dofs.iter().position(|&dof| dof == col).expect("local col");
            let expected = quadrature
                .iter()
                .map(|point| {
                    let shape = crate::basis::evaluate_shape(
                        ElementType::Triangle,
                        PolynomialDegree::P2,
                        point.xi(),
                        point.eta(),
                        0.0,
                    );
                    shape.values[local_row] * shape.values[local_col] * point.weight * 2.0 * area
                })
                .sum::<f64>();
            assert!((value - expected).abs() < 1.0e-12);
        }
    }
}
