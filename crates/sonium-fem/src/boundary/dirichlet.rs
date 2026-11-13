//! Dirichlet (essential) boundary conditions
//!
//! Implements u = g on the boundary by modifying the system matrix and RHS.

use crate::assembly::{HelmholtzMatrix, HelmholtzProblem};
use crate::basis::PolynomialDegree;
use crate::mesh::Mesh;
use crate::spaces::{FunctionSpace, H1Space};
use num_complex::Complex64;
use std::collections::HashSet;

/// Dirichlet boundary condition: u = g on boundary
pub struct DirichletBC {
    /// Boundary tag from mesh
    pub tag: usize,
    /// Value function g(x, y, z)
    value_fn: Box<dyn Fn(f64, f64, f64) -> Complex64>,
}

impl std::fmt::Debug for DirichletBC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirichletBC")
            .field("tag", &self.tag)
            .finish()
    }
}

impl DirichletBC {
    pub fn new<F>(tag: usize, value_fn: F) -> Self
    where
        F: Fn(f64, f64, f64) -> Complex64 + 'static,
    {
        Self {
            tag,
            value_fn: Box::new(value_fn),
        }
    }

    /// Evaluate the boundary value at a point
    pub fn value(&self, x: f64, y: f64, z: f64) -> Complex64 {
        (self.value_fn)(x, y, z)
    }

    /// Get boundary nodes from mesh with this tag (marker)
    pub fn boundary_nodes(&self, mesh: &Mesh) -> HashSet<usize> {
        let mut nodes = HashSet::new();
        for boundary in &mesh.boundaries {
            if boundary.marker == self.tag as i32 {
                for &node in &boundary.nodes {
                    nodes.insert(node);
                }
            }
        }
        nodes
    }
}

/// Apply Dirichlet conditions to the Helmholtz system using row elimination
///
/// For each Dirichlet node `i` with value g_i:
/// - Set `A[i, :] = 0`
/// - Set `A[i, i] = 1`
/// - Set `b[i] = g_i`
/// - Modify `b[j] -= A[j, i] * g_i` for all `j` (to preserve symmetry in RHS)
///
/// # Legacy API
/// This function operates on [`HelmholtzProblem`] directly. For new code,
/// prefer [`boundary::generic::apply_dirichlet_complex`](crate::boundary::generic::apply_dirichlet_complex)
/// which works with [`FemSystem`](crate::boundary::generic::FemSystem).
pub fn apply_dirichlet(problem: &mut HelmholtzProblem, mesh: &Mesh, dirichlet_bcs: &[DirichletBC]) {
    use std::collections::HashMap;

    // Collect all Dirichlet nodes and their values, avoiding duplicates
    // If a node appears on multiple boundaries (e.g., corners), use the first value
    let mut dirichlet_map: HashMap<usize, Complex64> = HashMap::new();
    let high_order_space =
        (problem.degree != PolynomialDegree::P1).then(|| H1Space::new(problem.degree));

    for bc in dirichlet_bcs {
        let boundary_dofs: Vec<usize> = if let Some(space) = &high_order_space {
            space.boundary_dofs(mesh, bc.tag as i32)
        } else {
            bc.boundary_nodes(mesh).into_iter().collect()
        };
        for node in boundary_dofs {
            // Only insert if not already present (first BC wins for shared nodes)
            dirichlet_map.entry(node).or_insert_with(|| {
                let point = high_order_space
                    .as_ref()
                    .and_then(|space| space.dof_coordinate(mesh, node))
                    .unwrap_or_else(|| {
                        let point = &mesh.nodes[node];
                        [point.x, point.y, point.z]
                    });
                bc.value(point[0], point[1], point[2])
            });
        }
    }

    // Convert to vec for iteration
    let dirichlet_nodes: Vec<(usize, Complex64)> =
        dirichlet_map.iter().map(|(&n, &v)| (n, v)).collect();

    let dirichlet_set: HashSet<usize> = dirichlet_map.keys().copied().collect();

    // Create new matrix with modified entries
    let matrix = &problem.matrix;
    let n = matrix.dim;
    // CSR/COO entries revisit the same DOFs millions of times. Indexing a
    // compact value table avoids a hash lookup for every row and column.
    let mut dirichlet_values = vec![None; n];
    for &(node, value) in &dirichlet_nodes {
        dirichlet_values[node] = Some(value);
    }

    // First pass: accumulate column contributions to RHS
    // b[j] -= A[j, i] * g_i for Dirichlet nodes i
    let mut rhs_correction = vec![Complex64::new(0.0, 0.0); n];

    for k in 0..matrix.nnz() {
        let col = matrix.cols[k];
        if let Some(value) = dirichlet_values[col] {
            let row = matrix.rows[k];
            if dirichlet_values[row].is_none() {
                rhs_correction[row] += matrix.values[k] * value;
            }
        }
    }

    // Apply RHS correction
    for (rhs_i, &corr) in problem.rhs.iter_mut().zip(rhs_correction.iter()) {
        *rhs_i -= corr;
    }

    // Set Dirichlet values in RHS
    for (node, value) in &dirichlet_nodes {
        problem.rhs[*node] = *value;
    }

    // Rebuild matrix with Dirichlet rows/columns zeroed
    let mut new_rows = Vec::with_capacity(matrix.nnz());
    let mut new_cols = Vec::with_capacity(matrix.nnz());
    let mut new_values = Vec::with_capacity(matrix.nnz());

    // Track which Dirichlet diagonals we've already added (to avoid duplicates)
    let mut dirichlet_diagonals_added = vec![false; n];

    for k in 0..matrix.nnz() {
        let row = matrix.rows[k];
        let col = matrix.cols[k];

        if dirichlet_values[row].is_some() {
            // Zero out entire row except diagonal
            if row == col && !dirichlet_diagonals_added[row] {
                new_rows.push(row);
                new_cols.push(col);
                new_values.push(Complex64::new(1.0, 0.0));
                dirichlet_diagonals_added[row] = true;
            }
            // Skip all other entries in Dirichlet rows
        } else if dirichlet_values[col].is_some() {
            // Zero out column entries (already handled in RHS)
            continue;
        } else {
            // Keep original entry
            new_rows.push(row);
            new_cols.push(col);
            new_values.push(matrix.values[k]);
        }
    }

    // Ensure all Dirichlet diagonal entries exist (for nodes that had no diagonal in original)
    for (node, _) in &dirichlet_nodes {
        if !dirichlet_diagonals_added[*node] {
            new_rows.push(*node);
            new_cols.push(*node);
            new_values.push(Complex64::new(1.0, 0.0));
            dirichlet_diagonals_added[*node] = true;
        }
    }

    problem.matrix = HelmholtzMatrix {
        rows: new_rows,
        cols: new_cols,
        values: new_values,
        dim: n,
        wavenumber: matrix.wavenumber,
    };

    // Record which nodes have Dirichlet BCs for downstream solvers (e.g. WaveHoltz)
    problem.dirichlet_nodes = dirichlet_set;
}

/// Apply homogeneous Dirichlet conditions (u = 0) to a [`HelmholtzProblem`].
///
/// # Legacy API
/// For new code, prefer [`boundary::generic::apply_homogeneous_dirichlet_complex`](crate::boundary::generic::apply_homogeneous_dirichlet_complex)
/// which works with [`FemSystem`](crate::boundary::generic::FemSystem).
pub fn apply_homogeneous_dirichlet(problem: &mut HelmholtzProblem, mesh: &Mesh, tags: &[usize]) {
    let bcs: Vec<DirichletBC> = tags
        .iter()
        .map(|&tag| DirichletBC::new(tag, |_, _, _| Complex64::new(0.0, 0.0)))
        .collect();

    #[allow(deprecated)]
    apply_dirichlet(problem, mesh, &bcs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::HelmholtzProblem;
    use crate::basis::PolynomialDegree;
    use crate::mesh::unit_square_triangles;

    #[test]
    fn test_dirichlet_bc_creation() {
        let bc = DirichletBC::new(1, |x, y, _z| Complex64::new(x + y, 0.0));
        assert_eq!(bc.tag, 1);
        assert_eq!(bc.value(1.0, 2.0, 0.0), Complex64::new(3.0, 0.0));
    }

    #[test]
    fn test_apply_homogeneous_dirichlet() {
        let mesh = unit_square_triangles(4);
        let k = Complex64::new(1.0, 0.0);

        let mut problem = HelmholtzProblem::assemble(&mesh, PolynomialDegree::P1, k, |_, _, _| {
            Complex64::new(1.0, 0.0)
        });

        // Apply homogeneous Dirichlet on tags 1 and 2 (left and right boundaries)
        apply_homogeneous_dirichlet(&mut problem, &mesh, &[1, 2]);

        // Check that Dirichlet nodes have RHS = 0
        let bc1 = DirichletBC::new(1, |_, _, _| Complex64::new(0.0, 0.0));
        let bc2 = DirichletBC::new(2, |_, _, _| Complex64::new(0.0, 0.0));

        for &node in &bc1.boundary_nodes(&mesh) {
            assert!(
                problem.rhs[node].norm() < 1e-10,
                "Node {} RHS should be 0",
                node
            );
        }
        for &node in &bc2.boundary_nodes(&mesh) {
            assert!(
                problem.rhs[node].norm() < 1e-10,
                "Node {} RHS should be 0",
                node
            );
        }
    }

    #[test]
    fn nonzero_dirichlet_system_matches_column_elimination() {
        let mesh = unit_square_triangles(4);
        let mut problem = HelmholtzProblem::assemble(
            &mesh,
            PolynomialDegree::P1,
            Complex64::new(1.0, 0.0),
            |_, _, _| Complex64::new(1.0, 0.0),
        );
        let bc = DirichletBC::new(1, |x, y, _| Complex64::new(1.0 + x + 2.0 * y, 0.5 * y));
        let nodes = bc.boundary_nodes(&mesh);
        assert!(!nodes.is_empty());
        let values: Vec<_> = nodes
            .iter()
            .map(|&node| {
                let point = &mesh.nodes[node];
                (node, bc.value(point.x, point.y, point.z))
            })
            .collect();
        let mut expected_rhs = problem.rhs.clone();
        let mut correction = vec![Complex64::new(0.0, 0.0); expected_rhs.len()];
        let size = problem.matrix.dim;
        let mut original = vec![Complex64::new(0.0, 0.0); size * size];
        for at in 0..problem.matrix.nnz() {
            let row = problem.matrix.rows[at];
            let col = problem.matrix.cols[at];
            original[row * size + col] += problem.matrix.values[at];
            if !nodes.contains(&row) {
                for &(node, value) in &values {
                    if node == col {
                        correction[row] += problem.matrix.values[at] * value;
                    }
                }
            }
        }
        for (rhs, value) in expected_rhs.iter_mut().zip(correction) {
            *rhs -= value;
        }
        for &(node, value) in &values {
            expected_rhs[node] = value;
        }

        apply_dirichlet(&mut problem, &mesh, &[bc]);

        assert_eq!(problem.dirichlet_nodes, nodes);
        for (actual, expected) in problem.rhs.iter().zip(expected_rhs) {
            assert!((*actual - expected).norm() < 1e-12);
        }
        let mut eliminated = vec![Complex64::new(0.0, 0.0); size * size];
        for at in 0..problem.matrix.nnz() {
            let row = problem.matrix.rows[at];
            let col = problem.matrix.cols[at];
            eliminated[row * size + col] += problem.matrix.values[at];
        }
        for row in 0..size {
            for col in 0..size {
                let expected = if nodes.contains(&row) {
                    if row == col {
                        Complex64::new(1.0, 0.0)
                    } else {
                        Complex64::new(0.0, 0.0)
                    }
                } else if nodes.contains(&col) {
                    Complex64::new(0.0, 0.0)
                } else {
                    original[row * size + col]
                };
                assert!((eliminated[row * size + col] - expected).norm() < 1e-12);
            }
        }
    }
}
