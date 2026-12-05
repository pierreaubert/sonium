//! Robin (mixed) boundary conditions
//!
//! Implements ∂u/∂n + αu = g on the boundary by modifying both matrix and RHS.
//! Robin BC adds:
//! - α * ∫_Γ φ_i * φ_j dΓ to the matrix (mass-like boundary term)
//! - ∫_Γ g * φ_i dΓ to the RHS

use crate::assembly::HelmholtzProblem;
use crate::conventions::{ACOUSTIC_CONVENTION, FemConvention, FemConventionError};
use crate::mesh::Mesh;
use crate::quadrature::gauss_legendre_1d;
use num_complex::Complex64;

/// Robin boundary condition: ∂u/∂n + αu = g on boundary
pub struct RobinBC {
    /// Boundary tag from mesh
    pub tag: usize,
    /// Alpha coefficient function α(x, y, z)
    alpha_fn: Box<dyn Fn(f64, f64, f64) -> Complex64>,
    /// RHS function g(x, y, z)
    g_fn: Box<dyn Fn(f64, f64, f64) -> Complex64>,
}

impl std::fmt::Debug for RobinBC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RobinBC").field("tag", &self.tag).finish()
    }
}

impl RobinBC {
    pub fn new<F, G>(tag: usize, alpha_fn: F, g_fn: G) -> Self
    where
        F: Fn(f64, f64, f64) -> Complex64 + 'static,
        G: Fn(f64, f64, f64) -> Complex64 + 'static,
    {
        Self {
            tag,
            alpha_fn: Box::new(alpha_fn),
            g_fn: Box::new(g_fn),
        }
    }

    /// Create a first-order absorbing boundary condition (Sommerfeld)
    /// `∂u/∂n - iku = 0` for Sonium's `exp(-iωt)` convention.
    pub fn absorbing(tag: usize, wavenumber: Complex64) -> Self {
        Self::absorbing_with_convention(tag, wavenumber, ACOUSTIC_CONVENTION)
    }

    /// Create a first-order absorbing boundary condition using an explicit
    /// exchange-derived convention.
    pub fn absorbing_with_convention(
        tag: usize,
        wavenumber: Complex64,
        convention: FemConvention,
    ) -> Self {
        let outgoing_alpha = convention.outgoing_robin_coefficient(wavenumber);
        Self::new(
            tag,
            move |_, _, _| outgoing_alpha,
            |_, _, _| Complex64::new(0.0, 0.0),
        )
    }

    /// Evaluate alpha at a point
    pub fn alpha(&self, x: f64, y: f64, z: f64) -> Complex64 {
        (self.alpha_fn)(x, y, z)
    }

    /// Evaluate g at a point
    pub fn g(&self, x: f64, y: f64, z: f64) -> Complex64 {
        (self.g_fn)(x, y, z)
    }
}

/// Integrate one bilinear face before scattering its four loads and sixteen entries.
pub(super) fn integrate_q1_robin(
    points: [[f64; 3]; 4],
    order: usize,
    boundary: usize,
    alpha: &dyn Fn(f64, f64, f64) -> Complex64,
    source: &dyn Fn(f64, f64, f64) -> Complex64,
) -> Result<([[Complex64; 4]; 4], [Complex64; 4]), super::BoundaryConditionError> {
    let rule = crate::assembly::cached_quadrature_rule(
        crate::mesh::ElementType::Quadrilateral,
        order.max(2),
    );
    let mut mass = [[Complex64::default(); 4]; 4];
    let mut load = [Complex64::default(); 4];
    for (shapes, [x, y, z], weight) in crate::assembly::q1_face_samples(points, &rule) {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(super::BoundaryConditionError::InvalidBoundaryGeometry { boundary });
        }
        let coefficient = alpha(x, y, z);
        let value = source(x, y, z);
        if !coefficient.is_finite() || !value.is_finite() {
            return Err(super::BoundaryConditionError::NonFiniteBoundaryValue { boundary });
        }
        for (i, ni) in shapes.into_iter().enumerate() {
            load[i] += value * (ni * weight);
            for (j, nj) in shapes.into_iter().enumerate() {
                mass[i][j] += coefficient * (ni * nj * weight);
            }
        }
    }
    Ok((mass, load))
}

/// Apply Robin conditions to the Helmholtz system
///
/// Modifies both matrix (adds boundary mass-like term) and RHS.
///
/// # Legacy API
/// For new code, prefer [`boundary::generic::apply_robin_complex`](crate::boundary::generic::apply_robin_complex)
/// which works with [`FemSystem`](crate::boundary::generic::FemSystem).
pub fn apply_robin(
    problem: &mut HelmholtzProblem,
    mesh: &Mesh,
    robin_bcs: &[RobinBC],
    quad_order: usize,
) {
    let quad_1d = gauss_legendre_1d(quad_order);

    for bc in robin_bcs {
        for (boundary_index, boundary) in mesh
            .boundaries
            .iter()
            .enumerate()
            .filter(|(_, b)| b.marker == bc.tag as i32)
        {
            let nodes = &boundary.nodes;

            if mesh.dimension == 3
                && let Ok(ids) = <[usize; 4]>::try_from(nodes.as_slice())
            {
                let points = ids.map(|i| {
                    let p = &mesh.nodes[i];
                    [p.x, p.y, p.z]
                });
                let (mass, load) = integrate_q1_robin(
                    points,
                    quad_order,
                    boundary_index,
                    &*bc.alpha_fn,
                    &*bc.g_fn,
                )
                .expect("invalid Q1 Robin boundary");
                for (i, &row) in ids.iter().enumerate() {
                    problem.rhs[row] += load[i];
                    for (j, &col) in ids.iter().enumerate() {
                        problem.matrix.rows.push(row);
                        problem.matrix.cols.push(col);
                        problem.matrix.values.push(mass[i][j]);
                    }
                }
            } else if nodes.len() == 2 {
                // P1 edge
                let p0 = &mesh.nodes[nodes[0]];
                let p1 = &mesh.nodes[nodes[1]];

                let dx = p1.x - p0.x;
                let dy = p1.y - p0.y;
                let edge_len = (dx * dx + dy * dy).sqrt();

                // Local contributions
                let mut m_local = [[Complex64::new(0.0, 0.0); 2]; 2];
                let mut f_local = [Complex64::new(0.0, 0.0); 2];

                for qp in &quad_1d {
                    let t = 0.5 * (qp.xi() + 1.0);
                    let w = 0.5 * qp.weight * edge_len;

                    let x = p0.x + t * dx;
                    let y = p0.y + t * dy;
                    let z = p0.z + t * (p1.z - p0.z);

                    let alpha = bc.alpha(x, y, z);
                    let g = bc.g(x, y, z);

                    let n0 = 1.0 - t;
                    let n1 = t;
                    let shapes = [n0, n1];

                    // Matrix: α * ∫ N_i * N_j dΓ
                    for i in 0..2 {
                        for j in 0..2 {
                            m_local[i][j] += alpha * Complex64::new(shapes[i] * shapes[j] * w, 0.0);
                        }
                        // RHS: ∫ g * N_i dΓ
                        f_local[i] += g * Complex64::new(shapes[i] * w, 0.0);
                    }
                }

                // Add to global matrix
                for i in 0..2 {
                    for j in 0..2 {
                        if m_local[i][j].norm() > 1e-15 {
                            problem.matrix.rows.push(nodes[i]);
                            problem.matrix.cols.push(nodes[j]);
                            problem.matrix.values.push(m_local[i][j]);
                        }
                    }
                    // Add to RHS
                    problem.rhs[nodes[i]] += f_local[i];
                }
            }
        }
    }
}

/// Create an absorbing (Sommerfeld) boundary condition
///
/// First-order ABC: `∂u/∂n - iku = 0` for `exp(-iωt)`.
/// This is exact for outgoing plane waves in 1D.
pub fn create_absorbing_bc(tag: usize, wavenumber: Complex64) -> RobinBC {
    RobinBC::absorbing(tag, wavenumber)
}

/// Create an absorbing boundary condition from exchange convention metadata.
pub fn create_absorbing_bc_with_convention(
    tag: usize,
    wavenumber: Complex64,
    convention: FemConvention,
) -> RobinBC {
    RobinBC::absorbing_with_convention(tag, wavenumber, convention)
}

/// Create an absorbing boundary directly from the versioned XEM convention.
///
/// This is the preferred exchange-to-FEM boundary entry point: adaptation and
/// validation happen before the Robin coefficient is constructed.
pub fn create_absorbing_bc_from_exchange(
    tag: usize,
    wavenumber: Complex64,
    registry: &sonium_xem::ConventionRegistry,
) -> Result<RobinBC, FemConventionError> {
    let convention = FemConvention::from_exchange(registry)?;
    Ok(create_absorbing_bc_with_convention(
        tag, wavenumber, convention,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::HelmholtzProblem;
    use crate::basis::PolynomialDegree;
    use crate::mesh::unit_square_triangles;

    #[test]
    fn test_robin_bc_creation() {
        let bc = RobinBC::new(
            1,
            |_, _, _| Complex64::new(1.0, 0.0),
            |x, y, _z| Complex64::new(x + y, 0.0),
        );
        assert_eq!(bc.tag, 1);
        assert_eq!(bc.alpha(0.0, 0.0, 0.0), Complex64::new(1.0, 0.0));
        assert_eq!(bc.g(1.0, 2.0, 0.0), Complex64::new(3.0, 0.0));
    }

    #[test]
    fn test_absorbing_bc() {
        let k = Complex64::new(1.0, 0.0);
        let bc = RobinBC::absorbing(1, k);

        // Under exp(-iωt), an outgoing exp(+ikr) wave requires alpha = -ik.
        let alpha = bc.alpha(0.0, 0.0, 0.0);
        assert!((alpha.re).abs() < 1e-10);
        assert!((alpha.im + 1.0).abs() < 1e-10);

        // g should be 0
        let g = bc.g(0.0, 0.0, 0.0);
        assert!(g.norm() < 1e-10);
    }

    #[test]
    fn test_absorbing_bc_uses_exchange_convention() {
        let mut registry = sonium_xem::ConventionRegistry::default();
        registry.harmonic_time = sonium_xem::HarmonicConvention::ExpPlusIwt;
        let convention = FemConvention::from_exchange(&registry).expect("valid convention");
        let bc = RobinBC::absorbing_with_convention(1, Complex64::new(1.0, 0.0), convention);

        // The plus-iωt convention has outgoing exp(-ikr), hence alpha = +ik.
        assert_eq!(bc.alpha(0.0, 0.0, 0.0), Complex64::new(0.0, 1.0));

        let direct = create_absorbing_bc_from_exchange(1, Complex64::new(1.0, 0.0), &registry)
            .expect("exchange convention should adapt at the FEM boundary");
        assert_eq!(direct.alpha(0.0, 0.0, 0.0), Complex64::new(0.0, 1.0));

        registry.outward_normals = false;
        assert!(matches!(
            create_absorbing_bc_from_exchange(1, Complex64::new(1.0, 0.0), &registry),
            Err(FemConventionError::InwardNormals)
        ));
    }

    #[test]
    fn test_apply_robin() {
        let mesh = unit_square_triangles(4);
        let k = Complex64::new(1.0, 0.0);

        let mut problem = HelmholtzProblem::assemble(&mesh, PolynomialDegree::P1, k, |_, _, _| {
            Complex64::new(0.0, 0.0)
        });

        let original_nnz = problem.matrix.nnz();

        // Apply Robin BC with α = 1, g = 0 on boundary tag 3
        let bcs = vec![RobinBC::new(
            3,
            |_, _, _| Complex64::new(1.0, 0.0),
            |_, _, _| Complex64::new(0.0, 0.0),
        )];
        apply_robin(&mut problem, &mesh, &bcs, 2);

        // Matrix should have more entries (boundary mass term)
        assert!(problem.matrix.nnz() > original_nnz);
    }
}
