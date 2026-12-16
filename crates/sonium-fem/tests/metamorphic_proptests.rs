//! Metamorphic and algebraic property tests for `sonium-fem`.
//!
//! Verifies basis-function invariants, quadrature exactness, matrix symmetry,
//! rigid-motion and scaling invariances, rigid-body nullspace in elasticity,
//! linearity of PDE solves, and `PrebakedAssembler` parity with generic
//! assembly.
//!
//! A per-entry known-value oracle pins the Q1 unit-square mass and stiffness
//! matrices: the 2026-12-04 review (priority 2) found a unit face assembling
//! alternating diagonal masses of 1/6 and 1/12 where Q1 requires 1/9, and the
//! total-mass check (1^T M 1 == area) is blind to the entry distribution.

// Rust guideline compliant 2026-10-09

use std::collections::HashMap;

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_fem::assembly::{PrebakedAssembler, TripletMatrix, assemble_bilinear, assemble_linear};
use sonium_fem::basis::nedelec::{
    nedelec1_tetrahedron, nedelec1_triangle, nedelec2_tetrahedron, nedelec2_triangle,
};
use sonium_fem::basis::raviart_thomas::{rt0_triangle, rt1_quadrilateral, rt1_triangle};
use sonium_fem::basis::{PolynomialDegree, evaluate_shape};
use sonium_fem::boundary::generic::{
    FemSystem, apply_homogeneous_dirichlet, try_apply_homogeneous_dirichlet_complex_dofs,
};
use sonium_fem::forms::{LaplacianForm, MassForm, SourceForm};
use sonium_fem::mesh::{
    ElementType, Mesh, unit_cube_hexahedra, unit_cube_tetrahedra, unit_square_quads,
    unit_square_triangles,
};
use sonium_fem::physics::acoustics::pressure::{
    AcousticsAssemblerExt, ComplexSourceForm, HelmholtzForm, build_acoustics_assembler,
};
use sonium_fem::physics::solid::elasticity::{
    BodyForceForm, ElasticityForm, IsotropicMaterial, PlaneAssumption,
};
use sonium_fem::quadrature::{
    QuadratureRule, gauss_hexahedron, gauss_legendre_1d, gauss_quadrilateral, gauss_tetrahedron,
    gauss_triangle,
};
use sonium_fem::spaces::{FunctionSpace, H1Space, VectorH1Space};
use sonium_solvers::{CsrMatrix, lu_solve};

fn dense_from_triplets(mat: &TripletMatrix<f64>) -> Vec<Vec<f64>> {
    let mut dense = vec![vec![0.0; mat.num_cols]; mat.num_rows];
    for ((&r, &c), &v) in mat.rows.iter().zip(&mat.cols).zip(&mat.values) {
        dense[r][c] += v;
    }
    dense
}

fn dense_from_csr_complex(csr: &CsrMatrix<Complex64>) -> Vec<Vec<Complex64>> {
    let mut dense = vec![vec![Complex64::new(0.0, 0.0); csr.num_cols]; csr.num_rows];
    for (row, dense_row) in dense.iter_mut().enumerate() {
        for (col, val) in csr.row_entries(row) {
            dense_row[col] += val;
        }
    }
    dense
}

fn dense_from_triplets_complex(mat: &TripletMatrix<Complex64>) -> Vec<Vec<Complex64>> {
    let mut dense = vec![vec![Complex64::new(0.0, 0.0); mat.num_cols]; mat.num_rows];
    for ((&r, &c), &v) in mat.rows.iter().zip(&mat.cols).zip(&mat.values) {
        dense[r][c] += v;
    }
    dense
}

fn transform_mesh_2d(mesh: &Mesh, theta: f64, tx: f64, ty: f64, scale: f64) -> Mesh {
    let mut out = mesh.clone();
    let (s, c) = theta.sin_cos();
    for node in &mut out.nodes {
        let x = node.x * scale;
        let y = node.y * scale;
        node.x = c * x - s * y + tx;
        node.y = s * x + c * y + ty;
    }
    out
}

fn transform_mesh_3d(
    mesh: &Mesh,
    rx: f64,
    ry: f64,
    rz: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    scale: f64,
) -> Mesh {
    let mut out = mesh.clone();
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    for node in &mut out.nodes {
        let x0 = node.x * scale;
        let y0 = node.y * scale;
        let z0 = node.z * scale;
        // Rotate around X, then Y, then Z.
        let y1 = cx * y0 - sx * z0;
        let z1 = sx * y0 + cx * z0;
        let x2 = cy * x0 + sy * z1;
        let z2 = -sy * x0 + cy * z1;
        let x3 = cz * x2 - sz * y1;
        let y3 = sz * x2 + cz * y1;
        node.x = x3 + tx;
        node.y = y3 + ty;
        node.z = z2 + tz;
    }
    out
}

fn assert_matrix_symmetric(mat: &[Vec<f64>], tol: f64) {
    let n = mat.len();
    for i in 0..n {
        for j in (i + 1)..n {
            assert!(
                (mat[i][j] - mat[j][i]).abs() <= tol,
                "asymmetry at ({i}, {j}): {} vs {}",
                mat[i][j],
                mat[j][i]
            );
        }
    }
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// Exact integral of x^a * y^b over the reference triangle {(x,y) >= 0, x+y <= 1}.
fn exact_triangle_monomial(a: usize, b: usize) -> f64 {
    factorial(a) * factorial(b) / factorial(a + b + 2)
}

/// Exact integral of x^a * y^b * z^c over the reference tetrahedron.
fn exact_tet_monomial(a: usize, b: usize, c: usize) -> f64 {
    factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)
}

/// Exact integral of x^a over [-1, 1].
fn exact_interval_monomial(a: usize) -> f64 {
    if a % 2 == 1 {
        0.0
    } else {
        2.0 / (a as f64 + 1.0)
    }
}

proptest! {
    // Rubric item 4 (full-solve band 64-128): raised from 48 with a measured
    // runtime delta (baseline 5.44 s wall for 10 properties x 48 cases; see
    // commit message / report).
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn basis_partition_of_unity_and_gradient_sum_2d(
        u in 0.01f64..0.49,
        v in 0.01f64..0.49,
        qx in -0.95f64..0.95,
        qy in -0.95f64..0.95,
    ) {
        for degree in [PolynomialDegree::P1, PolynomialDegree::P2, PolynomialDegree::P3] {
            let tri = evaluate_shape(ElementType::Triangle, degree, u, v, 0.0);
            let sum_tri: f64 = tri.values.iter().sum();
            prop_assert!((sum_tri - 1.0).abs() < 1e-12, "tri {degree:?} sum={sum_tri}");
            let mut gsum = [0.0; 2];
            for g in tri.gradients.chunks(2) {
                gsum[0] += g[0];
                gsum[1] += g[1];
            }
            prop_assert!(gsum[0].abs() < 1e-12 && gsum[1].abs() < 1e-12);

            let quad = evaluate_shape(ElementType::Quadrilateral, degree, qx, qy, 0.0);
            let sum_quad: f64 = quad.values.iter().sum();
            prop_assert!((sum_quad - 1.0).abs() < 1e-12, "quad {degree:?} sum={sum_quad}");
            let mut qgsum = [0.0; 2];
            for g in quad.gradients.chunks(2) {
                qgsum[0] += g[0];
                qgsum[1] += g[1];
            }
            prop_assert!(qgsum[0].abs() < 1e-12 && qgsum[1].abs() < 1e-12);
        }
    }

    #[test]
    fn basis_partition_of_unity_and_gradient_sum_3d(
        u in 0.01f64..0.32,
        v in 0.01f64..0.32,
        w in 0.01f64..0.32,
        hx in -0.95f64..0.95,
        hy in -0.95f64..0.95,
        hz in -0.95f64..0.95,
    ) {
        for degree in [PolynomialDegree::P1, PolynomialDegree::P2, PolynomialDegree::P3] {
            let tet = evaluate_shape(ElementType::Tetrahedron, degree, u, v, w);
            let sum_tet: f64 = tet.values.iter().sum();
            prop_assert!((sum_tet - 1.0).abs() < 1e-12, "tet {degree:?} sum={sum_tet}");
            let mut tgsum = [0.0; 3];
            for g in tet.gradients.chunks(3) {
                tgsum[0] += g[0];
                tgsum[1] += g[1];
                tgsum[2] += g[2];
            }
            prop_assert!(tgsum.iter().all(|x| x.abs() < 1e-12));
        }

        for degree in [PolynomialDegree::P1, PolynomialDegree::P2] {
            let hex = evaluate_shape(ElementType::Hexahedron, degree, hx, hy, hz);
            let sum_hex: f64 = hex.values.iter().sum();
            prop_assert!((sum_hex - 1.0).abs() < 1e-12, "hex {degree:?} sum={sum_hex}");
            let mut hgsum = [0.0; 3];
            for g in hex.gradients.chunks(3) {
                hgsum[0] += g[0];
                hgsum[1] += g[1];
                hgsum[2] += g[2];
            }
            prop_assert!(hgsum.iter().all(|x| x.abs() < 1e-12));
        }
    }

    #[test]
    fn basis_gradients_match_central_finite_differences(
        u in 0.05f64..0.42,
        v in 0.05f64..0.42,
        w in 0.05f64..0.28,
        qx in -0.8f64..0.8,
        qy in -0.8f64..0.8,
        qz in -0.8f64..0.8,
    ) {
        let h = 1e-6;
        let cases_2d = [
            (ElementType::Triangle, PolynomialDegree::P1, u, v),
            (ElementType::Triangle, PolynomialDegree::P2, u, v),
            (ElementType::Triangle, PolynomialDegree::P3, u, v),
            (ElementType::Quadrilateral, PolynomialDegree::P1, qx, qy),
            (ElementType::Quadrilateral, PolynomialDegree::P2, qx, qy),
            (ElementType::Quadrilateral, PolynomialDegree::P3, qx, qy),
        ];
        for (elem, deg, x, y) in cases_2d {
            let s = evaluate_shape(elem, deg, x, y, 0.0);
            let sxp = evaluate_shape(elem, deg, x + h, y, 0.0);
            let sxm = evaluate_shape(elem, deg, x - h, y, 0.0);
            let syp = evaluate_shape(elem, deg, x, y + h, 0.0);
            let sym = evaluate_shape(elem, deg, x, y - h, 0.0);
            for i in 0..s.values.len() {
                let fd_x = (sxp.values[i] - sxm.values[i]) / (2.0 * h);
                let fd_y = (syp.values[i] - sym.values[i]) / (2.0 * h);
                prop_assert!((s.gradients[2 * i] - fd_x).abs() < 1e-7);
                prop_assert!((s.gradients[2 * i + 1] - fd_y).abs() < 1e-7);
            }
        }

        let cases_3d = [
            (ElementType::Tetrahedron, PolynomialDegree::P1, u, v, w),
            (ElementType::Tetrahedron, PolynomialDegree::P2, u, v, w),
            (ElementType::Hexahedron, PolynomialDegree::P1, qx, qy, qz),
            (ElementType::Hexahedron, PolynomialDegree::P2, qx, qy, qz),
        ];
        for (elem, deg, x, y, z) in cases_3d {
            let s = evaluate_shape(elem, deg, x, y, z);
            let sxp = evaluate_shape(elem, deg, x + h, y, z);
            let sxm = evaluate_shape(elem, deg, x - h, y, z);
            let syp = evaluate_shape(elem, deg, x, y + h, z);
            let sym = evaluate_shape(elem, deg, x, y - h, z);
            let szp = evaluate_shape(elem, deg, x, y, z + h);
            let szm = evaluate_shape(elem, deg, x, y, z - h);
            for i in 0..s.values.len() {
                let fd_x = (sxp.values[i] - sxm.values[i]) / (2.0 * h);
                let fd_y = (syp.values[i] - sym.values[i]) / (2.0 * h);
                let fd_z = (szp.values[i] - szm.values[i]) / (2.0 * h);
                prop_assert!((s.gradients[3 * i] - fd_x).abs() < 1e-7);
                prop_assert!((s.gradients[3 * i + 1] - fd_y).abs() < 1e-7);
                prop_assert!((s.gradients[3 * i + 2] - fd_z).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn hcurl_and_hdiv_differential_operators_match_finite_differences(
        u in 0.05f64..0.4,
        v in 0.05f64..0.4,
        w in 0.05f64..0.28,
        qx in -0.8f64..0.8,
        qy in -0.8f64..0.8,
    ) {
        let h = 1e-6;

        // Nedelec 1 & 2 on triangle: curl = dNy/dx - dNx/dy
        let (_, c1) = nedelec1_triangle(u, v);
        let (xp1, _) = nedelec1_triangle(u + h, v);
        let (xm1, _) = nedelec1_triangle(u - h, v);
        let (yp1, _) = nedelec1_triangle(u, v + h);
        let (ym1, _) = nedelec1_triangle(u, v - h);
        for i in 0..3 {
            let fd = (xp1[i][1] - xm1[i][1]) / (2.0 * h) - (yp1[i][0] - ym1[i][0]) / (2.0 * h);
            prop_assert!((c1[i] - fd).abs() < 1e-7);
        }

        let (_, c2) = nedelec2_triangle(u, v);
        let (xp2, _) = nedelec2_triangle(u + h, v);
        let (xm2, _) = nedelec2_triangle(u - h, v);
        let (yp2, _) = nedelec2_triangle(u, v + h);
        let (ym2, _) = nedelec2_triangle(u, v - h);
        for i in 0..8 {
            let fd = (xp2[i][1] - xm2[i][1]) / (2.0 * h) - (yp2[i][0] - ym2[i][0]) / (2.0 * h);
            prop_assert!((c2[i] - fd).abs() < 1e-7);
        }

        // Nedelec 1 & 2 on tetrahedron: curl = (dNz/dy - dNy/dz, dNx/dz - dNz/dx, dNy/dx - dNx/dy)
        let (_, ct1) = nedelec1_tetrahedron(u, v, w);
        let (txp, _) = nedelec1_tetrahedron(u + h, v, w);
        let (txm, _) = nedelec1_tetrahedron(u - h, v, w);
        let (typ, _) = nedelec1_tetrahedron(u, v + h, w);
        let (tym, _) = nedelec1_tetrahedron(u, v - h, w);
        let (tzp, _) = nedelec1_tetrahedron(u, v, w + h);
        let (tzm, _) = nedelec1_tetrahedron(u, v, w - h);
        for i in 0..6 {
            let fd_x = (typ[i][2] - tym[i][2]) / (2.0 * h) - (tzp[i][1] - tzm[i][1]) / (2.0 * h);
            let fd_y = (tzp[i][0] - tzm[i][0]) / (2.0 * h) - (txp[i][2] - txm[i][2]) / (2.0 * h);
            let fd_z = (txp[i][1] - txm[i][1]) / (2.0 * h) - (typ[i][0] - tym[i][0]) / (2.0 * h);
            prop_assert!((ct1[i][0] - fd_x).abs() < 1e-7);
            prop_assert!((ct1[i][1] - fd_y).abs() < 1e-7);
            prop_assert!((ct1[i][2] - fd_z).abs() < 1e-7);
        }

        let (_, ct2) = nedelec2_tetrahedron(u, v, w);
        let (txp, _) = nedelec2_tetrahedron(u + h, v, w);
        let (txm, _) = nedelec2_tetrahedron(u - h, v, w);
        let (typ, _) = nedelec2_tetrahedron(u, v + h, w);
        let (tym, _) = nedelec2_tetrahedron(u, v - h, w);
        let (tzp, _) = nedelec2_tetrahedron(u, v, w + h);
        let (tzm, _) = nedelec2_tetrahedron(u, v, w - h);
        for i in 0..20 {
            let fd_x = (typ[i][2] - tym[i][2]) / (2.0 * h) - (tzp[i][1] - tzm[i][1]) / (2.0 * h);
            let fd_y = (tzp[i][0] - tzm[i][0]) / (2.0 * h) - (txp[i][2] - txm[i][2]) / (2.0 * h);
            let fd_z = (txp[i][1] - txm[i][1]) / (2.0 * h) - (typ[i][0] - tym[i][0]) / (2.0 * h);
            prop_assert!((ct2[i][0] - fd_x).abs() < 1e-7);
            prop_assert!((ct2[i][1] - fd_y).abs() < 1e-7);
            prop_assert!((ct2[i][2] - fd_z).abs() < 1e-7);
        }

        // RT0 & RT1 on triangle: div = dNx/dx + dNy/dy
        let (_, d0) = rt0_triangle(u, v);
        let (rxp, _) = rt0_triangle(u + h, v);
        let (rxm, _) = rt0_triangle(u - h, v);
        let (ryp, _) = rt0_triangle(u, v + h);
        let (rym, _) = rt0_triangle(u, v - h);
        for i in 0..3 {
            let fd = (rxp[i][0] - rxm[i][0]) / (2.0 * h) + (ryp[i][1] - rym[i][1]) / (2.0 * h);
            prop_assert!((d0[i] - fd).abs() < 1e-7);
        }

        let (_, d1) = rt1_triangle(u, v);
        let (rxp, _) = rt1_triangle(u + h, v);
        let (rxm, _) = rt1_triangle(u - h, v);
        let (ryp, _) = rt1_triangle(u, v + h);
        let (rym, _) = rt1_triangle(u, v - h);
        for i in 0..8 {
            let fd = (rxp[i][0] - rxm[i][0]) / (2.0 * h) + (ryp[i][1] - rym[i][1]) / (2.0 * h);
            prop_assert!((d1[i] - fd).abs() < 1e-7);
        }

        // RT1 on quadrilateral
        let (_, dq) = rt1_quadrilateral(qx, qy);
        let (qxp, _) = rt1_quadrilateral(qx + h, qy);
        let (qxm, _) = rt1_quadrilateral(qx - h, qy);
        let (qyp, _) = rt1_quadrilateral(qx, qy + h);
        let (qym, _) = rt1_quadrilateral(qx, qy - h);
        for i in 0..12 {
            let fd = (qxp[i][0] - qxm[i][0]) / (2.0 * h) + (qyp[i][1] - qym[i][1]) / (2.0 * h);
            prop_assert!((dq[i] - fd).abs() < 1e-7);
        }
    }

    #[test]
    fn quadrature_rules_integrate_arbitrary_polynomials_exactly(
        c0 in -3.0f64..3.0,
        c1 in -3.0f64..3.0,
        c2 in -3.0f64..3.0,
        c3 in -3.0f64..3.0,
    ) {
        // 1D Gauss-Legendre: n points integrate degree <= 2n - 1
        for n in 1usize..=7 {
            let pts = gauss_legendre_1d(n);
            prop_assert!(pts.iter().all(|p| p.weight > 0.0 && p.xi() > -1.0 && p.xi() < 1.0));
            let wsum: f64 = pts.iter().map(|p| p.weight).sum();
            prop_assert!((wsum - 2.0).abs() < 1e-13);

            let deg = 2 * n - 1;
            let coeffs = [c0, c1, c2, c3];
            let degs = [0, 1.min(deg), (deg / 2).min(deg), deg];
            let num: f64 = pts
                .iter()
                .map(|p| {
                    let val: f64 = coeffs
                        .iter()
                        .zip(&degs)
                        .map(|(&c, &d)| c * p.xi().powi(d as i32))
                        .sum();
                    val * p.weight
                })
                .sum();
            let exact: f64 = coeffs
                .iter()
                .zip(&degs)
                .map(|(&c, &d)| c * exact_interval_monomial(d))
                .sum();
            prop_assert!((num - exact).abs() < 1e-11, "1D n={n}: num={num} exact={exact}");
        }

        // Triangle rules: exact up to stated order
        for order in 1usize..=7 {
            let pts = gauss_triangle(order);
            let tri_interior = pts.iter().all(|p| {
                p.weight > 0.0 && p.xi() > 0.0 && p.eta() > 0.0 && p.xi() + p.eta() < 1.0
            });
            prop_assert!(tri_interior, "tri order={order} interior/positivity");
            let wsum: f64 = pts.iter().map(|p| p.weight).sum();
            prop_assert!((wsum - 0.5).abs() < 1e-12, "tri order={order} wsum={wsum}");

            let a = order / 2;
            let b = order - a;
            let num: f64 = pts
                .iter()
                .map(|p| {
                    let poly = c0
                        + c1 * p.xi().powi(a as i32) * p.eta().powi(b as i32)
                        + c2 * p.xi().powi(order as i32)
                        + c3 * p.eta().powi(order as i32);
                    poly * p.weight
                })
                .sum();
            let exact = c0 * 0.5
                + c1 * exact_triangle_monomial(a, b)
                + c2 * exact_triangle_monomial(order, 0)
                + c3 * exact_triangle_monomial(0, order);
            prop_assert!((num - exact).abs() < 1e-11, "tri order={order}: {num} vs {exact}");
        }

        // Quad rules
        for order in 1usize..=5 {
            let pts = gauss_quadrilateral(order);
            let quad_interior = pts
                .iter()
                .all(|p| p.weight > 0.0 && p.xi().abs() < 1.0 && p.eta().abs() < 1.0);
            prop_assert!(quad_interior, "quad order={order} interior/positivity");
            let wsum: f64 = pts.iter().map(|p| p.weight).sum();
            prop_assert!((wsum - 4.0).abs() < 1e-12);
            let deg = 2 * order - 1;
            let num: f64 = pts
                .iter()
                .map(|p| {
                    (c0 + c1 * p.xi().powi(deg as i32) + c2 * p.eta().powi(deg as i32)
                        + c3 * p.xi().powi((deg - 1) as i32) * p.eta().powi((deg - 1) as i32))
                        * p.weight
                })
                .sum();
            let exact = c0 * 4.0
                + c1 * exact_interval_monomial(deg) * 2.0
                + c2 * 2.0 * exact_interval_monomial(deg)
                + c3 * exact_interval_monomial(deg - 1) * exact_interval_monomial(deg - 1);
            prop_assert!((num - exact).abs() < 1e-11);
        }

        // Tetrahedron rules
        for order in 1usize..=5 {
            let pts = gauss_tetrahedron(order);
            let tet_interior = pts.iter().all(|p| {
                p.xi() > 0.0
                    && p.eta() > 0.0
                    && p.zeta() > 0.0
                    && p.xi() + p.eta() + p.zeta() < 1.0
            });
            prop_assert!(tet_interior, "tet order={order} interior");
            if order != 3 && order != 4 {
                prop_assert!(pts.iter().all(|p| p.weight > 0.0));
            }
            let wsum: f64 = pts.iter().map(|p| p.weight).sum();
            prop_assert!((wsum - 1.0 / 6.0).abs() < 1e-12);

            let a = order / 3;
            let b = (order - a) / 2;
            let c = order - a - b;
            let num: f64 = pts
                .iter()
                .map(|p| {
                    (c0 + c1 * p.xi().powi(a as i32) * p.eta().powi(b as i32) * p.zeta().powi(c as i32)
                        + c2 * p.xi().powi(order as i32))
                        * p.weight
                })
                .sum();
            let exact = c0 / 6.0
                + c1 * exact_tet_monomial(a, b, c)
                + c2 * exact_tet_monomial(order, 0, 0);
            prop_assert!((num - exact).abs() < 1e-11, "tet order={order}: {num} vs {exact}");
        }

        // Hexahedron rules
        for order in 1usize..=3 {
            let pts = gauss_hexahedron(order);
            let hex_interior = pts.iter().all(|p| {
                p.weight > 0.0 && p.xi().abs() < 1.0 && p.eta().abs() < 1.0 && p.zeta().abs() < 1.0
            });
            prop_assert!(hex_interior, "hex order={order} interior/positivity");
            let wsum: f64 = pts.iter().map(|p| p.weight).sum();
            prop_assert!((wsum - 8.0).abs() < 1e-12);
            let deg = 2 * order - 1;
            let num: f64 = pts
                .iter()
                .map(|p| (c0 + c1 * p.xi().powi(deg as i32) * p.eta().powi(0) * p.zeta().powi(0)) * p.weight)
                .sum();
            let exact = c0 * 8.0 + c1 * exact_interval_monomial(deg) * 4.0;
            prop_assert!((num - exact).abs() < 1e-11);
        }
    }

    #[test]
    fn assembly_2d_rigid_motion_and_scaling_invariance(
        theta in -std::f64::consts::PI..std::f64::consts::PI,
        tx in -5.0f64..5.0,
        ty in -5.0f64..5.0,
        scale in 0.25f64..4.0,
        use_quads in any::<bool>(),
    ) {
        let base_mesh = if use_quads {
            unit_square_quads(2)
        } else {
            unit_square_triangles(2)
        };
        let transformed = transform_mesh_2d(&base_mesh, theta, tx, ty, scale);
        let space = H1Space::new(PolynomialDegree::P1);

        let k_base = dense_from_triplets(&assemble_bilinear(&LaplacianForm, &space, &space, &base_mesh, 2));
        let m_base = dense_from_triplets(&assemble_bilinear(&MassForm, &space, &space, &base_mesh, 2));
        let k_tr = dense_from_triplets(&assemble_bilinear(&LaplacianForm, &space, &space, &transformed, 2));
        let m_tr = dense_from_triplets(&assemble_bilinear(&MassForm, &space, &space, &transformed, 2));

        assert_matrix_symmetric(&k_tr, 1e-12);
        assert_matrix_symmetric(&m_tr, 1e-12);

        // 1^T M 1 == Area = scale^2, K * 1 == 0
        let total_mass: f64 = m_tr.iter().flatten().sum();
        prop_assert!((total_mass - scale * scale).abs() < 1e-11 * scale * scale);
        for row in &k_tr {
            let rsum: f64 = row.iter().sum();
            prop_assert!(rsum.abs() < 1e-11);
        }

        // In 2D: K(s*mesh) == s^(2-2) K(mesh) = K(mesh), M(s*mesh) == s^2 M(mesh)
        let n = k_base.len();
        for i in 0..n {
            for j in 0..n {
                prop_assert!((k_tr[i][j] - k_base[i][j]).abs() < 1e-11);
                prop_assert!((m_tr[i][j] - scale * scale * m_base[i][j]).abs() < 1e-11 * scale * scale);
            }
        }
    }

    #[test]
    fn assembly_3d_rigid_motion_and_scaling_invariance(
        rx in -1.5f64..1.5,
        ry in -1.5f64..1.5,
        rz in -1.5f64..1.5,
        tx in -3.0f64..3.0,
        ty in -3.0f64..3.0,
        tz in -3.0f64..3.0,
        scale in 0.4f64..3.0,
        use_hex in any::<bool>(),
    ) {
        let base_mesh = if use_hex {
            unit_cube_hexahedra(1)
        } else {
            unit_cube_tetrahedra(1)
        };
        let transformed = transform_mesh_3d(&base_mesh, rx, ry, rz, tx, ty, tz, scale);
        let space = H1Space::new(PolynomialDegree::P1);

        let k_base = dense_from_triplets(&assemble_bilinear(&LaplacianForm, &space, &space, &base_mesh, 2));
        let m_base = dense_from_triplets(&assemble_bilinear(&MassForm, &space, &space, &base_mesh, 2));
        let k_tr = dense_from_triplets(&assemble_bilinear(&LaplacianForm, &space, &space, &transformed, 2));
        let m_tr = dense_from_triplets(&assemble_bilinear(&MassForm, &space, &space, &transformed, 2));

        assert_matrix_symmetric(&k_tr, 1e-11);
        assert_matrix_symmetric(&m_tr, 1e-11);

        let vol = scale.powi(3);
        let total_mass: f64 = m_tr.iter().flatten().sum();
        prop_assert!((total_mass - vol).abs() < 1e-10 * vol);
        for row in &k_tr {
            let rsum: f64 = row.iter().sum();
            prop_assert!(rsum.abs() < 1e-10 * scale);
        }

        // In 3D: K(s*mesh) == s^(3-2) K(mesh) = s K(mesh), M(s*mesh) == s^3 M(mesh)
        let n = k_base.len();
        for i in 0..n {
            for j in 0..n {
                prop_assert!((k_tr[i][j] - scale * k_base[i][j]).abs() < 1e-10 * scale);
                prop_assert!((m_tr[i][j] - vol * m_base[i][j]).abs() < 1e-10 * vol);
            }
        }
    }

    #[test]
    fn elasticity_2d_and_3d_rigid_body_nullspace(
        youngs in 1e3f64..1e9,
        nu in -0.5f64..0.45,
        tx in -2.0f64..2.0,
        ty in -2.0f64..2.0,
        tz in -2.0f64..2.0,
        wx in -1.0f64..1.0,
        wy in -1.0f64..1.0,
        wz in -1.0f64..1.0,
    ) {
        let mat = IsotropicMaterial::new(youngs, nu);

        // 2D plane strain
        let mesh_2d = unit_square_triangles(2);
        let space_2d = VectorH1Space::new(PolynomialDegree::P1, 2);
        let form_2d = ElasticityForm::new_2d(mat, PlaneAssumption::PlaneStrain);
        let k_2d = dense_from_triplets(&assemble_bilinear(&form_2d, &space_2d, &space_2d, &mesh_2d, 2));
        assert_matrix_symmetric(&k_2d, 1e-10 * youngs);

        let mut u_rigid_2d = Vec::with_capacity(mesh_2d.num_nodes() * 2);
        for node in &mesh_2d.nodes {
            u_rigid_2d.push(tx - wz * node.y);
            u_rigid_2d.push(ty + wz * node.x);
        }
        for row in &k_2d {
            let val: f64 = row.iter().zip(&u_rigid_2d).map(|(a, b)| a * b).sum();
            prop_assert!(val.abs() < 1e-9 * youngs, "2D rigid body residual: {val}");
        }

        // 3D elasticity
        let mesh_3d = unit_cube_tetrahedra(1);
        let space_3d = VectorH1Space::new(PolynomialDegree::P1, 3);
        let form_3d = ElasticityForm::new_3d(mat);
        let k_3d = dense_from_triplets(&assemble_bilinear(&form_3d, &space_3d, &space_3d, &mesh_3d, 2));
        assert_matrix_symmetric(&k_3d, 1e-10 * youngs);

        let mut u_rigid_3d = Vec::with_capacity(mesh_3d.num_nodes() * 3);
        for node in &mesh_3d.nodes {
            // u = t + omega x r
            u_rigid_3d.push(tx + wy * node.z - wz * node.y);
            u_rigid_3d.push(ty + wz * node.x - wx * node.z);
            u_rigid_3d.push(tz + wx * node.y - wy * node.x);
        }
        for row in &k_3d {
            let val: f64 = row.iter().zip(&u_rigid_3d).map(|(a, b)| a * b).sum();
            prop_assert!(val.abs() < 1e-9 * youngs, "3D rigid body residual: {val}");
        }
    }

    #[test]
    fn prebaked_assembler_exact_parity_with_generic_helmholtz(
        k_re in 0.0f64..6.0,
        k_im in -2.0f64..2.0,
        use_p2 in any::<bool>(),
    ) {
        let mesh = unit_square_triangles(2);
        let degree = if use_p2 {
            PolynomialDegree::P2
        } else {
            PolynomialDegree::P1
        };
        let k = Complex64::new(k_re, k_im);
        let space = H1Space::new(degree);
        let quad_order = if use_p2 { 4 } else { 2 };

        let generic = assemble_bilinear(&HelmholtzForm::new(k), &space, &space, &mesh, quad_order);
        let prebaked = build_acoustics_assembler(&mesh, degree);
        let csr = prebaked.assemble_helmholtz(k, &HashMap::new());

        let d_gen = dense_from_triplets_complex(&generic);
        let d_pre = dense_from_csr_complex(&csr);
        prop_assert_eq!(d_gen.len(), d_pre.len());
        for i in 0..d_gen.len() {
            for j in 0..d_gen.len() {
                prop_assert!(
                    (d_gen[i][j] - d_pre[i][j]).norm() < 1e-11,
                    "parity mismatch at ({i},{j}): {:?} vs {:?}",
                    d_gen[i][j],
                    d_pre[i][j]
                );
            }
        }
    }

    #[test]
    fn pde_solve_linearity_poisson_helmholtz_and_elasticity(
        a in -2.5f64..2.5,
        b in -2.5f64..2.5,
    ) {
        let mesh = unit_square_triangles(3);

        // 1. Poisson linearity
        let space = H1Space::new(PolynomialDegree::P1);
        let k_mat = assemble_bilinear(&LaplacianForm, &space, &space, &mesh, 2);
        let f1 = assemble_linear(&SourceForm::new(|x, y, _| 1.0 + x - 2.0 * y), &space, &mesh, 2);
        let f2 = assemble_linear(&SourceForm::new(|x, y, _| x * y + 0.5), &space, &mesh, 2);
        let f_comb: Vec<f64> = f1.iter().zip(&f2).map(|(&u, &v)| a * u + b * v).collect();

        let solve_poisson = |rhs: Vec<f64>| -> Vec<f64> {
            let mut sys = FemSystem::new(k_mat.clone(), rhs);
            for marker in [1, 2, 3, 4] {
                apply_homogeneous_dirichlet(&mut sys, &mesh, &space, marker);
            }
            lu_solve(&sys.matrix.to_csr().to_dense(), &sys.rhs).expect("Poisson LU solve")
        };

        let u1 = solve_poisson(f1);
        let u2 = solve_poisson(f2);
        let u_comb = solve_poisson(f_comb);
        for i in 0..u1.len() {
            let expected = a * u1[i] + b * u2[i];
            prop_assert!((u_comb[i] - expected).abs() < 1e-10);
        }

        // 2. Complex Helmholtz linearity (avoiding Dirichlet eigenvalues with complex k)
        let k = Complex64::new(2.1, 0.35);
        let h_mat = assemble_bilinear(&HelmholtzForm::new(k), &space, &space, &mesh, 2);
        let hc1 = assemble_linear(
            &ComplexSourceForm::new(|x, y, _| Complex64::new(x + 1.0, y)),
            &space,
            &mesh,
            2,
        );
        let hc2 = assemble_linear(
            &ComplexSourceForm::new(|x, y, _| Complex64::new(-y, x - 0.5)),
            &space,
            &mesh,
            2,
        );
        let hc_comb: Vec<Complex64> = hc1
            .iter()
            .zip(&hc2)
            .map(|(&u, &v)| u * a + v * b)
            .collect();

        let mut bnd_dofs = Vec::new();
        for marker in [1, 2, 3, 4] {
            bnd_dofs.extend(space.boundary_dofs(&mesh, marker));
        }

        let solve_helmholtz = |rhs: Vec<Complex64>| -> Vec<Complex64> {
            let mut sys = FemSystem::new(h_mat.clone(), rhs);
            try_apply_homogeneous_dirichlet_complex_dofs(&mut sys, &bnd_dofs)
                .expect("complex Dirichlet");
            lu_solve(&sys.matrix.to_csr().to_dense(), &sys.rhs).expect("Helmholtz LU solve")
        };

        let p1 = solve_helmholtz(hc1);
        let p2 = solve_helmholtz(hc2);
        let p_comb = solve_helmholtz(hc_comb);
        for i in 0..p1.len() {
            let expected = p1[i] * a + p2[i] * b;
            prop_assert!((p_comb[i] - expected).norm() < 1e-10);
        }

        // 3. Linear elasticity linearity
        let vspace = VectorH1Space::new(PolynomialDegree::P1, 2);
        let eform = ElasticityForm::new_2d(
            IsotropicMaterial::new(1000.0, 0.3),
            PlaneAssumption::PlaneStress,
        );
        let ek_mat = assemble_bilinear(&eform, &vspace, &vspace, &mesh, 2);
        let bf1 = assemble_linear(
            &BodyForceForm {
                force_fn: |x, y, _| vec![1.0 + x, -y],
            },
            &vspace,
            &mesh,
            2,
        );
        let bf2 = assemble_linear(
            &BodyForceForm {
                force_fn: |x, y, _| vec![y, 2.0 - x],
            },
            &vspace,
            &mesh,
            2,
        );
        let bf_comb: Vec<f64> = bf1.iter().zip(&bf2).map(|(&u, &v)| a * u + b * v).collect();

        let solve_elast = |rhs: Vec<f64>| -> Vec<f64> {
            let mut sys = FemSystem::new(ek_mat.clone(), rhs);
            apply_homogeneous_dirichlet(&mut sys, &mesh, &vspace, 1);
            lu_solve(&sys.matrix.to_csr().to_dense(), &sys.rhs).expect("elasticity LU solve")
        };

        let d1 = solve_elast(bf1);
        let d2 = solve_elast(bf2);
        let d_comb = solve_elast(bf_comb);
        for i in 0..d1.len() {
            let expected = a * d1[i] + b * d2[i];
            prop_assert!((d_comb[i] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn prebaked_assembler_real_and_complex_into_parity() {
    let mesh = unit_square_triangles(2);
    let space = H1Space::new(PolynomialDegree::P1);
    let k_mat = assemble_bilinear(&LaplacianForm, &space, &space, &mesh, 2);
    let m_mat = assemble_bilinear(&MassForm, &space, &space, &mesh, 2);

    let prebaked = PrebakedAssembler::try_from_triplets([k_mat.clone(), m_mat.clone()], &[])
        .expect("valid prebaked assembler");
    let combined = prebaked.assemble_real(&[2.5, -1.25]);
    let mut reused = prebaked.assemble_real(&[0.0, 0.0]);
    prebaked.assemble_real_into(&[2.5, -1.25], &mut reused);
    assert_eq!(combined.values, reused.values);

    // Verify QuadratureRule::try_new accepts valid orders for all element types.
    for elem in [
        ElementType::Triangle,
        ElementType::Quadrilateral,
        ElementType::Tetrahedron,
        ElementType::Hexahedron,
    ] {
        for order in 1..=6 {
            let rule = QuadratureRule::try_new(elem, order).expect("valid quadrature order");
            assert!(!rule.points.is_empty());
        }
    }
}

/// Per-entry known values for the Q1 unit square. The 2026-12-04 review
/// (priority 2) found a unit face assembling alternating diagonal masses of
/// 1/6 and 1/12 where Q1 requires 1/9 — and the existing total-mass check
/// (1^T M 1 == area) passes for any entries that sum correctly, so it is
/// blind to the distribution. Node order of `unit_square_quads(1)` is
/// (0,0), (1,0), (0,1), (1,1) (row-major grid). Hand-computed matrices:
/// mass (1/36)·[[4,2,2,1],[2,4,1,2],[2,1,4,2],[1,2,2,4]] — diagonal 1/9,
/// edge neighbours 1/18, corner pairs 1/36 — and stiffness
/// (1/6)·[[4,-1,-1,-2],[-1,4,-2,-1],[-1,-2,4,-1],[-2,-1,-1,4]] with zero
/// row sums.
#[test]
fn q1_unit_square_mass_and_stiffness_match_hand_computed_entries() {
    let mesh = unit_square_quads(1);
    assert_eq!(mesh.num_nodes(), 4, "single unit square must have 4 nodes");
    let space = H1Space::new(PolynomialDegree::P1);

    let expected_mass = [
        [4.0, 2.0, 2.0, 1.0],
        [2.0, 4.0, 1.0, 2.0],
        [2.0, 1.0, 4.0, 2.0],
        [1.0, 2.0, 2.0, 4.0],
    ];
    let m = dense_from_triplets(&assemble_bilinear(&MassForm, &space, &space, &mesh, 2));
    for i in 0..4 {
        for j in 0..4 {
            let expected = expected_mass[i][j] / 36.0;
            assert!(
                (m[i][j] - expected).abs() <= 1e-12,
                "mass entry ({i},{j}): {} != {expected}",
                m[i][j]
            );
        }
    }

    let expected_stiff = [
        [4.0, -1.0, -1.0, -2.0],
        [-1.0, 4.0, -2.0, -1.0],
        [-1.0, -2.0, 4.0, -1.0],
        [-2.0, -1.0, -1.0, 4.0],
    ];
    let k = dense_from_triplets(&assemble_bilinear(&LaplacianForm, &space, &space, &mesh, 2));
    for i in 0..4 {
        for j in 0..4 {
            let expected = expected_stiff[i][j] / 6.0;
            assert!(
                (k[i][j] - expected).abs() <= 1e-12,
                "stiffness entry ({i},{j}): {} != {expected}",
                k[i][j]
            );
        }
        let row_sum: f64 = k[i].iter().sum();
        assert!(
            row_sum.abs() <= 1e-12,
            "stiffness row {i} sum {row_sum} != 0"
        );
    }
    let total: f64 = m.iter().flatten().sum();
    assert!((total - 1.0).abs() <= 1e-12, "total mass {total} != area 1");
}
