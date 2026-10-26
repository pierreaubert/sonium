//! Manual exporter for conditioning of the exact production C1 matrices.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::core::mesh::element::{
    compute_element_area, compute_element_center, compute_element_normal,
};
use crate::core::mesh::generators::{generate_cubed_sphere_quad_mesh, generate_icosphere_mesh};

/// This is an explicit research command, not an ordinary regression-test pass.
#[test]
#[ignore = "manual bounded C1 matrix export; requires SONIUM_CUDA2_C1_EXPORT"]
fn export_c1_production_matrix_for_conditioning() {
    let output = std::env::var("SONIUM_CUDA2_C1_EXPORT").expect("explicit output path required");
    let geometry = std::env::var("SONIUM_CUDA2_C1_GEOMETRY").unwrap_or_else(|_| "sphere".into());
    let basis = std::env::var("SONIUM_CUDA2_C1_BASIS").unwrap_or_else(|_| "constant".into());
    let boundary = std::env::var("SONIUM_CUDA2_C1_BOUNDARY").unwrap_or_else(|_| "rigid".into());
    assert!(["sphere", "quad", "nonsmooth"].contains(&geometry.as_str()));
    assert!(["rigid", "soft"].contains(&boundary.as_str()));
    let radius = 0.2;
    let frequency = 0.5 * 343.0 / (2.0 * PI * radius);
    let mut problem =
        BemProblem::try_rigid_sphere_scattering(radius, frequency, 343.0, 1.21).unwrap();
    problem.bc_type = if boundary == "soft" {
        BoundaryConditionType::Soft
    } else {
        BoundaryConditionType::Rigid
    };
    problem.mesh = if geometry == "quad" {
        generate_cubed_sphere_quad_mesh(radius, 2)
    } else {
        generate_icosphere_mesh(radius, 1)
    };
    if geometry == "nonsmooth" {
        for p in &mut problem.mesh.nodes {
            let maximum = p.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            for coordinate in p {
                *coordinate *= radius / maximum;
            }
        }
        for element in &mut problem.mesh.elements {
            element.area = compute_element_area(
                &problem.mesh.nodes,
                &element.connectivity,
                element.element_type,
            );
            element.center = compute_element_center(&problem.mesh.nodes, &element.connectivity);
            element.normal = compute_element_normal(
                &problem.mesh.nodes,
                &element.connectivity,
                element.element_type,
            );
            element.node_normals = vec![element.normal; element.connectivity.len()];
        }
        problem.incident_field = IncidentField::point_source([0.0; 3], 1.0);
    }
    problem.validate().unwrap();
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_solver_method(SolverMethod::Direct);
    let solver = match basis.as_str() {
        "constant" => solver.with_basis_order(BasisOrder::Constant),
        "linear" => solver.with_continuous_linear(),
        "quadratic" => solver.with_continuous_quadratic(),
        _ => panic!("invalid basis"),
    };
    let elements = solver.prepare_elements(&problem).unwrap();
    let start = std::time::Instant::now();
    let matrix = if problem.bc_type == BoundaryConditionType::Soft {
        solver
            .assemble_soft_dirichlet_matrix(&problem, &elements)
            .unwrap()
    } else {
        let AssemblyResult::Dense(matrix, _) = solver
            .assemble_system_stabilized(
                &elements,
                &problem.mesh.nodes,
                &problem.physics,
                PhysicsParams::optimal_formulation_sign(problem.ka()),
                PhysicsParams::optimal_beta_scale(problem.ka()),
            )
            .unwrap()
        else {
            panic!("C1 requires the production dense matrix");
        };
        matrix
    };
    let assembly_ms = start.elapsed().as_secs_f64() * 1e3;
    let n = matrix.nrows();
    let entries: Vec<_> = (0..n)
        .flat_map(|i| {
            let matrix = &matrix;
            (0..n).map(move |j| [matrix[[i, j]].re, matrix[[i, j]].im])
        })
        .collect();
    let payload = serde_json::json!({"geometry":geometry,"basis":basis,"boundary":boundary,
        "N":n,"panels":elements.len(),"ka":0.5,"matrix_row_major":entries,
        "geometry_nodes":problem.mesh.nodes,"geometry_connectivity":elements.iter().map(|e| &e.connectivity).collect::<Vec<_>>(),
        "assembly_including_quadrature_ms":assembly_ms,"matrix_bytes":n*n*16,
        "compression_rank":null,"compression_rank_reason":"production Direct TBEM/Galerkin matrix has no compression",
        "soft_galerkin_quadrature_order":if boundary=="soft" && basis!="constant" {Some(solver.soft_dirichlet_quadrature_order())} else {None},
        "scope":"exact private production assembly branch used by matching C1 solve; coefficients at kR=.5; conditioning computed independently from exported matrix"});
    std::fs::write(output, serde_json::to_vec(&payload).unwrap()).unwrap();
}
