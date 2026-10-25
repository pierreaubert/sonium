//! Public opt-in CUDA controls retain checked solve and publication semantics.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use sonium_bem::core::bem_solver::{AssemblyMethod, BemProblem, BemSolver};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};

#[test]
fn public_fused_assembly_preserves_factors_output_and_failure_recovery() {
    let backend = match CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "required CUDA backend unavailable: {error}"
            );
            eprintln!("SKIP public fused assembly: {error}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(128 << 20)).unwrap();
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 1);
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_tolerance(1e-10);
    let mut session = solver.prepare_cuda(&problem, pool.backend()).unwrap();
    assert!(!session.fused_assembly_enabled());
    session.solve_device(&problem).unwrap();
    let baseline = session.download_solution().unwrap();
    session.try_enable_fused_assembly(pool.clone()).unwrap();
    assert!(session.fused_assembly_enabled());
    assert!(session.solution_device().is_some());
    let bytes = pool.bytes_in_use();
    session.try_enable_fused_assembly(pool.clone()).unwrap();
    assert_eq!(pool.bytes_in_use(), bytes);
    let outcome = session.solve_device(&problem).unwrap();
    assert!(outcome.factorization_reused);
    assert!(outcome.relative_residual < 1e-10);
    let fused = session.download_solution().unwrap();
    for (a, b) in fused.coefficients().iter().zip(baseline.coefficients()) {
        assert!((*a - *b).norm() < 1e-10);
    }
    let mut invalid = problem.clone();
    invalid.mesh.nodes[0][0] += 1e-3;
    assert!(session.solve_device(&invalid).is_err());
    assert!(session.solution_device().is_none());
    assert!(session.download_solution().is_err());
    session.solve_device(&problem).unwrap();
    session.disable_fused_assembly();
    assert!(!session.fused_assembly_enabled());
    assert!(session.solution_device().is_some());
    session.solve_device(&problem).unwrap();
}
