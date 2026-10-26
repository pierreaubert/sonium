//! Checked public BEM calls reject capture before validation, uploads or growth.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use sonium_bem::core::assembly::mlfmm::{
    build_cluster_tree, build_mlfmm_system_stabilized_checked,
};
use sonium_bem::core::assembly::tbem::CudaTbemAssemblyWorkspace;
use sonium_bem::core::bem_solver::{
    CudaHMatrixAction, CudaHMatrixPreconditioner, CudaMlfmmPreconditioner,
};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::{AssemblyMethod, BemProblem, BemSolver, SolverMethod};
use sonium_compute::Transpose;
use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_solvers::iterative::{BackendKrylovConfig, DeviceInitialGuess};

fn rejected_without_work<E: std::fmt::Debug>(
    pool: &MemoryPool<CudaBackend>,
    call: impl FnOnce() -> Result<(), E>,
) {
    let backend = pool.backend();
    let mut marker = pool.try_alloc::<C>(1).unwrap();
    let value = [C::new(7.0, -2.0)];
    backend.try_copy_h2d(&value, marker.raw_mut()).unwrap();
    backend
        .try_scale(C::new(1.0, 0.0), marker.raw_mut())
        .unwrap();
    backend.try_synchronize().unwrap();
    let bytes = pool.bytes_in_use();
    let graph = backend
        .try_capture_graph_checked(|b| {
            let before = b.begin_runtime_stats();
            assert!(call().is_err());
            let stats = b.runtime_stats_since(before);
            assert_eq!(stats.allocation_operations, 0);
            assert_eq!(stats.kernel_launches, 0);
            assert_eq!(stats.synchronization_calls, 0);
            assert_eq!(stats.transfer.h2d_bytes, 0);
            assert_eq!(stats.transfer.d2h_bytes, 0);
            assert_eq!(pool.bytes_in_use(), bytes);
            // An independent known node proves the rejected call did not invalidate
            // capture. Its buffer remains owned until after replay and completion.
            b.try_scale(C::new(1.0, 0.0), marker.raw_mut())
        })
        .expect("checked rejection must leave the caller capture valid");
    graph.try_launch().unwrap();
    backend.try_synchronize().unwrap();
    let mut observed = [C::default()];
    backend.try_copy_d2h(marker.raw(), &mut observed).unwrap();
    assert_eq!(observed, value);
}

#[test]
fn public_numeric_entrypoints_reject_capture_before_any_device_work() {
    let backend = match CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "required native CUDA unavailable: {error}"
            );
            eprintln!("SKIP native BEM capture admission: {error}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 30)).unwrap();
    let mut problem = BemProblem::try_rigid_sphere_scattering(0.2, 100.0, 343.0, 1.21).unwrap();
    problem.mesh = generate_icosphere_mesh(0.2, 0);
    let n = problem.mesh.elements.len();
    let mut elements = problem.mesh.elements.clone();
    for (i, e) in elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
    }
    let beta = problem.physics.burton_miller_beta();
    let mut assembly = CudaTbemAssemblyWorkspace::new(
        &elements,
        &problem.mesh.nodes,
        &problem.physics,
        pool.backend(),
    )
    .unwrap();
    assembly.try_enable_fused_assembly(pool.clone()).unwrap();
    rejected_without_work(&pool, || {
        assembly
            .assemble_device(
                &elements,
                &problem.mesh.nodes,
                &problem.physics,
                beta,
                pool.backend(),
            )
            .map(|_| ())
    });
    // The first numeric call still has no route/result storage before rejection.
    assembly
        .assemble_device(
            &elements,
            &problem.mesh.nodes,
            &problem.physics,
            beta,
            pool.backend(),
        )
        .unwrap();
    let mut dense = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .prepare_cuda(&problem, pool.backend())
        .unwrap();
    dense.try_enable_fused_assembly(pool.clone()).unwrap();
    dense.solve_device(&problem).unwrap();
    let pressure = dense.download_solution().unwrap().surface_pressure;
    rejected_without_work(&pool, || dense.download_solution().map(|_| ()));
    assert_eq!(
        dense.download_solution().unwrap().surface_pressure,
        pressure
    );
    rejected_without_work(&pool, || dense.solve_device(&problem).map(|_| ()));
    assert!(dense.solution_device().is_none());
    let solver = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Hmatrix)
        .with_solver_method(SolverMethod::Gmres)
        .with_tolerance(1e-8);
    let mut h = solver
        .prepare_cuda_hmatrix_batched(&problem, &pool, CudaHMatrixPreconditioner::Jacobi)
        .unwrap();
    h.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
        .unwrap();
    let pressure = h.download_solution().unwrap().surface_pressure;
    rejected_without_work(&pool, || h.download_solution().map(|_| ()));
    assert_eq!(h.download_solution().unwrap().surface_pressure, pressure);
    rejected_without_work(&pool, || {
        h.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
            .map(|_| ())
    });
    assert!(h.solution_device().is_none() && h.rhs_device().is_none());
    let mut rhs = pool.try_alloc::<C>(n).unwrap();
    pool.backend()
        .try_copy_h2d(&vec![C::default(); n], rhs.raw_mut())
        .unwrap();
    let mut linear = solver
        .prepare_cuda_hmatrix_block_batched(
            &problem,
            &pool,
            CudaHMatrixPreconditioner::Jacobi,
            CudaHMatrixAction::Forward,
        )
        .unwrap();
    linear
        .solve_device(rhs.raw(), DeviceInitialGuess::Zero)
        .unwrap();
    rejected_without_work(&pool, || {
        linear
            .solve_device(rhs.raw(), DeviceInitialGuess::Zero)
            .map(|_| ())
    });
    let mut block_rhs = pool.try_alloc::<C>(2 * n).unwrap();
    pool.backend()
        .try_copy_h2d(&vec![C::default(); 2 * n], block_rhs.raw_mut())
        .unwrap();
    linear
        .solve_block_device(block_rhs.raw(), 2, DeviceInitialGuess::Zero)
        .unwrap();
    rejected_without_work(&pool, || {
        linear
            .solve_block_device(block_rhs.raw(), 2, DeviceInitialGuess::Zero)
            .map(|_| ())
    });
    let msolver = solver.with_assembly_method(AssemblyMethod::Mlfmm);
    let mut m = msolver
        .prepare_cuda_mlfmm_batched(&problem, &pool, CudaMlfmmPreconditioner::Jacobi, 16)
        .unwrap();
    m.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
        .unwrap();
    let pressure = m.download_solution().unwrap().surface_pressure;
    rejected_without_work(&pool, || m.download_solution().map(|_| ()));
    assert_eq!(m.download_solution().unwrap().surface_pressure, pressure);
    rejected_without_work(&pool, || {
        m.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)
            .map(|_| ())
    });
    assert!(m.solution_device().is_none());
    let tree = build_cluster_tree(&elements, 16, &problem.physics);
    let host = build_mlfmm_system_stabilized_checked(
        &elements,
        &problem.mesh.nodes,
        tree,
        &problem.physics,
        1.0,
        0.2,
    )
    .unwrap();
    let controls = BackendKrylovConfig {
        restart: 20,
        max_iterations: 100,
        tolerance: 1e-8,
        require_native: true,
        ..Default::default()
    };
    let mut lower = host
        .try_prepare_cuda_solve_batched(
            &pool,
            Transpose::NoTrans,
            CudaMlfmmPreconditioner::Jacobi,
            controls,
        )
        .unwrap();
    lower
        .solve_device(rhs.raw(), DeviceInitialGuess::Zero)
        .unwrap();
    rejected_without_work(&pool, || {
        lower
            .solve_device(rhs.raw(), DeviceInitialGuess::Zero)
            .map(|_| ())
    });
}
