//! Native numeric refresh is certified against fresh systems after dependency changes.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use sonium_bem::core::assembly::tbem::{CudaTbemGmresSession, build_tbem_system_stabilized};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
use sonium_compute::{
    Backend, CudaBackend, CudaFailureInjectionPoint, MemoryPool, MemoryPoolConfig,
};
use sonium_solvers::iterative::{BackendKrylovConfig, DeviceInitialGuess};

#[test]
fn material_boundary_and_schedule_updates_refresh_numeric_state_and_failures_unpublish() {
    let backend = match CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "{error}"
            );
            eprintln!("SKIP B5 native invalidation: {error}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(256 << 20)).unwrap();
    let mesh = generate_icosphere_mesh(0.2, 0);
    let mut elements = mesh.elements.clone();
    for (i, e) in elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
            velocity: vec![C::new(0.001, -0.002)],
            admittance: C::new(0.0001, 0.0002),
        };
    }
    let first = PhysicsParams::new(80.0, 343.0, 1.21, false);
    let controls = BackendKrylovConfig {
        restart: 20,
        max_iterations: 200,
        tolerance: 1e-10,
        require_native: true,
        ..Default::default()
    };
    let mut session = CudaTbemGmresSession::try_new(
        &pool,
        &elements,
        &mesh.nodes,
        &first,
        first.burton_miller_beta_scaled(4.0),
        controls,
    )
    .unwrap();
    for (index, (frequency, speed, density)) in [
        (80.0, 343.0, 1.21),
        (83.0, 310.0, 1.6),
        (450.0, 360.0, 1.1),
        (81.0, 343.0, 1.21),
    ]
    .into_iter()
    .enumerate()
    {
        let physics = PhysicsParams::new(frequency, speed, density, false);
        for (i, e) in elements.iter_mut().enumerate() {
            e.boundary_condition = if index == 2 && i % 3 == 0 {
                BoundaryCondition::Pressure(vec![C::new(0.03, -0.01)])
            } else {
                BoundaryCondition::VelocityWithAdmittance {
                    velocity: vec![C::new(0.001 * (index + 1) as f64, -0.002)],
                    admittance: C::new(0.0001 * (index + 1) as f64, 0.0002),
                }
            };
        }
        session
            .solve_device(
                &elements,
                &mesh.nodes,
                &physics,
                physics.burton_miller_beta_scaled(4.0),
                None,
                if index == 0 {
                    DeviceInitialGuess::Zero
                } else {
                    DeviceInitialGuess::PreviousSolution
                },
            )
            .unwrap();
        let mut x = vec![C::default(); elements.len()];
        pool.backend()
            .try_copy_d2h(session.solution_device().unwrap(), &mut x)
            .unwrap();
        let fresh = build_tbem_system_stabilized(&elements, &mesh.nodes, &physics, 1.0, 4.0);
        let ax = fresh.matrix.matvec(&x);
        let residual = ax
            .iter()
            .zip(&fresh.rhs)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>()
            .sqrt()
            / fresh.rhs.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        assert!(residual < 1e-7, "update{index} residual{residual}");
    }
    let beta = first.burton_miller_beta_scaled(4.0);
    let mut changed = mesh.nodes.clone();
    changed[0][0] += 0.001;
    assert!(
        session
            .solve_device(
                &elements,
                &changed,
                &first,
                beta,
                None,
                DeviceInitialGuess::Zero
            )
            .is_err()
    );
    assert!(session.solution_device().is_none());
    assert!(
        session
            .solve_device(
                &elements,
                &mesh.nodes,
                &first,
                beta,
                None,
                DeviceInitialGuess::PreviousSolution
            )
            .is_err()
    );
    session
        .solve_device(
            &elements,
            &mesh.nodes,
            &first,
            beta,
            None,
            DeviceInitialGuess::Zero,
        )
        .unwrap();
    pool.backend()
        .inject_failure(CudaFailureInjectionPoint::Launch);
    assert!(
        session
            .solve_device(
                &elements,
                &mesh.nodes,
                &first,
                beta,
                None,
                DeviceInitialGuess::PreviousSolution
            )
            .is_err()
    );
    assert!(session.solution_device().is_none());
    pool.backend().recover_after_error().unwrap();
    assert!(
        session
            .solve_device(
                &elements,
                &mesh.nodes,
                &first,
                beta,
                None,
                DeviceInitialGuess::PreviousSolution
            )
            .is_err()
    );
    session
        .solve_device(
            &elements,
            &mesh.nodes,
            &first,
            beta,
            None,
            DeviceInitialGuess::Zero,
        )
        .unwrap();
}
