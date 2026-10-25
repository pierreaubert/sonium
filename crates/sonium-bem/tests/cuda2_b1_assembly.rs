//! Checked fused TBEM reuse and retained direct-solve integration.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::assembly::tbem::{
    CudaTbemAssemblyWorkspace, CudaTbemSolveSession, build_tbem_system_with_beta_parallel,
};
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};

#[test]
fn fused_tbem_refresh_rejects_stale_charts_and_preserves_certification() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            eprintln!("SKIP fused TBEM integration: {e}");
            return;
        }
    };
    let pool = MemoryPool::new(b, MemoryPoolConfig::with_cap(128 << 20)).unwrap();
    let b = pool.backend();
    let mesh = generate_icosphere_mesh(1.0, 0);
    let mut elements = mesh.elements.clone();
    for (i, e) in elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
        e.boundary_condition =
            BoundaryCondition::Pressure(vec![Complex64::new(0.2 + 0.01 * i as f64, -0.1)]);
    }
    let physics = PhysicsParams::new(343.0 / (2.0 * std::f64::consts::PI), 343.0, 1.21, false);
    let mut workspace =
        CudaTbemAssemblyWorkspace::new(&elements, &mesh.nodes, &physics, b).unwrap();
    assert!(!workspace.fused_assembly_enabled());
    workspace.try_enable_fused_assembly(pool.clone()).unwrap();
    assert!(workspace.fused_assembly_enabled());
    let used = pool.bytes_in_use();
    workspace.try_enable_fused_assembly(pool.clone()).unwrap();
    assert_eq!(used, pool.bytes_in_use());
    let mut session = CudaTbemSolveSession::new(&elements, &mesh.nodes, &physics, b).unwrap();
    session.try_enable_fused_assembly(pool.clone()).unwrap();
    for (step, rho) in [(0, 1.21), (1, 1.21), (2, 1.3)] {
        let physics = PhysicsParams::new(
            (1.0 + 0.01 * step as f64) * 343.0 / (2.0 * std::f64::consts::PI),
            343.0,
            rho,
            false,
        );
        elements[0].boundary_condition =
            BoundaryCondition::Pressure(vec![Complex64::new(0.3 + step as f64 * 0.01, 0.1)]);
        let beta = physics.burton_miller_beta();
        let cpu = build_tbem_system_with_beta_parallel(&elements, &mesh.nodes, &physics, beta);
        let report = session
            .solve(&elements, &mesh.nodes, &physics, beta, b, 1e-10)
            .unwrap();
        assert!(report.relative_residual < 1e-10);
        let mut x = vec![Complex64::default(); elements.len()];
        b.try_copy_d2h(session.solution().unwrap(), &mut x).unwrap();
        let num = (0..x.len())
            .map(|i| {
                ((0..x.len())
                    .map(|j| cpu.matrix[[i, j]] * x[j])
                    .sum::<Complex64>()
                    - cpu.rhs[i])
                    .norm_sqr()
            })
            .sum::<f64>();
        let den = cpu.rhs.iter().map(|v| v.norm_sqr()).sum::<f64>();
        assert!((num / den).sqrt() < 1e-10);
    }
    let mut changed_nodes = mesh.nodes.clone();
    changed_nodes[0][0] += 1e-3;
    assert!(
        workspace
            .assemble_device(
                &elements,
                &changed_nodes,
                &physics,
                physics.burton_miller_beta(),
                b
            )
            .is_err()
    );
    let changed_frequency = PhysicsParams::new(
        100.0 * 343.0 / (2.0 * std::f64::consts::PI),
        343.0,
        1.21,
        false,
    );
    assert!(
        workspace
            .assemble_device(
                &elements,
                &mesh.nodes,
                &changed_frequency,
                changed_frequency.burton_miller_beta(),
                b
            )
            .is_err()
    );
    // A rejected numeric generation does not poison the original valid chart.
    workspace
        .assemble_device(
            &elements,
            &mesh.nodes,
            &physics,
            physics.burton_miller_beta(),
            b,
        )
        .unwrap();
    workspace.disable_fused_assembly();
    assert!(!workspace.fused_assembly_enabled());
    workspace
        .assemble_device(
            &elements,
            &mesh.nodes,
            &physics,
            physics.burton_miller_beta(),
            b,
        )
        .unwrap();
    session.disable_fused_assembly();
    session
        .solve(
            &elements,
            &mesh.nodes,
            &physics,
            physics.burton_miller_beta(),
            b,
            1e-10,
        )
        .unwrap();
}
