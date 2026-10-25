//! Numerical and reuse contracts for the explicit CPU fused PCG candidate.

// Rust guideline compliant 2026-02-21
use sonium_compute::pcg::cpu_fused::CpuPcgJacobiWorkspace;
use sonium_compute::{
    Backend, CpuBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PcgBackendConfig, ReductionMode,
};

fn diagonal(n: usize, value: f64) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    (
        (0..=n).map(|i| i as i32).collect(),
        (0..n).map(|i| i as i32).collect(),
        vec![value; n],
    )
}

#[test]
fn cpu_fused_pcg_reuses_warm_and_zero_rhs_and_rejects_invalid_updates() {
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(1 << 24)).unwrap();
    let cpu = pool.backend();
    let n = 8195;
    let (rows, cols, vals) = diagonal(n, 2.0);
    let a = DeviceCsr::try_from_host(cpu, n, n, &rows, &cols, &vals).unwrap();
    let mut workspace =
        CpuPcgJacobiWorkspace::try_new(&pool, &vec![0.5; n], ReductionMode::Fast).unwrap();
    let mut rhs = pool.try_alloc::<f64>(n).unwrap();
    let mut output = pool.try_alloc::<f64>(n).unwrap();
    let mut guess = pool.try_alloc::<f64>(n).unwrap();
    let config = PcgBackendConfig {
        max_iterations: 10,
        tolerance: 1e-12,
    };
    for value in [1.0, 3.0] {
        cpu.try_copy_h2d(&vec![value; n], rhs.raw_mut()).unwrap();
        let status = workspace
            .try_solve(cpu, &a, rhs.raw(), None, output.raw_mut(), &config)
            .unwrap();
        assert!(status.converged);
        assert_eq!(status.iterations, 1);
        assert!(
            output
                .raw()
                .as_slice()
                .iter()
                .all(|x| (*x - value / 2.0).abs() < 1e-14)
        );
        cpu.try_copy_d2d(output.raw(), guess.raw_mut()).unwrap();
        let status = workspace
            .try_solve(
                cpu,
                &a,
                rhs.raw(),
                Some(guess.raw()),
                output.raw_mut(),
                &config,
            )
            .unwrap();
        assert!(status.converged);
        assert_eq!(status.iterations, 0);
    }
    assert!(workspace.try_update_inverse(&vec![-1.0; n]).is_err());
    assert!(workspace.try_update_inverse(&[0.5]).is_err());
    cpu.try_copy_h2d(&vec![0.0; n], rhs.raw_mut()).unwrap();
    let status = workspace
        .try_solve(
            cpu,
            &a,
            rhs.raw(),
            Some(guess.raw()),
            output.raw_mut(),
            &config,
        )
        .unwrap();
    assert!(status.converged);
    assert!(output.raw().as_slice().iter().all(|x| *x == 0.0));
}

#[test]
fn cpu_fused_pcg_f32_and_invalid_curvature_and_quota() {
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let cpu = pool.backend();
    let n = 33;
    let rows: Vec<_> = (0..=n).map(|i| i as i32).collect();
    let cols: Vec<_> = (0..n).map(|i| i as i32).collect();
    let a = DeviceCsr::try_from_host(cpu, n, n, &rows, &cols, &vec![2f32; n]).unwrap();
    let bad = DeviceCsr::try_from_host(cpu, n, n, &rows, &cols, &vec![-2f32; n]).unwrap();
    let mut workspace =
        CpuPcgJacobiWorkspace::try_new(&pool, &vec![0.5f32; n], ReductionMode::Deterministic)
            .unwrap();
    let mut rhs = pool.try_alloc::<f32>(n).unwrap();
    let mut output = pool.try_alloc::<f32>(n).unwrap();
    cpu.try_copy_h2d(&vec![1f32; n], rhs.raw_mut()).unwrap();
    let config = PcgBackendConfig {
        max_iterations: 10,
        tolerance: 1e-5f32,
    };
    assert!(
        workspace
            .try_solve(cpu, &a, rhs.raw(), None, output.raw_mut(), &config)
            .unwrap()
            .converged
    );
    assert!(
        workspace
            .try_solve(cpu, &bad, rhs.raw(), None, output.raw_mut(), &config)
            .is_err()
    );
    assert!(
        !workspace
            .try_solve(
                cpu,
                &a,
                rhs.raw(),
                None,
                output.raw_mut(),
                &PcgBackendConfig {
                    max_iterations: 0,
                    tolerance: 1e-5
                }
            )
            .unwrap()
            .converged
    );
    let tiny = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(32)).unwrap();
    assert!(CpuPcgJacobiWorkspace::try_new(&tiny, &[0.5f64; 10], ReductionMode::Fast).is_err());
}

#[test]
fn cpu_fused_pcg_deterministic_results_ignore_thread_count() {
    let n = 17003;
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(1 << 24)).unwrap();
    let cpu = pool.backend();
    let (rows, cols, vals) = diagonal(n, 2.0);
    let a = DeviceCsr::try_from_host(cpu, n, n, &rows, &cols, &vals).unwrap();
    let mut rhs = pool.try_alloc::<f64>(n).unwrap();
    let mut output = pool.try_alloc::<f64>(n).unwrap();
    cpu.try_copy_h2d(
        &(0..n)
            .map(|i| 1.0 + (i % 97) as f64 / 97.0)
            .collect::<Vec<_>>(),
        rhs.raw_mut(),
    )
    .unwrap();
    let mut results = Vec::new();
    for threads in [1, 4] {
        let mut workspace =
            CpuPcgJacobiWorkspace::try_new(&pool, &vec![0.5; n], ReductionMode::Reproducible)
                .unwrap();
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let status = thread_pool
            .install(|| {
                workspace.try_solve(
                    cpu,
                    &a,
                    rhs.raw(),
                    None,
                    output.raw_mut(),
                    &PcgBackendConfig {
                        max_iterations: 10,
                        tolerance: 1e-12,
                    },
                )
            })
            .unwrap();
        assert!(status.converged);
        results.push(output.raw().as_slice().to_vec());
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn cpu_fused_pcg_parallel_phases_match_spd_solution() {
    let n = 17003;
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(1 << 24)).unwrap();
    let cpu = pool.backend();
    let mut rows = Vec::new();
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        rows.push(columns.len() as i32);
        if i > 0 {
            columns.push(i as i32 - 1);
            values.push(-1.0f64);
        }
        columns.push(i as i32);
        values.push(3.0);
        if i + 1 < n {
            columns.push(i as i32 + 1);
            values.push(-1.0);
        }
    }
    rows.push(columns.len() as i32);
    let a = DeviceCsr::try_from_host(cpu, n, n, &rows, &columns, &values).unwrap();
    let mut rhs = pool.try_alloc::<f64>(n).unwrap();
    let mut output = pool.try_alloc::<f64>(n).unwrap();
    let mut host_rhs = vec![1.0; n];
    host_rhs[0] = 2.0;
    host_rhs[n - 1] = 2.0;
    cpu.try_copy_h2d(&host_rhs, rhs.raw_mut()).unwrap();
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut workspace =
        CpuPcgJacobiWorkspace::try_new(&pool, &vec![1.0 / 3.0; n], ReductionMode::Fast).unwrap();
    let status = workers
        .install(|| {
            workspace.try_solve(
                cpu,
                &a,
                rhs.raw(),
                None,
                output.raw_mut(),
                &PcgBackendConfig {
                    max_iterations: 100,
                    tolerance: 1e-10,
                },
            )
        })
        .unwrap();
    assert!(status.converged);
    assert!(status.iterations > 1);
    assert!(
        output
            .raw()
            .as_slice()
            .iter()
            .all(|x| (*x - 1.0).abs() < 1e-7)
    );
}
