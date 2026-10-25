//! CUDA2 prepared PCG numerical, replay and refresh contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use sonium_compute::cuda::CudaPcgPrepared;
use sonium_compute::{CudaBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PersistentDeviceCsr};

fn pool(cap: usize) -> Option<MemoryPool<CudaBackend>> {
    match CudaBackend::new_default() {
        Ok(backend) => Some(MemoryPool::new(backend, MemoryPoolConfig::with_cap(cap)).unwrap()),
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "{error}"
            );
            eprintln!("SKIP cuda_pcg_fused: {error}");
            None
        }
    }
}
fn matrix(
    pool: &MemoryPool<CudaBackend>,
    n: usize,
    scale: f64,
) -> PersistentDeviceCsr<CudaBackend, f64> {
    let mut rows = vec![0];
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        if i > 0 {
            cols.push((i - 1) as i32);
            vals.push(-scale);
        }
        cols.push(i as i32);
        vals.push(3.0 * scale);
        if i + 1 < n {
            cols.push((i + 1) as i32);
            vals.push(-scale);
        }
        rows.push(cols.len() as i32);
    }
    PersistentDeviceCsr::try_from_device_csr(
        pool.backend(),
        DeviceCsr::try_from_host(pool.backend(), n, n, &rows, &cols, &vals).unwrap(),
    )
    .unwrap()
}
fn residual(x: &[f64], b: &[f64], scale: f64) -> f64 {
    let mut r = 0.0_f64;
    let mut bn = 0.0_f64;
    for i in 0..x.len() {
        let mut ax = 3.0 * scale * x[i];
        if i > 0 {
            ax -= scale * x[i - 1];
        }
        if i + 1 < x.len() {
            ax -= scale * x[i + 1];
        }
        r = r.hypot(b[i] - ax);
        bn = bn.hypot(b[i]);
    }
    r / if bn == 0.0 { 1.0 } else { bn }
}
#[test]
fn cuda_pcg_fused_replay_reuse_and_refresh() {
    let Some(pool) = pool(1 << 26) else { return };
    // Tail lengths and more than one reduction block; repeat with graph disabled
    // to ensure the same arithmetic is independently enqueued correctly.
    for replay in [false, true] {
        let n = 1027;
        let operator = matrix(&pool, n, 1.0);
        let values = operator.nnz();
        let mut solve =
            CudaPcgPrepared::try_new(&pool, operator, &vec![1.0 / 3.0; n], 1e-10, 200, replay)
                .unwrap();
        let rhs: Vec<_> = (0..n).map(|i| 1.0 + (i % 17) as f64 / 17.0).collect();
        let mut x = vec![0.0; n];
        for factor in [1.0, 2.0] {
            let b: Vec<_> = rhs.iter().map(|v| v * factor).collect();
            solve.try_reset(&b, None).unwrap();
            let status = solve.try_solve().unwrap();
            assert_eq!(status.status, 1, "{status:?}");
            solve.try_download_solution(&mut x).unwrap();
            assert!(residual(&x, &b, 1.0) < 1e-10);
            // Converged warm start exits before any division or update.
            solve.try_reset(&b, Some(&x)).unwrap();
            let status = solve.try_solve().unwrap();
            assert_eq!(status.status, 1);
            assert_eq!(status.iterations, 0);
        }
        solve.try_reset(&vec![0.0; n], None).unwrap();
        let status = solve.try_solve().unwrap();
        assert_eq!(status.status, 1);
        assert_eq!(status.iterations, 0);
        assert!(solve.try_reset(&vec![f64::NAN; n], None).is_err());
        assert!(solve.try_solve().is_err());
        // Failed refresh must invalidate both numeric readiness and old replay.
        assert!(
            solve
                .try_refresh(&vec![0.0; values], &vec![-1.0; n])
                .is_err()
        );
        assert!(solve.try_reset(&rhs, None).is_err());
        let mut refreshed = Vec::new();
        for i in 0..n {
            if i > 0 {
                refreshed.push(-2.0);
            }
            refreshed.push(6.0);
            if i + 1 < n {
                refreshed.push(-2.0);
            }
        }
        solve.try_refresh(&refreshed, &vec![1.0 / 6.0; n]).unwrap();
        solve.try_reset(&rhs, None).unwrap();
        assert_eq!(solve.try_solve().unwrap().status, 1);
        solve.try_download_solution(&mut x).unwrap();
        assert!(residual(&x, &rhs, 2.0) < 1e-10);
    }
}
#[test]
fn cuda_pcg_fused_limits_curvature_types_and_quota() {
    let Some(pool) = pool(1 << 26) else { return };
    for (diagonal, budget, expected) in [(2.0, 5, 1), (-1.0, 5, 2), (2.0, 0, 4)] {
        let operator =
            PersistentDeviceCsr::try_from_host_diagonal(pool.backend(), &[diagonal; 17]).unwrap();
        let mut solve =
            CudaPcgPrepared::try_new(&pool, operator, &[1.0; 17], 1e-12, budget, true).unwrap();
        solve.try_reset(&[1.0; 17], None).unwrap();
        let status = solve.try_solve().unwrap();
        assert_eq!(status.status, expected, "{status:?}");
        if expected == 1 {
            assert_eq!(status.iterations, 1);
        }
    }
    let operator = matrix(&pool, 17, 1.0);
    let mut limited =
        CudaPcgPrepared::try_new(&pool, operator, &[1.0 / 3.0; 17], 1e-12, 1, true).unwrap();
    limited.try_reset(&[1.0; 17], None).unwrap();
    let status = limited.try_solve().unwrap();
    assert_eq!(status.status, 4);
    assert_eq!(status.iterations, 1);
    let operator = PersistentDeviceCsr::try_from_host_diagonal(
        pool.backend(),
        &[num_complex::Complex64::new(1.0, 0.0)],
    )
    .unwrap();
    assert!(
        CudaPcgPrepared::try_new(
            &pool,
            operator,
            &[num_complex::Complex64::new(1.0, 0.0)],
            1e-8,
            10,
            true
        )
        .is_err()
    );
    let tiny = MemoryPool::new(
        CudaBackend::new_default().unwrap(),
        MemoryPoolConfig::with_cap(64 * 1024),
    )
    .unwrap();
    let operator = matrix(&tiny, 1027, 1.0);
    assert!(CudaPcgPrepared::try_new(&tiny, operator, &[1.0 / 3.0; 1027], 1e-8, 10, true).is_err());
}
#[test]
fn cuda_pcg_fused_f32_and_scaled_norm_policy() {
    let Some(pool) = pool(1 << 26) else { return };
    let operator =
        PersistentDeviceCsr::try_from_host_diagonal(pool.backend(), &[2.0f32; 259]).unwrap();
    let mut solve =
        CudaPcgPrepared::try_new(&pool, operator, &[0.5f32; 259], 1e-5, 10, true).unwrap();
    solve.try_reset(&[1.0f32; 259], None).unwrap();
    let status = solve.try_solve().unwrap();
    assert_eq!(status.status, 1);
    assert_eq!(status.iterations, 1);
    let mut x = vec![0.0f32; 259];
    solve.try_download_solution(&mut x).unwrap();
    assert!(x.iter().all(|v| (*v - 0.5).abs() < 1e-6));
    // Stable Euclidean norm still succeeds above sqrt(MAX); scalar dot overflow
    // is explicit nonfinite termination rather than false zero/convergence.
    for scale in [1e-100, 1e100, 1e200] {
        let op =
            PersistentDeviceCsr::try_from_host_diagonal(pool.backend(), &[1.0f64; 17]).unwrap();
        let mut s = CudaPcgPrepared::try_new(&pool, op, &[1.0; 17], 1e-10, 10, true).unwrap();
        s.try_reset(&[scale; 17], None).unwrap();
        let status = s.try_solve().unwrap();
        if scale < 1e150 {
            assert_eq!(status.status, 1, "{status:?}");
        } else {
            assert_eq!(status.status, 3);
            assert!(status.residual_norm.is_finite());
        }
    }
}

#[test]
fn cuda_pcg_private_capture_allows_concurrent_foreign_copies() {
    use sonium_compute::Backend;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let Some(pool) = pool(1 << 27) else { return };
    let stop = AtomicBool::new(false);
    let progress = AtomicUsize::new(0);
    let start = Barrier::new(2);
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let mut foreign = pool.try_alloc::<f64>(64).unwrap();
    std::thread::scope(|scope| {
        let _stop_on_drop = StopOnDrop(&stop);
        let copy = scope.spawn(|| {
            let backend = pool.backend();
            let mut values = [0.0; 64];
            let mut observed = [0.0; 64];
            let mut epoch = 0;
            start.wait();
            while !stop.load(Ordering::Acquire) || epoch < 16 {
                for (i, v) in values.iter_mut().enumerate() {
                    *v = epoch as f64 + i as f64 / 128.0;
                }
                backend.try_copy_h2d(&values, foreign.raw_mut()).unwrap();
                backend.try_copy_d2h(foreign.raw(), &mut observed).unwrap();
                assert_eq!(
                    values, observed,
                    "foreign copy must not be captured or replayed"
                );
                progress.fetch_add(1, Ordering::Release);
                epoch += 1;
            }
        });
        start.wait();
        for round in 0..8 {
            let n = 259;
            let op = matrix(&pool, n, 1.0);
            let mut prepared =
                CudaPcgPrepared::try_new(&pool, op, &vec![1.0 / 3.0; n], 1e-10, 200, true).unwrap();
            let rhs: Vec<_> = (0..n)
                .map(|i| 1.0 + ((i + round) % 17) as f64 / 17.0)
                .collect();
            prepared.try_reset(&rhs, None).unwrap();
            assert_eq!(prepared.try_solve().unwrap().status, 1);
            let mut x = vec![0.0; n];
            prepared.try_download_solution(&mut x).unwrap();
            assert!(residual(&x, &rhs, 1.0) < 1e-10);
            let mut values = Vec::new();
            for i in 0..n {
                if i > 0 {
                    values.push(-2.0);
                }
                values.push(6.0);
                if i + 1 < n {
                    values.push(-2.0);
                }
            }
            prepared.try_refresh(&values, &vec![1.0 / 6.0; n]).unwrap();
            prepared.try_reset(&rhs, None).unwrap();
            assert_eq!(prepared.try_solve().unwrap().status, 1);
            prepared.try_download_solution(&mut x).unwrap();
            assert!(residual(&x, &rhs, 2.0) < 1e-10);
        }
        stop.store(true, Ordering::Release);
        copy.join().unwrap();
    });
    assert!(progress.load(Ordering::Acquire) >= 16);
}

#[test]
fn cuda_pcg_private_capture_allows_concurrent_preparation() {
    use std::sync::Barrier;
    let Some(pool) = pool(1 << 27) else { return };
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for worker in 0..2 {
            let pool = &pool;
            let start = &start;
            workers.push(scope.spawn(move || {
                start.wait();
                for round in 0..6 {
                    let n = 257;
                    let op = matrix(pool, n, 1.0);
                    let mut prepared =
                        CudaPcgPrepared::try_new(pool, op, &vec![1.0 / 3.0; n], 1e-10, 200, true)
                            .unwrap();
                    let rhs: Vec<_> = (0..n)
                        .map(|i| 1.0 + ((i + round + worker) % 19) as f64 / 19.0)
                        .collect();
                    prepared.try_reset(&rhs, None).unwrap();
                    assert_eq!(prepared.try_solve().unwrap().status, 1);
                    let mut x = vec![0.0; n];
                    prepared.try_download_solution(&mut x).unwrap();
                    assert!(residual(&x, &rhs, 1.0) < 1e-10);
                }
            }));
        }
        start.wait();
        for worker in workers {
            worker.join().unwrap();
        }
    });
}
