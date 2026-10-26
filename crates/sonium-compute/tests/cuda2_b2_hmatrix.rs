//! Native packed H-matrix block actions, orientations and publication contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use sonium_compute::{
    Backend, BufferView, CudaBackend, CudaDenseBlockC64Input as Dense, CudaFailureInjectionPoint,
    CudaHMatrixC64, CudaLowRankBlockC64Input as Low, DeviceOperator, MemoryPool, MemoryPoolConfig,
};

fn fixture() -> (Vec<Dense>, Vec<Low>, Vec<C>) {
    let dense = vec![
        Dense {
            row_indices: vec![0, 1, 2],
            col_indices: vec![0, 2, 4],
            matrix: (0..9)
                .map(|j| C::new(j as f64 * 0.1, 0.03 * j as f64 - 0.2))
                .collect(),
        },
        Dense {
            row_indices: vec![1, 3, 4],
            col_indices: vec![1, 2],
            matrix: (0..6)
                .map(|j| C::new(0.7 - j as f64 * 0.09, 0.12))
                .collect(),
        },
    ];
    let low = vec![
        Low {
            row_indices: vec![0, 2, 4],
            col_indices: vec![1, 2, 3],
            rank: 2,
            u: (0..6).map(|j| C::new(0.2 * j as f64, -0.3)).collect(),
            v: (0..6).map(|j| C::new(-0.15 * j as f64, 0.2)).collect(),
        },
        Low {
            row_indices: vec![1, 2],
            col_indices: vec![0, 4],
            rank: 1,
            u: vec![C::new(0.2, 0.4), C::new(-0.3, 0.1)],
            v: vec![C::new(0.7, -0.2), C::new(0.6, 0.3)],
        },
    ];
    let mut matrix = vec![C::default(); 25];
    for b in &dense {
        for (i, &r) in b.row_indices.iter().enumerate() {
            for (j, &c) in b.col_indices.iter().enumerate() {
                matrix[r * 5 + c] += b.matrix[i * b.col_indices.len() + j];
            }
        }
    }
    for b in &low {
        for (i, &r) in b.row_indices.iter().enumerate() {
            for (j, &c) in b.col_indices.iter().enumerate() {
                for k in 0..b.rank {
                    matrix[r * 5 + c] += b.u[i * b.rank + k] * b.v[j * b.rank + k];
                }
            }
        }
    }
    (dense, low, matrix)
}
#[test]
fn packed_block_orientations_and_publication() {
    let backend = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            eprintln!("SKIP native H-matrix: {e}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(32 << 20)).unwrap();
    let (dense, low, matrix) = fixture();
    let operator = CudaHMatrixC64::new_batched(pool.clone(), 5, dense, low).unwrap();
    assert!(operator.is_batched());
    operator.try_reserve_batched_rhs(64).unwrap();
    let b = pool.backend();
    let mut launch_counts = Vec::new();
    for rhs in [1, 4, 16, 64, 3, 1] {
        let values = (0..5 * rhs)
            .map(|j| C::new((j as f64 * 0.17).sin(), (j as f64 * 0.31).cos()))
            .collect::<Vec<_>>();
        let mut x = pool.try_alloc(values.len()).unwrap();
        let mut y = pool.try_alloc(values.len()).unwrap();
        b.try_copy_h2d(&values, x.raw_mut()).unwrap();
        for kind in 0..3 {
            let start = b.begin_runtime_stats();
            match kind {
                0 => operator.try_apply_colmajor(b, rhs, x.raw(), y.raw_mut()),
                1 => operator.try_apply_transpose_colmajor_raw(rhs, x.raw(), y.raw_mut()),
                _ => operator.try_apply_hermitian_colmajor_raw(rhs, x.raw(), y.raw_mut()),
            }
            .unwrap();
            let stats = b.runtime_stats_since(start);
            assert_eq!(stats.allocation_operations, 0, "{stats:?}");
            assert_eq!(stats.transfer.h2d_bytes, 0);
            assert_eq!(stats.transfer.d2h_bytes, 0);
            if kind == 0 {
                launch_counts.push(stats.kernel_launches);
            }
            let mut got = vec![C::default(); values.len()];
            b.try_copy_d2h(y.raw(), &mut got).unwrap();
            for col in 0..rhs {
                for r in 0..5 {
                    let expected = (0..5)
                        .map(|j| {
                            let a = match kind {
                                0 => matrix[r * 5 + j],
                                1 => matrix[j * 5 + r],
                                _ => matrix[j * 5 + r].conj(),
                            };
                            a * values[col * 5 + j]
                        })
                        .sum::<C>();
                    assert!(
                        (expected - got[col * 5 + r]).norm() < 1e-11,
                        "kind={kind} rhs={rhs} row={r}"
                    );
                }
            }
        }
        assert!(
            operator
                .try_apply_colmajor(b, rhs + 1, x.raw(), y.raw_mut())
                .is_err()
        );
        assert!(
            operator
                .try_apply_transpose_colmajor_raw(usize::MAX, x.raw(), y.raw_mut())
                .is_err()
        );
    }
    assert!(
        launch_counts.iter().all(|&count| count == 2),
        "two launches regardless of blocks/RHS: {launch_counts:?}"
    );
    let x = pool.try_alloc::<C>(5).unwrap();
    let mut y = pool.try_alloc::<C>(5).unwrap();
    let sentinel = vec![C::new(123., -456.); 5];
    b.try_copy_h2d(&sentinel, y.raw_mut()).unwrap();
    b.inject_failure(CudaFailureInjectionPoint::Launch);
    assert!(DeviceOperator::try_apply(&operator, b, x.raw(), y.raw_mut()).is_err());
    b.recover_after_error().unwrap();
    let mut after = vec![C::default(); 5];
    b.try_copy_d2h(y.raw(), &mut after).unwrap();
    assert_eq!(after, sentinel);
    DeviceOperator::try_apply(&operator, b, x.raw(), y.raw_mut()).unwrap();
    let retained_bytes = pool.bytes_in_use();
    assert!(operator.try_reserve_batched_rhs(300_000).is_err());
    assert_eq!(
        pool.bytes_in_use(),
        retained_bytes,
        "failed second scratch allocation must roll back"
    );
    assert!(operator.try_reserve_batched_rhs(usize::MAX).is_err());
    DeviceOperator::try_apply(&operator, b, x.raw(), y.raw_mut()).unwrap();
    let mut padded_x = pool.try_alloc::<C>(12).unwrap();
    let mut padded_y = pool.try_alloc::<C>(12).unwrap();
    let input_view = BufferView::new(12, 1, 5, 2).unwrap();
    let output_view = BufferView::new(12, 2, 5, 2).unwrap();
    let padding = C::new(321., -654.);
    let mut padded_input = vec![padding; 12];
    for j in 0..5 {
        padded_input[1 + 2 * j] = C::new(0.1 * j as f64, -0.3);
    }
    b.try_copy_h2d(&padded_input, padded_x.raw_mut()).unwrap();
    for kind in 0..3 {
        b.try_copy_h2d(&[padding; 12], padded_y.raw_mut()).unwrap();
        match kind {
            0 => operator.try_apply_view(&padded_x, input_view, &mut padded_y, output_view),
            1 => {
                operator.try_apply_transpose_view(&padded_x, input_view, &mut padded_y, output_view)
            }
            _ => {
                operator.try_apply_hermitian_view(&padded_x, input_view, &mut padded_y, output_view)
            }
        }
        .unwrap();
        let mut actual = vec![C::default(); 12];
        b.try_copy_d2h(padded_y.raw(), &mut actual).unwrap();
        for (index, value) in actual.iter().enumerate() {
            if (2..=10).contains(&index) && index % 2 == 0 {
                let row = (index - 2) / 2;
                let expected: C = (0..5)
                    .map(|j| {
                        let a = match kind {
                            0 => matrix[row * 5 + j],
                            1 => matrix[j * 5 + row],
                            _ => matrix[j * 5 + row].conj(),
                        };
                        a * padded_input[1 + 2 * j]
                    })
                    .sum();
                assert!((*value - expected).norm() < 1e-11);
            } else {
                assert_eq!(*value, padding);
            }
        }
    }
    b.try_copy_h2d(&[padding; 12], padded_y.raw_mut()).unwrap();
    let capture_bytes = pool.bytes_in_use();
    let capture_before = b.begin_runtime_stats();
    b.stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    assert!(DeviceOperator::try_apply(&operator, b, x.raw(), y.raw_mut()).is_err());
    assert!(operator.try_reserve_batched_rhs(32).is_err());
    assert!(
        operator
            .try_apply_view(&padded_x, input_view, &mut padded_y, output_view)
            .is_err()
    );
    assert!(
        operator
            .try_apply_transpose_view(&padded_x, input_view, &mut padded_y, output_view)
            .is_err()
    );
    assert!(
        operator
            .try_apply_hermitian_view(&padded_x, input_view, &mut padded_y, output_view)
            .is_err()
    );
    let (d, l, _) = fixture();
    assert!(CudaHMatrixC64::new_batched(pool.clone(), 5, d, l).is_err());
    let graph = b.stream().end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH).unwrap();
    drop(graph);
    assert_eq!(pool.bytes_in_use(), capture_bytes);
    let capture_stats = b.runtime_stats_since(capture_before);
    assert_eq!(capture_stats.allocation_operations, 0);
    assert_eq!(capture_stats.kernel_launches, 0);
    assert_eq!(capture_stats.transfer.h2d_bytes, 0);
    assert_eq!(capture_stats.transfer.d2h_bytes, 0);
    let mut actual = vec![C::default(); 12];
    b.try_copy_d2h(padded_y.raw(), &mut actual).unwrap();
    assert_eq!(actual, vec![padding; 12]);
    DeviceOperator::try_apply(&operator, b, x.raw(), y.raw_mut()).unwrap();
    let foreign = MemoryPool::new(
        CudaBackend::new(0).unwrap(),
        MemoryPoolConfig::with_cap(1 << 20),
    )
    .unwrap();
    let fx = foreign.try_alloc::<C>(5).unwrap();
    assert!(DeviceOperator::try_apply(&operator, b, fx.raw(), y.raw_mut()).is_err());
    let empty = pool.try_alloc::<C>(0).unwrap();
    let mut out = pool.try_alloc::<C>(0).unwrap();
    operator
        .try_apply_colmajor(b, 0, empty.raw(), out.raw_mut())
        .unwrap();
    let small =
        MemoryPool::new(CudaBackend::new(0).unwrap(), MemoryPoolConfig::with_cap(1)).unwrap();
    let (d, l, _) = fixture();
    assert!(CudaHMatrixC64::new_batched(small, 5, d, l).is_err());
    let (mut d, l, _) = fixture();
    d[0].row_indices[0] = 5;
    assert!(CudaHMatrixC64::new_batched(pool.clone(), 5, d, l).is_err());
    let (mut d, l, _) = fixture();
    d[0].matrix[0] = C::new(f64::NAN, 0.);
    assert!(CudaHMatrixC64::new_batched(pool.clone(), 5, d, l).is_err());
    let (mut d, l, _) = fixture();
    d[0].row_indices[0] = d[0].row_indices[1];
    assert!(CudaHMatrixC64::new_batched(pool.clone(), 5, d, l).is_err());
}

#[test]
fn dense_only_low_only_zero_rank_and_empty_blocks() {
    let backend = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            eprintln!("SKIP native H-matrix: {e}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(32 << 20)).unwrap();
    for kind in 0..4 {
        let (mut dense, mut low, _) = fixture();
        match kind {
            0 => low.clear(),
            1 => dense.clear(),
            2 => {
                dense.clear();
                for b in &mut low {
                    b.rank = 0;
                    b.u.clear();
                    b.v.clear();
                }
            }
            _ => {
                dense.clear();
                low.clear();
            }
        }
        let mut expected_matrix = vec![C::default(); 25];
        for b in &dense {
            for (i, &r) in b.row_indices.iter().enumerate() {
                for (j, &c) in b.col_indices.iter().enumerate() {
                    expected_matrix[r * 5 + c] += b.matrix[i * b.col_indices.len() + j];
                }
            }
        }
        for b in &low {
            for (i, &r) in b.row_indices.iter().enumerate() {
                for (j, &c) in b.col_indices.iter().enumerate() {
                    for k in 0..b.rank {
                        expected_matrix[r * 5 + c] += b.u[i * b.rank + k] * b.v[j * b.rank + k];
                    }
                }
            }
        }
        let operator = CudaHMatrixC64::new_batched(pool.clone(), 5, dense, low).unwrap();
        operator.try_reserve_batched_rhs(4).unwrap();
        let values = (0..20)
            .map(|i| C::new(i as f64 * 0.07, -0.1))
            .collect::<Vec<_>>();
        let mut x = pool.try_alloc(20).unwrap();
        let mut y = pool.try_alloc(20).unwrap();
        pool.backend().try_copy_h2d(&values, x.raw_mut()).unwrap();
        for action in 0..3 {
            let before = pool.backend().begin_runtime_stats();
            match action {
                0 => operator.try_apply_colmajor(pool.backend(), 4, x.raw(), y.raw_mut()),
                1 => operator.try_apply_transpose_colmajor_raw(4, x.raw(), y.raw_mut()),
                _ => operator.try_apply_hermitian_colmajor_raw(4, x.raw(), y.raw_mut()),
            }
            .unwrap();
            assert_eq!(
                pool.backend()
                    .runtime_stats_since(before)
                    .allocation_operations,
                0
            );
            let mut got = vec![C::default(); 20];
            pool.backend().try_copy_d2h(y.raw(), &mut got).unwrap();
            for col in 0..4 {
                for row in 0..5 {
                    let expected = (0..5)
                        .map(|j| {
                            let a = match action {
                                0 => expected_matrix[row * 5 + j],
                                1 => expected_matrix[j * 5 + row],
                                _ => expected_matrix[j * 5 + row].conj(),
                            };
                            a * values[col * 5 + j]
                        })
                        .sum::<C>();
                    assert!((got[col * 5 + row] - expected).norm() < 1e-11);
                }
            }
        }
    }
    let empty = CudaHMatrixC64::new_batched(pool.clone(), 0, Vec::new(), Vec::new()).unwrap();
    let x = pool.try_alloc::<C>(0).unwrap();
    let mut y = pool.try_alloc::<C>(0).unwrap();
    for rhs in [0, 1, 4] {
        let before = pool.backend().begin_runtime_stats();
        empty
            .try_apply_colmajor(pool.backend(), rhs, x.raw(), y.raw_mut())
            .unwrap();
        let stats = pool.backend().runtime_stats_since(before);
        assert_eq!(stats.kernel_launches, 0);
        assert_eq!(stats.allocation_operations, 0);
    }
}

#[test]
fn bad_numeric_action_does_not_poison_later_scalar_actions() {
    let backend = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            eprintln!("SKIP native H-matrix: {e}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(32 << 20)).unwrap();
    for batched in [false, true] {
        let (d, l, matrix) = fixture();
        let operator = if batched {
            CudaHMatrixC64::new_batched(pool.clone(), 5, d, l)
        } else {
            CudaHMatrixC64::new(pool.clone(), 5, d, l)
        }
        .unwrap();
        for width in [1, 4] {
            let count = 5 * width;
            let mut x = pool.try_alloc(count).unwrap();
            let mut y = pool.try_alloc(count).unwrap();
            let good = vec![C::new(0.4, -0.1); count];
            let expected = (0..count)
                .map(|i| (0..5).map(|j| matrix[(i % 5) * 5 + j] * good[j]).sum::<C>())
                .collect::<Vec<_>>();
            for bad in [C::new(f64::NAN, 0.), C::new(f64::MAX, 0.)] {
                pool.backend()
                    .try_copy_h2d(&vec![bad; count], x.raw_mut())
                    .unwrap();
                if width == 1 {
                    DeviceOperator::try_apply(&operator, pool.backend(), x.raw(), y.raw_mut())
                        .unwrap();
                } else {
                    operator
                        .try_apply_colmajor(pool.backend(), width, x.raw(), y.raw_mut())
                        .unwrap();
                }
                pool.backend().try_copy_h2d(&good, x.raw_mut()).unwrap();
                if width == 1 {
                    DeviceOperator::try_apply(&operator, pool.backend(), x.raw(), y.raw_mut())
                        .unwrap();
                } else {
                    operator
                        .try_apply_colmajor(pool.backend(), width, x.raw(), y.raw_mut())
                        .unwrap();
                }
                let mut got = vec![C::default(); count];
                pool.backend().try_copy_d2h(y.raw(), &mut got).unwrap();
                assert!(
                    got.iter().zip(&expected).all(|(a, b)| a.re.is_finite()
                        && a.im.is_finite()
                        && (*a - *b).norm() < 1e-11),
                    "recovery failed batched={batched}, width={width}: {got:?}"
                );
            }
        }
    }
}

#[test]
fn zero_rank_preflight_fits_exact_retained_quota() {
    let backend = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            return;
        }
    };
    let low = vec![Low {
        row_indices: (0..5).collect(),
        col_indices: (0..5).collect(),
        u: Vec::new(),
        v: Vec::new(),
        rank: 0,
    }];
    let roomy = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let op = CudaHMatrixC64::new_batched(roomy.clone(), 5, Vec::new(), low.clone()).unwrap();
    let retained = roomy.bytes_in_use();
    drop(op);
    let tight = MemoryPool::new(
        CudaBackend::new(0).unwrap(),
        MemoryPoolConfig::with_cap(retained),
    )
    .unwrap();
    let op = CudaHMatrixC64::new_batched(tight.clone(), 5, Vec::new(), low).unwrap();
    assert_eq!(tight.bytes_in_use(), retained);
    drop(op);
    assert_eq!(tight.bytes_in_use(), 0);
}
