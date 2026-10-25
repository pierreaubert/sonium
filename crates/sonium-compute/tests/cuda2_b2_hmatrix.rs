//! Native packed H-matrix block actions, orientations and publication contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use sonium_compute::{
    Backend, CudaBackend, CudaDenseBlockC64Input as Dense, CudaFailureInjectionPoint,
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
