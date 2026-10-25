//! Retained LU block solves preserve layouts, factors, and refresh admission.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig, Transpose};

#[test]
fn retained_block_solve_layouts_and_invalid_shapes() {
    let backend = match CudaBackend::new_default() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("SKIP CUDA block solve: {error}");
            assert!(std::env::var("SONIUM_REQUIRE_CUDA").is_err());
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let backend = pool.backend();
    // The zero leading diagonal requires pivoting; imaginary entries distinguish
    // transpose from Hermitian transpose. Three RHS columns exercise a tail.
    let a = [
        Complex64::new(0.0, 0.0),
        Complex64::new(2.0, 0.5),
        Complex64::new(1.0, -0.4),
        Complex64::new(3.0, 0.2),
    ];
    let mut lu = backend.dense_lu_c64_from_column_major(2, &a).unwrap();
    let expected: Vec<_> = (0..6)
        .map(|i| Complex64::new(i as f64 * 0.2 - 0.3, i as f64 * -0.1))
        .collect();
    let mut rhs = pool.try_alloc::<Complex64>(6).unwrap();
    let mut out = pool.try_alloc::<Complex64>(6).unwrap();
    for operation in [Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans] {
        let mut b = vec![Complex64::new(0.0, 0.0); 6];
        for col in 0..3 {
            for i in 0..2 {
                for j in 0..2 {
                    let entry = match operation {
                        Transpose::NoTrans => a[i + j * 2],
                        Transpose::Trans => a[j + i * 2],
                        Transpose::ConjTrans => a[j + i * 2].conj(),
                    };
                    b[i + col * 2] += entry * expected[j + col * 2];
                }
            }
        }
        backend.try_copy_h2d(&b, rhs.raw_mut()).unwrap();
        let before = backend.begin_runtime_stats();
        backend
            .dense_lu_c64_solve_block(&lu, rhs.raw(), out.raw_mut(), operation, 3)
            .unwrap();
        let stats = backend.runtime_stats_since(before);
        assert_eq!(stats.allocation_operations, 0);
        assert_eq!(stats.transfer.h2d_bytes, 0);
        assert_eq!(stats.transfer.d2h_bytes, 0);
        let mut result = vec![Complex64::new(0.0, 0.0); 6];
        backend.try_copy_d2h(out.raw(), &mut result).unwrap();
        for (actual, want) in result.iter().zip(&expected) {
            assert!((*actual - *want).norm() < 1e-12);
        }
        // Inputs and factors remain available to subsequent solves.
        backend.try_copy_d2h(rhs.raw(), &mut result).unwrap();
        assert_eq!(result, b);
    }
    for count in [0, 1, 2, 4, usize::MAX, i32::MAX as usize + 1] {
        assert!(
            backend
                .dense_lu_c64_solve_block(&lu, rhs.raw(), out.raw_mut(), Transpose::NoTrans, count)
                .is_err()
        );
    }
    let foreign_pool = MemoryPool::new(
        CudaBackend::new_default().unwrap(),
        MemoryPoolConfig::with_cap(1 << 20),
    )
    .unwrap();
    let foreign_rhs = foreign_pool.try_alloc::<Complex64>(6).unwrap();
    assert!(
        backend
            .dense_lu_c64_solve_block(&lu, foreign_rhs.raw(), out.raw_mut(), Transpose::NoTrans, 3,)
            .is_err()
    );
    let singular = [Complex64::new(0.0, 0.0); 4];
    assert!(
        backend
            .dense_lu_c64_refactor_column_major(&mut lu, &singular)
            .is_err()
    );
    assert!(
        backend
            .dense_lu_c64_solve_block(&lu, rhs.raw(), out.raw_mut(), Transpose::NoTrans, 3)
            .is_err()
    );
    backend
        .dense_lu_c64_refactor_column_major(&mut lu, &a)
        .unwrap();
    backend
        .dense_lu_c64_solve_block(&lu, rhs.raw(), out.raw_mut(), Transpose::NoTrans, 3)
        .unwrap();
}
