//! Compare the row-major scalar fallback and fused dense block action.
//!
//! Run with `cargo bench -p sonium-solvers-core --bench block_apply`.
//! Gather/scatter traffic includes both reads and writes of the copied data.
//! The reported rate is for that traffic alone, excluding matrix kernel traffic.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_solvers_core::{dense::DenseMatrix, traits::LinearOperator};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: all allocation and deallocation requests are delegated unchanged.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller satisfies the allocator's layout contract.
        let pointer = unsafe { System.alloc(layout) };
        if COUNTING.load(Relaxed) && !pointer.is_null() {
            ALLOCATIONS.fetch_add(1, Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller supplies the allocation and its original layout.
        unsafe { System.dealloc(pointer, layout) };
    }
}

struct ScalarFallback<'a>(&'a DenseMatrix<Complex64>);

impl LinearOperator<Complex64> for ScalarFallback<'_> {
    fn num_rows(&self) -> usize {
        self.0.nrows()
    }

    fn num_cols(&self) -> usize {
        self.0.ncols()
    }

    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_into(x, y);
    }

    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0.matvec_transpose_into(x, y);
    }
}

fn measure(mut apply: impl FnMut()) -> (f64, usize) {
    const REPEATS: usize = 30;
    apply();
    ALLOCATIONS.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    apply();
    COUNTING.store(false, Relaxed);
    let allocations = ALLOCATIONS.load(Relaxed);
    let start = Instant::now();
    for _ in 0..REPEATS {
        apply();
    }
    (start.elapsed().as_secs_f64() / REPEATS as f64, allocations)
}

fn assert_similar(a: &DenseMatrix<Complex64>, b: &DenseMatrix<Complex64>) {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    for (actual, expected) in a.as_slice().iter().zip(b.as_slice()) {
        assert!(
            (*actual - *expected).norm() < 1.0e-12 * expected.norm().max(1.0),
            "scalar and block disagree: {actual} versus {expected}"
        );
    }
}

fn main() {
    let a = DenseMatrix::from_fn(512, 256, |i, j| {
        Complex64::new(((i + j) % 19) as f64 / 19.0, (j % 13) as f64 / 13.0)
    });
    let fallback = ScalarFallback(&a);
    let adjoint = a.adjoint();
    println!(
        "rhs,fallback_us,block_us,fallback_allocs,block_allocs,copied_bytes,fallback_copy_gb_s"
    );
    for count in [1, 2, 4, 8, 16, 32] {
        let x = DenseMatrix::from_fn(a.ncols(), count, |i, j| {
            Complex64::new(((i + 3 * j) % 23) as f64 / 23.0, j as f64 / count as f64)
        });
        let mut y = DenseMatrix::zeros(a.nrows(), count);
        let mut block = DenseMatrix::zeros(a.nrows(), count);
        fallback.apply_block(&x, &mut y);
        a.matmul_into(&x, &mut block);
        assert_similar(&y, &block);
        let mut adjoint_result = DenseMatrix::zeros(a.ncols(), count);
        fallback.apply_hermitian_block(&y, &mut adjoint_result);
        assert_similar(&adjoint_result, &adjoint.matmul(&y));

        let (scalar_seconds, scalar_allocations) = measure(|| {
            fallback.apply_block(black_box(&x), black_box(&mut y));
        });
        let (block_seconds, block_allocations) = measure(|| {
            a.matmul_into(black_box(&x), black_box(&mut block));
        });
        let copied_bytes = count * (a.nrows() + a.ncols()) * size_of::<Complex64>();
        let achieved = 2.0 * copied_bytes as f64 / scalar_seconds / 1.0e9;
        println!(
            "{count},{:.3},{:.3},{scalar_allocations},{block_allocations},{copied_bytes},{achieved:.3}",
            scalar_seconds * 1.0e6,
            block_seconds * 1.0e6,
        );
    }
}
