//! Compare default scalar-fallback and fused block overrides via trait dispatch.
//!
//! Run with `cargo bench -p sonium-solvers-core --bench block_apply`.
//! Both arms are invoked through `&dyn LinearOperator<Complex64>::apply_block`
//! on identical row-major `X`/`Y` matrices. Reports per-call heap allocations,
//! allocated bytes, isolated gather/scatter overhead (fallback minus `b`
//! contiguous scalar `apply_into` calls), and roofline memory bandwidth.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_solvers_core::{
    dense::DenseMatrix,
    traits::{AdjointCapability, LinearOperator},
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: all allocation and deallocation requests are delegated unchanged.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller satisfies the allocator's layout contract.
        let pointer = unsafe { System.alloc(layout) };
        if COUNTING.load(Relaxed) && !pointer.is_null() {
            ALLOCATIONS.fetch_add(1, Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller supplies the allocation and its original layout.
        unsafe { System.dealloc(pointer, layout) };
    }
}

/// Operator inheriting the default `LinearOperator::apply_block` gather/scatter path.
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

    fn transpose_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }

    fn hermitian_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
}

/// Operator overriding `apply_block` and `apply_transpose_block` with fused GEMM.
struct FusedDense<'a>(&'a DenseMatrix<Complex64>);

impl LinearOperator<Complex64> for FusedDense<'_> {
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

    fn apply_block(&self, x: &DenseMatrix<Complex64>, y: &mut DenseMatrix<Complex64>) {
        self.0.matmul_into(x, y);
    }

    fn apply_transpose_block(&self, x: &DenseMatrix<Complex64>, y: &mut DenseMatrix<Complex64>) {
        self.0.matmul_transa_into(x, y);
    }

    fn transpose_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }

    fn hermitian_capability(&self) -> AdjointCapability {
        AdjointCapability::Exact
    }
}

#[inline(never)]
fn dispatch_block(
    operator: &dyn LinearOperator<Complex64>,
    x: &DenseMatrix<Complex64>,
    y: &mut DenseMatrix<Complex64>,
) {
    operator.apply_block(x, y);
}

fn measure(mut apply: impl FnMut()) -> (f64, usize, usize) {
    const REPEATS: usize = 40;
    // Warm up thread pools and caches outside allocation counting.
    for _ in 0..3 {
        apply();
    }
    ALLOCATIONS.store(0, Relaxed);
    ALLOC_BYTES.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    apply();
    COUNTING.store(false, Relaxed);
    let allocations = ALLOCATIONS.load(Relaxed);
    let alloc_bytes = ALLOC_BYTES.load(Relaxed);
    let start = Instant::now();
    for _ in 0..REPEATS {
        apply();
    }
    (
        start.elapsed().as_secs_f64() / REPEATS as f64,
        allocations,
        alloc_bytes,
    )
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
    let m = 512usize;
    let n = 256usize;
    let a = DenseMatrix::from_fn(m, n, |i, j| {
        Complex64::new(((i + j) % 19) as f64 / 19.0, (j % 13) as f64 / 13.0)
    });
    let fallback = ScalarFallback(&a);
    let fused = FusedDense(&a);
    let adjoint = a.adjoint();
    let transpose = a.transposed();

    let fallback_dyn: &dyn LinearOperator<Complex64> = &fallback;
    let fused_dyn: &dyn LinearOperator<Complex64> = &fused;

    let elem_bytes = size_of::<Complex64>();
    let matrix_bytes = m * n * elem_bytes;

    println!(
        "rhs,fallback_us,contiguous_b_matvec_us,gather_scatter_overhead_us,fused_us,speedup,fallback_allocs,fallback_alloc_bytes,fused_allocs,fused_alloc_bytes,copied_bytes,fallback_total_gb_s,fused_total_gb_s"
    );
    for count in [1, 2, 4, 8, 16, 32] {
        let x = DenseMatrix::from_fn(n, count, |i, j| {
            Complex64::new(((i + 3 * j) % 23) as f64 / 23.0, j as f64 / count as f64)
        });
        let mut y_fallback = DenseMatrix::zeros(m, count);
        let mut y_fused = DenseMatrix::zeros(m, count);
        dispatch_block(fallback_dyn, &x, &mut y_fallback);
        dispatch_block(fused_dyn, &x, &mut y_fused);
        assert_similar(&y_fallback, &y_fused);

        let mut yt_fallback = DenseMatrix::zeros(n, count);
        let mut yt_fused = DenseMatrix::zeros(n, count);
        fallback_dyn.apply_transpose_block(&y_fallback, &mut yt_fallback);
        fused_dyn.apply_transpose_block(&y_fallback, &mut yt_fused);
        assert_similar(&yt_fallback, &transpose.matmul(&y_fallback));
        assert_similar(&yt_fused, &yt_fallback);

        let mut yh_fallback = DenseMatrix::zeros(n, count);
        fallback_dyn.apply_hermitian_block(&y_fallback, &mut yh_fallback);
        assert_similar(&yh_fallback, &adjoint.matmul(&y_fallback));

        let (fallback_s, fallback_allocs, fallback_alloc_bytes) = measure(|| {
            dispatch_block(fallback_dyn, black_box(&x), black_box(&mut y_fallback));
        });
        let (fused_s, fused_allocs, fused_alloc_bytes) = measure(|| {
            dispatch_block(fused_dyn, black_box(&x), black_box(&mut y_fused));
        });

        // Baseline: `count` contiguous `apply_into` calls without gather/scatter or allocation.
        let cols_x: Vec<Vec<Complex64>> = (0..count)
            .map(|j| (0..n).map(|i| x[[i, j]]).collect())
            .collect();
        let mut col_y = vec![Complex64::ZERO; m];
        let (contig_s, _, _) = measure(|| {
            for col in &cols_x {
                fallback_dyn.apply_into(black_box(col), black_box(&mut col_y));
            }
        });

        // Gather reads X + writes temp_x; scatter reads temp_y + writes Y.
        let copied_bytes = 2 * count * (m + n) * elem_bytes;
        // Minimum logical traffic: fallback reads A once per RHS + X/Y + gather/scatter;
        // fused GEMM reads A once + X + writes Y.
        let fallback_total_bytes =
            count * matrix_bytes + count * (m + n) * elem_bytes + copied_bytes;
        let fused_total_bytes = matrix_bytes + count * (m + n) * elem_bytes;
        let overhead_us = ((fallback_s - contig_s) * 1.0e6).max(0.0);
        println!(
            "{count},{:.3},{:.3},{overhead_us:.3},{:.3},{:.2},{fallback_allocs},{fallback_alloc_bytes},{fused_allocs},{fused_alloc_bytes},{copied_bytes},{:.3},{:.3}",
            fallback_s * 1.0e6,
            contig_s * 1.0e6,
            fused_s * 1.0e6,
            fallback_s / fused_s,
            fallback_total_bytes as f64 / fallback_s / 1.0e9,
            fused_total_bytes as f64 / fused_s / 1.0e9,
        );
    }
}
