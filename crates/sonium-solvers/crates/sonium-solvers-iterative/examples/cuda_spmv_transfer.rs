//! Measure CUDA CSR SpMV preparation, H2D/D2H transfers, and repeated applies,
//! plus host-default vs device-resident block-apply transfer accounting.
//!
//! Run: `cargo run --release -p sonium-solvers-iterative --features cuda --example cuda_spmv_transfer`

// Rust guideline compliant 2026-10-09

#[cfg(feature = "cuda")]
fn main() {
    use sonium_compute::{
        Backend, BackendCsr, BackendOperator, CudaBackend, MemoryPool, MemoryPoolConfig,
    };
    use sonium_solvers_core::{dense::DenseMatrix, traits::LinearOperator};
    use sonium_solvers_sparse::CsrMatrix;
    use std::time::Instant;

    let side = 316usize; // 99,856 DOFs, 498,016 NNZ
    let n = side * side;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    for y in 0..side {
        for x in 0..side {
            row_ptr.push(col_idx.len() as i32);
            let r = y * side + x;
            let mut cols = vec![r];
            if x > 0 {
                cols.push(r - 1);
            }
            if x + 1 < side {
                cols.push(r + 1);
            }
            if y > 0 {
                cols.push(r - side);
            }
            if y + 1 < side {
                cols.push(r + side);
            }
            cols.sort_unstable();
            for c in cols {
                col_idx.push(c as i32);
                values.push(if c == r { 4.0 } else { -1.0 });
            }
        }
    }
    row_ptr.push(col_idx.len() as i32);

    let host_csr = CsrMatrix::from_raw_parts(
        n,
        n,
        row_ptr.iter().map(|&v| v as usize).collect(),
        col_idx.iter().map(|&v| v as usize).collect(),
        values.clone(),
    );

    let backend = CudaBackend::new(0).expect("CUDA device");
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(512 << 20)).expect("pool");
    let backend = pool.backend();

    println!(
        "case,n,nnz,repeats_or_rhs,prep_h2d_ms,apply_ms,h2d_ops,h2d_bytes,d2h_ops,d2h_bytes,sync_calls,max_err"
    );

    // 1. One-off vs repeated device-resident CSR SpMV (1, 10, 100 applies).
    let x_host: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.17).sin()).collect();
    let y_ref = host_csr.matvec(&x_host);

    for repeats in [1usize, 10, 100] {
        let s0 = backend.begin_runtime_stats();
        let t_prep = Instant::now();
        let dev_a =
            BackendCsr::try_from_host(backend, n, n, &row_ptr, &col_idx, &values).expect("upload");
        let mut dev_x = pool.try_alloc::<f64>(n).expect("x");
        let mut dev_y = pool.try_alloc::<f64>(n).expect("y");
        backend
            .try_copy_h2d(&x_host, dev_x.raw_mut())
            .expect("h2d x");
        backend.try_synchronize().expect("sync prep");
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        let t_apply = Instant::now();
        for _ in 0..repeats {
            dev_a
                .try_apply(backend, dev_x.raw(), dev_y.raw_mut())
                .expect("spmv");
        }
        backend.try_synchronize().expect("sync apply");
        let apply_ms = t_apply.elapsed().as_secs_f64() * 1e3;

        let mut y_out = vec![0.0_f64; n];
        backend
            .try_copy_d2h(dev_y.raw(), &mut y_out)
            .expect("d2h y");
        let stats = backend.runtime_stats_since(s0);
        let err = y_out
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-12, "CUDA SpMV error {err:e}");
        println!(
            "cuda-csr-spmv,{n},{},{repeats},{prep_ms:.3},{apply_ms:.3},{},{},{},{},{},{err:.3e}",
            values.len(),
            stats.transfer.h2d_operations,
            stats.transfer.h2d_bytes,
            stats.transfer.d2h_operations,
            stats.transfer.d2h_bytes,
            stats.synchronization_calls,
        );
    }

    // 2. Host-default LinearOperator::apply_block wrapping a CUDA SpMV adapter
    //    demonstrates why default block dispatch triggers 2*b H2D/D2H transfers per call!
    struct HostDefaultCudaAdapter<'a> {
        backend: &'a CudaBackend,
        pool: &'a MemoryPool<CudaBackend>,
        dev_a: &'a BackendCsr<CudaBackend, f64>,
        n: usize,
    }
    impl LinearOperator<f64> for HostDefaultCudaAdapter<'_> {
        fn num_rows(&self) -> usize {
            self.n
        }
        fn num_cols(&self) -> usize {
            self.n
        }
        fn apply_into(&self, x: &[f64], y: &mut [f64]) {
            let mut dx = self.pool.try_alloc::<f64>(self.n).expect("dx");
            let mut dy = self.pool.try_alloc::<f64>(self.n).expect("dy");
            self.backend.try_copy_h2d(x, dx.raw_mut()).expect("h2d");
            self.dev_a
                .try_apply(self.backend, dx.raw(), dy.raw_mut())
                .expect("spmv");
            self.backend.try_copy_d2h(dy.raw(), y).expect("d2h");
        }
        fn apply_transpose_into(&self, x: &[f64], y: &mut [f64]) {
            self.apply_into(x, y);
        }
    }

    let dev_a =
        BackendCsr::try_from_host(backend, n, n, &row_ptr, &col_idx, &values).expect("upload");
    let adapter = HostDefaultCudaAdapter {
        backend,
        pool: &pool,
        dev_a: &dev_a,
        n,
    };
    for rhs in [1usize, 4, 16] {
        let x_blk = DenseMatrix::from_fn(n, rhs, |i, j| ((i + 3 * j) as f64 * 0.11).sin());
        let mut y_blk = DenseMatrix::zeros(n, rhs);
        let mut y_cpu = DenseMatrix::zeros(n, rhs);
        host_csr.apply_block(&x_blk, &mut y_cpu);

        let s0 = backend.begin_runtime_stats();
        let t0 = Instant::now();
        adapter.apply_block(&x_blk, &mut y_blk);
        let apply_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stats = backend.runtime_stats_since(s0);
        let err = y_blk
            .as_slice()
            .iter()
            .zip(y_cpu.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-12);
        println!(
            "cuda-host-default-block,{n},{},{rhs},0.000,{apply_ms:.3},{},{},{},{},{},{err:.3e}",
            values.len(),
            stats.transfer.h2d_operations,
            stats.transfer.h2d_bytes,
            stats.transfer.d2h_operations,
            stats.transfer.d2h_bytes,
            stats.synchronization_calls,
        );

        // Compare against device-resident col-major SpMM (`apply_colmajor`).
        let mut x_cm = Vec::with_capacity(n * rhs);
        for j in 0..rhs {
            for i in 0..n {
                x_cm.push(x_blk[[i, j]]);
            }
        }
        let mut dx = pool.try_alloc::<f64>(n * rhs).expect("dx_cm");
        let mut dy = pool.try_alloc::<f64>(n * rhs).expect("dy_cm");
        backend.try_copy_h2d(&x_cm, dx.raw_mut()).expect("h2d cm");
        backend.try_synchronize().expect("sync cm prep");

        let s1 = backend.begin_runtime_stats();
        let t1 = Instant::now();
        dev_a.apply_colmajor(backend, rhs, dx.raw(), dy.raw_mut());
        backend.try_synchronize().expect("sync cm apply");
        let spmm_ms = t1.elapsed().as_secs_f64() * 1e3;
        let stats_cm = backend.runtime_stats_since(s1);

        let mut y_cm = vec![0.0_f64; n * rhs];
        backend.try_copy_d2h(dy.raw(), &mut y_cm).expect("d2h cm");
        let mut cm_err = 0.0_f64;
        for j in 0..rhs {
            for i in 0..n {
                cm_err = cm_err.max((y_cm[j * n + i] - y_cpu[[i, j]]).abs());
            }
        }
        assert!(cm_err < 1e-12);
        println!(
            "cuda-device-spmm,{n},{},{rhs},0.000,{spmm_ms:.3},{},{},{},{},{},{cm_err:.3e}",
            values.len(),
            stats_cm.transfer.h2d_operations,
            stats_cm.transfer.h2d_bytes,
            stats_cm.transfer.d2h_operations,
            stats_cm.transfer.d2h_bytes,
            stats_cm.synchronization_calls,
        );
    }
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda_spmv_transfer requires --features cuda");
    std::process::exit(2);
}
