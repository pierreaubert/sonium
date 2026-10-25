//! Matched uncaptured, per-index, and masked Arnoldi graph comparisons.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
mod run {
    use num_complex::Complex64;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use sonium_compute::gmres::cuda_resident::{
        CudaGmresGraphMode, CudaGmresTermination, CudaGmresWorkspace,
    };
    use sonium_compute::{
        Backend, CudaBackend, DeviceCsr, DeviceScalar, IdentityDevicePreconditioner, MemoryPool,
        MemoryPoolConfig, PersistentDeviceCsr,
    };
    use std::error::Error;
    use std::time::Instant;
    type Result<T> = std::result::Result<T, Box<dyn Error>>;
    const TOL: f64 = 1e-8;
    const CAPACITY: usize = 100;

    trait Fixture: DeviceScalar<Real = f64> {
        fn diagonal() -> Self;
        fn lower() -> Self;
        fn upper() -> Self;
        fn parts(self) -> [f64; 2];
    }
    impl Fixture for f64 {
        fn diagonal() -> Self {
            3.0
        }
        fn lower() -> Self {
            -1.0
        }
        fn upper() -> Self {
            -0.5
        }
        fn parts(self) -> [f64; 2] {
            [self, 0.0]
        }
    }
    impl Fixture for Complex64 {
        // Uniform P1 Helmholtz chain with a lossy mass coefficient. The real
        // spectrum crosses zero; absorption prevents a real-axis singularity.
        fn diagonal() -> Self {
            Self::new(0.5, 0.75)
        }
        fn lower() -> Self {
            Self::new(-1.0, 0.0)
        }
        fn upper() -> Self {
            Self::new(-1.0, 0.0)
        }
        fn parts(self) -> [f64; 2] {
            [self.re, self.im]
        }
    }
    fn rss_bytes() -> Option<usize> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|line| {
            line.strip_prefix("VmRSS:")
                .and_then(|value| value.split_whitespace().next())
                .and_then(|value| value.parse::<usize>().ok())
                .and_then(|kib| kib.checked_mul(1024))
        })
    }
    fn measure<T: Fixture>(n: usize, dtype: &str) -> Result<Value> {
        let pool = MemoryPool::new(
            CudaBackend::new_default()?,
            MemoryPoolConfig::with_cap(2 << 30),
        )?;
        let backend = pool.backend();
        let mut rows = vec![0i32];
        let mut cols = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for i in 0..n {
            if i > 0 {
                cols.push((i - 1) as i32);
                values.push(T::lower());
            }
            cols.push(i as i32);
            values.push(T::diagonal());
            if i + 1 < n {
                cols.push((i + 1) as i32);
                values.push(T::upper());
            }
            rows.push(cols.len() as i32);
        }
        let expected: Vec<_> = (0..n)
            .map(|i| T::from_real(1.0 + ((i * 17 + 23) % 97) as f64 / 97.0))
            .collect();
        let rhs: Vec<_> = (0..n)
            .map(|i| {
                (rows[i] as usize..rows[i + 1] as usize)
                    .fold(T::zero(), |s, k| s + values[k] * expected[cols[k] as usize])
            })
            .collect();
        let fixture = json!({"rows":rows,"cols":cols,"values":values.iter().map(|&v|v.parts()).collect::<Vec<_>>(),"rhs":rhs.iter().map(|&v|v.parts()).collect::<Vec<_>>()});
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&fixture)?));
        let begin = Instant::now();
        let a = DeviceCsr::try_from_host(backend, n, n, &rows, &cols, &values)?;
        let a = PersistentDeviceCsr::try_from_device_csr(backend, a)?;
        let mut b = pool.try_alloc::<T>(n)?;
        let mut out = pool.try_alloc::<T>(n)?;
        backend.try_copy_h2d(&rhs, b.raw_mut())?;
        backend.try_synchronize()?;
        let operator_setup_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let begin = Instant::now();
        let mut baseline = CudaGmresWorkspace::<T>::try_new(&pool, n, CAPACITY)?;
        backend.try_synchronize()?;
        let baseline_preparation_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let begin = Instant::now();
        let mut candidate = CudaGmresWorkspace::<T>::try_new(&pool, n, CAPACITY)?;
        let per_index_rss_before = rss_bytes();
        let per_index = candidate.try_prepare_arnoldi_graphs(
            CudaGmresGraphMode::PerIndex,
            CAPACITY,
            TOL,
            CAPACITY,
        )?;
        backend.try_synchronize()?;
        let candidate_preparation_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let per_index_rss_after = rss_bytes();
        let begin = Instant::now();
        let mut masked = CudaGmresWorkspace::<T>::try_new(&pool, n, CAPACITY)?;
        let masked_rss_before = rss_bytes();
        let masked_graph =
            masked.try_prepare_arnoldi_graphs(CudaGmresGraphMode::Masked, CAPACITY, TOL, 1)?;
        backend.try_synchronize()?;
        let masked_preparation_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let masked_rss_after = rss_bytes();
        let graph_details =
            |info: &sonium_compute::gmres::cuda_resident::CudaGmresGraphPreparation| {
                json!({"graph_count": info.graph_count, "arithmetic_kernel_nodes": info.arithmetic_kernel_nodes,
                "graph_preparation_ms": info.preparation_ms, "driver_free_bytes_before": info.free_device_bytes_before,
                "driver_free_bytes_after": info.free_device_bytes_after, "note": "opaque driver metadata not counted as pooled buffer memory; arithmetic node count excludes event dependencies"})
            };
        let mut actual = vec![T::zero(); n];
        let mut samples = vec![];
        let bnorm = rhs.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let binf = rhs.iter().fold(0.0f64, |s, v| s.max(v.magnitude()));
        let ainf = (0..n)
            .map(|i| {
                (rows[i] as usize..rows[i + 1] as usize)
                    .map(|k| values[k].magnitude())
                    .sum::<f64>()
            })
            .fold(0.0f64, f64::max);
        // Two first solves are kept separate; each warmed interval starts from
        // None and cannot inherit the preceding sample's converged solution.
        for round in 0..4usize {
            for sample in 0..if round == 0 { 1 } else { 10 } {
                for order in 0..3 {
                    let path = ["plain", "per_index", "masked"][(round + order) % 3];
                    backend.try_synchronize()?;
                    let counters = backend.begin_runtime_stats();
                    let begin = Instant::now();
                    let workspace = match path {
                        "plain" => &mut baseline,
                        "per_index" => &mut candidate,
                        _ => &mut masked,
                    };
                    let status = workspace.try_solve(
                        &a,
                        &IdentityDevicePreconditioner,
                        b.raw(),
                        None,
                        out.raw_mut(),
                        CAPACITY,
                        TOL,
                    )?;
                    if status.termination != CudaGmresTermination::Converged {
                        return Err(format!("{path} failed: {status:?}").into());
                    }
                    let iterations = status.iterations;
                    backend.try_synchronize()?;
                    let solve_ms = begin.elapsed().as_secs_f64() * 1000.0;
                    let stats = backend.runtime_stats_since(counters);
                    let begin = Instant::now();
                    backend.try_copy_d2h(out.raw(), &mut actual)?;
                    backend.try_synchronize()?;
                    let download_ms = begin.elapsed().as_secs_f64() * 1000.0;
                    let mut r2 = 0.0;
                    let mut rinf = 0.0f64;
                    for i in 0..n {
                        let ax = (rows[i] as usize..rows[i + 1] as usize)
                            .fold(T::zero(), |s, k| s + values[k] * actual[cols[k] as usize]);
                        let r = rhs[i] - ax;
                        r2 += r.norm_sqr();
                        rinf = rinf.max(r.magnitude());
                    }
                    let relative = r2.sqrt() / bnorm;
                    let xinf = actual.iter().fold(0.0f64, |s, v| s.max(v.magnitude()));
                    let backward = rinf / (ainf * xinf + binf);
                    if !relative.is_finite() || relative > TOL || !backward.is_finite() {
                        return Err(format!("{path} independent certification failed: residual {relative}, backward {backward}").into());
                    }
                    samples.push(json!({"path":path,"round":round,"sample":sample,"timing_scope":if round==0 {"first_solve"} else {"warm_resident_solve"},"solve_ms":solve_ms,"download_ms":download_ms,"iterations":iterations,"termination":"converged","true_relative_residual":relative,"backward_error":backward,
                "recorded_kernel_or_graph_submissions":stats.kernel_launches,"custom_arithmetic_kernels":stats.kernel_launches + iterations * match path {"plain" => 0,"per_index" => 6,_ => 7},"graph_replays":if path == "plain" {0} else {iterations},"library_operations":stats.library_operations,"explicit_host_syncs":stats.synchronization_calls,"d2h_operations":stats.transfer.d2h_operations,"d2h_bytes":stats.transfer.d2h_bytes,"h2d_operations":stats.transfer.h2d_operations,"h2d_bytes":stats.transfer.h2d_bytes,
                "allocation_operations":stats.allocation_operations,"staging_allocation_operations":stats.staging_allocation_operations,"peak_bytes":stats.allocation_high_water_bytes}));
                }
            }
        }
        Ok(
            json!({"task_id":"P3-graphs","dtype":dtype,"shape":[n,n],"nnz":values.len(),"fixture":if dtype=="f64" {"nonsymmetric_tridiagonal"} else {"lossy_indefinite_helmholtz_chain"},"fixture_hash":hash,"preconditioner":"identity","arithmetic_mode":"double CGS2 flexible GMRES","nrhs":1,"restart":CAPACITY,"max_iterations":CAPACITY,"tolerance":TOL,"operator_setup_ms":operator_setup_ms,"baseline_preparation_ms":baseline_preparation_ms,"candidate_preparation_ms":candidate_preparation_ms,"masked_preparation_ms":masked_preparation_ms,"per_index_rss_before":per_index_rss_before,"per_index_rss_after":per_index_rss_after,"masked_rss_before":masked_rss_before,"masked_rss_after":masked_rss_after,"per_index_graph":graph_details(&per_index),"masked_graph":graph_details(&masked_graph),"refresh_ms":null,"samples":samples}),
        )
    }
    pub fn main() -> Result<()> {
        let n: usize = std::env::args()
            .nth(1)
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(1024);
        if n == 0 || n > 50_000 {
            return Err("require 1 <= n <= 50000".into());
        }
        let dtype = std::env::args().nth(2).unwrap_or("both".into());
        let mut results = vec![];
        if dtype == "f64" || dtype == "both" {
            results.push(measure::<f64>(n, "f64")?);
        }
        if dtype == "c64" || dtype == "both" {
            results.push(measure::<Complex64>(n, "c64")?);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"rows":results}))?
        );
        Ok(())
    }
}
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda2_gmres_graphs requires --features cuda");
    std::process::exit(1);
}
