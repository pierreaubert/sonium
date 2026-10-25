//! Independent compression, packed native-block and device-control experiments.
//!
//! Usage: subdivision kD geometry cpu/cuda/gmres. Timed CUDA mode requires
//! an idle GPU; correctness-only mode is explicitly ineligible for promotion.
#![recursion_limit = "256"]
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::hmatrix::{
    AcaVariant, HMatrix, LowRankFactors, LowRankPrecision,
    build_hmatrix_with_variant_precision_and_beta,
};
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::types::{Cluster, Element, PhysicsParams};
use sonium_solvers::dense::DenseMatrix;
use std::time::Instant;
#[path = "cuda2_b2_support/mod.rs"]
mod support;
use support::{clusters, elapsed_ms, fixture, probes, quantiles, relative};
fn rank_summary(h: &HMatrix, c: &[Cluster]) -> Value {
    let r = h.rank_stats();
    let fallback = h
        .dense_blocks
        .iter()
        .filter(|b| !c[b.source_cluster].near_clusters.contains(&b.field_cluster))
        .collect::<Vec<_>>();
    json!({"rank":{"min":r.min_rank,"p50":r.p50_rank,"mean":r.mean_rank,"p90":r.p90_rank,"max":r.max_rank,"saturated_unresolved":r.saturated_count},
        "low_rank_blocks":h.low_rank_blocks.len(),"dense_blocks":h.dense_blocks.len(),"dense_fallback_count":fallback.len(),"dense_fallback_bytes":fallback.iter().map(|b|b.matrix.as_slice().len()*16).sum::<usize>(),
        "geometric_near_bytes":h.dense_blocks.iter().filter(|b|c[b.source_cluster].near_clusters.contains(&b.field_cluster)).map(|b|b.matrix.as_slice().len()*16).sum::<usize>(),
        "factor_bytes":h.low_rank_blocks.iter().map(|b|b.factors.bytes()).sum::<usize>(),"stored_bytes":h.memory_bytes})
}
fn errors(
    h: &HMatrix,
    probes: &[(String, Vec<Complex64>)],
    references: &[Vec<Complex64>],
) -> Value {
    json!(probes.iter().zip(references).map(|((name,p),reference)|json!({"probe":name,"relative_error":relative(reference,&h.matvec(p))})).collect::<Vec<_>>())
}
fn median(v: &[f64]) -> f64 {
    let mut x = v.to_vec();
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}
fn represented_dense(h: &HMatrix) -> DenseMatrix<Complex64> {
    let mut result = DenseMatrix::zeros(h.num_dofs, h.num_dofs);
    for b in &h.dense_blocks {
        for (i, &r) in h.cluster_dof_indices[b.source_cluster].iter().enumerate() {
            for (j, &c) in h.cluster_dof_indices[b.field_cluster].iter().enumerate() {
                result[(r, c)] += b.matrix[(i, j)];
            }
        }
    }
    for b in &h.low_rank_blocks {
        let (u, v) = match &b.factors {
            LowRankFactors::F64 { u, v } => (u.clone(), v.clone()),
            LowRankFactors::F32 {
                u,
                v,
                scale_u,
                scale_v,
            } => (
                DenseMatrix::from_fn(u.nrows(), u.ncols(), |i, j| {
                    Complex64::new(u[(i, j)].re as f64 * scale_u, u[(i, j)].im as f64 * scale_u)
                }),
                DenseMatrix::from_fn(v.nrows(), v.ncols(), |i, j| {
                    Complex64::new(v[(i, j)].re as f64 * scale_v, v[(i, j)].im as f64 * scale_v)
                }),
            ),
        };
        for (i, &r) in h.cluster_dof_indices[b.source_cluster].iter().enumerate() {
            for (j, &c) in h.cluster_dof_indices[b.field_cluster].iter().enumerate() {
                for k in 0..b.rank {
                    result[(r, c)] += u[(i, k)] * v[(j, k)];
                }
            }
        }
    }
    result
}
fn build(
    elements: &[Element],
    nodes: &[[f64; 3]],
    c: &[Cluster],
    p: &PhysicsParams,
    v: AcaVariant,
    precision: LowRankPrecision,
    cap: usize,
) -> HMatrix {
    build_hmatrix_with_variant_precision_and_beta(
        elements,
        nodes,
        c,
        p,
        1e-5,
        cap,
        v,
        precision,
        PhysicsParams::optimal_formulation_sign(p.wave_number),
        p.burton_miller_beta_scaled(1.),
    )
}
#[cfg(feature = "cuda")]
fn other_gpu_processes() -> Result<String, String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("GPU process query failed".into());
    }
    let own = std::process::id().to_string();
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| line.split(',').next().is_some_and(|pid| pid.trim() != own))
        .collect::<Vec<_>>()
        .join("\n"))
}
#[cfg(feature = "cuda")]
fn gpu(h: &HMatrix, reference: &DenseMatrix<Complex64>, gmres: bool) -> Result<Value, String> {
    use sonium_compute::{
        Backend, CudaBackend, CudaBuffer, DeviceOperator, DevicePreconditioner, MemoryPool,
        MemoryPoolConfig, Transpose,
    };
    let action = std::env::var("SONIUM_B2_ACTION").unwrap_or_else(|_| "forward".into());
    if !matches!(action.as_str(), "forward" | "transpose" | "hermitian") {
        return Err("invalid B2 action".into());
    }
    if gmres && action != "forward" {
        return Err("GMRES control study is forward only".into());
    }
    let correctness = std::env::var("SONIUM_B2_CORRECTNESS_ONLY").as_deref() == Ok("1");
    let competitors = other_gpu_processes()?;
    if !competitors.is_empty() && !correctness {
        return Ok(
            json!({"decision":"postponed_due_to_unrelated_gpu_job","competitors":competitors}),
        );
    }
    let pool = MemoryPool::new(
        CudaBackend::new(0).map_err(|e| e.to_string())?,
        MemoryPoolConfig::with_cap(2 << 30),
    )
    .map_err(|e| e.to_string())?;
    let b = pool.backend();
    let n = h.num_dofs;
    let started = Instant::now();
    let legacy = h.try_to_cuda(pool.clone()).map_err(|e| e.to_string())?;
    let baseline_setup_ms = elapsed_ms(started);
    let baseline_bytes = pool.bytes_in_use();
    let before = pool.bytes_in_use();
    let started = Instant::now();
    let packed = h
        .try_to_cuda_batched(pool.clone())
        .map_err(|e| e.to_string())?;
    let candidate_setup_ms = elapsed_ms(started);
    let candidate_bytes = pool.bytes_in_use() - before;
    let represented = represented_dense(h);
    let start = Instant::now();
    let transposed = (0..n * n)
        .map(|q| match action.as_str() {
            "forward" => represented[(q % n, q / n)],
            "transpose" => represented[(q / n, q % n)],
            _ => represented[(q / n, q % n)].conj(),
        })
        .collect::<Vec<_>>();
    let materialization_ms = elapsed_ms(start);
    let mut matrix = pool.try_alloc(n * n).map_err(|e| e.to_string())?;
    b.try_copy_h2d(&transposed, matrix.raw_mut())
        .map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    let mut eligible = competitors.is_empty() && !correctness;
    let widths = if gmres { vec![1] } else { vec![1, 4, 16, 64] };
    for rhs in widths {
        let values = (0..n * rhs)
            .map(|j| Complex64::new((j as f64 * 0.17).sin(), (j as f64 * 0.31).cos()))
            .collect::<Vec<_>>();
        let mut x = pool.try_alloc(values.len()).map_err(|e| e.to_string())?;
        let mut y = pool.try_alloc(values.len()).map_err(|e| e.to_string())?;
        b.try_copy_h2d(&values, x.raw_mut())
            .map_err(|e| e.to_string())?;
        packed
            .try_reserve_batched_rhs(rhs)
            .map_err(|e| e.to_string())?;
        let expected = (0..rhs)
            .flat_map(|j| match action.as_str() {
                "forward" => h.matvec(&values[j * n..(j + 1) * n]),
                "transpose" => h
                    .matvec_transpose_checked(&values[j * n..(j + 1) * n])
                    .expect("valid transpose probe"),
                _ => h
                    .matvec_hermitian_checked(&values[j * n..(j + 1) * n])
                    .expect("valid Hermitian probe"),
            })
            .collect::<Vec<_>>();
        let mut records = Vec::new();
        for round in 0..=if correctness { 1 } else { 3 } {
            for sample in 0..if round == 0 {
                3
            } else if correctness {
                1
            } else {
                10
            } {
                for offset in 0..3 {
                    let path = (sample + round + offset) % 3;
                    let stats = b.begin_runtime_stats();
                    let started = Instant::now();
                    match path {
                        0 => match action.as_str() {
                            "forward" => legacy.try_apply_colmajor(b, rhs, x.raw(), y.raw_mut()),
                            "transpose" => {
                                legacy.try_apply_transpose_colmajor_raw(rhs, x.raw(), y.raw_mut())
                            }
                            _ => legacy.try_apply_hermitian_colmajor_raw(rhs, x.raw(), y.raw_mut()),
                        },
                        1 => match action.as_str() {
                            "forward" => packed.try_apply_colmajor(b, rhs, x.raw(), y.raw_mut()),
                            "transpose" => {
                                packed.try_apply_transpose_colmajor_raw(rhs, x.raw(), y.raw_mut())
                            }
                            _ => packed.try_apply_hermitian_colmajor_raw(rhs, x.raw(), y.raw_mut()),
                        },
                        _ => b.try_gemm(
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            rhs,
                            n,
                            n,
                            Complex64::new(1., 0.),
                            x.raw(),
                            n,
                            matrix.raw(),
                            n,
                            Complex64::new(0., 0.),
                            y.raw_mut(),
                            n,
                        ),
                    }
                    .map_err(|e| e.to_string())?;
                    b.try_synchronize().map_err(|e| e.to_string())?;
                    let ms = elapsed_ms(started);
                    let stats = b.runtime_stats_since(stats);
                    let mut got = vec![Complex64::default(); values.len()];
                    b.try_copy_d2h(y.raw(), &mut got)
                        .map_err(|e| e.to_string())?;
                    let error = relative(&expected, &got);
                    if error > 1e-11 || !error.is_finite() {
                        return Err(format!(
                            "native action mismatch path={path} error={error:e}"
                        ));
                    }
                    if round > 0 {
                        records.push(json!({"round":round,"sample":sample,"path":(["legacy_column_blocks","packed_native_blocks","represented_dense_vendor_gemm"][path]),"ms":ms,"relative_represented_error":error,"runtime_stats":format!("{stats:?}")}));
                    }
                }
                if !other_gpu_processes()?.is_empty() {
                    eligible = false;
                }
            }
        }
        rows.push(json!({"nrhs":rhs,"records":records,"packed_workspace_pool_peak_bytes":pool.high_water_bytes(),"eligible_for_promotion":eligible}));
    }
    let mut solver_result = json!(null);
    if gmres {
        use sonium_compute::gmres::cuda_resident::{CudaGmresTermination, CudaGmresWorkspace};
        use sonium_solvers::iterative::{
            BackendKrylovConfig, DeviceGmresSession, DeviceInitialGuess,
        };
        struct Identity;
        impl DevicePreconditioner<CudaBackend, Complex64> for Identity {
            fn apply(
                &self,
                b: &CudaBackend,
                r: &CudaBuffer<Complex64>,
                z: &mut CudaBuffer<Complex64>,
            ) {
                b.copy_d2d(r, z);
            }
            fn try_apply(
                &self,
                b: &CudaBackend,
                r: &CudaBuffer<Complex64>,
                z: &mut CudaBuffer<Complex64>,
            ) -> sonium_compute::BackendResult<()> {
                b.try_copy_d2d(r, z)
            }
        }
        let controls = BackendKrylovConfig {
            restart: 30,
            max_iterations: 300,
            tolerance: 1e-8,
            require_native: true,
            exact_residual_check_interval: 0,
        };
        let start = Instant::now();
        let mut baseline = DeviceGmresSession::try_new(&pool, n).map_err(|e| e.to_string())?;
        baseline.try_reserve_cycle(30).map_err(|e| e.to_string())?;
        let host_control_setup_ms = elapsed_ms(start);
        let start = Instant::now();
        let mut resident = CudaGmresWorkspace::try_new(&pool, n, 30).map_err(|e| e.to_string())?;
        let device_control_setup_ms = elapsed_ms(start);
        let values = (0..n)
            .map(|i| Complex64::new((i as f64 * 0.17).sin(), (i as f64 * 0.31).cos()))
            .collect::<Vec<_>>();
        let mut rhs = pool.try_alloc(n).map_err(|e| e.to_string())?;
        let mut out = pool.try_alloc(n).map_err(|e| e.to_string())?;
        b.try_copy_h2d(&values, rhs.raw_mut())
            .map_err(|e| e.to_string())?;
        let mut records = Vec::new();
        for round in 0..=if correctness { 1 } else { 3 } {
            for sample in 0..if round == 0 {
                2
            } else if correctness {
                1
            } else {
                10
            } {
                for path in if sample % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let started = Instant::now();
                    let (iterations, represented_residual) = if path == 0 {
                        let status = baseline
                            .solve(
                                &packed,
                                &Identity,
                                rhs.raw(),
                                DeviceInitialGuess::Zero,
                                &controls,
                                None,
                            )
                            .map_err(|e| e.to_string())?;
                        if !status.converged {
                            return Err(format!("host-controlled GMRES failed {status:?}"));
                        }
                        (status.iterations, status.true_residual)
                    } else {
                        let status = resident
                            .try_solve(
                                &packed,
                                &Identity,
                                rhs.raw(),
                                None,
                                out.raw_mut(),
                                300,
                                1e-8,
                            )
                            .map_err(|e| e.to_string())?;
                        if status.termination != CudaGmresTermination::Converged {
                            return Err(format!("device-controlled GMRES failed {status:?}"));
                        }
                        (status.iterations, status.true_relative_residual)
                    };
                    b.try_synchronize().map_err(|e| e.to_string())?;
                    let ms = elapsed_ms(started);
                    let solution = if path == 0 {
                        baseline.solution().ok_or("unpublished baseline")?
                    } else {
                        out.raw()
                    };
                    let mut host = vec![Complex64::default(); n];
                    b.try_copy_d2h(solution, &mut host)
                        .map_err(|e| e.to_string())?;
                    let independent = relative(&values, &reference.matvec(&host));
                    if independent > 1e-3 || !independent.is_finite() {
                        return Err(format!("independent direct solve residual {independent:e}"));
                    }
                    if round > 0 {
                        records.push(json!({"path":(["host_control","cuda2_device_control"][path]),"round":round,"sample":sample,"solve_ms":ms,"iterations":iterations,"represented_residual":represented_residual,"independent_direct_residual":independent}));
                    }
                }
                if !other_gpu_processes()?.is_empty() {
                    eligible = false;
                }
            }
        }
        solver_result = json!({"preconditioner":"identity, identical for both controls","host_control_setup_ms":host_control_setup_ms,"device_control_setup_ms":device_control_setup_ms,"records":records,"eligible_for_promotion":eligible});
    }
    Ok(
        json!({"baseline_setup_ms":baseline_setup_ms,"candidate_setup_ms":candidate_setup_ms,"baseline_pool_bytes":baseline_bytes,"candidate_pool_bytes":candidate_bytes,"dense_comparator_materialization_ms":materialization_ms,"dense_comparator_matrix_bytes":n*n*16,"blocks":rows,"gmres":solver_result,"eligible_for_promotion":eligible,"initial_competitors":competitors,"orientation":action}),
    )
}
fn run() -> Result<Value, String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let subdivision = args
        .first()
        .map_or("3", String::as_str)
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let kd = args
        .get(1)
        .map_or("10", String::as_str)
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let geometry = args.get(2).map_or("sphere", String::as_str);
    let mode = args.get(3).map_or("cpu", String::as_str);
    if subdivision > 3 || !kd.is_finite() || kd <= 0. {
        return Err("bounded study requires subdivision<=3, positive finite kD".into());
    }
    let (elements, nodes) = fixture(subdivision, geometry)?;
    let n = elements.len();
    let diameter = nodes
        .iter()
        .enumerate()
        .flat_map(|(i, a)| {
            nodes[i + 1..].iter().map(move |b| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
        .fold(0., f64::max);
    let k = kd / diameter;
    let physics = PhysicsParams::new(
        k * 343. / (2. * std::f64::consts::PI),
        343.,
        1.21,
        geometry == "interior",
    );
    let c = clusters(&elements);
    let hash=format!("{:x}",Sha256::digest(serde_json::to_vec(&json!({"nodes":nodes,"connectivity":elements.iter().map(|e|&e.connectivity).collect::<Vec<_>>()})).map_err(|e|e.to_string())?));
    let reference = build_tbem_system_stabilized(
        &elements,
        &nodes,
        &physics,
        PhysicsParams::optimal_formulation_sign(k),
        1.,
    )
    .matrix;
    let mut p = probes(n);
    let rhs = p.last().unwrap().1.clone();
    let solution = sonium_solvers::lu_solve(&reference, &rhs).map_err(|e| e.to_string())?;
    p.push(("solver_generated".into(), solution));
    let references = p
        .iter()
        .map(|(_, x)| reference.matvec(x))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    let mut native = json!(null);
    if mode == "cpu" {
        for variant in [
            AcaVariant::PartialPivot,
            AcaVariant::Plus,
            AcaVariant::Gp,
            AcaVariant::Hca,
        ] {
            for precision in [LowRankPrecision::F64, LowRankPrecision::F32] {
                let started = Instant::now();
                let h = build(&elements, &nodes, &c, &physics, variant, precision, 64);
                let setup = elapsed_ms(started);
                let error = errors(&h, &p, &references);
                let mut samples = Vec::new();
                for _ in 0..3 {
                    for _ in 0..10 {
                        let t = Instant::now();
                        std::hint::black_box(h.matvec(&p[0].1));
                        samples.push(elapsed_ms(t));
                    }
                }
                let mut compressed = h.clone();
                let start = Instant::now();
                let mut reports = Vec::new();
                for block in &mut compressed.low_rank_blocks {
                    match block.try_recompress_qr(1e-6){Ok(r)=>reports.push(json!({"ranks":r.ranks,"bytes":r.bytes,"relative_factor_error":r.relative_factor_error})),Err(e)=>reports.push(json!({"error":e.to_string()}))}
                }
                let recompression_ms = elapsed_ms(start);
                let recompressed_error = errors(&compressed, &p, &references);
                let mut compressed_samples = Vec::new();
                for _ in 0..10 {
                    let t = Instant::now();
                    std::hint::black_box(compressed.matvec(&p[0].1));
                    compressed_samples.push(elapsed_ms(t));
                }
                rows.push(json!({"variant":format!("{variant:?}"),"storage":format!("{precision:?}"),"setup_ms":setup,"diagnostics":rank_summary(&h,&c),"errors":error,"apply_ms":samples,"recompression":{"setup_ms":recompression_ms,"reports":reports,"errors":recompressed_error,"apply_ms":compressed_samples,"median_speedup":median(&samples)/median(&compressed_samples)},"operator_error_budget":1e-3}));
            }
        }
        let start = Instant::now();
        let capped = build(
            &elements,
            &nodes,
            &c,
            &physics,
            AcaVariant::Hca,
            LowRankPrecision::F64,
            2,
        );
        rows.push(json!({"variant":"Hca_rankcap2_dense_fallback","setup_ms":elapsed_ms(start),"diagnostics":rank_summary(&capped,&c),"errors":errors(&capped,&p,&references)}));
    } else {
        #[cfg(feature = "cuda")]
        {
            let h = build(
                &elements,
                &nodes,
                &c,
                &physics,
                AcaVariant::Hca,
                LowRankPrecision::F64,
                64,
            );
            native = gpu(&h, &reference, mode == "gmres")?;
        }
        #[cfg(not(feature = "cuda"))]
        return Err("native study requires cuda feature".into());
    }
    Ok(
        json!({"schema":"sonium.cuda2-bem.hmatrix-study/v1","geometry":geometry,"geometry_hash":hash,"N":n,"kD":kd,"kh_summary":quantiles(elements.iter().map(|e|k*e.area.sqrt()).collect()),"physical_mesh_admitted":elements.iter().all(|e|k*e.area.sqrt()<=2.*std::f64::consts::PI/6.),"physical_mesh_admission_reason":"sqrt(panel area)<=wavelength/6 is only a necessary heuristic; physical field certification remains separate","basis":"constant discontinuous Tri3","geometry_order":1,"formulation":"matched stabilized Burton-Miller with beta_scale1","quadrature_reference":"current corrected production TBEM, independent graded-Duffy integral evidence B1","operator_error_budget":1e-3,"field_error":null,"field_error_reason":"operator study; public field certification B7","cpu":rows,"cuda":native}),
    )
}
fn main() {
    match run() {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("B2 study failed: {e}");
            std::process::exit(1);
        }
    }
}
