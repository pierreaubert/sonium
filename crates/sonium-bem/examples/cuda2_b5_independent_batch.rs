//! Bounded independent Arnoldi batching with explicit host basis and transfer costs.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
mod native {
    use num_complex::Complex64 as C;
    use serde_json::json;
    use sonium_bem::core::assembly::hmatrix::build_hmatrix_stabilized;
    use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
    use sonium_bem::core::incident::IncidentField;
    use sonium_bem::core::mesh::{generators::generate_icosphere_mesh, octree::Octree};
    use sonium_bem::core::types::{BoundaryCondition, Cluster, PhysicsParams};
    use sonium_compute::{
        Backend, CudaBackend, CudaBuffer, CudaHMatrixC64, DeviceOperator, DevicePreconditioner,
        MemoryPool, MemoryPoolConfig,
    };
    use sonium_solvers::dense::DenseMatrix;
    use sonium_solvers::direct::QrFactorization;
    use sonium_solvers::iterative::{
        BackendKrylovConfig, BackendKrylovWorkspace, DeviceGmresSession, DeviceInitialGuess,
        try_block_gmres_backend,
    };
    use std::time::Instant;

    struct Identity;
    impl DevicePreconditioner<CudaBackend, C> for Identity {
        fn apply(&self, b: &CudaBackend, r: &CudaBuffer<C>, z: &mut CudaBuffer<C>) {
            b.copy_d2d(r, z);
        }
        fn try_apply(
            &self,
            b: &CudaBackend,
            r: &CudaBuffer<C>,
            z: &mut CudaBuffer<C>,
        ) -> sonium_compute::BackendResult<()> {
            b.try_copy_d2d(r, z)
        }
        fn try_apply_colmajor(
            &self,
            b: &CudaBackend,
            _nrhs: usize,
            r: &CudaBuffer<C>,
            z: &mut CudaBuffer<C>,
        ) -> sonium_compute::BackendResult<()> {
            b.try_copy_d2d(r, z)
        }
    }
    fn norm(v: &[C]) -> f64 {
        v.iter().fold(0.0_f64, |a, z| a.hypot(z.norm()))
    }
    fn relative(a: &[C], b: &[C]) -> f64 {
        norm(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm(b).max(1.0e-300)
    }

    // Host solutions, per-column iteration counts, and native batch actions.
    type IndependentBatchSolution = (Vec<C>, Vec<usize>, usize);

    /// Keep each RHS's Arnoldi basis, least squares and stopping test independent.
    fn independent_batch(
        operator: &CudaHMatrixC64,
        pool: &MemoryPool<CudaBackend>,
        rhs: &[C],
        nrhs: usize,
    ) -> Result<IndependentBatchSolution, Box<dyn std::error::Error>> {
        let n = operator.n();
        let len = n.checked_mul(nrhs).ok_or("batch size overflow")?;
        if n == 0
            || nrhs == 0
            || rhs.len() != len
            || rhs.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err("invalid independent-batch RHS".into());
        }
        // Restricted, unrestarted prototype: the declared fixtures converge
        // before this bound. A failed bound is a failure, never a partial pass.
        let cap = n.min(30);
        let mut basis: Vec<Vec<Vec<C>>> = Vec::with_capacity(nrhs);
        let mut h = (0..nrhs)
            .map(|_| DenseMatrix::<C>::zeros(cap + 1, cap))
            .collect::<Vec<_>>();
        let mut beta = Vec::with_capacity(nrhs);
        let mut active = Vec::with_capacity(nrhs);
        for b in rhs.chunks(n) {
            let value = norm(b);
            beta.push(value);
            active.push(value > 0.0);
            basis.push(vec![if value > 0.0 {
                b.iter().map(|z| z / value).collect()
            } else {
                vec![C::default(); n]
            }]);
        }
        let mut x = vec![C::default(); len];
        let mut iterations = vec![0; nrhs];
        let mut input = pool.try_alloc::<C>(len)?;
        let mut output = pool.try_alloc::<C>(len)?;
        let mut packed = vec![C::default(); len];
        let mut applied = vec![C::default(); len];
        let mut batch_actions = 0;
        for step in 0..cap {
            if active.iter().all(|v| !*v) {
                return Ok((x, iterations, batch_actions));
            }
            packed.fill(C::default());
            for col in 0..nrhs {
                if active[col] {
                    packed[col * n..(col + 1) * n].copy_from_slice(&basis[col][step]);
                }
            }
            // A single native column-major action batches independent Krylov
            // directions. All packing, copies and CPU controller work are timed.
            pool.backend().try_copy_h2d(&packed, input.raw_mut())?;
            operator.try_apply_colmajor(pool.backend(), nrhs, input.raw(), output.raw_mut())?;
            pool.backend().try_copy_d2h(output.raw(), &mut applied)?;
            batch_actions += 1;
            for col in 0..nrhs {
                if !active[col] {
                    continue;
                }
                let mut w = applied[col * n..(col + 1) * n].to_vec();
                // Reorthogonalized MGS within this RHS only. No direction from
                // another source enters this basis or its small least squares.
                for _ in 0..2 {
                    for row in 0..=step {
                        let dot = basis[col][row]
                            .iter()
                            .zip(&w)
                            .map(|(v, w)| v.conj() * w)
                            .sum::<C>();
                        h[col][[row, step]] += dot;
                        for (w, v) in w.iter_mut().zip(&basis[col][row]) {
                            *w -= dot * v;
                        }
                    }
                }
                let length = norm(&w);
                h[col][[step + 1, step]] = C::new(length, 0.0);
                basis[col].push(if length > 1e-28 {
                    w.iter().map(|v| v / length).collect()
                } else {
                    vec![C::default(); n]
                });
                let small = DenseMatrix::from_fn(step + 2, step + 1, |r, c| h[col][[r, c]]);
                let mut g = vec![C::default(); step + 2];
                g[0] = C::new(beta[col], 0.0);
                let coefficients = QrFactorization::factorize(&small)?.solve_least_squares(&g)?;
                x[col * n..(col + 1) * n].fill(C::default());
                for (coefficient, v) in coefficients.iter().zip(&basis[col]) {
                    for (entry, v) in x[col * n..(col + 1) * n].iter_mut().zip(v) {
                        *entry += coefficient * v;
                    }
                }
                iterations[col] = step + 1;
            }
            // Check the actual represented A*x for each RHS independently;
            // the projected least-squares residual is not an acceptance test.
            pool.backend().try_copy_h2d(&x, input.raw_mut())?;
            operator.try_apply_colmajor(pool.backend(), nrhs, input.raw(), output.raw_mut())?;
            pool.backend().try_copy_d2h(output.raw(), &mut applied)?;
            batch_actions += 1;
            for col in 0..nrhs {
                if active[col] {
                    let residual = relative(
                        &applied[col * n..(col + 1) * n],
                        &rhs[col * n..(col + 1) * n],
                    );
                    if !residual.is_finite() {
                        return Err("nonfinite independent-batch residual".into());
                    }
                    active[col] = residual > 1e-8;
                }
            }
        }
        if active.iter().any(|v| *v) {
            return Err(
                "restricted independent-batch Arnoldi did not converge within30steps".into(),
            );
        }
        Ok((x, iterations, batch_actions))
    }

    pub(crate) fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<_> = std::env::args().collect();
        let subdivision: usize = args.get(1).map_or("1", String::as_str).parse()?;
        let nrhs: usize = args.get(2).map_or("4", String::as_str).parse()?;
        if subdivision > 3 || ![1, 4, 16, 64].contains(&nrhs) {
            return Err("bounded prototype requires subdivision<=3 and width1/4/16/64".into());
        }
        let timed = args.get(3).is_some_and(|s| s == "timed");
        let radius = 0.2;
        let ka = 0.5;
        let physics = PhysicsParams::try_new(
            ka * 343.0 / (2.0 * std::f64::consts::PI * radius),
            343.0,
            1.21,
            false,
        )?;
        let mut mesh = generate_icosphere_mesh(radius, subdivision);
        let n = mesh.elements.len();
        for (i, e) in mesh.elements.iter_mut().enumerate() {
            e.dof_addresses = vec![i];
            e.boundary_condition = BoundaryCondition::Velocity(vec![C::default()]);
        }
        let centers: Vec<_> = mesh.elements.iter().map(|e| e.center).collect();
        let normals: Vec<_> = mesh.elements.iter().map(|e| e.normal).collect();
        let mut tree = Octree::build(&centers, 32, 8);
        tree.compute_interaction_lists(1.2);
        let leaves = tree.leaves();
        let map: std::collections::HashMap<_, _> = leaves
            .iter()
            .enumerate()
            .map(|(i, node)| (*node, i))
            .collect();
        let clusters: Vec<_> = leaves
            .iter()
            .map(|i| {
                let node = &tree.nodes[*i];
                let mut c = Cluster::new(node.center);
                c.element_indices = node.element_indices.clone();
                c.num_elements = c.element_indices.len();
                c.radius = node.radius();
                c.near_clusters = node
                    .near_clusters
                    .iter()
                    .filter_map(|n| map.get(n).copied())
                    .collect();
                c.far_clusters = node
                    .far_clusters
                    .iter()
                    .filter_map(|n| map.get(n).copied())
                    .collect();
                c
            })
            .collect();
        let started = Instant::now();
        let host = build_hmatrix_stabilized(
            &mesh.elements,
            &mesh.nodes,
            &clusters,
            &physics,
            1e-7,
            n / 4 + 1,
            1.0,
            0.2,
        );
        let reference =
            build_tbem_system_stabilized(&mesh.elements, &mesh.nodes, &physics, 1.0, 0.2);
        let cpu_preparation_ms = started.elapsed().as_secs_f64() * 1e3;
        let started = Instant::now();
        let pool = MemoryPool::new(CudaBackend::new(0)?, MemoryPoolConfig::with_cap(2 << 30))?;
        let operator = host.try_to_cuda_batched(pool.clone())?;
        let backend_operator_setup_ms = started.elapsed().as_secs_f64() * 1e3;
        let base = IncidentField::plane_wave_z().compute_rhs_with_beta(
            &centers,
            &normals,
            &physics,
            physics.burton_miller_beta_scaled(0.2),
        );
        let mut rhs = Vec::new();
        for col in 0..nrhs {
            let b = if col % 4 == 2 {
                vec![C::default(); n]
            } else if col % 4 < 2 {
                base.iter().map(|v| v * (1.0 + (col % 2) as f64)).collect()
            } else {
                let a = 0.7;
                IncidentField::PlaneWave {
                    direction: [f64::sin(a), 0.0, f64::cos(a)],
                    amplitude: C::new(1.0, 0.0),
                }
                .compute_rhs_with_beta(
                    &centers,
                    &normals,
                    &physics,
                    physics.burton_miller_beta_scaled(0.2),
                )
            };
            rhs.extend(b);
        }
        let mut block_rhs = pool.try_alloc::<C>(rhs.len())?;
        pool.backend().try_copy_h2d(&rhs, block_rhs.raw_mut())?;
        let mut columns = (0..nrhs)
            .map(|_| pool.try_alloc::<C>(n))
            .collect::<Result<Vec<_>, _>>()?;
        for (device, host) in columns.iter_mut().zip(rhs.chunks(n)) {
            pool.backend().try_copy_h2d(host, device.raw_mut())?;
        }
        let controls = BackendKrylovConfig {
            restart: 30,
            max_iterations: 400,
            tolerance: 1e-8,
            require_native: true,
            ..Default::default()
        };
        let mut scalar = DeviceGmresSession::try_new(&pool, n)?;
        scalar.try_reserve_cycle(30)?;
        let mut block = BackendKrylovWorkspace::with_pool(n, &pool);
        let mut block_output = pool.try_alloc::<C>(rhs.len())?;
        let mut rows = Vec::new();
        for round in 0..=if timed { 3 } else { 1 } {
            for sample in 0..if round == 0 || !timed { 1 } else { 10 } {
                for arm in if (round + sample) % 2 == 0 {
                    [0, 1, 2]
                } else {
                    [2, 1, 0]
                } {
                    let before = pool.backend().begin_runtime_stats();
                    let started = Instant::now();
                    let (x, iterations, batch_actions) = if arm == 0 {
                        let mut x = vec![C::default(); rhs.len()];
                        let mut iterations = Vec::new();
                        for col in 0..nrhs {
                            let status = scalar.solve(
                                &operator,
                                &Identity,
                                columns[col].raw(),
                                DeviceInitialGuess::Zero,
                                &controls,
                                None,
                            )?;
                            if !status.converged {
                                return Err("scalar baseline did not converge".into());
                            }
                            iterations.push(status.iterations);
                            pool.backend().try_copy_d2h(
                                scalar.solution().ok_or("missing scalar output")?,
                                &mut x[col * n..(col + 1) * n],
                            )?;
                        }
                        (x, iterations, 0)
                    } else if arm == 1 {
                        independent_batch(&operator, &pool, &rhs, nrhs)?
                    } else {
                        let status = try_block_gmres_backend(
                            pool.backend(),
                            &mut block,
                            &operator,
                            &Identity,
                            block_rhs.raw(),
                            None,
                            block_output.raw_mut(),
                            nrhs,
                            &controls,
                            None,
                        )?;
                        if !status.converged {
                            return Err("block baseline did not converge".into());
                        }
                        let mut x = vec![C::default(); rhs.len()];
                        pool.backend().try_copy_d2h(block_output.raw(), &mut x)?;
                        (x, vec![status.iterations], 0)
                    };
                    pool.backend().try_synchronize()?;
                    let solve_download_ms = started.elapsed().as_secs_f64() * 1e3;
                    let certification = Instant::now();
                    let residuals: Vec<_> = x
                        .chunks(n)
                        .zip(rhs.chunks(n))
                        .map(|(x, b)| {
                            let ax = reference.matrix.matvec(x);
                            if norm(b) == 0.0 {
                                norm(&ax)
                            } else {
                                relative(&ax, b)
                            }
                        })
                        .collect();
                    let certification_ms = certification.elapsed().as_secs_f64() * 1e3;
                    if residuals.iter().any(|r| !r.is_finite() || *r > 1e-6) {
                        return Err("independent current-A residual failed".into());
                    }
                    let stats = pool.backend().runtime_stats_since(before);
                    rows.push(json!({"round":round,"sample":sample,"warmup":round==0,"arm":(["packed_scalar_independent","host_staged_independent_arnoldi_batch","packed_block_gmres"][arm]),
                    "solve_download_ms":solve_download_ms,"certification_ms":certification_ms,"total_ms":solve_download_ms+certification_ms,
                    "iterations":iterations,"native_batch_actions":if arm==1 {Some(batch_actions)}else{None},"independent_full_tbem_residuals":residuals,
                    "h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes,"launches":stats.kernel_launches,"syncs":stats.synchronization_calls,"allocations":stats.allocation_operations}));
                }
            }
        }
        let mut invalid = rhs.clone();
        invalid[0] = C::new(f64::NAN, 0.0);
        assert!(independent_batch(&operator, &pool, &invalid, nrhs).is_err());
        let (recovered, _, _) = independent_batch(&operator, &pool, &rhs, nrhs)?;
        assert!(
            recovered
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        );
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"task":"B5","mode":"genuinely_independent_arnoldi_batch_prototype","N":n,"nrhs":nrhs,"ka":ka,
            "preconditioner":"identity for all three arms; not the Jacobi physical workflow baseline","aca_tolerance":1e-7,"solver_tolerance":1e-8,"independent_residual_target":1e-6,
            "low_rank_blocks":host.low_rank_blocks.len(),"host_compression_ratio":host.compression_ratio,
            "cpu_preparation_ms":cpu_preparation_ms,"backend_operator_setup_ms":backend_operator_setup_ms,"rows":rows,
            "rhs_pattern":"four-column cycle: plane wave, twice same wave, zero, different direction; every column independently certified",
            "controller_scope":"separate Arnoldi basis, QR least squares and actual represented residual per RHS; only native A times directions/residual candidates is batched",
            "host_staging_scope":"explicit CPU basis, reorthogonalization, QR, packing and per-step H2D/D2H; all costs included, no resident-solver claim",
            "publication_scope":"private result returned only after every RHS converges; NaN RHS rejected and subsequent finite retry checked",
            "timing_scope":if timed {"3x10interleavedrounds with excluded warmup; requires external guard before performance use"}else{"bounded correctness/cost diagnostic only; no performance promotion"}})
            )?
        );
        Ok(())
    }
}
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}
#[cfg(not(feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("independent batch prototype requires --features cuda".into())
}
