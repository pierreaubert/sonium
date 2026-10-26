//! Reproducible production BEM operator baseline with explicit approximation diagnostics.
//!
//! Usage: `cuda2_b3_mlfmm subdivision kD geometry leaf mode [RHS/rotation]`.
//! Geometry is sphere, ellipsoid, separated, gap, graded, or interior.
//! The direct reference uses the existing production quadrature; its error is
//! separate from compression and must be assessed with the B1 refinement study.

// The evidence row contains many explicit metrics and null reasons.
#![recursion_limit = "256"]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::mlfmm::{
    build_cluster_tree, build_mlfmm_system_stabilized_checked,
};
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::PhysicsParams;
use sonium_bem::core::types::{BoundaryCondition, Element};
use std::time::Instant;

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn norm(v: &[Complex64]) -> f64 {
    v.iter().fold(0.0, |n, z| n.hypot(z.norm()))
}

fn relative(a: &[Complex64], b: &[Complex64]) -> f64 {
    norm(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>()) / norm(a).max(1e-300)
}

fn probes(n: usize) -> Vec<(String, Vec<Complex64>)> {
    let mut result = vec![
        ("constant".into(), vec![Complex64::new(1.0, 0.0); n]),
        (
            "localized".into(),
            (0..n)
                .map(|i| Complex64::new(f64::from(i == n / 3), 0.0))
                .collect(),
        ),
        (
            "oscillatory".into(),
            (0..n)
                .map(|i| Complex64::from_polar(1.0, i as f64 * 2.399963229728653))
                .collect(),
        ),
    ];
    for seed in [17_u64, 41, 103] {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        result.push((
            format!("random-{seed}"),
            (0..n).map(|_| Complex64::new(next(), next())).collect(),
        ));
    }
    result
}

fn update_geometry(elements: &mut [Element], nodes: &[[f64; 3]], interior: bool) {
    for (i, e) in elements.iter_mut().enumerate() {
        let a = nodes[e.connectivity[0]];
        let b = nodes[e.connectivity[1]];
        let c = nodes[e.connectivity[2]];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let w = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let length = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        e.area = length / 2.0;
        e.normal = w.map(|x| x / length * if interior { -1.0 } else { 1.0 });
        e.center = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        e.node_normals = vec![e.normal; 3];
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::default()]);
    }
}

fn fixture(subdivision: usize, geometry: &str) -> Result<(Vec<Element>, Vec<[f64; 3]>), String> {
    let mesh = generate_icosphere_mesh(1.0, subdivision);
    let mut nodes = mesh.nodes;
    let mut elements = mesh.elements;
    match geometry {
        "sphere" | "interior" => {}
        "ellipsoid" => {
            for p in &mut nodes {
                p[1] *= 0.65;
                p[2] *= 1.4;
            }
        }
        "graded" => {
            for p in &mut nodes {
                let z = p[2];
                p[2] = z + 0.35 * (1.0 - z * z);
                let l = p.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in p {
                    *x /= l;
                }
            }
        }
        "separated" | "gap" => {
            let distance = if geometry == "gap" { 2.02 } else { 6.0 };
            let offset = nodes.len();
            let original = nodes.clone();
            nodes.extend(original.into_iter().map(|mut p| {
                p[0] += distance;
                p
            }));
            let extra = elements
                .iter()
                .cloned()
                .map(|mut e| {
                    for i in &mut e.connectivity {
                        *i += offset;
                    }
                    e
                })
                .collect::<Vec<_>>();
            elements.extend(extra);
        }
        _ => return Err(format!("unknown geometry {geometry}")),
    }
    update_geometry(&mut elements, &nodes, geometry == "interior");
    Ok((elements, nodes))
}

fn direct_action(
    matrix: &sonium_solvers::dense::DenseMatrix<Complex64>,
    x: &[Complex64],
) -> Vec<Complex64> {
    let n = x.len();
    (0..n)
        .map(|i| (0..n).map(|j| matrix.as_slice()[i * n + j] * x[j]).sum())
        .collect()
}

fn coverage(system: &sonium_bem::core::assembly::mlfmm::MlfmmSystem) -> Value {
    let n = system.num_dofs;
    let mut counts = vec![0u32; n * n];
    for block in &system.near_matrix {
        for &i in &system.leaf_dof_indices[block.source_cluster] {
            for &j in &system.leaf_dof_indices[block.field_cluster] {
                counts[i * n + j] += 1;
            }
        }
    }
    for (level, entries) in system.d_matrices.iter().enumerate() {
        for entry in entries {
            for &i in &system.cluster_levels()[level].clusters[entry.field_cluster].element_indices
            {
                for &j in
                    &system.cluster_levels()[level].clusters[entry.source_cluster].element_indices
                {
                    counts[i * n + j] += 1;
                }
            }
        }
    }
    json!({"missing":counts.iter().filter(|&&c|c==0).count(),"once":counts.iter().filter(|&&c|c==1).count(),"multiple":counts.iter().filter(|&&c|c>1).count(),"maximum":counts.iter().max(),"scope":"exact constant-panel DOF-pair combinatorial coverage, not numerical approximation error"})
}
fn partition(
    mut levels: Vec<sonium_bem::core::types::ClusterLevel>,
    k: f64,
    separation: f64,
) -> Vec<sonium_bem::core::types::ClusterLevel> {
    let mut selected = std::collections::HashSet::<(usize, usize, usize)>::new();
    for level in 0..levels.len() {
        let count = levels[level].clusters.len();
        let mut near = vec![Vec::new(); count];
        let mut far = vec![Vec::new(); count];
        for i in 0..count {
            for j in 0..count {
                if i == j {
                    continue;
                }
                let (mut ai, mut aj) = (i, j);
                let mut covered = false;
                for ancestor in (0..level).rev() {
                    ai = levels[ancestor + 1].clusters[ai].father.unwrap();
                    aj = levels[ancestor + 1].clusters[aj].father.unwrap();
                    if selected.contains(&(ancestor, ai, aj)) {
                        covered = true;
                        break;
                    }
                }
                if covered {
                    continue;
                }
                let a = &levels[level].clusters[i];
                let b = &levels[level].clusters[j];
                let distance = a
                    .center
                    .iter()
                    .zip(b.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance > separation * (a.radius + b.radius).max(1e-15) && k * distance > 2. {
                    far[i].push(j);
                    selected.insert((level, i, j));
                } else {
                    near[i].push(j);
                }
            }
        }
        for i in 0..count {
            levels[level].clusters[i].near_clusters = std::mem::take(&mut near[i]);
            levels[level].clusters[i].far_clusters = std::mem::take(&mut far[i]);
        }
    }
    levels
}
fn phase_probes(elements: &[Element]) -> Vec<(String, Vec<Complex64>)> {
    let mut p = probes(elements.len());
    for direction in [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.,
        ],
    ] {
        p.push((
            format!("plane-wave-{direction:?}"),
            elements
                .iter()
                .map(|e| {
                    Complex64::from_polar(
                        1.,
                        e.center
                            .iter()
                            .zip(direction)
                            .map(|(a, b)| a * b * 12.)
                            .sum(),
                    )
                })
                .collect(),
        ));
    }
    p
}

struct LowBlock {
    rows: Vec<usize>,
    columns: Vec<usize>,
    dense: Vec<Complex64>,
    u: Vec<Vec<Complex64>>,
    v: Vec<Vec<Complex64>>,
}
fn lowfreq(
    system: &sonium_bem::core::assembly::mlfmm::MlfmmSystem,
    k: f64,
    matrix: &sonium_solvers::dense::DenseMatrix<Complex64>,
) -> Result<Value, String> {
    let clusters = &system
        .cluster_levels()
        .last()
        .ok_or("missing leaves")?
        .clusters;
    let start = Instant::now();
    let mut blocks = Vec::new();
    let mut original_bytes = 0usize;
    let mut retained_bytes = 0usize;
    let mut eligible = 0usize;
    let mut accepted = 0usize;
    let mut ranks = Vec::new();
    let mut fallback = 0usize;
    let mut max_block_error = 0.0_f64;
    for block in &system.near_matrix {
        let rows = system.leaf_dof_indices[block.source_cluster].clone();
        let columns = system.leaf_dof_indices[block.field_cluster].clone();
        let a = &clusters[block.source_cluster];
        let b = &clusters[block.field_cluster];
        let distance = a
            .center
            .iter()
            .zip(b.center)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut u = Vec::new();
        let mut v = Vec::new();
        let mut dense = block.coefficients.as_slice().to_vec();
        original_bytes += dense.len() * 16;
        if distance > 3. * (a.radius + b.radius) && k * distance <= 2. {
            eligible += 1;
            let reference = norm(&dense);
            let mut residual = dense.clone();
            for _ in 0..16.min(rows.len()).min(columns.len()) {
                if norm(&residual) <= reference * 1e-7 {
                    break;
                }
                let (pivot_index, pivot) = residual
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.norm().total_cmp(&b.norm()))
                    .ok_or("empty block")?;
                if pivot.norm() == 0. {
                    break;
                }
                let r = pivot_index / columns.len();
                let c = pivot_index % columns.len();
                let uc = (0..rows.len())
                    .map(|i| residual[i * columns.len() + c])
                    .collect::<Vec<_>>();
                let vc = (0..columns.len())
                    .map(|j| residual[r * columns.len() + j] / pivot)
                    .collect::<Vec<_>>();
                for i in 0..rows.len() {
                    for j in 0..columns.len() {
                        residual[i * columns.len() + j] -= uc[i] * vc[j];
                    }
                }
                u.push(uc);
                v.push(vc);
            }
            let error = norm(&residual) / reference.max(1e-300);
            max_block_error = max_block_error.max(error);
            if error <= 1e-7 && u.len() * (rows.len() + columns.len()) < dense.len() {
                accepted += 1;
                ranks.push(u.len());
                dense.clear();
            } else {
                fallback += 1;
                u.clear();
                v.clear();
            }
        }
        retained_bytes += if dense.is_empty() {
            u.len() * (rows.len() + columns.len()) * 16
        } else {
            dense.len() * 16
        };
        blocks.push(LowBlock {
            rows,
            columns,
            dense,
            u,
            v,
        });
    }
    let setup_ms = elapsed_ms(start);
    let mut errors = Vec::new();
    for (name, x) in probes(system.num_dofs) {
        let near = system.near_field_matvec(&x);
        let full = system.matvec_checked(&x).map_err(|e| e.to_string())?;
        let mut approximate = vec![Complex64::default(); system.num_dofs];
        for block in &blocks {
            if block.dense.is_empty() {
                for (u, v) in block.u.iter().zip(&block.v) {
                    let projection = v
                        .iter()
                        .zip(&block.columns)
                        .map(|(a, &j)| a * x[j])
                        .sum::<Complex64>();
                    for (a, &i) in u.iter().zip(&block.rows) {
                        approximate[i] += a * projection;
                    }
                }
            } else {
                for (r, &i) in block.rows.iter().enumerate() {
                    for (c, &j) in block.columns.iter().enumerate() {
                        approximate[i] += block.dense[r * block.columns.len() + c] * x[j];
                    }
                }
            }
        }
        let candidate = full
            .iter()
            .zip(&near)
            .zip(&approximate)
            .map(|((f, n), a)| f - n + a)
            .collect::<Vec<_>>();
        let exact = direct_action(matrix, &x);
        errors.push(json!({"probe":name,"near_error":relative(&near,&approximate),"full_operator_change":relative(&full,&candidate),"baseline_independent_error":relative(&exact,&full),"candidate_independent_error":relative(&exact,&candidate)}));
    }
    Ok(
        json!({"eligible_lowkr_geometrically_far_blocks":eligible,"accepted_compressed_blocks":accepted,"dense_fallback_blocks":fallback,"ranks":ranks,
        "baseline_near_bytes":original_bytes,"prototype_near_bytes":retained_bytes,"setup_ms":setup_ms,"maximum_block_frobenius_residual":max_block_error,"errors":errors,
        "arithmetic":"c64 complete-pivot UV^T factors; full dense block residual certified at1e-7; rankcap16 then densefallback",
        "decision":"no-go production wideband promotion: this bounded lowfrequency prototype still assembles dense near blocks and has no nested bases or low/high expansion conversions",
        "construction_scope":"complete original near storage plus temporary residual clone; retained factor bytes are not construction peak"}),
    )
}

#[cfg(feature = "cuda")]
fn gpu(
    system: &sonium_bem::core::assembly::mlfmm::MlfmmSystem,
    matrix: &sonium_solvers::dense::DenseMatrix<Complex64>,
    rhs: usize,
    probe_only: bool,
    block_baseline: bool,
) -> Result<Value, String> {
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig, Transpose};
    let backend_start = Instant::now();
    let pool = MemoryPool::new(
        CudaBackend::new(0).map_err(|e| e.to_string())?,
        MemoryPoolConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let backend_setup_ms = elapsed_ms(backend_start);
    let b = pool.backend();
    let before_legacy = pool.bytes_in_use();
    let start = Instant::now();
    let legacy = if !probe_only && !block_baseline {
        Some(
            system
                .try_to_cuda(pool.clone())
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let legacy_setup_ms = legacy.as_ref().map(|_| elapsed_ms(start));
    let legacy_bytes = legacy.as_ref().map(|_| pool.bytes_in_use() - before_legacy);
    let before_batch = pool.bytes_in_use();
    let start = Instant::now();
    let batch = system
        .try_to_cuda_batched(pool.clone())
        .map_err(|e| e.to_string())?;
    let batch_setup_ms = elapsed_ms(start);
    let batch_bytes = pool.bytes_in_use() - before_batch;
    let before_scalar = pool.bytes_in_use();
    let start = Instant::now();
    let scalar_batch = if block_baseline {
        Some(
            system
                .try_to_cuda_batched(pool.clone())
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let scalar_batch_setup_ms = scalar_batch.as_ref().map(|_| elapsed_ms(start));
    let scalar_batch_bytes = scalar_batch
        .as_ref()
        .map(|_| pool.bytes_in_use() - before_scalar);
    // Probe-only runs need no baseline CUDA instance; CPU/reference actions
    // independently certify them. Timed modes always prepare their comparator.
    let scalar_operator = scalar_batch.as_ref().or(legacy.as_ref()).unwrap_or(&batch);
    let n = system.num_dofs;
    let probes = probes(n);
    let columns = (0..rhs)
        .map(|i| probes[i % probes.len()].1.clone())
        .collect::<Vec<_>>();
    let values = columns.iter().flatten().copied().collect::<Vec<_>>();
    let mut x = pool.try_alloc(values.len()).map_err(|e| e.to_string())?;
    let mut y = pool.try_alloc(values.len()).map_err(|e| e.to_string())?;
    b.try_copy_h2d(&values, x.raw_mut())
        .map_err(|e| e.to_string())?;
    let before_width = pool.bytes_in_use();
    batch.try_reserve_block(rhs).map_err(|e| e.to_string())?;
    let width_bytes = pool.bytes_in_use() - before_width;
    let mut scalar_inputs = Vec::new();
    let mut scalar_outputs = Vec::new();
    for column in &columns {
        let mut a = pool.try_alloc(n).map_err(|e| e.to_string())?;
        b.try_copy_h2d(column, a.raw_mut())
            .map_err(|e| e.to_string())?;
        scalar_inputs.push(a);
        scalar_outputs.push(pool.try_alloc::<Complex64>(n).map_err(|e| e.to_string())?);
    }
    let mut parity = Vec::new();
    let mut direct = Vec::new();
    for (name, probe) in &probes {
        let mut px = pool.try_alloc(n).map_err(|e| e.to_string())?;
        let mut py = pool.try_alloc(n).map_err(|e| e.to_string())?;
        b.try_copy_h2d(probe, px.raw_mut())
            .map_err(|e| e.to_string())?;
        let expected = system.matvec_checked(probe).map_err(|e| e.to_string())?;
        batch
            .try_apply_raw(px.raw(), py.raw_mut(), Transpose::NoTrans)
            .map_err(|e| e.to_string())?;
        let mut got = vec![Complex64::default(); n];
        b.try_copy_d2h(py.raw(), &mut got)
            .map_err(|e| e.to_string())?;
        let error = relative(&expected, &got);
        if error > 1e-10 {
            return Err(format!("candidate parity failed {name}: {error}"));
        }
        parity.push(json!({"probe":name,"relative_error":error}));
        direct.push(
            json!({"probe":name,"relative_error":relative(&direct_action(matrix,probe),&got)}),
        );
    }
    for _ in 0..3 {
        batch
            .try_apply_block_raw(rhs, x.raw(), y.raw_mut(), Transpose::NoTrans)
            .map_err(|e| e.to_string())?;
        if !probe_only {
            for j in 0..rhs {
                scalar_operator
                    .try_apply_raw(
                        scalar_inputs[j].raw(),
                        scalar_outputs[j].raw_mut(),
                        Transpose::NoTrans,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    let mut samples = Vec::new();
    if !probe_only {
        for round in 0..3 {
            for pair in 0..10 {
                let mut baseline_ms = 0.;
                let mut candidate_ms = 0.;
                for candidate in if (round + pair) % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let start = Instant::now();
                    if candidate {
                        batch
                            .try_apply_block_raw(rhs, x.raw(), y.raw_mut(), Transpose::NoTrans)
                            .map_err(|e| e.to_string())?;
                    } else {
                        for j in 0..rhs {
                            scalar_operator
                                .try_apply_raw(
                                    scalar_inputs[j].raw(),
                                    scalar_outputs[j].raw_mut(),
                                    Transpose::NoTrans,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    b.try_synchronize().map_err(|e| e.to_string())?;
                    if candidate {
                        candidate_ms = elapsed_ms(start);
                    } else {
                        baseline_ms = elapsed_ms(start);
                    }
                }
                samples.push(json!({"round":round,"pair":pair,"baseline_ms":baseline_ms,"candidate_ms":candidate_ms}));
            }
        }
    }
    let mut stage_samples = Vec::new();
    if !probe_only {
        for round in 0..3 {
            for sample in 0..10 {
                for offset in 0..3 {
                    let stage = (round + sample + offset) % 3;
                    let start = Instant::now();
                    match stage {
                        0 => batch.try_apply_near_block_raw(
                            rhs,
                            x.raw(),
                            y.raw_mut(),
                            Transpose::NoTrans,
                        ),
                        1 => batch.try_apply_far_block_raw(
                            rhs,
                            x.raw(),
                            y.raw_mut(),
                            Transpose::NoTrans,
                        ),
                        _ => {
                            batch.try_apply_block_raw(rhs, x.raw(), y.raw_mut(), Transpose::NoTrans)
                        }
                    }
                    .map_err(|e| e.to_string())?;
                    b.try_synchronize().map_err(|e| e.to_string())?;
                    stage_samples.push(json!({"round":round,"sample":sample,"stage":(["near","far","full"][stage]),"milliseconds":elapsed_ms(start)}));
                }
            }
        }
    }
    let before = b.begin_runtime_stats();
    batch
        .try_apply_block_raw(rhs, x.raw(), y.raw_mut(), Transpose::NoTrans)
        .map_err(|e| e.to_string())?;
    let stats = b.runtime_stats_since(before);
    let mut got = vec![Complex64::default(); n * rhs];
    b.try_copy_d2h(y.raw(), &mut got)
        .map_err(|e| e.to_string())?;
    let mut block_errors = Vec::new();
    for (j, column) in columns.iter().enumerate() {
        let reference = system.matvec_checked(column).map_err(|e| e.to_string())?;
        let error = relative(&reference, &got[j * n..(j + 1) * n]);
        if error > 1e-10 {
            return Err(format!("block RHS{j} failed {error}"));
        }
        block_errors.push(error);
    }
    Ok(
        json!({"backend_setup_ms":backend_setup_ms,"legacy_setup_ms":legacy_setup_ms,"batch_setup_ms":batch_setup_ms,"nrhs":rhs,"samples":samples,"stage_samples":stage_samples,"probe_only":probe_only,
       "baseline_kind":if block_baseline{"batched independent scalar RHS actions (isolates block reuse)"}else{"legacy scalar hierarchy actions (includes batching/fusion)"},
       "legacy_pool_bytes":legacy_bytes,"legacy_missing_reason":if legacy.is_none(){Some("not needed for probe/block baseline; legacy scalar fusion comparator measured in cuda mode")}else{None},"scalar_batch_setup_ms":scalar_batch_setup_ms,"scalar_batch_pool_bytes":scalar_batch_bytes,"batch_pool_bytes":batch_bytes,"batch_bytes_at_rhs":batch_bytes+width_bytes,"experiment_pool_high_water_bytes":pool.high_water_bytes(),
       "peak_device_bytes_reason":"pool highwater covers all comparator plans+scratch, excludes CUDAmodule/driver storage; per-operator retained bytes separately reported",
       "parity":parity,"independent_production_tbem_error":direct,"block_parity":block_errors,
       "runtime_stats_debug":format!("{stats:?}"),"warm_allocations":stats.allocation_operations,"kernel_launches":stats.kernel_launches,
       "timing_scope":"checked resident actions+completion; declared scalar comparator vs true block candidate; input/output packing excluded and prepared identically",
       "field_error":null,"field_error_reason":"operator-only experiment; physical end-to-end B7 gates separate"}),
    )
}

fn run() -> Result<Value, String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let subdivision = args
        .first()
        .map_or(Ok(2), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    let kd = args
        .get(1)
        .map_or(Ok(10.), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    let geometry = args.get(2).map_or("sphere", String::as_str);
    let leaf = args
        .get(3)
        .map_or(Ok(16), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    let mode = args.get(4).map_or("probe", String::as_str);
    let parameter = args
        .get(5)
        .map_or(Ok(1.), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    if subdivision > 4 || !kd.is_finite() || kd <= 0. || leaf == 0 || !parameter.is_finite() {
        return Err("invalid fixture parameters".into());
    }
    let (mut elements, mut nodes) = fixture(subdivision, geometry)?;
    if mode == "directional" {
        let (s, c) = parameter.sin_cos();
        for p in &mut nodes {
            let x = p[0];
            p[0] = c * x - s * p[1];
            p[1] = s * x + c * p[1];
        }
        update_geometry(&mut elements, &nodes, geometry == "interior");
    }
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
    let physics = PhysicsParams::new(
        kd / diameter * 343. / (2. * std::f64::consts::PI),
        343.,
        1.21,
        geometry == "interior",
    );
    let beta = 1.0;
    let start = Instant::now();
    let tree = build_cluster_tree(&elements, leaf, &physics);
    let system =
        build_mlfmm_system_stabilized_checked(&elements, &nodes, tree.clone(), &physics, 1., beta)
            .map_err(|e| e.to_string())?;
    let setup_ms = elapsed_ms(start);
    let matrix = build_tbem_system_stabilized(&elements, &nodes, &physics, 1., beta).matrix;
    let n = elements.len();
    let far = system.d_matrices.iter().map(Vec::len).collect::<Vec<_>>();
    let near_entries = system
        .near_matrix
        .iter()
        .map(|b| b.coefficients.nrows() * b.coefficients.ncols())
        .sum::<usize>();
    let result = match mode {
        #[cfg(feature = "cuda")]
        "cuda" | "probe" | "block" => {
            if !parameter.is_finite()
                || parameter < 1.
                || parameter > 64.
                || parameter.fract() != 0.
            {
                return Err("GPU harness requires integer RHS1..64".into());
            }
            gpu(
                &system,
                &matrix,
                parameter as usize,
                mode == "probe",
                mode == "block",
            )?
        }
        "lowfreq" => lowfreq(&system, physics.wave_number, &matrix)?,
        "algorithm" => {
            let separation = parameter.max(3.);
            let order_factor = args
                .get(6)
                .map_or(Ok(1.), |s| s.parse::<f64>())
                .map_err(|e| e.to_string())?;
            let angular_factor = args
                .get(7)
                .map_or(Ok(1.), |s| s.parse::<f64>())
                .map_err(|e| e.to_string())?;
            if !separation.is_finite()
                || !order_factor.is_finite()
                || order_factor <= 0.
                || !angular_factor.is_finite()
                || angular_factor <= 0.
            {
                return Err("invalid study factors".into());
            }
            let mut study_tree = partition(tree, physics.wave_number, separation);
            for level in &mut study_tree {
                level.expansion_terms =
                    ((level.expansion_terms as f64 * order_factor).ceil() as usize).clamp(4, 28);
                level.theta_points =
                    ((level.theta_points as f64 * angular_factor).ceil() as usize).clamp(4, 32);
                level.phi_points = 2 * level.theta_points + 2;
            }
            let start = Instant::now();
            let candidate = build_mlfmm_system_stabilized_checked(
                &elements, &nodes, study_tree, &physics, 1., beta,
            )
            .map_err(|e| e.to_string())?;
            let candidate_setup_ms = elapsed_ms(start);
            let mut rows = Vec::new();
            for (name, x) in phase_probes(&elements) {
                let exact = direct_action(&matrix, &x);
                let old = system.matvec_checked(&x).map_err(|e| e.to_string())?;
                let new = candidate.matvec_checked(&x).map_err(|e| e.to_string())?;
                rows.push(json!({"probe":name,"baseline_error":relative(&exact,&old),"candidate_error":relative(&exact,&new)}));
            }
            json!({"separation":separation,"order_factor":order_factor,"angular_factor":angular_factor,"baseline_coverage":coverage(&system),"candidate_coverage":coverage(&candidate),"errors":rows,"candidate_setup_ms":candidate_setup_ms,
                "candidate_near_entries":candidate.near_matrix.iter().map(|b|b.coefficients.nrows()*b.coefficients.ncols()).sum::<usize>(),"candidate_far_by_level":candidate.d_matrices.iter().map(Vec::len).collect::<Vec<_>>(),
                "candidate_orders":candidate.cluster_levels().iter().map(|l|l.expansion_terms).collect::<Vec<_>>(),"candidate_angular_points":candidate.sphere_points_per_level,
                "decision":"bounded exact-pair-partition study; no numerical guards relaxed; no automatic promotion"})
        }
        "directional" => {
            use sonium_bem::core::assembly::mlfmm::{
                DirectionalMlfmmConfig, build_directional_mlfmm_system_stabilized_with_config,
            };
            let directional = build_directional_mlfmm_system_stabilized_with_config(
                &elements,
                &nodes,
                tree,
                &physics,
                1.,
                beta,
                DirectionalMlfmmConfig::default(),
            );
            let mut rows = Vec::new();
            for (name, x) in phase_probes(&elements) {
                let exact = direct_action(&matrix, &x);
                let full = system.matvec_checked(&x).map_err(|e| e.to_string())?;
                let pruned = directional.matvec_checked(&x).map_err(|e| e.to_string())?;
                rows.push(json!({"probe":name,"standard_error":relative(&exact,&full),"directional_error":relative(&exact,&pruned),"pruning_change":relative(&full,&pruned)}));
            }
            let stats = directional.translation_stats();
            json!({"rotation":parameter,"errors":rows,"translation_stats":{"entries":stats.entries,"directional_entries":stats.directional_entries,"full_points":stats.full_points,"active_points":stats.active_points,"active_fraction":stats.active_fraction(),"cone_count":stats.cone_count,"cone_workspace_points":stats.cone_workspace_points},"physical_accuracy_certified":false,"physical_reason":"fixed-N highfrequency operator audit only"})
        }
        _ => {
            return Err(
                "mode must be probe, cuda, block, lowfreq, algorithm or directional".into(),
            );
        }
    };
    let process_peak_host_rss_bytes =
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                status.lines().find_map(|line| {
                    line.strip_prefix("VmHWM:")
                        .and_then(|s| s.split_whitespace().next())
                        .and_then(|s| s.parse::<usize>().ok())
                        .and_then(|n| n.checked_mul(1024))
                })
            });
    let mut hasher = Sha256::new();
    for p in &nodes {
        for x in p {
            hasher.update(x.to_le_bytes());
        }
    }
    for element in &elements {
        for &index in &element.connectivity {
            hasher.update((index as u64).to_le_bytes());
        }
        for value in element
            .normal
            .into_iter()
            .chain(element.center)
            .chain(std::iter::once(element.area))
        {
            hasher.update(value.to_le_bytes());
        }
        for &dof in &element.dof_addresses {
            hasher.update((dof as u64).to_le_bytes());
        }
    }
    let parameters=serde_json::to_vec(&json!({"cli_args":args,"kD":kd,"leaf":leaf,"mode":mode,"parameter":parameter,"subdivision":subdivision,"beta":beta,"sound_speed":343.,"density":1.21})).map_err(|e|e.to_string())?;
    let parameter_hash = format!("{:x}", Sha256::digest(&parameters));
    let lowkr_near_entries = system.cluster_levels().last().map_or(0, |level| {
        system
            .near_matrix
            .iter()
            .filter_map(|block| {
                let a = &level.clusters[block.source_cluster];
                let b = &level.clusters[block.field_cluster];
                let distance = a
                    .center
                    .iter()
                    .zip(b.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                (distance > 3. * (a.radius + b.radius) && physics.wave_number * distance <= 2.)
                    .then_some(block.coefficients.nrows() * block.coefficients.ncols())
            })
            .sum::<usize>()
    });
    Ok(
        json!({"schema":"sonium.cuda2-bem.b3/v1","N":n,"geometry":geometry,"geometry_hash":format!("{:x}",hasher.finalize()),"parameter_hash":parameter_hash,"kD":kd,"diameter":diameter,
        "basis":"constant discontinuous","geometry_order":1,"formulation":"production Burton-Miller velocity","beta_scale":beta,
        "kh_max":elements.iter().map(|e|physics.wave_number*e.area.sqrt()).fold(0.,f64::max),"leaf":leaf,"setup_ms":setup_ms,
        "near_entries":near_entries,"near_fraction":near_entries as f64/(n*n)as f64,"lowkr_geometrically_far_near_entries":lowkr_near_entries,"far_translations_by_level":far,"result":result,
        "cluster_count_by_level":system.cluster_levels().iter().map(|l|l.clusters.len()).collect::<Vec<_>>(),"expansion_terms_by_level":system.cluster_levels().iter().map(|l|l.expansion_terms).collect::<Vec<_>>(),"sphere_points_by_level":system.sphere_points_per_level,
        "peak_host_rss_bytes":process_peak_host_rss_bytes,"peak_host_scope":"Linux process VmHWM before final JSON serialization; includes CPU preparation/references/comparators, excludes GPU bytes",
        "operator_error_budget":1e-3,"candidate_parity_budget":1e-10,"baseline_id":if mode=="block"{"independent scalar batched stages on same corrected tree"}else{"checked legacy scalar hierarchy on same corrected tree"},"mode":mode}),
    )
}
fn main() {
    match run() {
        Ok(row) => println!("{}", serde_json::to_string_pretty(&row).unwrap()),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
