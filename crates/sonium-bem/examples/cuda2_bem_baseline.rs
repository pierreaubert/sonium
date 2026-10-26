//! Reproducible production BEM operator baseline with explicit approximation diagnostics.
//!
//! Usage: `cuda2_bem_baseline subdivision kD geometry leaf [cuda] [compressed]`.
//! Geometry is sphere, ellipsoid, separated, gap, graded, or interior.
//! The direct reference uses the existing production quadrature; its error is
//! separate from compression and must be assessed with the B1 refinement study.

// The evidence row contains many explicit metrics and null reasons.
#![recursion_limit = "256"]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::hmatrix::build_hmatrix_stabilized;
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

fn quantiles(mut values: Vec<f64>) -> Value {
    values.sort_by(f64::total_cmp);
    json!({"min":values[0],"p50":values[values.len()/2],"max":values[values.len()-1]})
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

fn timings(mut apply: impl FnMut() -> Result<(), String>) -> Result<Vec<Vec<f64>>, String> {
    for _ in 0..3 {
        apply()?;
    }
    let mut rounds = Vec::new();
    for _ in 0..3 {
        let mut samples = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            apply()?;
            samples.push(elapsed_ms(t));
        }
        rounds.push(samples);
    }
    Ok(rounds)
}

#[cfg(feature = "cuda")]
fn cuda_actions<O: sonium_compute::DeviceOperator<sonium_compute::CudaBackend, Complex64>>(
    pool: &sonium_compute::MemoryPool<sonium_compute::CudaBackend>,
    op: &O,
    probes: &[(String, Vec<Complex64>)],
    references: &[Vec<Complex64>],
) -> Result<Value, String> {
    use sonium_compute::Backend;
    let backend = pool.backend();
    let n = op.n();
    let mut x = pool.try_alloc::<Complex64>(n).map_err(|e| e.to_string())?;
    let mut y = pool.try_alloc::<Complex64>(n).map_err(|e| e.to_string())?;
    let mut out = vec![Complex64::default(); n];
    let mut errors = Vec::new();
    for ((name, probe), reference) in probes.iter().zip(references) {
        backend
            .try_copy_h2d(probe, x.raw_mut())
            .map_err(|e| e.to_string())?;
        op.try_apply(backend, x.raw(), y.raw_mut())
            .map_err(|e| e.to_string())?;
        backend
            .try_copy_d2h(y.raw(), &mut out)
            .map_err(|e| e.to_string())?;
        errors.push(json!({"probe":name,"relative_error":relative(reference,&out)}));
    }
    let before = backend.begin_runtime_stats();
    let samples = timings(|| {
        op.try_apply(backend, x.raw(), y.raw_mut())
            .map_err(|e| e.to_string())?;
        backend.try_synchronize().map_err(|e| e.to_string())
    })?;
    let stats = backend.runtime_stats_since(before);
    Ok(
        json!({"errors":errors,"apply_ms_rounds":samples,"runtime_stats_debug":format!("{stats:?}"),"scope":"resident checked native action plus explicit completion; no vector transfer in timed scope"}),
    )
}

fn run() -> Result<Value, String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let subdivision = args
        .first()
        .map_or(Ok(1), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    let kd = args
        .get(1)
        .map_or(Ok(1.0), |s| s.parse::<f64>())
        .map_err(|e| e.to_string())?;
    let geometry = args.get(2).map_or("sphere", String::as_str);
    let leaf = args
        .get(3)
        .map_or(Ok(16), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    if !kd.is_finite() || kd <= 0.0 || leaf == 0 || subdivision > 5 {
        return Err("invalid fixture parameters".into());
    }
    let gpu = args.iter().any(|s| s == "cuda");
    let compressed = args.iter().any(|s| s == "compressed");
    #[cfg(not(feature = "cuda"))]
    if gpu {
        return Err("CUDA requested without cuda feature".into());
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
        .fold(0.0, f64::max);
    let k = kd / diameter;
    let frequency = k * 343.0 / (2.0 * std::f64::consts::PI);
    let physics = PhysicsParams::new(frequency, 343.0, 1.21, geometry == "interior");
    let sign = PhysicsParams::optimal_formulation_sign(k);
    let serialized=serde_json::to_vec(&json!({"nodes":nodes,"connectivity":elements.iter().map(|e|&e.connectivity).collect::<Vec<_>>(),"normals":elements.iter().map(|e|e.normal).collect::<Vec<_>>()})).map_err(|e|e.to_string())?;
    let hash = format!("{:x}", Sha256::digest(serialized));
    let h = elements.iter().map(|e| e.area.sqrt()).collect::<Vec<_>>();
    let kh = h.iter().map(|h| k * h).collect::<Vec<_>>();
    let max_kh = kh.iter().copied().fold(0.0, f64::max);
    let t = Instant::now();
    let tree = build_cluster_tree(&elements, leaf, &physics);
    let tree_ms = elapsed_ms(t);
    // Match BemSolver::build_hmatrix_clusters exactly (Octree threshold1.2,
    // leaf32). MLFMM leaf lists have different ownership semantics.
    let centers = elements.iter().map(|e| e.center).collect::<Vec<_>>();
    let mut octree = sonium_bem::core::mesh::octree::Octree::build(&centers, 32, 8);
    octree.compute_interaction_lists(1.2);
    let leaves = octree.leaves();
    let mapping = leaves
        .iter()
        .enumerate()
        .map(|(i, &node)| (node, i))
        .collect::<std::collections::HashMap<_, _>>();
    let clusters = leaves
        .iter()
        .map(|&index| {
            let node = &octree.nodes[index];
            let mut c = sonium_bem::core::types::Cluster::new(node.center);
            c.element_indices = node.element_indices.clone();
            c.num_elements = node.element_indices.len();
            c.radius = node.radius();
            c.near_clusters = node
                .near_clusters
                .iter()
                .filter_map(|j| mapping.get(j).copied())
                .collect();
            c.far_clusters = node
                .far_clusters
                .iter()
                .filter_map(|j| mapping.get(j).copied())
                .collect();
            c
        })
        .collect::<Vec<_>>();
    let tree_info=tree.iter().map(|level|json!({"clusters":level.clusters.len(),"theta":level.theta_points,"phi":level.phi_points,"order":level.expansion_terms,"cluster_ka":quantiles(level.clusters.iter().map(|c|k*c.radius).collect())})).collect::<Vec<_>>();
    let probes = probes(n);
    let t = Instant::now();
    let dense = if compressed {
        None
    } else {
        Some(build_tbem_system_stabilized(&elements, &nodes, &physics, sign, 1.0).matrix)
    };
    let dense_ms = elapsed_ms(t);
    let references = dense
        .as_ref()
        .map(|d| probes.iter().map(|(_, p)| d.matvec(p)).collect::<Vec<_>>());
    let dense_timing = if let Some(d) = &dense {
        Some(timings(|| {
            std::hint::black_box(d.matvec(&probes[0].1));
            Ok(())
        })?)
    } else {
        None
    };
    let t = Instant::now();
    let hm = build_hmatrix_stabilized(&elements, &nodes, &clusters, &physics, 1e-5, 64, sign, 1.0);
    let hm_ms = elapsed_ms(t);
    let ranks = hm.rank_stats();
    let hm_errors = references.as_ref().map(|r| {
        probes
            .iter()
            .zip(r)
            .map(|((name, p), r)| json!({"probe":name,"relative_error":relative(r,&hm.matvec(p))}))
            .collect::<Vec<_>>()
    });
    let hm_timings = timings(|| {
        std::hint::black_box(hm.matvec(&probes[0].1));
        Ok(())
    })?;
    let t = Instant::now();
    let mf = build_mlfmm_system_stabilized_checked(&elements, &nodes, tree, &physics, sign, 1.0)
        .map_err(|e| e.to_string())?;
    let mf_ms = elapsed_ms(t);
    let mf_errors = references.as_ref().map(|r| {
        probes
            .iter()
            .zip(r)
            .map(|((name, p), r)| json!({"probe":name,"relative_error":relative(r,&mf.matvec(p))}))
            .collect::<Vec<_>>()
    });
    let mf_timings = timings(|| {
        std::hint::black_box(mf.matvec(&probes[0].1));
        Ok(())
    })?;
    let translations = mf.translation_stats();
    let far_share = probes
        .iter()
        .map(|(name, p)| {
            let a = mf.matvec(p);
            let b = mf.near_field_matvec(p);
            json!({"probe":name,"far_share":relative(&a,&b)})
        })
        .collect::<Vec<_>>();
    let near_entries = mf
        .near_matrix
        .iter()
        .map(|b| b.coefficients.as_slice().len())
        .sum::<usize>();
    let mut cuda = Value::Null;
    #[cfg(feature = "cuda")]
    if gpu {
        use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
        let t = Instant::now();
        let pool = MemoryPool::new(
            CudaBackend::new_default().map_err(|e| e.to_string())?,
            MemoryPoolConfig::default(),
        )
        .map_err(|e| e.to_string())?;
        let context_ms = elapsed_ms(t);
        let t = Instant::now();
        let ch = hm.try_to_cuda(pool.clone()).map_err(|e| e.to_string())?;
        let h_upload = elapsed_ms(t);
        let hr = probes.iter().map(|(_, p)| hm.matvec(p)).collect::<Vec<_>>();
        let h_results = cuda_actions(&pool, &ch, &probes, &hr)?;
        drop(ch);
        let t = Instant::now();
        let cm = mf.try_to_cuda(pool.clone()).map_err(|e| e.to_string())?;
        let m_upload = elapsed_ms(t);
        let mr = probes.iter().map(|(_, p)| mf.matvec(p)).collect::<Vec<_>>();
        let m_results = cuda_actions(&pool, &cm, &probes, &mr)?;
        cuda = json!({"context_ms":context_ms,"hmatrix":{"upload_ms":h_upload,"result":h_results},"mlfmm":{"upload_ms":m_upload,"result":m_results},"error_reference":"matching represented CPU operator; direct compression error reported separately"});
    }
    Ok(
        json!({"schema":"sonium.cuda2-bem.baseline/v1","geometry":geometry,"geometry_hash":hash,"subdivision":subdivision,"N":n,"kD":kd,"diameter":diameter,"k":k,"frequency_hz":frequency,"sound_speed":343.0,"density":1.21,"basis":"constant discontinuous","geometry_order":1,"formulation":"Burton-Miller velocity boundary","stabilization_sign":sign,"beta_scale":1.0,"h_summary":quantiles(h),"kh_summary":quantiles(kh),"physical_mesh_admitted":max_kh<=std::f64::consts::PI/3.0,"physical_mesh_admission_reason":"panel sqrt(area) <= wavelength/6; necessary heuristic, not physical-error certificate","operator_error_target":1e-3,"quadrature_reference":"current production TBEM; not high-accuracy independent quadrature","field_error":null,"field_error_reason":"operator-only baseline; physical solve/field validation in B4/B6/B7","leaf_target":leaf,"tree_ms":tree_ms,"tree":tree_info,"dense":{"setup_ms":if compressed{None}else{Some(dense_ms)},"apply_ms_rounds":dense_timing,"bytes":if compressed{None}else{Some(n*n*16)}},"hmatrix":{"setup_ms":hm_ms,"apply_ms_rounds":hm_timings,"errors":hm_errors,"bytes":hm.memory_bytes,"compression_ratio":hm.compression_ratio,"dense_blocks":hm.dense_blocks.len(),"dense_entries":hm.dense_blocks.iter().map(|b|b.matrix.as_slice().len()).sum::<usize>(),"low_rank_blocks":hm.low_rank_blocks.len(),"rank_summary":{"min":ranks.min_rank,"max":ranks.max_rank,"mean":ranks.mean_rank,"p50":ranks.p50_rank,"p90":ranks.p90_rank,"saturated":ranks.saturated_count},"dense_fallback_count":null,"dense_fallback_reason":"baseline API merges geometric near and rank-cap fallback dense blocks; B2 diagnostics will separate"},"mlfmm":{"setup_ms":mf_ms,"apply_ms_rounds":mf_timings,"errors":mf_errors,"levels":mf.num_levels,"near_entries":near_entries,"near_fraction":near_entries as f64/(n*n) as f64,"far_translations":translations.entries,"translation_full_points":translations.full_points,"translation_active_points":translations.active_points,"sphere_points_per_level":mf.sphere_points_per_level,"far_share":far_share},"cuda":cuda,"sample_design":"3 warmup then three rounds x10 samples; baseline characterization, not promotion comparison","missing_metrics":{"peak_host_bytes":"external process RSS only; not exact allocation peak","HBM_traffic":"hardware counters unavailable unless profiler permissions permit","occupancy_spills":"not inferred from launch counts"}}),
    )
}

fn main() {
    match run() {
        Ok(value) => println!("{value}"),
        Err(e) => {
            eprintln!("baseline failed: {e}");
            std::process::exit(1)
        }
    }
}
