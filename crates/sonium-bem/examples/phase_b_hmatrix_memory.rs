//! Phase B2 H-matrix memory probe: per-phase RSS for cluster build,
//! H-matrix assembly, and repeated matvecs on the rigid-sphere
//! problem from `phase_b_auto_crossover`, to localize the memory
//! blow-up measured there (18 GiB peak at 1,280 DOFs where the
//! dense operator is 26 MB; OOM-killed at 5,120 DOFs).
//!
//! Run optimised:
//! `cargo run --release -p sonium-bem --example phase_b_hmatrix_memory`
//! Size via `HMEM_SUBDIV=3` (icosphere elements = 20*4^subdiv).

// Rust guideline compliant 2026-02-21

use std::collections::HashMap;
use std::time::Instant;

use num_complex::Complex64;
use sonium_bem::core::assembly::hmatrix::build_hmatrix_stabilized;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::mesh::octree::Octree;
use sonium_bem::core::types::{Cluster, PhysicsParams};

fn rss_gib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0);
            return kb / 1_048_576.0;
        }
    }
    0.0
}

fn main() {
    let subdiv: usize = std::env::var("HMEM_SUBDIV")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let kd = 10.0_f64;
    let radius = 0.5;
    let speed_of_sound = 343.0;
    let frequency = kd * speed_of_sound / (2.0 * std::f64::consts::PI);
    let physics = PhysicsParams::new(frequency, speed_of_sound, 1.225, false);

    let mesh = generate_icosphere_mesh(radius, subdiv);
    let elements = mesh.elements.clone();
    println!(
        "subdiv={subdiv} elements={} rss={:.3} GiB",
        elements.len(),
        rss_gib()
    );

    // Cluster construction mirroring BemSolver's Hmatrix branch.
    let t0 = Instant::now();
    let centers: Vec<[f64; 3]> = elements.iter().map(|e| e.center).collect();
    let mut octree = Octree::build(&centers, 32, 8);
    octree.compute_interaction_lists(1.2);
    let leaf_indices = octree.leaves();
    let mut node_to_cluster: HashMap<usize, usize> = HashMap::new();
    for (cluster_idx, &node_idx) in leaf_indices.iter().enumerate() {
        node_to_cluster.insert(node_idx, cluster_idx);
    }
    let mut clusters: Vec<Cluster> = Vec::with_capacity(leaf_indices.len());
    for &node_idx in &leaf_indices {
        let node = &octree.nodes[node_idx];
        let mut cluster = Cluster::new(node.center);
        cluster.element_indices = node.element_indices.clone();
        cluster.num_elements = node.element_indices.len();
        cluster.radius = node.radius();
        cluster.near_clusters = node
            .near_clusters
            .iter()
            .filter_map(|ni| node_to_cluster.get(ni).copied())
            .collect();
        cluster.far_clusters = node
            .far_clusters
            .iter()
            .filter_map(|ni| node_to_cluster.get(ni).copied())
            .collect();
        clusters.push(cluster);
    }
    let near_total: usize = clusters.iter().map(|c| c.near_clusters.len()).sum();
    let far_total: usize = clusters.iter().map(|c| c.far_clusters.len()).sum();
    println!(
        "clusters={} near_pairs={} far_pairs={} octree_nodes={} in {:.2}s rss={:.3} GiB",
        clusters.len(),
        near_total,
        far_total,
        octree.nodes.len(),
        t0.elapsed().as_secs_f64(),
        rss_gib()
    );

    let t0 = Instant::now();
    let sign = PhysicsParams::optimal_formulation_sign(kd / 2.0);
    let beta_scale = PhysicsParams::optimal_beta_scale(kd / 2.0);
    let max_rank = elements.len() / 4 + 1;
    let hmatrix = build_hmatrix_stabilized(
        &elements,
        &mesh.nodes,
        &clusters,
        &physics,
        1e-6,
        max_rank,
        sign,
        beta_scale,
    );
    println!(
        "hmatrix: dofs={} dense_blocks={} low_rank_blocks={} partitions={} memory_bytes={:.1} MiB ratio={:.2} in {:.2}s rss={:.3} GiB",
        hmatrix.num_dofs,
        hmatrix.dense_blocks.len(),
        hmatrix.low_rank_blocks.len(),
        hmatrix.partitions.len(),
        hmatrix.memory_bytes as f64 / 1_048_576.0,
        hmatrix.compression_ratio,
        t0.elapsed().as_secs_f64(),
        rss_gib()
    );

    // TBEM RHS build (runs inside assemble_system_stabilized right
    // after the H-matrix in the solver path).
    let t_tbem = Instant::now();
    let tbem = sonium_bem::core::assembly::tbem::build_tbem_system_stabilized(
        &elements,
        &mesh.nodes,
        &physics,
        sign,
        beta_scale,
    );
    println!(
        "tbem rhs build in {:.2}s rss={:.3} GiB",
        t_tbem.elapsed().as_secs_f64(),
        rss_gib()
    );

    // GMRES exactly as run_gmres configures it (Identity precond).
    let t_gmres = Instant::now();
    let config = sonium_solvers::iterative::GmresConfig::<f64> {
        max_iterations: 500,
        restart: 50,
        tolerance: 1e-6,
        print_interval: 0,
        convergence_check_interval: 1,
        exact_residual_check_interval: 0,
        min_restart: None,
        max_restart: None,
    };
    let sol = sonium_solvers::iterative::gmres(&hmatrix, &tbem.rhs, &config);
    println!(
        "gmres converged={} iters={} residual={:.3e} in {:.2}s rss={:.3} GiB",
        sol.converged,
        sol.iterations,
        sol.residual,
        t_gmres.elapsed().as_secs_f64(),
        rss_gib()
    );
    drop(sol);
    drop(tbem);
    println!("after drops rss={:.3} GiB", rss_gib());

    let x: Vec<Complex64> = (0..hmatrix.num_dofs)
        .map(|i| Complex64::new(1.0, i as f64 * 1e-3))
        .collect();
    let mut y = vec![Complex64::new(0.0, 0.0); hmatrix.num_dofs];
    let t0 = Instant::now();
    for iter in 0..200 {
        hmatrix.matvec_into(&x, &mut y);
        if iter % 20 == 19 {
            println!(
                "matvec {} rss={:.3} GiB elapsed={:.2}s",
                iter + 1,
                rss_gib(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    println!("y[0]={}", y[0]);
}
