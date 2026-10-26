//! Test-only matrix-entry and HCA phase diagnostics, absent from production builds.

// Rust guideline compliant 2026-02-21

use super::*;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;
#[derive(Default)]
struct Probe {
    active: bool,
    capacity: usize,
    cache: HashMap<(usize, usize), Complex64>,
    order: VecDeque<(usize, usize)>,
    requests: usize,
    evaluations: usize,
    hits: usize,
    entry_ns: u128,
    seed_ns: u128,
    refine_ns: u128,
    seed_entries: usize,
    refine_entries: usize,
    phase: u8,
    clock: Option<Instant>,
}
thread_local! { static PROBE:RefCell<Probe>=RefCell::new(Probe::default()); }
pub(super) fn lookup(i: usize, j: usize) -> Option<Complex64> {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if !p.active {
            return None;
        }
        p.requests += 1;
        let v = p.cache.get(&(i, j)).copied();
        if v.is_some() {
            p.hits += 1;
        }
        v
    })
}
pub(super) fn record(i: usize, j: usize, value: Complex64, elapsed: u128) {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if !p.active {
            return;
        }
        p.evaluations += 1;
        p.entry_ns += elapsed;
        if p.phase == 1 {
            p.seed_entries += 1;
        } else if p.phase == 2 {
            p.refine_entries += 1;
        }
        if p.capacity > 0 {
            let key = (i, j);
            if !p.cache.contains_key(&key) {
                if p.cache.len() == p.capacity {
                    if let Some(old) = p.order.pop_front() {
                        p.cache.remove(&old);
                    }
                }
                p.cache.insert(key, value);
                p.order.push_back(key);
            }
        }
    })
}
pub(super) fn seed_start() {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if p.active {
            p.phase = 1;
            p.clock = Some(Instant::now());
        }
    })
}
pub(super) fn seed_end() {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if p.active {
            p.seed_ns += p.clock.take().map_or(0, |t| t.elapsed().as_nanos());
            p.phase = 2;
            p.clock = Some(Instant::now());
        }
    })
}
pub(super) fn refine_end() {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if p.active {
            p.refine_ns += p.clock.take().map_or(0, |t| t.elapsed().as_nanos());
            p.phase = 0;
        }
    })
}

#[test]
#[ignore = "manual B2 construction cost/count/cache experiment"]
fn b2_compression_probe() {
    let subdivision = std::env::var("SONIUM_B2_SUBDIV")
        .unwrap_or_else(|_| "3".into())
        .parse()
        .unwrap();
    let kd: f64 = std::env::var("SONIUM_B2_KD")
        .unwrap_or_else(|_| "10".into())
        .parse()
        .unwrap();
    assert!(
        subdivision <= 3 && kd.is_finite() && kd > 0.,
        "bounded study controls"
    );
    let mut mesh = crate::core::mesh::generators::generate_icosphere_mesh(1., subdivision);
    for (i, e) in mesh.elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
    }
    let points = mesh.elements.iter().map(|e| e.center).collect::<Vec<_>>();
    let mut tree = crate::core::mesh::octree::Octree::build(&points, 32, 8);
    tree.compute_interaction_lists(1.2);
    let leaves = tree.leaves();
    let map = leaves
        .iter()
        .enumerate()
        .map(|(i, &node)| (node, i))
        .collect::<HashMap<_, _>>();
    let clusters = leaves
        .iter()
        .map(|&i| {
            let n = &tree.nodes[i];
            let mut c = Cluster::new(n.center);
            c.radius = n.radius();
            c.element_indices = n.element_indices.clone();
            c.num_elements = c.element_indices.len();
            c.near_clusters = n
                .near_clusters
                .iter()
                .filter_map(|j| map.get(j).copied())
                .collect();
            c.far_clusters = n
                .far_clusters
                .iter()
                .filter_map(|j| map.get(j).copied())
                .collect();
            c
        })
        .collect::<Vec<_>>();
    let physics = PhysicsParams::new(
        kd / 2. * 343. / (2. * std::f64::consts::PI),
        343.,
        1.21,
        false,
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut rows = Vec::new();
    for variant in [
        AcaVariant::PartialPivot,
        AcaVariant::Plus,
        AcaVariant::Gp,
        AcaVariant::Hca,
    ] {
        let mut prior: Option<Vec<Complex64>> = None;
        for capacity in [0, 256] {
            let (h,elapsed,metrics)=pool.install(||{
                PROBE.with(|p|*p.borrow_mut()=Probe{active:true,capacity,..Default::default()});
                let t=Instant::now();let h=build_hmatrix_with_variant_precision_and_beta(&mesh.elements,&mesh.nodes,&clusters,&physics,1e-5,64,variant,LowRankPrecision::F64,PhysicsParams::optimal_formulation_sign(physics.wave_number),physics.burton_miller_beta_scaled(1.));let elapsed=t.elapsed().as_secs_f64()*1e3;
                let metrics=PROBE.with(|p|{let mut p=p.borrow_mut();p.active=false;serde_json::json!({"entry_requests":p.requests,"actual_entry_evaluations":p.evaluations,"cache_hits":p.hits,"entry_elapsed_ms":p.entry_ns as f64/1e6,"hca_seed_ms":p.seed_ns as f64/1e6,"hca_refinement_ms":p.refine_ns as f64/1e6,"seed_entries":p.seed_entries,"refinement_entries":p.refine_entries,"cache_capacity":capacity})});(h,elapsed,metrics)
            });
            let x = (0..h.num_dofs)
                .map(|i| Complex64::new((i as f64 * 0.31).sin(), (i as f64 * 0.27).cos()))
                .collect::<Vec<_>>();
            let y = h.matvec(&x);
            if let Some(a) = &prior {
                assert!(
                    a.iter().zip(&y).all(|(a, b)| (*a - *b).norm() < 1e-12),
                    "bounded cache must preserve every numerical coefficient"
                );
            } else {
                prior = Some(y);
            }
            rows.push(serde_json::json!({"variant":format!("{variant:?}"),"N":h.num_dofs,"kD":kd,"build_ms":elapsed,"instrumentation":metrics,"low_rank_blocks":h.low_rank_blocks.len(),"dense_blocks":h.dense_blocks.len(),"timing_scope":"test-only counter/cache prototype, not production promotion timing","cache_generation":"fresh per build; no cross-frequency cache reuse"}));
        }
    }
    let output = std::env::var("SONIUM_B2_STUDY_OUTPUT").expect("output path required");
    std::fs::write(output, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
}
