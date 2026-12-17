//! Metamorphic property tests for `sonium-solvers-sys`.
//!
//! Worker-placement decision oracle: for any requested worker count, the
//! placement plan must be deterministic, honor the requested count exactly,
//! assign contiguous ranks, and stay within the cpus and NUMA node ids the
//! detected topology reports. Mirrors tests/worker_placement.rs without the
//! live affinity/pinning checks (those stay host-gated there).

// Rust guideline compliant 2026-12-15

use proptest::prelude::*;
use sonium_solvers_sys::topology::MachineTopology;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Placement decisions are deterministic and within reported bounds:
    /// exact worker count, contiguous ranks, and every placement confined
    /// to the topology's reported nodes and cpus.
    #[test]
    fn placement_plan_is_deterministic_and_within_reported_bounds(
        worker_count in 0..=32usize,
    ) {
        let topology = MachineTopology::detect();
        // Reported bounds. placement_plan synthesizes one node over all
        // logical cpus when detection finds no NUMA nodes.
        let allowed_nodes: Vec<usize> = if topology.numa_nodes.is_empty() {
            vec![0]
        } else {
            topology.numa_nodes.iter().map(|node| node.id).collect()
        };
        let allowed_cpus: Vec<usize> = if topology.numa_nodes.is_empty() {
            (0..topology.total_logical_cpus.max(1)).collect()
        } else {
            topology
                .numa_nodes
                .iter()
                .flat_map(|node| node.logical_cpus.iter().copied())
                .collect()
        };

        let plan = topology.placement_plan(worker_count);
        prop_assert_eq!(
            &plan,
            &topology.placement_plan(worker_count),
            "placement must be deterministic"
        );
        prop_assert_eq!(
            plan.workers.len(),
            worker_count,
            "requested worker count must be honored"
        );
        for (position, worker) in plan.workers.iter().enumerate() {
            prop_assert_eq!(
                worker.worker_index,
                position,
                "ranks must be contiguous"
            );
            prop_assert!(
                allowed_nodes.contains(&worker.numa_node_id),
                "node {} outside reported topology",
                worker.numa_node_id
            );
            prop_assert!(
                !worker.logical_cpus.is_empty(),
                "worker {} must be assigned at least one logical cpu",
                worker.worker_index
            );
            prop_assert!(
                worker
                    .logical_cpus
                    .iter()
                    .all(|cpu| allowed_cpus.contains(cpu)),
                "worker {} placed outside reported cpus",
                worker.worker_index
            );
        }
    }
}
