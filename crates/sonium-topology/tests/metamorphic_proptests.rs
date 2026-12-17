//! Metamorphic and property-based tests for `sonium-topology`.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_topology::{affinity, bandwidth};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// `pinned_cpu(index)` is deterministic, periodic modulo `packed_cpus().len()`,
    /// and always returns a member of `packed_cpus()`.
    #[test]
    fn pinned_cpu_periodicity_and_membership(
        index in 0_usize..10_000_usize,
        period_mult in 1_usize..16_usize,
    ) {
        match affinity::packed_cpus() {
            Some(list) => {
                prop_assert!(!list.is_empty());
                let cpu = affinity::pinned_cpu(index).expect("pinned_cpu present");
                prop_assert!(list.contains(&cpu));
                let wrapped = affinity::pinned_cpu(index + period_mult * list.len())
                    .expect("wrapped pinned_cpu present");
                prop_assert_eq!(cpu, wrapped);
            }
            None => {
                prop_assert_eq!(affinity::pinned_cpu(index), None);
            }
        }
    }

    /// `stream_width()` always lies within `1..=spread_len` and is deterministic
    /// across repeated calls.
    #[test]
    fn stream_width_bounds_and_determinism(_seed in 0_u32..1000_u32) {
        let spread = affinity::spread_cpus()
            .map(|cpus| cpus.len())
            .unwrap_or(1)
            .max(1);
        let w1 = bandwidth::stream_width();
        let w2 = bandwidth::stream_width();
        prop_assert_eq!(w1, w2);
        prop_assert!((1..=spread).contains(&w1));
    }
}

#[test]
fn affinity_sets_partition_and_subset_invariants() {
    let packed = affinity::packed_cpus();
    let mask_count = affinity::mask_cpu_count();
    assert_eq!(packed.as_ref().map(Vec::len), mask_count);

    if let Some(ref packed) = packed {
        // Every CPU in packed_cpus is unique.
        let mut unique = packed.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), packed.len());

        // Physical CPUs are a unique subset of packed CPUs.
        if let Some(physical) = affinity::physical_cpus() {
            assert_eq!(Some(physical.len()), affinity::physical_cpu_count());
            assert!(physical.len() <= packed.len());
            for cpu in &physical {
                assert!(packed.contains(cpu));
            }
        }

        // Compact, wide compact, and spread sets are all subsets of packed CPUs.
        for subset in [
            affinity::compact_cpus(),
            affinity::compact_cpus_wide(),
            affinity::spread_cpus(),
        ]
        .into_iter()
        .flatten()
        {
            assert!(!subset.is_empty());
            let mut u = subset.clone();
            u.sort_unstable();
            u.dedup();
            assert_eq!(u.len(), subset.len());
            for cpu in &subset {
                assert!(packed.contains(cpu));
            }
        }
    }
}
