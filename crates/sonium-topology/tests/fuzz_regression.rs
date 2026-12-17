//! Adversarial and fuzz-regression tests for `sonium-topology`.

// Rust guideline compliant 2026-10-09

use sonium_topology::{affinity, bandwidth};

#[test]
fn extreme_worker_indices_never_panic() {
    for idx in [0, 1, 7, 63, 1024, 1_000_000, usize::MAX - 1, usize::MAX] {
        let _ = affinity::pinned_cpu(idx);
    }

    // Exercise pinning on a dedicated worker thread so we never perturb the
    // test runner thread's affinity mask.
    std::thread::spawn(|| {
        for idx in [0, 1, usize::MAX] {
            affinity::pin_worker(idx);
            affinity::pin_compact_worker(idx);
            affinity::pin_compact_wide_worker(idx);
            affinity::pin_spread_worker(idx);
            affinity::pin_physical_worker(idx);
        }
    })
    .join()
    .expect("pinning thread must not panic");
}

#[test]
fn adversarial_stream_width_env_overrides_never_panic() {
    let _guard = sonium_topology::env_test_lock();
    let spread = affinity::spread_cpus()
        .map(|cpus| cpus.len())
        .unwrap_or(1)
        .max(1);

    // SAFETY: holding the crate-wide `env_test_lock` across set/call/restore.
    unsafe {
        let prev = std::env::var_os("SONIUM_STREAM_WIDTH");
        for raw in [
            "",
            "0",
            "-1",
            "not_a_number",
            "999999999999999999999999999999",
            "18446744073709551615",
            "   42  ",
        ] {
            std::env::set_var("SONIUM_STREAM_WIDTH", raw);
            let w = bandwidth::stream_width();
            assert!((1..=spread).contains(&w), "raw={raw:?} yielded w={w}");
        }
        match prev {
            Some(v) => std::env::set_var("SONIUM_STREAM_WIDTH", v),
            None => std::env::remove_var("SONIUM_STREAM_WIDTH"),
        }
    }
}
