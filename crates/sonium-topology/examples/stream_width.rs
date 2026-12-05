//! Measures cold and cached streaming-width selection in one process.

// Rust guideline compliant 2026-10-09

use std::time::Instant;

use sonium_topology::{affinity, bandwidth};

fn main() {
    let start = Instant::now();
    let width = bandwidth::stream_width();
    let cold = start.elapsed();
    let start = Instant::now();
    let cached = bandwidth::stream_width();
    let warm = start.elapsed();
    println!(
        "selected={width},cached={cached},cold_ms={:.3},warm_ns={},mask={:?},spread={:?}",
        cold.as_secs_f64() * 1e3,
        warm.as_nanos(),
        affinity::current_mask(),
        affinity::spread_cpus()
    );
}
