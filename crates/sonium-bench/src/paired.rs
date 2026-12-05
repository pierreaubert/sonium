//! Repeated, interleaved measurements on one host.

// Rust guideline compliant 2026-10-09

use crate::compute_regression::{HardwareFingerprint, RowKey};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// One synchronized timing and its independent correctness result.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimedRun {
    pub wall_ns: f64,
    pub correctness_passed: bool,
}

impl TimedRun {
    /// Measure execution through completion, then evaluate result correctness.
    pub fn measure<T>(
        run: impl FnOnce() -> T,
        synchronize: impl FnOnce(),
        check: impl FnOnce(T) -> bool,
    ) -> Self {
        let start = Instant::now();
        let result = run();
        synchronize();
        let wall_ns = start.elapsed().as_secs_f64() * 1.0e9;
        Self {
            wall_ns,
            correctness_passed: check(result),
        }
    }
}

/// Both observations of one adjacent baseline/candidate pair.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimingPair {
    pub baseline_first: bool,
    pub baseline: TimedRun,
    pub candidate: TimedRun,
}

/// Raw timing pairs and the one host/cell on which they were captured.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedEvidence {
    pub hardware: HardwareFingerprint,
    pub cell: RowKey,
    /// Build, workload, affinity and power/thermal settings for the two arms.
    pub protocol: serde_json::Value,
    pub samples: Vec<TimingPair>,
}

/// Summary of verified wall times from a paired measurement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PairedSummary {
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub baseline_p95_ns: f64,
    pub candidate_p95_ns: f64,
    /// Median of candidate/baseline ratios, calculated within each pair.
    pub median_ratio: f64,
    /// Distribution-free 95% confidence interval on the median pair ratio.
    pub ratio_ci95: [f64; 2],
}

/// Measure alternating baseline-first and candidate-first pairs.
pub fn measure_pairs(
    repeats: usize,
    mut baseline: impl FnMut() -> TimedRun,
    mut candidate: impl FnMut() -> TimedRun,
) -> Vec<TimingPair> {
    (0..repeats)
        .map(|index| {
            let baseline_first = index % 2 == 0;
            let (baseline, candidate) = if baseline_first {
                let baseline = baseline();
                (baseline, candidate())
            } else {
                let candidate = candidate();
                (baseline(), candidate)
            };
            TimingPair {
                baseline_first,
                baseline,
                candidate,
            }
        })
        .collect()
}

impl PairedEvidence {
    /// Summarize a same-host measurement without discarding raw runs.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for an incomplete protocol, fewer than six pairs,
    /// non-alternating order, non-finite or nonpositive times, or any failed
    /// correctness check. On failure all raw runs remain in this evidence.
    pub fn summarize(&self) -> Result<PairedSummary, String> {
        if self.hardware.arch.is_empty()
            || self.hardware.model.is_empty()
            || self.hardware.rayon_threads.is_empty()
            || !self
                .protocol
                .as_object()
                .is_some_and(|record| !record.is_empty())
            || self.samples.len() < 6
        {
            return Err(
                "paired evidence requires host identity, a protocol and at least six pairs".into(),
            );
        }
        let mut baseline = Vec::with_capacity(self.samples.len());
        let mut candidate = Vec::with_capacity(self.samples.len());
        let mut ratios = Vec::with_capacity(self.samples.len());
        let mut failures = Vec::new();
        for (index, pair) in self.samples.iter().enumerate() {
            if pair.baseline_first != (index % 2 == 0) {
                failures.push(format!("pair {index} violates the alternating order"));
            }
            for (name, run) in [("baseline", pair.baseline), ("candidate", pair.candidate)] {
                if !run.wall_ns.is_finite() || run.wall_ns <= 0.0 {
                    failures.push(format!(
                        "pair {index} {name} timing is not finite and positive"
                    ));
                }
                if !run.correctness_passed {
                    failures.push(format!("pair {index} {name} failed its correctness check"));
                }
            }
            let ratio = pair.candidate.wall_ns / pair.baseline.wall_ns;
            if !ratio.is_finite() || ratio <= 0.0 {
                failures.push(format!(
                    "pair {index} timing ratio is not finite and positive"
                ));
            }
            baseline.push(pair.baseline.wall_ns);
            candidate.push(pair.candidate.wall_ns);
            ratios.push(ratio);
        }
        if !failures.is_empty() {
            return Err(failures.join("\n"));
        }
        for values in [&mut baseline, &mut candidate, &mut ratios] {
            values.sort_unstable_by(f64::total_cmp);
        }
        let n = ratios.len();
        let lo = median_ci95_lower_rank(n);
        let p95 = (n * 95).div_ceil(100) - 1;
        Ok(PairedSummary {
            baseline_median_ns: median(&baseline),
            candidate_median_ns: median(&candidate),
            baseline_p95_ns: baseline[p95],
            candidate_p95_ns: candidate[p95],
            median_ratio: median(&ratios),
            ratio_ci95: [ratios[lo], ratios[n - 1 - lo]],
        })
    }
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    sorted[(n - 1) / 2].midpoint(sorted[n / 2])
}

/// Lower rank of the distribution-free two-sided median interval.
#[doc(hidden)]
pub fn median_ci95_lower_rank(n: usize) -> usize {
    assert!(n > 0, "median CI requires at least one timing sample");
    // Find the largest k with P(X <= k) <= 0.025 for X ~ Bin(n, 1/2).
    let mut cumulative = 0.0;
    let mut lower = 0;
    let mut log_prob = -(n as f64) * std::f64::consts::LN_2;
    for k in 0..n {
        cumulative += log_prob.exp();
        if cumulative > 0.025 {
            break;
        }
        lower = k;
        log_prob += ((n - k) as f64).ln() - ((k + 1) as f64).ln();
    }
    lower.min(n / 2)
}
