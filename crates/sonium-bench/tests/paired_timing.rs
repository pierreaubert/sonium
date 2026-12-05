// Rust guideline compliant 2026-10-09

use serde_json::json;
use sonium_bench::{
    compute_regression::{HardwareFingerprint, RowKey},
    paired::{PairedEvidence, TimedRun, measure_pairs},
};
use std::cell::RefCell;

fn evidence(model: String) -> PairedEvidence {
    PairedEvidence {
        hardware: HardwareFingerprint {
            arch: std::env::consts::ARCH.into(),
            model,
            rayon_threads: "1".into(),
            environment: Default::default(),
        },
        cell: RowKey {
            implementation: "scalar-vs-dispatched".into(),
            blas_level: "1".into(),
            operation: "axpy".into(),
            regime: "hot".into(),
            dtype: "f64".into(),
            shape: "4096".into(),
            threads: "1".into(),
        },
        protocol: json!({"completion": "synchronous", "affinity": "operating system default",
            "power_thermal": "uncontrolled", "iterations_per_run": 64}),
        samples: Vec::new(),
    }
}

#[test]
fn equal_medians_do_not_hide_a_different_timing_tail() {
    let order = RefCell::new(String::new());
    let mut candidate_calls = 0;
    let mut evidence = evidence("fixture".into());
    evidence.samples = measure_pairs(
        30,
        || {
            order.borrow_mut().push('b');
            TimedRun {
                wall_ns: 100.0,
                correctness_passed: true,
            }
        },
        || {
            order.borrow_mut().push('c');
            candidate_calls += 1;
            TimedRun {
                wall_ns: if candidate_calls <= 26 { 100.0 } else { 200.0 },
                correctness_passed: true,
            }
        },
    );
    assert_eq!(*order.borrow(), "bccb".repeat(15));
    let summary = evidence.summarize().expect("verified pairs");
    assert_eq!(summary.median_ratio, 1.0);
    assert_eq!(summary.ratio_ci95, [1.0, 1.0]);
    assert_eq!(summary.baseline_p95_ns, 100.0);
    assert_eq!(summary.candidate_p95_ns, 200.0);
    evidence.samples[2].baseline.correctness_passed = false;
    evidence.samples[12].candidate.correctness_passed = false;
    let failure = evidence.summarize().unwrap_err();
    assert!(failure.contains("pair 2 baseline") && failure.contains("pair 12 candidate"));
    assert_eq!(evidence.samples.len(), 30);
}

#[test]
#[ignore = "opt-in native AXPY timing"]
fn live_interleaved_axpy() {
    use sonium_compute::cpu::blas1::axpy_f64;
    use std::hint::black_box;

    let model = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("model name")
                    .and_then(|rest| rest.split_once(':'))
                    .map(|(_, model)| model.trim().to_owned())
            })
        })
        .or_else(|| std::env::var("SONIUM_BENCH_HOST_MODEL").ok())
        .expect("host model is required");
    let mut evidence = evidence(model);
    let x: Vec<_> = (0..4096).map(|i| (i % 27) as f64 / 16.0).collect();
    let x = &x;
    let run = |dispatched: bool| {
        let mut y = vec![1.0; x.len()];
        TimedRun::measure(
            move || {
                for _ in 0..64 {
                    if dispatched {
                        axpy_f64(0.25, black_box(x), black_box(&mut y));
                    } else {
                        for (&x, y) in black_box(x).iter().zip(black_box(&mut y)) {
                            *y += 0.25 * x;
                        }
                    }
                }
                y
            },
            || {},
            |y| {
                y.iter()
                    .zip(x)
                    .all(|(&actual, &x)| actual == 1.0 + 16.0 * x)
            },
        )
    };
    for dispatch in [false, true, true, false] {
        assert!(run(dispatch).correctness_passed);
    }
    // Keep each timed run's setup and result checks outside its timer.
    let run = RefCell::new(run);
    evidence.samples = measure_pairs(30, || run.borrow_mut()(false), || run.borrow_mut()(true));
    let summary = evidence.summarize().expect("complete evidence");
    println!("{}", serde_json::to_string(&evidence).unwrap());
    println!("{}", serde_json::to_string(&summary).unwrap());
}
