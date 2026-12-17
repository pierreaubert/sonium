//! Adversarial and fuzz-regression tests for `sonium-roomeq`.

// Rust guideline compliant 2026-10-09

use sonium_roomeq::cea2034::{
    ContiguousCea2034InputRef, ProvenancedScoreMetrics, nbd, sm, try_cea2034,
    try_directivity_index, try_lfx, try_octave, try_score,
};
use sonium_roomeq::roomeq::RoomConfig;

#[test]
fn non_finite_and_malformed_cea2034_inputs_return_err_never_panic() {
    let freq = vec![20.0, 100.0, 1000.0, 10_000.0];
    let idx: Vec<Vec<usize>> = (0..8).map(|_| vec![0]).collect();
    let weights = vec![1.0];

    // Non-finite SPL rejected.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let spl = vec![vec![80.0, bad, 80.0, 80.0]];
        assert!(try_cea2034(&spl, &idx, &weights).is_err());
        assert!(try_directivity_index(&[80.0, bad], &[80.0, 80.0]).is_err());
        assert!(try_lfx(&freq, &[80.0, bad, 80.0, 80.0], &[80.0; 4]).is_err());
        assert!(try_score(&freq, &[(0, 4)], &[80.0; 4], &[80.0; 4], &[bad; 4], &[80.0; 4]).is_err());
        assert!(ContiguousCea2034InputRef::new(&[80.0, bad], 1, 2).is_err());
    }

    // Overflowing contiguous dimensions rejected.
    assert!(ContiguousCea2034InputRef::new(&[], 0, 0).is_err());
    assert!(ContiguousCea2034InputRef::new(&[1.0], usize::MAX, 2).is_err());

    // Out-of-bounds intervals in `nbd` and mismatched slices in `sm` must not panic.
    assert!(nbd(&[(0, 999), (5, 2)], &[80.0, 81.0]).is_nan());
    assert!(sm(&freq, &[80.0, 81.0]).is_nan());
    assert!(sm(&[], &[]).is_nan());

    // Extreme/degenerate octave counts return None instead of overflowing.
    for bad_count in [0, 1, 100_000, usize::MAX] {
        assert!(try_octave(bad_count).is_none());
    }
}

#[test]
fn malformed_roomeq_json_and_provenance_never_panic() {
    let adversarial = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        "{\"version\": \"99.0.0\", \"speakers\": {}}",
        "{\"version\": 123}",
        "{\"speakers\": {}}",
        "{\"metrics\": {\"nbd_on\": 0, \"nbd_pir\": 0, \"lfx\": 1.5, \"sm_pir\": 0.9, \"pref_score\": 5.0}, \"frequency_provenance\": [\"synthetic\"], \"contains_synthetic\": false, \"contains_non_authoritative\": false}",
        "\0\x01\x02",
    ];
    for input in adversarial {
        let _ = RoomConfig::from_json_migrated(input);
        assert!(serde_json::from_str::<ProvenancedScoreMetrics>(input).is_err());
    }
}
