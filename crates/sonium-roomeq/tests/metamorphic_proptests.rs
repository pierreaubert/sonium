//! Metamorphic and property-based tests for `sonium-roomeq`.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_roomeq::cea2034::{
    ContiguousCea2034InputRef, nbd, octave_intervals, sm, try_cea2034, try_cea2034_contiguous,
    try_directivity_index, try_lfx, try_octave, try_score,
};

fn log_grid(n: usize) -> Vec<f64> {
    let f_min = 20.0_f64;
    let f_max = 20_000.0_f64;
    let ratio = (f_max / f_min).powf(1.0 / (n - 1) as f64);
    (0..n).map(|i| f_min * ratio.powi(i as i32)).collect()
}

fn minimal_idx() -> Vec<Vec<usize>> {
    vec![
        vec![0],
        vec![0],
        vec![1],
        vec![2],
        vec![3],
        vec![4],
        vec![5],
        vec![0, 1, 2, 3, 4, 5],
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Constant SPL offset invariance: shifting every SPL sample by `delta` dB
    /// shifts every CEA-2034 curve by `delta` dB, leaves Directivity Index,
    /// NBD, LFX, SM, and preference score invariant, and matches contiguous
    /// matrix evaluation.
    #[test]
    fn cea2034_constant_offset_and_contiguous_invariance(
        base_db in 40.0_f64..110.0_f64,
        slope_db_per_dec in -6.0_f64..-0.5_f64,
        delta_db in -30.0_f64..30.0_f64,
    ) {
        let freq = log_grid(64);
        let idx = minimal_idx();
        let weights = vec![1.0; 6];

        let spl: Vec<Vec<f64>> = (0..6)
            .map(|row| {
                let row_off = -(row as f64) * 1.5;
                freq.iter()
                    .map(|&f| {
                        let bass_rolloff = if f < 60.0 { -12.0 * (60.0 / f).log2() } else { 0.0 };
                        base_db + row_off + slope_db_per_dec * (f / 1000.0).log10() + bass_rolloff
                    })
                    .collect()
            })
            .collect();

        let shifted: Vec<Vec<f64>> = spl
            .iter()
            .map(|row| row.iter().map(|&v| v + delta_db).collect())
            .collect();

        let cea1 = try_cea2034(&spl, &idx, &weights).expect("cea1");
        let cea2 = try_cea2034(&shifted, &idx, &weights).expect("cea2");

        // Contiguous storage must match nested Vec storage.
        let flat: Vec<f64> = spl.iter().flatten().copied().collect();
        let contig = ContiguousCea2034InputRef::new(&flat, 6, freq.len()).expect("contig");
        let cea_contig = try_cea2034_contiguous(contig, &idx, &weights).expect("cea_contig");
        for g in 0..9 {
            for k in 0..freq.len() {
                prop_assert!((cea1[g][k] - cea_contig[g][k]).abs() <= 1e-12);
                prop_assert!(((cea2[g][k] - cea1[g][k]) - delta_db).abs() <= 1e-10);
            }
        }

        // Directivity index DI = LW - SP is invariant to uniform SPL shifts.
        let di1 = try_directivity_index(&cea1[0], &cea1[7]).expect("di1");
        let di2 = try_directivity_index(&cea2[0], &cea2[7]).expect("di2");
        for k in 0..freq.len() {
            prop_assert!((di1[k] - di2[k]).abs() <= 1e-10);
        }

        // Preference score & sub-metrics are invariant to uniform SPL shift.
        let intervals = octave_intervals(2, &freq);
        let s1 = try_score(&freq, &intervals, &spl[0], &cea1[0], &cea1[7], &cea1[8]).expect("s1");
        let s2 = try_score(&freq, &intervals, &shifted[0], &cea2[0], &cea2[7], &cea2[8]).expect("s2");
        prop_assert!((s1.nbd_on - s2.nbd_on).abs() <= 1e-10);
        prop_assert!((s1.nbd_pir - s2.nbd_pir).abs() <= 1e-10);
        prop_assert!((s1.lfx - s2.lfx).abs() <= 1e-12);
        prop_assert!((s1.sm_pir - s2.sm_pir).abs() <= 1e-10);
        prop_assert!((s1.pref_score - s2.pref_score).abs() <= 1e-10);
    }

    /// Constant response preserves exact SPL in CEA-2034 (idempotence), yields
    /// zero NBD, and yields zero directivity index.
    #[test]
    fn constant_spl_preserves_level_and_zero_nbd(level in 20.0_f64..120.0_f64) {
        let freq = log_grid(48);
        let idx = minimal_idx();
        let weights = vec![1.0; 6];
        let spl = vec![vec![level; freq.len()]; 6];

        let cea = try_cea2034(&spl, &idx, &weights).expect("cea");
        for row in &cea {
            for &v in row {
                prop_assert!((v - level).abs() <= 1e-10);
            }
        }

        let intervals = octave_intervals(2, &freq);
        prop_assert!((nbd(&intervals, &spl[0])).abs() <= 1e-12);

        let di = try_directivity_index(&cea[0], &cea[7]).expect("di");
        prop_assert!(di.iter().all(|&v| v.abs() <= 1e-10));
    }

    /// Smoothness metric SM on a pure linear-in-log-frequency tilt equals 1.0.
    #[test]
    fn perfect_log_linear_tilt_has_unit_smoothness(
        intercept in 50.0_f64..100.0_f64,
        slope in -10.0_f64..-0.1_f64,
    ) {
        let freq = log_grid(80);
        let curve: Vec<f64> = freq.iter().map(|&f| intercept + slope * f.log10()).collect();
        let r2 = sm(&freq, &curve);
        prop_assert!((r2 - 1.0).abs() <= 1e-12, "expected R^2 = 1, got {r2}");
    }

    /// `try_octave(n)` bands are strictly ordered with `low < center < high`.
    #[test]
    fn octave_bands_strictly_ordered(count in 2_usize..48_usize) {
        let bands = try_octave(count).expect("valid octave count");
        prop_assert!(!bands.is_empty());
        for &(lo, c, hi) in &bands {
            prop_assert!(lo > 0.0 && lo < c && c < hi);
        }
        prop_assert!(bands.windows(2).all(|w| w[1].1 > w[0].1));
    }

    /// Exact octave geometry from the `try_octave` construction: centers are
    /// spaced by p = 2^(1/count) around the 1290 Hz reference, edges are
    /// c·2^(±1/(2·count)). Hence adjacent bands tile exactly (hi_i == lo_{i+1}),
    /// each center is the geometric mean of its edges (c² == lo·hi), and
    /// hi/lo == 2^(1/count) — one count-th octave per band. The ordering-only
    /// test above passes for a generator with wrong ratios; these identities
    /// do not. Tolerances are ~1e-9 relative, far below any real geometry
    /// error and far above the few-ulp float rounding of the powi/powf chain.
    #[test]
    fn octave_bands_tile_with_exact_octave_geometry(count in 2_usize..64_usize) {
        let bands = try_octave(count).expect("valid octave count");
        let p = 2.0_f64.powf(1.0 / count as f64);
        for &(lo, c, hi) in &bands {
            // hi/lo == 2^(1/count): exactly one count-th octave per band.
            prop_assert!(
                (hi / lo - p).abs() <= 1e-12 * p,
                "band width ratio {}/{} != 2^(1/{}) = {}",
                hi,
                lo,
                count,
                p
            );
            // Center is the geometric mean of the edges: c² == lo·hi.
            prop_assert!(
                (c * c - lo * hi).abs() <= 1e-9 * c * c,
                "center {} is not the geometric mean of {} and {}",
                c,
                lo,
                hi
            );
        }
        // Adjacent bands share edges exactly (tiling without gaps/overlaps).
        // NOTE: an explicit message is required here — the message-less
        // prop_assert! stringify!s the condition into a format string, and
        // the closure braces would be reparsed as placeholders.
        prop_assert!(
            bands
                .windows(2)
                .all(|w| (w[0].2 - w[1].0).abs() <= 1e-9 * w[0].2),
            "adjacent octave bands must share edges exactly"
        );
        // The reference band is centered exactly at 1290 Hz.
        prop_assert!(
            bands.iter().any(|&(_, c, _)| (c - 1290.0).abs() <= 1e-9),
            "no band centered at the 1290 Hz reference"
        );
    }

    /// `try_lfx` is invariant to uniform SPL shifts on both LW and SP.
    #[test]
    fn lfx_shift_invariance(
        base in 60.0_f64..100.0_f64,
        shift in -25.0_f64..25.0_f64,
    ) {
        let freq = log_grid(64);
        let lw: Vec<f64> = vec![base; freq.len()];
        let sp: Vec<f64> = freq
            .iter()
            .map(|&f| if f < 80.0 { base - 10.0 } else { base })
            .collect();
        let lw2: Vec<f64> = lw.iter().map(|&v| v + shift).collect();
        let sp2: Vec<f64> = sp.iter().map(|&v| v + shift).collect();

        let e1 = try_lfx(&freq, &lw, &sp).expect("lfx1");
        let e2 = try_lfx(&freq, &lw2, &sp2).expect("lfx2");
        prop_assert_eq!(e1.frequency_hz, e2.frequency_hz);
        prop_assert_eq!(e1.bracket_hz, e2.bracket_hz);
        prop_assert_eq!(e1.fallback, e2.fallback);
    }
}
