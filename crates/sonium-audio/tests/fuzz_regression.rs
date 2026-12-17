//! Deterministic fuzz-regression tests for `sonium-audio` filter APIs.
//!
//! In-crate replay of the root `audio_filters` libFuzzer target's contract
//! (see `fuzz/fuzz_targets/audio_filters.rs`) plus FIR/Kautz validity-edge
//! sweeps, runnable under plain `cargo test` without cargo-fuzz or nightly.
//! A seeded xorshift PRNG drives adversarial parameters and samples; the
//! oracles are the documented API contracts only:
//!
//! * checked constructors (`Biquad::try_new`, `Fir::try_*`,
//!   `KautzCorrection::new`) reject out-of-domain parameters with a typed
//!   error and never panic;
//! * any filter those constructors accept emits finite samples for bounded
//!   finite input;
//! * degenerate samples (zero, NaN, infinities) fed to a valid filter never
//!   panic (the biquad sample path sanitizes non-finite input to zero).

// Rust guideline compliant 2026-12-17

use sonium_audio::fir::{Fir, FirError, WindowType};
use sonium_audio::iir::{Biquad, BiquadFilterType, IirError, KautzCorrection};

/// Minimal deterministic xorshift64 PRNG for reproducible adversarial sweeps.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64_bits(&mut self) -> f64 {
        f64::from_bits(self.next_u64())
    }

    /// Bounded sample in `[-1, 1)` derived from the next word.
    fn next_bounded(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

const ALL_TYPES: [BiquadFilterType; 12] = [
    BiquadFilterType::Lowpass,
    BiquadFilterType::Highpass,
    BiquadFilterType::HighpassVariableQ,
    BiquadFilterType::Bandpass,
    BiquadFilterType::Peak,
    BiquadFilterType::Notch,
    BiquadFilterType::Lowshelf,
    BiquadFilterType::Highshelf,
    BiquadFilterType::AllPass,
    BiquadFilterType::LowshelfOrf,
    BiquadFilterType::HighshelfOrf,
    BiquadFilterType::PeakMatched,
];

fn bounded_block(rng: &mut XorShift64, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.next_bounded()).collect()
}

fn assert_block_finite(block: &[f64], context: &str) {
    for (i, &y) in block.iter().enumerate() {
        assert!(y.is_finite(), "{context}: sample {i} not finite ({y})");
    }
}

#[test]
fn biquad_try_new_validity_edges_error_cleanly() {
    // Sample-rate edges: zero, negative, NaN and infinities are typed errors.
    for srate in [0.0, -48_000.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let res = Biquad::<f64>::try_new(BiquadFilterType::Lowpass, 1_000.0, srate, 1.0, 0.0);
        assert!(
            matches!(res, Err(IirError::InvalidSampleRate { .. })),
            "srate {srate} must be InvalidSampleRate, got {res:?}"
        );
    }
    // Frequency edges at a 48 kHz rate (Nyquist 24 kHz).
    for freq in [0.0, -1.0, 24_000.0, 24_000.1, 1.0e12, f64::NAN, f64::INFINITY] {
        let res = Biquad::<f64>::try_new(BiquadFilterType::Lowpass, freq, 48_000.0, 1.0, 0.0);
        assert!(
            matches!(res, Err(IirError::InvalidFrequency { .. })),
            "freq {freq} must be InvalidFrequency, got {res:?}"
        );
    }
    // Q edges: negative and non-finite (other than the 0.0 default) error.
    for q in [-1.0, -1.0e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let res = Biquad::<f64>::try_new(BiquadFilterType::Peak, 1_000.0, 48_000.0, q, 0.0);
        assert!(
            matches!(res, Err(IirError::InvalidQ { .. })),
            "q {q} must be InvalidQ, got {res:?}"
        );
    }
    // Gain edges: non-finite gain errors.
    for gain in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let res = Biquad::<f64>::try_new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 1.0, gain);
        assert!(
            matches!(res, Err(IirError::InvalidGain { .. })),
            "gain {gain} must be InvalidGain, got {res:?}"
        );
    }
    // Just-inside-the-domain parameters must construct for every type and
    // emit finite output for bounded input (fuzz-target branch 1 contract).
    for ftype in ALL_TYPES {
        for (freq, q) in [(0.5, 0.0), (23_999.5, 0.0), (1_000.0, 20.0), (100.0, 0.01)] {
            let mut filter = Biquad::<f64>::try_new(ftype, freq, 48_000.0, q, 6.0)
                .unwrap_or_else(|e| panic!("in-domain {ftype:?} f={freq} q={q} rejected: {e}"));
            let mut block = [0.25, -0.5, 0.75, -1.0, 1.0, 0.0];
            filter.process_block(&mut block);
            assert_block_finite(&block, "in-domain biquad");
        }
    }
}

#[test]
fn biquad_wild_bit_patterns_never_panic_and_ok_filters_stay_finite() {
    // Fuzz-target branch 2 replay: arbitrary IEEE-754 bit patterns for every
    // parameter. Typed Err is a valid outcome; an Ok filter must stay finite
    // for bounded input. Reaching the end proves no panic.
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    for i in 0..1024 {
        let ftype = ALL_TYPES[i % ALL_TYPES.len()];
        let freq = rng.next_f64_bits();
        let srate = rng.next_f64_bits();
        let q = rng.next_f64_bits();
        let gain = rng.next_f64_bits();
        if let Ok(mut filter) = Biquad::<f64>::try_new(ftype, freq, srate, q, gain) {
            let mut block = bounded_block(&mut rng, 32);
            filter.process_block(&mut block);
            assert_block_finite(&block, "wild-parameter biquad");
        }
        // The clamping constructor must also never panic on the same input.
        let mut clamped = Biquad::<f64>::new(ftype, freq, srate, q, gain);
        let _ = clamped.process(rng.next_f64_bits());
    }
}

#[test]
fn biquad_degenerate_samples_never_panic_and_do_not_poison_state() {
    let mut filter =
        Biquad::<f64>::try_new(BiquadFilterType::Lowpass, 1_000.0, 48_000.0, 1.0, 0.0)
            .expect("valid biquad");
    // Non-finite and zero samples are sanitized on entry, so every output in
    // this sequence must stay finite.
    for x in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5, -0.5] {
        let y = filter.process(x);
        assert!(y.is_finite(), "degenerate sample {x} produced {y}");
    }
    let mut block = [f64::NAN, f64::INFINITY, 0.25, f64::NEG_INFINITY, -0.25];
    filter.process_block(&mut block);
    assert_block_finite(&block, "degenerate block");
    // Huge finite samples may overflow the output; the contract is no panic.
    let _ = filter.process(f64::MAX);
    let _ = filter.process(f64::MIN_POSITIVE);
    // State is not poisoned: bounded input afterwards is finite again. Reset
    // first so the huge-sample state cannot dominate the check.
    filter.reset();
    let mut block = bounded_block(&mut XorShift64(0x1234_5678_9abc_def0), 64);
    filter.process_block(&mut block);
    assert_block_finite(&block, "post-degenerate bounded block");
    // Empty blocks are a no-op.
    filter.process_block(&mut []);
}

#[test]
fn fir_try_constructors_validity_edges_error_cleanly() {
    assert!(matches!(
        Fir::<f64>::try_new_custom(Vec::new(), 48_000.0),
        Err(FirError::EmptyCoeffs)
    ));
    for srate in [0.0, -48_000.0, f64::NAN] {
        assert!(
            matches!(
                Fir::<f64>::try_new_custom(vec![1.0], srate),
                Err(FirError::InvalidSampleRate { .. })
            ),
            "custom srate {srate} must be InvalidSampleRate"
        );
        assert!(
            matches!(
                Fir::<f64>::try_lowpass(31, 1_000.0, srate, WindowType::Hann, 0.0),
                Err(FirError::InvalidSampleRate { .. })
            ),
            "lowpass srate {srate} must be InvalidSampleRate"
        );
    }
    assert!(matches!(
        Fir::<f64>::try_lowpass(0, 1_000.0, 48_000.0, WindowType::Hann, 0.0),
        Err(FirError::InvalidTaps { n_taps: 0 })
    ));
    for cutoff in [0.0, -100.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        assert!(
            Fir::<f64>::try_lowpass(31, cutoff, 48_000.0, WindowType::Hann, 0.0).is_err(),
            "cutoff {cutoff} must be rejected"
        );
        assert!(
            Fir::<f64>::try_highpass(31, cutoff, 48_000.0, WindowType::Hann, 0.0).is_err(),
            "highpass cutoff {cutoff} must be rejected"
        );
    }
    // Band edges: reversed, touching, and out-of-range bands all error.
    for (lo, hi) in [(2_000.0, 1_000.0), (1_000.0, 1_000.0), (0.0, 1_000.0), (1_000.0, 24_000.0)] {
        assert!(
            matches!(
                Fir::<f64>::try_bandpass(31, lo, hi, 48_000.0, WindowType::Hann, 0.0),
                Err(FirError::InvalidBand { .. })
            ),
            "band ({lo}, {hi}) must be InvalidBand"
        );
        assert!(
            Fir::<f64>::try_bandstop(31, lo, hi, 48_000.0, WindowType::Hann, 0.0).is_err(),
            "bandstop ({lo}, {hi}) must be rejected"
        );
    }
    // Kaiser beta edges: non-finite, negative, and huge beta are typed
    // errors (regression: they previously hung the Bessel series).
    for beta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 51.0, 1.0e300] {
        assert!(
            matches!(
                Fir::<f64>::try_lowpass(31, 1_000.0, 48_000.0, WindowType::Kaiser, beta),
                Err(FirError::InvalidKaiserBeta { .. })
            ),
            "Kaiser beta {beta} must be InvalidKaiserBeta"
        );
    }
    // Wild cutoffs/sample rates from raw bits: Err or Ok, never a panic
    // (and never a hang: Kaiser beta here is bounded to the valid range).
    let mut rng = XorShift64(0x2545_f491_4f6c_dd1d);
    for _ in 0..512 {
        let _ = Fir::<f64>::try_lowpass(15, rng.next_f64_bits(), rng.next_f64_bits(), WindowType::Kaiser, 14.0 * rng.next_bounded().abs());
        let _ = Fir::<f64>::try_bandpass(15, rng.next_f64_bits(), rng.next_f64_bits(), 48_000.0, WindowType::Blackman, 0.0);
    }
}

#[test]
fn fir_valid_filters_bounded_empty_and_degenerate_inputs() {
    for window in [
        WindowType::Rectangular,
        WindowType::Hamming,
        WindowType::Hann,
        WindowType::Blackman,
        WindowType::Kaiser,
    ] {
        let mut fir = Fir::<f64>::try_lowpass(31, 4_000.0, 48_000.0, window, 8.6)
            .unwrap_or_else(|e| panic!("valid {window:?} lowpass rejected: {e}"));
        assert!(!fir.coeffs().is_empty());
        assert!(fir.coeffs().iter().all(|c| c.is_finite()), "{window:?} coeffs finite");
        fir.process_block(&mut []);
        let mut block = bounded_block(&mut XorShift64(0xfeed_face_cafe_beef), 128);
        fir.process_block(&mut block);
        assert_block_finite(&block, "valid FIR bounded block");
        // Degenerate samples never panic (output may legitimately be
        // non-finite for NaN input: FIR has no sanitize contract).
        for x in [0.0, f64::NAN, f64::INFINITY, f64::MAX] {
            let _ = fir.process(x);
        }
        fir.reset();
    }
    // Custom coefficients, including non-finite taps, construct via the
    // checked API (only emptiness/rate are validated) and never panic.
    let mut custom = Fir::<f64>::try_new_custom(vec![0.5, f64::NAN, f64::INFINITY, -0.25], 48_000.0)
        .expect("non-empty custom coeffs with valid rate construct");
    let _ = custom.process(1.0);
    custom.process_block(&mut [1.0, -1.0, 0.0]);
}

#[test]
fn kautz_correction_validity_edges_error_cleanly() {
    // Empty bank and non-finite/out-of-range rates are typed errors.
    assert!(KautzCorrection::<f64>::new(&[], 48_000.0).is_err());
    for rate in [f64::NAN, f64::INFINITY, 0.0, -44_100.0] {
        assert!(
            KautzCorrection::<f64>::new(&[(100.0, 1.0)], rate).is_err(),
            "rate {rate} must be rejected"
        );
    }
    // Mode edges: zero/negative/Nyquist-and-above frequencies and
    // non-finite mode values are rejected without panic.
    for mode in [(0.0, 1.0), (-50.0, 1.0), (24_000.0, 1.0), (30_000.0, 1.0), (f64::NAN, 1.0), (100.0, f64::NAN), (100.0, f64::INFINITY)] {
        assert!(
            KautzCorrection::<f64>::new(&[mode], 48_000.0).is_err(),
            "mode {mode:?} must be rejected"
        );
    }
    // A validated bank emits finite samples for bounded input
    // (fuzz-target branch 3 contract).
    let mut bank = KautzCorrection::<f64>::new(&[(100.0, 2.0), (1_000.0, 5.0)], 48_000.0)
        .expect("valid Kautz modes construct");
    let mut rng = XorShift64(0xabcdef01_2345_6789);
    for _ in 0..256 {
        let y = bank.process(rng.next_bounded());
        assert!(y.is_finite(), "validated Kautz bank emitted {y}");
    }
    // Wild mode/rate bit patterns: Err or a finite-emitting Ok, never panic.
    for _ in 0..256 {
        let modes = [(rng.next_f64_bits(), rng.next_f64_bits())];
        if let Ok(mut wild) = KautzCorrection::<f64>::new(&modes, 48_000.0) {
            assert!(wild.process(0.5).is_finite());
        }
    }
}

#[test]
fn structured_in_domain_replay_stays_finite() {
    // Deterministic replay of fuzz-target branch 1: structured in-domain
    // parameters derived from PRNG bytes must always construct and stay
    // finite for bounded input.
    let mut rng = XorShift64(0x57a7_1c5e_ed00_0001);
    for i in 0..512 {
        let srate = 8_000.0 + (rng.next_u64() % 184_001) as f64;
        let freq = (srate / 2.0) * (0.001 + 0.998 * rng.next_bounded().abs());
        let q = if i % 7 == 0 { 0.0 } else { 0.1 + 19.9 * rng.next_bounded().abs() };
        let gain = -24.0 + 48.0 * rng.next_bounded().abs();
        let ftype = ALL_TYPES[i % ALL_TYPES.len()];
        let mut filter = Biquad::<f64>::try_new(ftype, freq, srate, q, gain)
            .unwrap_or_else(|e| panic!("structured case {i} rejected: {e}"));
        let mut block = bounded_block(&mut rng, 64);
        filter.process_block(&mut block);
        assert_block_finite(&block, "structured replay");
    }
}
