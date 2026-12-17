//! Regression tests for `Biquad::try_new` coefficient-overflow rejection,
//! covering the two edge cases found by the `audio_filters` fuzz target:
//! - extreme finite `|db_gain|` where `A = 10^(|db_gain| / 40)` overflows to `+Inf`;
//! - subnormal `q` where `alpha = sin(omega) / (2 * q)` overflows to `+Inf`.

// Rust guideline compliant 2026-10-09

use sonium_audio::iir::{Biquad, BiquadFilterType, IirError};

#[test]
fn extreme_finite_gain_is_rejected_by_try_new() {
    let pos = Biquad::<f64>::try_new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 2.0, 20_000.0);
    assert!(
        matches!(pos, Err(IirError::InvalidGain { .. })),
        "extreme +20000 dB gain must be rejected with InvalidGain, got {pos:?}"
    );
    let neg = Biquad::<f64>::try_new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 2.0, -20_000.0);
    assert!(
        matches!(neg, Err(IirError::InvalidGain { .. })),
        "extreme -20000 dB gain must be rejected with InvalidGain, got {neg:?}"
    );
}

#[test]
fn subnormal_q_is_rejected_by_try_new() {
    let res = Biquad::<f64>::try_new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 5e-324, 0.0);
    assert!(
        matches!(res, Err(IirError::InvalidQ { .. })),
        "subnormal Q causing alpha overflow must be rejected with InvalidQ, got {res:?}"
    );
}
