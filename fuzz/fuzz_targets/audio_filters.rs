#![no_main]

// Rust guideline compliant 2026-12-16

use libfuzzer_sys::fuzz_target;
use sonium_audio::iir::{Biquad, BiquadFilterType, KautzCorrection};

// Fuzzes the documented audio filter APIs with arbitrary bytes. Three branches:
//
// 1. Biquad, structured in-domain parameters. try_new's documented domain
//    (srate > 0 finite; 0 < freq < Nyquist; q >= 0 finite with 0.0 meaning
//    default; finite db_gain) is satisfied by construction, so try_new MUST
//    return Ok and the designed (stable) filter MUST emit finite outputs for
//    bounded input.
//
// 2. Biquad, wild bit-pattern parameters (NaN/Inf/subnormal/huge reachable).
//    Contract: out-of-domain or coefficient-overflow => typed Err, never a
//    panic; any Ok filter must produce finite samples for bounded input
//    (regression-tested in sonium-audio/tests/biquad_overflow_regression.rs).
//
// 3. Kautz correction bank straddling the documented stability boundary: every
//    mode is validated at construction (frequency range, q >= MIN_Q_FACTOR,
//    pole radius <= MAX_POLE_RADIUS), and processing is documented bounded, so
//    an Ok bank MUST emit finite outputs for bounded input; out-of-domain mode
//    sets MUST be typed Err.
fuzz_target!(|bytes: &[u8]| {
    if bytes.len() < 64 {
        return;
    }

    let variant = |b: u8| match b % 12 {
        0 => BiquadFilterType::Lowpass,
        1 => BiquadFilterType::Highpass,
        2 => BiquadFilterType::HighpassVariableQ,
        3 => BiquadFilterType::Bandpass,
        4 => BiquadFilterType::Peak,
        5 => BiquadFilterType::Notch,
        6 => BiquadFilterType::Lowshelf,
        7 => BiquadFilterType::Highshelf,
        8 => BiquadFilterType::AllPass,
        9 => BiquadFilterType::LowshelfOrf,
        10 => BiquadFilterType::HighshelfOrf,
        _ => BiquadFilterType::PeakMatched,
    };

    let samples = |off: usize| -> Vec<f64> {
        (0..64)
            .map(|i| (bytes[off + i % 25] as f64 - 128.0) / 128.0)
            .collect()
    };

    // --- Branch 1: structured in-domain Biquad ---
    let srate = 8_000.0 + (((bytes[0] as u32) | ((bytes[1] as u32) << 8)) % 184_001) as f64;
    let freq = (srate / 2.0) * ((bytes[2] as f64 + 0.5) / 256.0);
    let q = if bytes[4] == 0 {
        0.0
    } else {
        0.1 + (bytes[4] as f64 / 256.0) * 19.9
    };
    let gain = -24.0 + (bytes[5] as f64) * (48.0 / 255.0);
    let ftype = variant(bytes[6]);
    let mut filter = Biquad::try_new(ftype, freq, srate, q, gain)
        .expect("documented-domain biquad parameters must construct");
    let mut buf = samples(7);
    filter.process_block(&mut buf);
    for (i, &y) in buf.iter().enumerate() {
        assert!(
            y.is_finite(),
            "in-domain biquad emitted non-finite sample {i} ({y}): {ftype:?} f={freq} sr={srate} q={q} g={gain}"
        );
    }

    // --- Branch 2: wild bit-pattern parameters ---
    let wild = |i: usize| -> f64 {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes[8 + i * 8..16 + i * 8]);
        f64::from_bits(u64::from_le_bytes(arr))
    };
    let (wf, ws, wq, wg) = (wild(0), wild(1), wild(2), wild(3));
    if let Ok(mut wild_filter) = Biquad::try_new(variant(bytes[7]), wf, ws, wq, wg) {
        let mut wild_buf = samples(7);
        wild_filter.process_block(&mut wild_buf);
        for (i, &y) in wild_buf.iter().enumerate() {
            assert!(
                y.is_finite(),
                "wild-branch biquad emitted non-finite sample {i} ({y}) (f={wf}, sr={ws}, q={wq}, g={wg})"
            );
        }
    }
    // Err path: typed rejection is valid; reaching here proves no panic.

    // --- Branch 3: Kautz bank straddling the stability boundary ---
    let rate_table = [
        0.0,
        1_000.0,
        2_000.0,
        44_100.0,
        48_000.0,
        96_000.0,
        768_000.0,
        f64::NAN,
    ];
    let ksrate = rate_table[bytes[48] as usize % 8];
    let n_modes = 1 + bytes[49] as usize % 4;
    let mut modes = Vec::with_capacity(n_modes);
    for m in 0..n_modes {
        // Frequency straddles Nyquist (up to 1.2x srate); q straddles MIN_Q_FACTOR.
        let mf = ((bytes[50 + 2 * m] as f64 + 1.0) / 257.0) * ksrate * 1.2;
        let mq = (bytes[51 + 2 * m] as f64 / 256.0) * 30.0;
        modes.push((mf, mq));
    }
    if let Ok(mut bank) = KautzCorrection::<f64>::new(&modes, ksrate) {
        let kbuf = samples(7);
        for (i, &x) in kbuf.iter().enumerate() {
            let y = bank.process(x);
            assert!(
                y.is_finite(),
                "validated Kautz bank emitted non-finite sample {i} ({y}) — modes {modes:?} at srate {ksrate}"
            );
        }
    }
    // Note: q derivation may produce q < MIN_Q_FACTOR (0.1) — those banks must
    // be typed Err; the loop above only runs for validated (Ok) banks.
});
