//! Deterministic fuzz-campaign and corpus-replay regression suite.
//!
//! Replays all checked-in `fuzz/corpus/planner_round_trip/` seeds and executes
//! thousands of structured adversarial inputs across every transform family
//! directly under `cargo test`: extreme scales, subnormals, `-0.0`, non-finite
//! values (`NaN`, `+/-Inf`), prime/odd/composite sizes, poisoned scratch reuse,
//! batched plans, and error-contract boundaries.

// Rust guideline compliant 2026-10-09

use num_complex::{Complex32, Complex64};
use sonium_fft::{
    CircularConvolutionPlan, ConvolutionError, DctPlan, DstPlan, Fft2dPlan, Fft3dPlan,
    FftDirection, FftPlan, FftPlanError, FftPlanner, LinearConvolutionPlan, NdFftError,
    PlanLengthError, RealFftPlan, SixStepFftPlan, StftConfig, StftError, StftPlan, WindowFunction,
    try_circular_convolution, try_linear_convolution, try_process_strided,
};
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;
use std::sync::Arc;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn assert_c64_close(actual: Complex64, expected: Complex64, n: usize, label: &str) {
    let tol = 2e-11 * (1.0 + (n as f64).log2()) * expected.norm().max(1.0);
    assert!(
        (actual - expected).norm() <= tol,
        "{label}: n={n} actual={actual:?} expected={expected:?} tol={tol:e}"
    );
}

fn replay_planner_round_trip_bytes(bytes: &[u8], label: &str) {
    let [selector, payload @ ..] = bytes else {
        return;
    };
    if payload.is_empty() {
        return;
    }

    let n = 1 + usize::from(*selector);
    let input: Vec<Complex64> = (0..n)
        .map(|index| {
            let component = |offset| f64::from(payload[offset % payload.len()]) / 127.5 - 1.0;
            Complex64::new(component(2 * index), component(2 * index + 1))
        })
        .collect();

    let planner = FftPlanner::<f64>::new();
    let forward = planner.try_plan_forward(n).expect("bounded length");
    let inverse = planner.try_plan_inverse(n).expect("bounded length");
    let cached = planner.try_plan_forward(n).expect("cached plan");
    assert!(Arc::ptr_eq(&cached, &forward));

    let mut single = input.clone();
    forward.try_process(&mut single).expect("single spectrum");

    // Direct DFT spot-check (all bins for n <= 32, selected bins otherwise).
    let check_bin = |k: usize| {
        let expected: Complex64 = input
            .iter()
            .enumerate()
            .map(|(j, value)| {
                let angle = -TAU * ((j * k) % n) as f64 / n as f64;
                value * Complex64::from_polar(1.0, angle)
            })
            .sum();
        assert_c64_close(single[k], expected, n, label);
    };
    if n <= 32 {
        (0..n).for_each(check_bin);
    } else {
        [0, 1, n / 3, n / 2, n - 1].into_iter().for_each(check_bin);
    }

    // Batched + poisoned-scratch reuse check.
    let mut batch = vec![Complex64::ZERO; 2 * n];
    batch[..n].copy_from_slice(&input);
    let impulse = Complex64::new(0.75, -0.25);
    batch[2 * n - 1] = impulse;
    let mut scratch =
        vec![Complex64::new(f64::NAN, f64::NAN); forward.scratch_len().max(inverse.scratch_len())];
    forward
        .try_process_with_scratch(&mut batch, &mut scratch)
        .expect("batched forward");
    for (k, &actual) in batch[..n].iter().enumerate() {
        assert_c64_close(actual, single[k], n, label);
    }
    inverse
        .try_process_with_scratch(&mut batch, &mut scratch)
        .expect("batched inverse");
    for (&actual, &expected) in batch[..n].iter().zip(&input) {
        assert_c64_close(actual / n as f64, expected, n, label);
    }
}

#[test]
fn replay_checked_in_fuzz_corpus_seeds() {
    let corpus_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz")
        .join("corpus")
        .join("planner_round_trip");
    let entries: Vec<_> = fs::read_dir(&corpus_dir)
        .expect("fuzz corpus directory must exist")
        .map(|e| e.expect("valid dir entry").path())
        .filter(|p| p.is_file())
        .collect();
    assert!(!entries.is_empty(), "expected non-empty fuzz corpus");
    for path in entries {
        let bytes = fs::read(&path).expect("read corpus seed");
        replay_planner_round_trip_bytes(&bytes, &path.display().to_string());
    }
}

#[test]
fn deterministic_adversarial_complex_fft_campaign() {
    let mut rng = SplitMix64::new(0x504E_104D_0001);
    let planner64 = FftPlanner::<f64>::new();
    let planner32 = FftPlanner::<f32>::new();

    // 1,500 structured fuzz iterations across smooth, prime, odd, and composite sizes.
    for iter in 0..1_500usize {
        let n = 1 + (iter % 128);
        let batch = 1 + (iter % 3);
        let scale_exp = match iter % 7 {
            0 => -150,
            1 => 150,
            2 => -50,
            3 => 50,
            _ => 0,
        };
        let scale = 10.0_f64.powi(scale_exp);
        let inv_scale = 10.0_f64.powi(-scale_exp);

        let input: Vec<Complex64> = (0..n * batch)
            .map(|_| Complex64::new(rng.next_unit() * scale, rng.next_unit() * scale))
            .collect();

        let fwd = planner64.plan_forward(n);
        let inv = planner64.plan_inverse(n);
        let mut scratch =
            vec![Complex64::new(f64::NAN, f64::NAN); fwd.scratch_len().max(inv.scratch_len())];

        let mut buf = input.clone();
        fwd.process_with_scratch(&mut buf, &mut scratch);
        assert!(buf.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        inv.process_with_scratch(&mut buf, &mut scratch);

        let tol = 1e-10 * (1.0 + (n as f64).log2());
        for (&got, &want) in buf.iter().zip(&input) {
            let err = ((got / n as f64) - want).norm() * inv_scale;
            let mag = (want.norm() * inv_scale).max(1.0);
            assert!(
                err <= tol * mag,
                "iter={iter} n={n} scale=1e{scale_exp}: err={err:e}"
            );
        }

        // Also test f32 every 5th iteration.
        if iter % 5 == 0 {
            let input32: Vec<Complex32> = (0..n)
                .map(|_| Complex32::new(rng.next_unit() as f32, rng.next_unit() as f32))
                .collect();
            let fwd32 = planner32.plan_forward(n);
            let inv32 = planner32.plan_inverse(n);
            let mut scratch32 = vec![
                Complex32::new(f32::NAN, f32::NAN);
                fwd32.scratch_len().max(inv32.scratch_len())
            ];
            let mut buf32 = input32.clone();
            fwd32.process_with_scratch(&mut buf32, &mut scratch32);
            inv32.process_with_scratch(&mut buf32, &mut scratch32);
            for (&got, &want) in buf32.iter().zip(&input32) {
                let err = (got / n as f32 - want).norm();
                assert!(err <= 5e-4 * (1.0 + n as f32), "f32 iter={iter} n={n}");
            }
        }
    }
}

#[test]
fn non_finite_subnormal_and_signed_zero_never_panic() {
    let planner = FftPlanner::<f64>::new();
    let special_values = [
        0.0_f64,
        -0.0_f64,
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE * 0.5, // subnormal
        -f64::MIN_POSITIVE * 0.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for &n in &[1usize, 2, 3, 4, 5, 7, 8, 12, 13, 16, 31, 64, 65] {
        let fwd = planner.plan_forward(n);
        let inv = planner.plan_inverse(n);
        let real_plan = RealFftPlan::<f64>::new(n);
        let dct = DctPlan::<f64>::new(n);
        let dst = DstPlan::<f64>::new(n);

        for &val in &special_values {
            // Complex FFT: must never panic or abort.
            let mut cbuf = vec![Complex64::new(val, -val); n];
            fwd.process(&mut cbuf);
            inv.process(&mut cbuf);
            if val.is_finite() {
                assert!(cbuf.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
            }

            // Real FFT: must never panic.
            let rbuf = vec![val; n];
            let spec = real_plan.forward(&rbuf);
            let rec = real_plan.inverse(&spec);
            assert_eq!(rec.len(), n);
            if val.is_finite() {
                assert_eq!(spec[0].im, 0.0);
                if n % 2 == 0 {
                    assert_eq!(spec[n / 2].im, 0.0);
                }
                assert!(rec.iter().all(|v| v.is_finite()));
            }

            // DCT/DST: must never panic.
            let mut out = vec![0.0; n];
            dct.forward(&rbuf, &mut out);
            dct.inverse(&rbuf, &mut out);
            dst.forward(&rbuf, &mut out);
            dst.inverse(&rbuf, &mut out);
            if val.is_finite() {
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
    }

    // Six-step plan with subnormals, -0.0, and non-finite inputs.
    for &n in &[1usize, 6, 15, 32, 77] {
        let plan = SixStepFftPlan::<f64>::new(n, FftDirection::Forward);
        for &val in &special_values {
            let mut buf = vec![Complex64::new(val, 0.0); n];
            plan.process(&mut buf);
        }
    }
}

#[test]
fn deterministic_adversarial_real_dct_nd_conv_stft_campaign() {
    let mut rng = SplitMix64::new(0x504E_104D_0002);

    // 500 mixed-family structured fuzz iterations with poisoned scratch buffers.
    for iter in 0..500usize {
        // Real FFT (even & odd, batched).
        let n = 1 + (iter % 65);
        let real_plan = RealFftPlan::<f64>::new(n);
        let input: Vec<f64> = (0..n * 2).map(|_| rng.next_unit()).collect();
        let mut spectra = vec![Complex64::ZERO; real_plan.spectrum_len() * 2];
        let mut scratch = vec![Complex64::new(f64::NAN, f64::NAN); real_plan.scratch_len()];
        real_plan.forward_batched_with_scratch(&input, &mut spectra, &mut scratch);
        let mut rec = vec![0.0; n * 2];
        real_plan.inverse_batched_with_scratch(&spectra, &mut rec, &mut scratch);
        let tol = 1e-10 * (1.0 + n as f64);
        for (&a, &e) in rec.iter().zip(&input) {
            assert!((a - e).abs() <= tol, "real batch iter={iter} n={n}");
        }

        // 2D & 3D ND FFT with poisoned scratch.
        let r = 1 + rng.next_usize(9);
        let c = 1 + rng.next_usize(9);
        let data2: Vec<Complex64> = (0..r * c)
            .map(|_| Complex64::new(rng.next_unit(), rng.next_unit()))
            .collect();
        let p2_fwd = Fft2dPlan::<f64>::new(r, c, FftDirection::Forward);
        let p2_inv = Fft2dPlan::<f64>::new(r, c, FftDirection::Inverse);
        let mut buf2 = data2.clone();
        let mut scratch2 = vec![
            Complex64::new(f64::NAN, f64::NAN);
            p2_fwd.scratch_len().max(p2_inv.scratch_len())
        ];
        p2_fwd.process_with_scratch(&mut buf2, &mut scratch2);
        p2_inv.process_with_scratch(&mut buf2, &mut scratch2);
        let total2 = (r * c) as f64;
        for (&a, &e) in buf2.iter().zip(&data2) {
            assert!((a / total2 - e).norm() <= 1e-10 * (1.0 + total2));
        }

        if iter % 4 == 0 {
            let d = 1 + rng.next_usize(4);
            let r3 = 1 + rng.next_usize(4);
            let c3 = 1 + rng.next_usize(4);
            let data3: Vec<Complex64> = (0..d * r3 * c3)
                .map(|_| Complex64::new(rng.next_unit(), rng.next_unit()))
                .collect();
            let p3_fwd = Fft3dPlan::<f64>::new(d, r3, c3, FftDirection::Forward);
            let p3_inv = Fft3dPlan::<f64>::new(d, r3, c3, FftDirection::Inverse);
            let mut buf3 = data3.clone();
            let mut scratch3 = vec![
                Complex64::new(f64::NAN, f64::NAN);
                p3_fwd.scratch_len().max(p3_inv.scratch_len())
            ];
            p3_fwd.process_with_scratch(&mut buf3, &mut scratch3);
            p3_inv.process_with_scratch(&mut buf3, &mut scratch3);
            let total3 = (d * r3 * c3) as f64;
            for (&a, &e) in buf3.iter().zip(&data3) {
                assert!((a / total3 - e).norm() <= 1e-10 * (1.0 + total3));
            }
        }

        // Linear & circular convolution with poisoned scratch.
        let l1 = 1 + rng.next_usize(16);
        let l2 = 1 + rng.next_usize(16);
        let lhs: Vec<Complex64> = (0..l1)
            .map(|_| Complex64::new(rng.next_unit(), rng.next_unit()))
            .collect();
        let rhs: Vec<Complex64> = (0..l2)
            .map(|_| Complex64::new(rng.next_unit(), rng.next_unit()))
            .collect();
        let lplan = LinearConvolutionPlan::<f64>::new(l1, l2);
        let mut lout = vec![Complex64::ZERO; lplan.output_len()];
        let mut lscratch = vec![Complex64::new(f64::NAN, f64::NAN); lplan.scratch_len()];
        lplan
            .try_process_with_scratch(&lhs, &rhs, &mut lout, &mut lscratch)
            .expect("valid convolution");
        assert!(lout.iter().all(|z| z.re.is_finite() && z.im.is_finite()));

        let cplan = CircularConvolutionPlan::<f64>::new(l1);
        let mut cout = vec![Complex64::ZERO; l1];
        let mut cscratch = vec![Complex64::new(f64::NAN, f64::NAN); cplan.scratch_len()];
        cplan
            .try_process_with_scratch(&lhs, &lhs, &mut cout, &mut cscratch)
            .expect("valid circular convolution");
        assert!(cout.iter().all(|z| z.re.is_finite() && z.im.is_finite()));

        // STFT short signals (including 0, 1, < fft_size) and all windows.
        let fft_size = [1usize, 2, 4, 8, 16][iter % 5];
        let hop_size = (fft_size / 4).max(1);
        let window = [
            WindowFunction::Rectangular,
            WindowFunction::Hann,
            WindowFunction::Hamming,
            WindowFunction::Blackman,
        ][iter % 4];
        let mut cfg = StftConfig::new(fft_size, hop_size, window);
        cfg.center = iter % 2 == 0;
        cfg.pad_end = (iter / 2) % 2 == 0;
        let stft = StftPlan::<f64>::new(cfg);
        let sig_len = iter % 24;
        let sig: Vec<f64> = (0..sig_len).map(|_| rng.next_unit()).collect();
        let spec = stft.analyze(&sig);
        let synth = stft.synthesize(&spec, sig_len);
        assert_eq!(synth.len(), sig_len);
        assert!(synth.iter().all(|v| v.is_finite()));
        if cfg.center && cfg.pad_end {
            for (&a, &e) in synth.iter().zip(&sig) {
                assert!(
                    (a - e).abs() <= 1e-9,
                    "STFT COLA fail iter={iter} fft={fft_size} hop={hop_size} len={sig_len}"
                );
            }
        }
    }
}

#[test]
fn checked_api_error_contracts_cover_edge_cases() {
    let planner = FftPlanner::<f64>::new();
    assert_eq!(
        planner.try_plan_forward(0).err(),
        Some(PlanLengthError::ZeroLength)
    );
    assert!(matches!(
        planner.try_plan_forward(usize::MAX),
        Err(PlanLengthError::LengthOverflow { .. })
    ));

    let plan = planner.plan_forward(8);
    let mut bad_buf = vec![Complex64::ZERO; 5];
    assert!(matches!(
        plan.try_process(&mut bad_buf),
        Err(FftPlanError::InvalidBufferLength {
            plan_length: 8,
            buffer_length: 5
        })
    ));
    let mut ok_buf = vec![Complex64::ZERO; 8];
    let mut short_scratch = vec![Complex64::ZERO; 1];
    assert!(matches!(
        plan.try_process_with_scratch(&mut ok_buf, &mut short_scratch),
        Err(FftPlanError::ScratchTooShort { .. })
    ));

    // ND FFT zero-dimension and strided edge cases.
    assert!(matches!(
        Fft2dPlan::<f64>::try_new(0, 4, FftDirection::Forward),
        Err(NdFftError::InvalidDimension)
    ));
    assert!(matches!(
        Fft3dPlan::<f64>::try_new(2, 0, 4, FftDirection::Forward),
        Err(NdFftError::InvalidDimension)
    ));
    let mut strided_buf = vec![Complex64::ZERO; 16];
    let mut strided_scratch = vec![Complex64::ZERO; plan.len() + plan.scratch_len()];
    assert!(matches!(
        try_process_strided(plan.as_ref(), &mut strided_buf, 1, 4, &mut strided_scratch),
        Err(NdFftError::InvalidDimension)
    ));
    // Zero-batch strided call is a valid no-op.
    try_process_strided(plan.as_ref(), &mut [], 0, 8, &mut strided_scratch).expect("zero batch");

    // Convolution checked errors: empty, non-finite, mismatched lengths.
    assert_eq!(
        try_linear_convolution::<f64>(&[], &[Complex64::new(1.0, 0.0)]),
        Err(ConvolutionError::EmptyInput)
    );
    assert!(matches!(
        try_linear_convolution::<f64>(
            &[Complex64::new(f64::INFINITY, 0.0)],
            &[Complex64::new(1.0, 0.0)]
        ),
        Err(ConvolutionError::NonFiniteInput {
            buffer: "lhs",
            index: 0
        })
    ));
    assert!(matches!(
        try_circular_convolution::<f64>(
            &[Complex64::new(1.0, 0.0)],
            &[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)]
        ),
        Err(ConvolutionError::LengthMismatch { .. })
    ));

    // STFT checked errors: zero fft_size, zero hop_size, hop > fft_size.
    assert!(matches!(
        StftPlan::<f64>::try_new(StftConfig::new(0, 1, WindowFunction::Hann)),
        Err(StftError::InvalidConfig { .. })
    ));
    assert!(matches!(
        StftPlan::<f64>::try_new(StftConfig::new(8, 0, WindowFunction::Hann)),
        Err(StftError::InvalidConfig { .. })
    ));
    assert!(matches!(
        StftPlan::<f64>::try_new(StftConfig::new(8, 16, WindowFunction::Hann)),
        Err(StftError::InvalidConfig { .. })
    ));
}
