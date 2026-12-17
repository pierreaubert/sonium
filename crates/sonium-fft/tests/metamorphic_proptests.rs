//! Metamorphic property-based tests for `sonium-fft`.
//!
//! Verifies algebraic and numerical invariants across complex FFT (`f64`/`f32`,
//! power-of-two, mixed-radix, Bluestein prime, and batched), real FFT (even
//! and odd), DCT/DST (direct and FFT-backed), 2D/3D ND FFT, linear/circular
//! convolution, and STFT/ISTFT.

// Rust guideline compliant 2026-10-09

use num_complex::{Complex32, Complex64};
use proptest::prelude::*;
use sonium_fft::{
    CircularConvolutionPlan, DctPlan, DstPlan, Fft2dPlan, Fft3dPlan, FftDirection, FftPlanner,
    LinearConvolutionPlan, RealFftPlan, StftConfig, StftPlan, WindowFunction, circular_convolution,
    dct2, dct2_adjoint, dct3, dct3_adjoint, dst2, dst2_adjoint, dst3, dst3_adjoint,
    linear_convolution,
};
use std::f64::consts::{PI, TAU};

const COMPLEX_SIZES: &[usize] = &[
    1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 15, 16, 17, 19, 23, 29, 30, 31, 32, 45, 64, 97, 128,
];

const ORACLE_SIZES: &[usize] = &[
    1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 15, 16, 17, 19, 23, 29, 30, 31, 45, 64, 97,
];

const REAL_SIZES: &[usize] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 22, 31, 32, 64,
];

const DCT_SIZES: &[usize] = &[1, 2, 3, 5, 7, 8, 13, 16, 31, 64, 65, 73, 128];

fn finite_f64() -> impl Strategy<Value = f64> {
    -100.0_f64..100.0_f64
}

fn finite_f32() -> impl Strategy<Value = f32> {
    -100.0_f32..100.0_f32
}

fn complex64_vec(len: usize) -> impl Strategy<Value = Vec<Complex64>> {
    prop::collection::vec(
        (finite_f64(), finite_f64()).prop_map(|(re, im)| Complex64::new(re, im)),
        len,
    )
}

fn complex32_vec(len: usize) -> impl Strategy<Value = Vec<Complex32>> {
    prop::collection::vec(
        (finite_f32(), finite_f32()).prop_map(|(re, im)| Complex32::new(re, im)),
        len,
    )
}

fn real64_vec(len: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(finite_f64(), len)
}

fn direct_dft_f64(input: &[Complex64], direction: FftDirection) -> Vec<Complex64> {
    let n = input.len();
    let sign = match direction {
        FftDirection::Forward => -1.0_f64,
        FftDirection::Inverse => 1.0_f64,
    };
    (0..n)
        .map(|k| {
            let mut acc = Complex64::ZERO;
            for (j, &x) in input.iter().enumerate() {
                let phase = sign * TAU * ((j * k) % n) as f64 / n as f64;
                let (sin, cos) = phase.sin_cos();
                acc += x * Complex64::new(cos, sin);
            }
            acc
        })
        .collect()
}

fn direct_dct2_f64(input: &[f64]) -> Vec<f64> {
    let n = input.len();
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .map(|(j, &x)| x * (PI * (j as f64 + 0.5) * k as f64 / n as f64).cos())
                .sum()
        })
        .collect()
}

fn direct_dst2_f64(input: &[f64]) -> Vec<f64> {
    let n = input.len();
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .map(|(j, &x)| x * (PI * (j as f64 + 0.5) * (k as f64 + 1.0) / n as f64).sin())
                .sum()
        })
        .collect()
}

fn direct_linear_conv(lhs: &[Complex64], rhs: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::ZERO; lhs.len() + rhs.len() - 1];
    for (i, &a) in lhs.iter().enumerate() {
        for (j, &b) in rhs.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    out
}

fn direct_circular_conv(lhs: &[Complex64], rhs: &[Complex64]) -> Vec<Complex64> {
    let n = lhs.len();
    let mut out = vec![Complex64::ZERO; n];
    for k in 0..n {
        let mut acc = Complex64::ZERO;
        for j in 0..n {
            acc += lhs[j] * rhs[(k + n - j) % n];
        }
        out[k] = acc;
    }
    out
}

fn l2_norm_c64(xs: &[Complex64]) -> f64 {
    xs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt()
}

fn l2_norm_c32(xs: &[Complex32]) -> f64 {
    xs.iter()
        .map(|z| f64::from(z.re) * f64::from(z.re) + f64::from(z.im) * f64::from(z.im))
        .sum::<f64>()
        .sqrt()
}

fn assert_c64_slices_close(actual: &[Complex64], expected: &[Complex64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let scale = l2_norm_c64(expected).max(1.0);
    for (idx, (a, e)) in actual.iter().zip(expected).enumerate() {
        let err = (*a - *e).norm();
        assert!(
            err <= tol * scale,
            "{label}[{idx}]: actual={a:?}, expected={e:?}, err={err:e}, bound={:e}",
            tol * scale
        );
    }
}

fn assert_c32_slices_close(actual: &[Complex32], expected: &[Complex32], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let scale = l2_norm_c32(expected).max(1.0);
    for (idx, (a, e)) in actual.iter().zip(expected).enumerate() {
        let dr = f64::from(a.re) - f64::from(e.re);
        let di = f64::from(a.im) - f64::from(e.im);
        let err = dr.hypot(di);
        assert!(
            err <= tol * scale,
            "{label}[{idx}]: actual={a:?}, expected={e:?}, err={err:e}, bound={:e}",
            tol * scale
        );
    }
}

fn assert_f64_slices_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let scale = expected.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let err = (a - e).abs();
        assert!(
            err <= tol * scale,
            "{label}[{idx}]: actual={a:e}, expected={e:e}, err={err:e}, bound={:e}",
            tol * scale
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn complex_f64_roundtrip_parseval_and_direct_oracle(
        (x, direction_fwd) in prop::sample::select(ORACLE_SIZES).prop_flat_map(|n| {
            (complex64_vec(n), any::<bool>())
        })
    ) {
        let n = x.len();
        let direction = if direction_fwd {
            FftDirection::Forward
        } else {
            FftDirection::Inverse
        };
        let planner = FftPlanner::<f64>::new();
        let plan = planner.plan(n, direction);
        let inv = planner.plan(n, direction.opposite());

        let mut spectrum = x.clone();
        plan.process(&mut spectrum);

        // Direct-DFT oracle check.
        let expected = direct_dft_f64(&x, direction);
        let tol = 1e-11 * (1.0 + (n as f64).log2());
        assert_c64_slices_close(&spectrum, &expected, tol, &format!("oracle n={n}"));

        // Parseval's theorem: sum |X[k]|^2 / N == sum |x[n]|^2.
        let time_energy: f64 = x.iter().map(Complex64::norm_sqr).sum();
        let freq_energy: f64 = spectrum.iter().map(Complex64::norm_sqr).sum::<f64>() / n as f64;
        let energy_bound = tol * time_energy.max(1.0);
        prop_assert!(
            (freq_energy - time_energy).abs() <= energy_bound,
            "Parseval failed n={}: freq={:e}, time={:e}",
            n,
            freq_energy,
            time_energy
        );

        // Round-trip: IFFT(FFT(x)) / N == x.
        let mut recovered = spectrum;
        inv.process(&mut recovered);
        for v in &mut recovered {
            *v /= n as f64;
        }
        assert_c64_slices_close(&recovered, &x, tol, &format!("roundtrip n={n}"));
    }

    #[test]
    fn complex_f64_linearity_shift_and_conjugate_symmetry(
        (x, y, a_re, a_im, b_re, b_im, shift) in prop::sample::select(COMPLEX_SIZES).prop_flat_map(|n| {
            (
                complex64_vec(n),
                complex64_vec(n),
                -10.0_f64..10.0_f64,
                -10.0_f64..10.0_f64,
                -10.0_f64..10.0_f64,
                -10.0_f64..10.0_f64,
                0usize..n,
            )
        })
    ) {
        let n = x.len();
        let planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_forward(n);
        let tol = 1e-11 * (1.0 + (n as f64).log2());

        // Linearity: FFT(a*x + b*y) == a*FFT(x) + b*FFT(y).
        let a = Complex64::new(a_re, a_im);
        let b = Complex64::new(b_re, b_im);
        let mut fx = x.clone();
        let mut fy = y.clone();
        fwd.process(&mut fx);
        fwd.process(&mut fy);

        let mut combo: Vec<Complex64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();
        fwd.process(&mut combo);
        let expected_combo: Vec<Complex64> = fx.iter().zip(&fy).map(|(&xi, &yi)| a * xi + b * yi).collect();
        assert_c64_slices_close(&combo, &expected_combo, tol, &format!("linearity n={n}"));

        // Circular shift: FFT(roll_right(x, s))[k] == FFT(x)[k] * exp(-i 2pi k s / N).
        let mut shifted = vec![Complex64::ZERO; n];
        for j in 0..n {
            shifted[(j + shift) % n] = x[j];
        }
        fwd.process(&mut shifted);
        let expected_shifted: Vec<Complex64> = fx
            .iter()
            .enumerate()
            .map(|(k, &val)| {
                let phase = -TAU * ((k * shift) % n) as f64 / n as f64;
                let (sin, cos) = phase.sin_cos();
                val * Complex64::new(cos, sin)
            })
            .collect();
        assert_c64_slices_close(&shifted, &expected_shifted, tol, &format!("shift n={n} s={shift}"));

        // Conjugate symmetry: FFT(conj(x))[k] == conj(FFT(x)[(N - k) % N]).
        let mut conj_x: Vec<Complex64> = x.iter().map(Complex64::conj).collect();
        fwd.process(&mut conj_x);
        let expected_conj: Vec<Complex64> = (0..n).map(|k| fx[(n - k) % n].conj()).collect();
        assert_c64_slices_close(&conj_x, &expected_conj, tol, &format!("conj n={n}"));
    }

    #[test]
    fn complex_f64_extreme_scale_invariance_and_batched(
        (x, exponent, batch) in prop::sample::select(COMPLEX_SIZES).prop_flat_map(|n| {
            (
                complex64_vec(n),
                prop::sample::select(&[-150i32, -80, 0, 80, 150][..]),
                1usize..=4usize,
            )
        })
    ) {
        let n = x.len();
        let scale = 10.0_f64.powi(exponent);
        let inv_scale = 10.0_f64.powi(-exponent);
        let planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_forward(n);
        let tol = 1e-11 * (1.0 + (n as f64).log2());

        let mut unscaled = x.clone();
        fwd.process(&mut unscaled);

        let mut scaled: Vec<Complex64> = x.iter().map(|&z| z * scale).collect();
        fwd.process(&mut scaled);
        prop_assert!(scaled.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        let rescaled: Vec<Complex64> = scaled.iter().map(|&z| z * inv_scale).collect();
        assert_c64_slices_close(&rescaled, &unscaled, tol, &format!("scale 1e{exponent} n={n}"));

        // Batched execution matches single execution on every chunk.
        let mut batched = Vec::with_capacity(batch * n);
        for b in 0..batch {
            let factor = (b as f64 + 1.0) * 0.5;
            batched.extend(x.iter().map(|&z| z * factor));
        }
        fwd.process(&mut batched);
        for b in 0..batch {
            let factor = (b as f64 + 1.0) * 0.5;
            let expected: Vec<Complex64> = unscaled.iter().map(|&z| z * factor).collect();
            assert_c64_slices_close(
                &batched[b * n..(b + 1) * n],
                &expected,
                tol,
                &format!("batch b={b} n={n}"),
            );
        }
    }

    #[test]
    fn complex_f32_roundtrip_oracle_and_scale_invariance(
        (x, exponent) in prop::sample::select(ORACLE_SIZES).prop_flat_map(|n| {
            (complex32_vec(n), prop::sample::select(&[-18i32, 0, 18][..]))
        })
    ) {
        let n = x.len();
        let planner = FftPlanner::<f32>::new();
        let fwd = planner.plan_forward(n);
        let inv = planner.plan_inverse(n);

        let mut spectrum = x.clone();
        fwd.process(&mut spectrum);

        let x64: Vec<Complex64> = x.iter().map(|z| Complex64::new(f64::from(z.re), f64::from(z.im))).collect();
        let oracle64 = direct_dft_f64(&x64, FftDirection::Forward);
        let oracle32: Vec<Complex32> = oracle64.iter().map(|z| Complex32::new(z.re as f32, z.im as f32)).collect();
        let tol = 5e-5 * (1.0 + (n as f64).log2());
        assert_c32_slices_close(&spectrum, &oracle32, tol, &format!("f32 oracle n={n}"));

        // Round-trip.
        let mut recovered = spectrum.clone();
        inv.process(&mut recovered);
        for z in &mut recovered {
            *z /= n as f32;
        }
        assert_c32_slices_close(&recovered, &x, tol, &format!("f32 roundtrip n={n}"));

        // Scale invariance.
        let scale = 10.0_f32.powi(exponent);
        let inv_scale = 10.0_f32.powi(-exponent);
        let mut scaled: Vec<Complex32> = x.iter().map(|&z| z * scale).collect();
        fwd.process(&mut scaled);
        prop_assert!(scaled.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        let rescaled: Vec<Complex32> = scaled.iter().map(|&z| z * inv_scale).collect();
        assert_c32_slices_close(&rescaled, &spectrum, tol, &format!("f32 scale 1e{exponent} n={n}"));
    }

    #[test]
    fn real_fft_consistency_roundtrip_and_linearity(
        (x, y, alpha, beta) in prop::sample::select(REAL_SIZES).prop_flat_map(|n| {
            (real64_vec(n), real64_vec(n), -10.0_f64..10.0_f64, -10.0_f64..10.0_f64)
        })
    ) {
        let n = x.len();
        let real_plan = RealFftPlan::<f64>::new(n);
        let complex_plan = FftPlanner::<f64>::new().plan_forward(n);
        let tol = 1e-11 * (1.0 + (n as f64).log2());

        let spec_x = real_plan.forward(&x);
        prop_assert_eq!(spec_x.len(), n / 2 + 1);
        // DC imaginary part must be exact zero; Nyquist imaginary part must be exact zero for even N.
        prop_assert_eq!(spec_x[0].im, 0.0, "DC bin imag must be exact 0 for n={}", n);
        if n % 2 == 0 {
            prop_assert_eq!(
                spec_x[n / 2].im,
                0.0,
                "Nyquist bin imag must be exact 0 for even n={}",
                n
            );
        }

        // Consistency with full complex FFT.
        let mut full: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        complex_plan.process(&mut full);
        assert_c64_slices_close(&spec_x, &full[..=n / 2], tol, &format!("real vs complex n={n}"));

        // Round-trip.
        let recovered = real_plan.inverse(&spec_x);
        assert_f64_slices_close(&recovered, &x, tol, &format!("real roundtrip n={n}"));

        // Linearity.
        let spec_y = real_plan.forward(&y);
        let combo: Vec<f64> = x.iter().zip(&y).map(|(&xi, &yi)| alpha * xi + beta * yi).collect();
        let spec_combo = real_plan.forward(&combo);
        let expected_combo: Vec<Complex64> = spec_x
            .iter()
            .zip(&spec_y)
            .map(|(&sx, &sy)| sx * alpha + sy * beta)
            .collect();
        assert_c64_slices_close(&spec_combo, &expected_combo, tol, &format!("real linearity n={n}"));
    }

    #[test]
    fn dct_and_dst_oracle_linearity_invertibility_and_adjoints(
        (x, y, alpha, beta) in prop::sample::select(DCT_SIZES).prop_flat_map(|n| {
            (real64_vec(n), real64_vec(n), -5.0_f64..5.0_f64, -5.0_f64..5.0_f64)
        })
    ) {
        let n = x.len();
        let tol = 1e-10 * (1.0 + n as f64);
        let dct_plan = DctPlan::<f64>::new(n);
        let dst_plan = DstPlan::<f64>::new(n);

        // Direct-sum oracle vs plan and free functions.
        let expected_dct = direct_dct2_f64(&x);
        let expected_dst = direct_dst2_f64(&x);

        let mut dct_out = vec![0.0; n];
        let mut dst_out = vec![0.0; n];
        dct_plan.forward(&x, &mut dct_out);
        dst_plan.forward(&x, &mut dst_out);
        assert_f64_slices_close(&dct_out, &expected_dct, tol, &format!("dct2 plan n={n}"));
        assert_f64_slices_close(&dst_out, &expected_dst, tol, &format!("dst2 plan n={n}"));

        if n <= 64 {
            let mut free_dct = vec![0.0; n];
            let mut free_dst = vec![0.0; n];
            dct2(&x, &mut free_dct);
            dst2(&x, &mut free_dst);
            assert_f64_slices_close(&free_dct, &expected_dct, tol, &format!("dct2 free n={n}"));
            assert_f64_slices_close(&free_dst, &expected_dst, tol, &format!("dst2 free n={n}"));
        }

        // Invertibility: dct3(dct2(x)) == x and dst3(dst2(x)) == x.
        let mut dct_rec = vec![0.0; n];
        let mut dst_rec = vec![0.0; n];
        dct_plan.inverse(&dct_out, &mut dct_rec);
        dst_plan.inverse(&dst_out, &mut dst_rec);
        assert_f64_slices_close(&dct_rec, &x, tol, &format!("dct roundtrip n={n}"));
        assert_f64_slices_close(&dst_rec, &x, tol, &format!("dst roundtrip n={n}"));

        if n <= 64 {
            let mut free_rec = vec![0.0; n];
            dct3(&dct_out, &mut free_rec);
            assert_f64_slices_close(&free_rec, &x, tol, &format!("dct3 free n={n}"));
            dst3(&dst_out, &mut free_rec);
            assert_f64_slices_close(&free_rec, &x, tol, &format!("dst3 free n={n}"));
        }

        // Linearity.
        let mut dct_y = vec![0.0; n];
        let mut dst_y = vec![0.0; n];
        dct_plan.forward(&y, &mut dct_y);
        dst_plan.forward(&y, &mut dst_y);
        let combo: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| alpha * a + beta * b).collect();
        let mut dct_combo = vec![0.0; n];
        let mut dst_combo = vec![0.0; n];
        dct_plan.forward(&combo, &mut dct_combo);
        dst_plan.forward(&combo, &mut dst_combo);
        let exp_dct_combo: Vec<f64> = dct_out.iter().zip(&dct_y).map(|(&a, &b)| alpha * a + beta * b).collect();
        let exp_dst_combo: Vec<f64> = dst_out.iter().zip(&dst_y).map(|(&a, &b)| alpha * a + beta * b).collect();
        assert_f64_slices_close(&dct_combo, &exp_dct_combo, tol, &format!("dct linearity n={n}"));
        assert_f64_slices_close(&dst_combo, &exp_dst_combo, tol, &format!("dst linearity n={n}"));

        // Adjoint inner-product identities: <A x, y> == <x, A^T y>.
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        let mut adj_y = vec![0.0; n];
        let norm_scale = (dot(&x, &x).sqrt() * dot(&y, &y).sqrt()).max(1.0);

        dct_plan.forward_adjoint(&y, &mut adj_y);
        prop_assert!((dot(&dct_out, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);

        let mut dct3_x = vec![0.0; n];
        dct_plan.inverse(&x, &mut dct3_x);
        dct_plan.inverse_adjoint(&y, &mut adj_y);
        prop_assert!((dot(&dct3_x, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);

        dst_plan.forward_adjoint(&y, &mut adj_y);
        prop_assert!((dot(&dst_out, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);

        let mut dst3_x = vec![0.0; n];
        dst_plan.inverse(&x, &mut dst3_x);
        dst_plan.inverse_adjoint(&y, &mut adj_y);
        prop_assert!((dot(&dst3_x, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);

        if n <= 64 {
            dct2_adjoint(&y, &mut adj_y);
            prop_assert!((dot(&dct_out, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);
            dct3_adjoint(&y, &mut adj_y);
            prop_assert!((dot(&dct3_x, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);
            dst2_adjoint(&y, &mut adj_y);
            prop_assert!((dot(&dst_out, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);
            dst3_adjoint(&y, &mut adj_y);
            prop_assert!((dot(&dst3_x, &y) - dot(&x, &adj_y)).abs() <= tol * norm_scale);
        }
    }

    #[test]
    fn nd_2d_separability_and_roundtrip(
        (rows, cols, data) in (
            prop::sample::select(&[1usize, 2, 3, 4, 5, 7, 8][..]),
            prop::sample::select(&[1usize, 2, 3, 4, 5, 7, 8][..]),
        ).prop_flat_map(|(r, c)| (Just(r), Just(c), complex64_vec(r * c)))
    ) {
        let total = rows * cols;
        let tol = 1e-11 * (1.0 + (total as f64).log2());
        let fwd = Fft2dPlan::<f64>::new(rows, cols, FftDirection::Forward);
        let inv = Fft2dPlan::<f64>::new(rows, cols, FftDirection::Inverse);

        let mut actual = data.clone();
        fwd.process(&mut actual);

        // Separable 1D reference: transform each row, then each column.
        let mut expected = data.clone();
        for r in 0..rows {
            let row_fft = direct_dft_f64(&expected[r * cols..(r + 1) * cols], FftDirection::Forward);
            expected[r * cols..(r + 1) * cols].copy_from_slice(&row_fft);
        }
        for c in 0..cols {
            let col: Vec<Complex64> = (0..rows).map(|r| expected[r * cols + c]).collect();
            let col_fft = direct_dft_f64(&col, FftDirection::Forward);
            for r in 0..rows {
                expected[r * cols + c] = col_fft[r];
            }
        }
        assert_c64_slices_close(&actual, &expected, tol, &format!("2d separable {rows}x{cols}"));

        inv.process(&mut actual);
        for v in &mut actual {
            *v /= total as f64;
        }
        assert_c64_slices_close(&actual, &data, tol, &format!("2d roundtrip {rows}x{cols}"));
    }

    #[test]
    fn nd_3d_separability_and_roundtrip(
        (depth, rows, cols, data) in (
            prop::sample::select(&[1usize, 2, 3, 5][..]),
            prop::sample::select(&[1usize, 2, 3, 4][..]),
            prop::sample::select(&[1usize, 2, 3, 5][..]),
        ).prop_flat_map(|(d, r, c)| (Just(d), Just(r), Just(c), complex64_vec(d * r * c)))
    ) {
        let total = depth * rows * cols;
        let plane = rows * cols;
        let tol = 1e-11 * (1.0 + (total as f64).log2());
        let fwd = Fft3dPlan::<f64>::new(depth, rows, cols, FftDirection::Forward);
        let inv = Fft3dPlan::<f64>::new(depth, rows, cols, FftDirection::Inverse);

        let mut actual = data.clone();
        fwd.process(&mut actual);

        // Separable 1D reference along cols, then rows, then depth.
        let mut expected = data.clone();
        for z in 0..depth {
            for r in 0..rows {
                let start = z * plane + r * cols;
                let row_fft = direct_dft_f64(&expected[start..start + cols], FftDirection::Forward);
                expected[start..start + cols].copy_from_slice(&row_fft);
            }
        }
        for z in 0..depth {
            for c in 0..cols {
                let col: Vec<Complex64> = (0..rows).map(|r| expected[z * plane + r * cols + c]).collect();
                let col_fft = direct_dft_f64(&col, FftDirection::Forward);
                for r in 0..rows {
                    expected[z * plane + r * cols + c] = col_fft[r];
                }
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let tube: Vec<Complex64> = (0..depth).map(|z| expected[z * plane + r * cols + c]).collect();
                let tube_fft = direct_dft_f64(&tube, FftDirection::Forward);
                for z in 0..depth {
                    expected[z * plane + r * cols + c] = tube_fft[z];
                }
            }
        }
        assert_c64_slices_close(&actual, &expected, tol, &format!("3d separable {depth}x{rows}x{cols}"));

        inv.process(&mut actual);
        for v in &mut actual {
            *v /= total as f64;
        }
        assert_c64_slices_close(&actual, &data, tol, &format!("3d roundtrip {depth}x{rows}x{cols}"));
    }

    #[test]
    fn convolution_oracle_commutativity_and_linearity(
        (a, b, c, alpha, beta) in (1usize..=20usize, 1usize..=20usize).prop_flat_map(|(n, m)| {
            (
                complex64_vec(n),
                complex64_vec(n),
                complex64_vec(m),
                -5.0_f64..5.0_f64,
                -5.0_f64..5.0_f64,
            )
        })
    ) {
        let tol = 1e-10 * (a.len() + c.len()) as f64;
        let expected = direct_linear_conv(&a, &c);
        let actual = linear_convolution(&a, &c);
        assert_c64_slices_close(&actual, &expected, tol, "linear conv oracle");

        // Commutativity: conv(a, c) == conv(c, a).
        let commuted = linear_convolution(&c, &a);
        assert_c64_slices_close(&commuted, &expected, tol, "linear conv commutativity");

        // Linearity: conv(alpha*a + beta*b, c) == alpha*conv(a, c) + beta*conv(b, c).
        let plan = LinearConvolutionPlan::<f64>::new(a.len(), c.len());
        let bc = plan.process(&b, &c);
        let combo: Vec<Complex64> = a.iter().zip(&b).map(|(&x, &y)| x * alpha + y * beta).collect();
        let actual_combo = plan.process(&combo, &c);
        let expected_combo: Vec<Complex64> = actual
            .iter()
            .zip(&bc)
            .map(|(&x, &y)| x * alpha + y * beta)
            .collect();
        assert_c64_slices_close(&actual_combo, &expected_combo, tol, "linear conv linearity");

        // Circular convolution on equal-length operands (a and b).
        let circ_expected = direct_circular_conv(&a, &b);
        let circ_actual = circular_convolution(&a, &b);
        let circ_plan = CircularConvolutionPlan::<f64>::new(a.len());
        let circ_planned = circ_plan.process(&a, &b);
        assert_c64_slices_close(&circ_actual, &circ_expected, tol, "circular conv oracle");
        assert_c64_slices_close(&circ_planned, &circ_expected, tol, "circular conv plan");
    }

    #[test]
    fn stft_cola_reconstruction_and_per_frame_parseval(
        (fft_size, hop_size, window, signal) in prop::sample::select(&[
            (1usize, 1usize, WindowFunction::Rectangular),
            (1, 1, WindowFunction::Hann),
            (1, 1, WindowFunction::Hamming),
            (1, 1, WindowFunction::Blackman),
            (8, 4, WindowFunction::Rectangular),
            (8, 2, WindowFunction::Hann),
            (16, 4, WindowFunction::Hann),
            (16, 4, WindowFunction::Hamming),
            (16, 4, WindowFunction::Blackman),
            (32, 8, WindowFunction::Hann),
            (32, 8, WindowFunction::Blackman),
        ][..]).prop_flat_map(|(fft_size, hop_size, window)| {
            let sig_len = (fft_size * 3).max(12);
            (Just(fft_size), Just(hop_size), Just(window), real64_vec(sig_len))
        })
    ) {
        let mut config = StftConfig::new(fft_size, hop_size, window);
        config.center = true;
        config.pad_end = true;
        let plan = StftPlan::<f64>::new(config);
        let spectra = plan.analyze(&signal);
        let reconstructed = plan.synthesize(&spectra, signal.len());
        assert_f64_slices_close(
            &reconstructed,
            &signal,
            1e-9,
            &format!("STFT COLA fft={fft_size} hop={hop_size} win={window:?}"),
        );

        // Per-frame Parseval check on uncentered, unpadded frames.
        let mut parseval_cfg = StftConfig::new(fft_size, hop_size, window);
        parseval_cfg.center = false;
        parseval_cfg.pad_end = false;
        let parseval_plan = StftPlan::<f64>::new(parseval_cfg);
        let frame_spectra = parseval_plan.analyze(&signal);
        let frames = parseval_plan.frame_count(signal.len());
        let spec_len = parseval_plan.spectrum_len();
        for f in 0..frames {
            let start = f * hop_size;
            let frame_slice = &signal[start..start + fft_size];
            // Reconstruct the windowed frame via a 1-frame Rectangular check or direct window formula.
            let spec = &frame_spectra[f * spec_len..(f + 1) * spec_len];
            let freq_energy: f64 = spec
                .iter()
                .enumerate()
                .map(|(bin, z)| {
                    let is_edge = bin == 0 || (fft_size % 2 == 0 && bin == fft_size / 2);
                    let weight = if is_edge { 1.0 } else { 2.0 };
                    weight * z.norm_sqr() / fft_size as f64
                })
                .sum();
            let synth_frame = RealFftPlan::<f64>::new(fft_size).inverse(spec);
            let time_energy: f64 = synth_frame.iter().map(|v| v * v).sum();
            let bound = 1e-10 * time_energy.max(1.0);
            prop_assert!(
                (freq_energy - time_energy).abs() <= bound,
                "STFT Parseval failed frame={} fft={}: freq={:e} time={:e}",
                f,
                fft_size,
                freq_energy,
                time_energy
            );
            // Sanity: rectangular window matches input frame directly.
            if window == WindowFunction::Rectangular {
                assert_f64_slices_close(&synth_frame, frame_slice, 1e-10, "STFT rect frame");
            }
        }
    }
}
