//! LibFuzzer target exercising real FFT, DCT/DST, ND FFT, convolution, and STFT.

// Rust guideline compliant 2026-10-09

#![no_main]

use libfuzzer_sys::fuzz_target;
use num_complex::Complex64;
use sonium_fft::{
    CircularConvolutionPlan, DctPlan, DstPlan, Fft2dPlan, Fft3dPlan, FftDirection,
    LinearConvolutionPlan, RealFftPlan, StftConfig, StftPlan, WindowFunction,
};

fn decode_real(payload: &[u8], len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| f64::from(payload[i % payload.len()]) / 127.5 - 1.0)
        .collect()
}

fn decode_complex(payload: &[u8], len: usize) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            let re = f64::from(payload[(2 * i) % payload.len()]) / 127.5 - 1.0;
            let im = f64::from(payload[(2 * i + 1) % payload.len()]) / 127.5 - 1.0;
            Complex64::new(re, im)
        })
        .collect()
}

fuzz_target!(|bytes: &[u8]| {
    let [family, size_byte, aux_byte, payload @ ..] = bytes else {
        return;
    };
    if payload.is_empty() {
        return;
    }

    match family % 5 {
        0 => {
            // Real FFT (even and odd lengths 1..=128).
            let n = 1 + usize::from(*size_byte % 128);
            let input = decode_real(payload, n);
            let plan = RealFftPlan::<f64>::new(n);
            let mut spec = vec![Complex64::ZERO; plan.spectrum_len()];
            let mut scratch = vec![Complex64::new(f64::NAN, f64::NAN); plan.scratch_len()];
            plan.forward_with_scratch(&input, &mut spec, &mut scratch);
            assert_eq!(spec[0].im, 0.0);
            if n % 2 == 0 {
                assert_eq!(spec[n / 2].im, 0.0);
            }
            let mut recovered = vec![0.0; n];
            plan.inverse_with_scratch(&spec, &mut recovered, &mut scratch);
            let tol = 1e-10 * (1.0 + n as f64);
            for (&a, &e) in recovered.iter().zip(&input) {
                assert!((a - e).abs() <= tol);
            }
        }
        1 => {
            // DCT-II/III and DST-II/III across direct and FFT-backed sizes.
            let n = usize::from(*size_byte % 96);
            let input = decode_real(payload, n);
            let dct = DctPlan::<f64>::new(n);
            let dst = DstPlan::<f64>::new(n);
            let mut fwd = vec![0.0; n];
            let mut rec = vec![0.0; n];
            dct.forward(&input, &mut fwd);
            dct.inverse(&fwd, &mut rec);
            let tol = 1e-9 * (1.0 + n as f64);
            for (&a, &e) in rec.iter().zip(&input) {
                assert!((a - e).abs() <= tol);
            }
            dst.forward(&input, &mut fwd);
            dst.inverse(&fwd, &mut rec);
            for (&a, &e) in rec.iter().zip(&input) {
                assert!((a - e).abs() <= tol);
            }
        }
        2 => {
            // 2D and 3D ND FFT round-trip.
            let rows = 1 + usize::from(*size_byte % 12);
            let cols = 1 + usize::from(*aux_byte % 12);
            let data = decode_complex(payload, rows * cols);
            let fwd = Fft2dPlan::<f64>::new(rows, cols, FftDirection::Forward);
            let inv = Fft2dPlan::<f64>::new(rows, cols, FftDirection::Inverse);
            let mut buf = data.clone();
            let mut scratch =
                vec![Complex64::new(f64::NAN, f64::NAN); fwd.scratch_len().max(inv.scratch_len())];
            fwd.process_with_scratch(&mut buf, &mut scratch);
            inv.process_with_scratch(&mut buf, &mut scratch);
            let total = (rows * cols) as f64;
            let tol = 1e-10 * (1.0 + total);
            for (&a, &e) in buf.iter().zip(&data) {
                assert!((a / total - e).norm() <= tol);
            }

            let d3 = 1 + (rows % 4);
            let r3 = 1 + (cols % 4);
            let c3 = 1 + (usize::from(payload[0]) % 4);
            let data3 = decode_complex(payload, d3 * r3 * c3);
            let fwd3 = Fft3dPlan::<f64>::new(d3, r3, c3, FftDirection::Forward);
            let inv3 = Fft3dPlan::<f64>::new(d3, r3, c3, FftDirection::Inverse);
            let mut buf3 = data3.clone();
            fwd3.process(&mut buf3);
            inv3.process(&mut buf3);
            let total3 = (d3 * r3 * c3) as f64;
            for (&a, &e) in buf3.iter().zip(&data3) {
                assert!((a / total3 - e).norm() <= 1e-10 * (1.0 + total3));
            }
        }
        3 => {
            // Linear and circular convolution.
            let lhs_len = 1 + usize::from(*size_byte % 32);
            let rhs_len = 1 + usize::from(*aux_byte % 32);
            let lhs = decode_complex(payload, lhs_len);
            let rhs = decode_complex(payload, rhs_len);
            let plan = LinearConvolutionPlan::<f64>::new(lhs_len, rhs_len);
            let mut out = vec![Complex64::ZERO; plan.output_len()];
            let mut scratch = vec![Complex64::new(f64::NAN, f64::NAN); plan.scratch_len()];
            plan.try_process_with_scratch(&lhs, &rhs, &mut out, &mut scratch)
                .expect("finite decoded inputs");
            let mut direct = vec![Complex64::ZERO; lhs_len + rhs_len - 1];
            for (i, &a) in lhs.iter().enumerate() {
                for (j, &b) in rhs.iter().enumerate() {
                    direct[i + j] += a * b;
                }
            }
            let tol = 1e-10 * (lhs_len + rhs_len) as f64;
            for (&a, &e) in out.iter().zip(&direct) {
                assert!((a - e).norm() <= tol);
            }

            let rhs_same = decode_complex(payload, lhs_len);
            let circ = CircularConvolutionPlan::<f64>::new(lhs_len);
            let circ_out = circ.process(&lhs, &rhs_same);
            assert_eq!(circ_out.len(), lhs_len);
        }
        _ => {
            // STFT / ISTFT round-trip across windows.
            let fft_size = 1usize << (usize::from(*size_byte % 5) + 1); // 2, 4, 8, 16, 32
            let hop_size = (fft_size / 4).max(1);
            let window = match aux_byte % 4 {
                0 => WindowFunction::Rectangular,
                1 => WindowFunction::Hann,
                2 => WindowFunction::Hamming,
                _ => WindowFunction::Blackman,
            };
            let mut config = StftConfig::new(fft_size, hop_size, window);
            config.center = true;
            config.pad_end = true;
            let plan = StftPlan::<f64>::new(config);
            let sig_len = usize::from(payload[0] % 64);
            let signal = decode_real(payload, sig_len);
            let spectra = plan.analyze(&signal);
            let reconstructed = plan.synthesize(&spectra, sig_len);
            assert_eq!(reconstructed.len(), sig_len);
            for (&a, &e) in reconstructed.iter().zip(&signal) {
                assert!((a - e).abs() <= 1e-9);
            }
        }
    }
});
