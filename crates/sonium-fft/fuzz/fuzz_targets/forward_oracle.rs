use num_complex::Complex64;
use std::f64::consts::TAU;

pub fn assert_close(actual: Complex64, expected: Complex64, n: usize) {
    let tolerance = 2e-12 * (1.0 + (n as f64).log2()) * expected.norm().max(1.0);
    assert!(
        (actual - expected).norm() <= tolerance,
        "n={n}: actual={actual:?}, expected={expected:?}, tolerance={tolerance:e}"
    );
}

/// Compare all short spectra and selected bins of longer spectra to a DFT.
pub fn assert_forward(input: &[Complex64], output: &[Complex64]) {
    let n = input.len();
    assert_eq!(n, output.len());
    let direct_bin = |k: usize| {
        let expected: Complex64 = input
            .iter()
            .enumerate()
            .map(|(j, value)| {
                // Reduce the exact integer phase index before conversion so
                // a bin near the end of the spectrum keeps full precision.
                let angle = -TAU * ((j * k) % n) as f64 / n as f64;
                value * Complex64::from_polar(1.0, angle)
            })
            .sum();
        assert_close(output[k], expected, n);
    };
    if n <= 32 {
        (0..n).for_each(direct_bin);
    } else {
        [0, 1, n / 3, n / 2, n - 1].into_iter().for_each(direct_bin);
    }
}
