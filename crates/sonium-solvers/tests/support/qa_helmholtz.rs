use num_complex::Complex64;
use sonium_solvers::{CsrBuilder, CsrMatrix};
pub fn helmholtz_1d_matrix(n: usize, k: f64) -> CsrMatrix<Complex64> {
    let h = 1.0 / (n as f64);
    let h2 = h * h;

    let mut builder = CsrBuilder::new(n, n);
    for i in 0..n {
        let mut entries = vec![(i, Complex64::new(2.0 / h2 - k * k, 0.0))];
        if i > 0 {
            entries.push((i - 1, Complex64::new(-1.0 / h2, 0.0)));
        }
        if i < n - 1 {
            entries.push((i + 1, Complex64::new(-1.0 / h2, 0.0)));
        }
        builder.add_row_entries(entries.into_iter());
    }
    builder.finish()
}

pub fn analytical_1d_helmholtz(n: usize, k: f64) -> Vec<Complex64> {
    let h = 1.0 / (n as f64);
    let mut u = vec![Complex64::new(0.0, 0.0); n];
    for i in 0..n {
        let x = (i as f64 + 0.5) * h;
        u[i] = Complex64::new((k * x).cos(), (k * x).sin());
    }
    u
}
