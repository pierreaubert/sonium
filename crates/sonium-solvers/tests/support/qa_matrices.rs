use num_traits::{Float, FromPrimitive, Zero};
use rand::Rng;
use sonium_qa_support::numeric::l2_norm;
use sonium_solvers::{ComplexField, CsrBuilder, CsrMatrix};
use std::f64::consts::PI;
pub fn residual_norm<T: ComplexField>(mat: &CsrMatrix<T>, x: &[T], b: &[T]) -> T::Real
where
    T::Real: Float + Zero,
{
    let ax = mat.matvec(x);
    let mut sum = T::Real::zero();
    for i in 0..b.len() {
        let diff = ax[i] - b[i];
        sum += diff.norm_sqr();
    }
    sum.sqrt()
}

pub fn relative_residual_norm<T: ComplexField>(mat: &CsrMatrix<T>, x: &[T], b: &[T]) -> T::Real
where
    T::Real: Float + Zero,
{
    let residual = residual_norm(mat, x, b);
    let rhs_norm = l2_norm(b);

    if rhs_norm <= T::Real::epsilon() {
        if residual <= T::Real::epsilon() {
            T::Real::zero()
        } else {
            T::Real::infinity()
        }
    } else {
        residual / rhs_norm
    }
}

pub fn check_symmetry<T>(mat: &CsrMatrix<T>) -> bool
where
    T: ComplexField + PartialEq,
    T::Real: Zero + FromPrimitive,
{
    let n = mat.num_rows;
    if n != mat.num_cols {
        return false;
    }
    let eps: T::Real = T::Real::from_f64(1e-10).unwrap_or(T::Real::zero());
    for i in 0..n {
        for j in 0..n {
            let diff = mat.get(i, j) - mat.get(j, i);
            let norm_diff = diff.norm_sqr();
            if norm_diff > eps * eps {
                return false;
            }
        }
    }
    true
}

pub fn check_spd<T>(mat: &CsrMatrix<T>) -> bool
where
    T: ComplexField,
    T::Real: Float + Zero,
{
    // Necessary screening check only: true SPD validation requires Cholesky or
    // an equivalent factorization. This helper intentionally stays cheap for QA
    // smoke tests.
    let n = mat.num_rows;
    if n != mat.num_cols {
        return false;
    }
    for i in 0..n {
        if mat.get(i, i).re() <= T::Real::zero() {
            return false;
        }
    }
    check_symmetry(mat)
}

pub fn tridiagonal_matrix(n: usize, diag: f64, off_diag: f64) -> CsrMatrix<f64> {
    let mut builder = CsrBuilder::new(n, n);
    for i in 0..n {
        let mut entries = vec![(i, diag)];
        if i > 0 {
            entries.push((i - 1, off_diag));
        }
        if i < n - 1 {
            entries.push((i + 1, off_diag));
        }
        builder.add_row_entries(entries.into_iter());
    }
    builder.finish()
}

pub fn spd_tridiagonal(n: usize) -> CsrMatrix<f64> {
    tridiagonal_matrix(n, 2.0, -1.0)
}

pub fn generate_rhs(n: usize, seed: u64) -> Vec<f64> {
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut b = vec![0.0; n];
    for i in 0..n {
        b[i] = rng.random();
    }
    b
}

pub fn analytical_1d_laplacian_eigenvalues(n: usize) -> Vec<f64> {
    (1..=n)
        .map(|k| 2.0 - 2.0 * (PI * k as f64 / (n + 1) as f64).cos())
        .collect()
}

pub fn analytical_1d_laplacian_eigenvector(k: usize, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for i in 0..n {
        let x = (i + 1) as f64 * PI / (n + 1) as f64;
        v[i] = (k as f64 * x).sin();
    }
    let norm: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    for i in 0..n {
        v[i] /= norm;
    }
    v
}
