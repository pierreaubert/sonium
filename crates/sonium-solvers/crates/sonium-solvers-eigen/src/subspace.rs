//! Invariant-subspace comparison for clustered and repeated modes.
//!
//! Eigenvector-by-eigenvector comparison is misleading for degenerate or
//! tightly clustered spectra: any orthonormal basis of the invariant subspace
//! is a valid answer, and signs are arbitrary. These helpers compare
//! subspaces through their orthogonal projectors instead of pairing
//! individual vectors.
//!
//! Both helpers use the Euclidean inner product. For a generalized problem
//! `K x = lambda M x`, principal angles must be measured in the `M` inner
//! product instead: transform every column by a square root of `M`
//! (`y = L^T x` for a Cholesky factorization `M = L L^T`, or elementwise
//! `sqrt(m_i)` scaling for diagonal mass) and pass the
//! transformed columns here. Euclidean angles of the transformed columns are
//! exactly the `M`-angles of the originals. Passing raw generalized modes
//! without this transform silently measures the wrong angles whenever `M`
//! is far from a scalar multiple of the identity.

// Rust guideline compliant 2026-10-09

use sonium_solvers_core::traits::SolverError;

/// Orthonormalize `columns` with twice-repeated modified Gram-Schmidt.
///
/// Zero columns are dropped. Each other column is normalized before projection,
/// so `drop_tolerance` is relative to the norm of that individual input column.
///
/// # Errors
///
/// Returns [`SolverError`] when the input is empty or ragged, contains
/// non-finite entries, uses an invalid tolerance, or is entirely
/// rank-deficient below the tolerance. Also returns an error if the resulting
/// basis fails the orthonormality check.
pub fn orthonormal_basis(
    columns: &[Vec<f64>],
    drop_tolerance: f64,
) -> Result<Vec<Vec<f64>>, SolverError> {
    if columns.is_empty() {
        return Err(SolverError::OperationFailed {
            operation: "subspace orthonormalization",
            reason: "at least one column is required".to_string(),
        });
    }
    if !drop_tolerance.is_finite() || drop_tolerance < 0.0 {
        return Err(SolverError::OperationFailed {
            operation: "subspace orthonormalization",
            reason: "drop tolerance must be finite and non-negative".to_string(),
        });
    }
    let dimension = columns[0].len();
    if dimension == 0 {
        return Err(SolverError::OperationFailed {
            operation: "subspace orthonormalization",
            reason: "columns must be non-empty".to_string(),
        });
    }
    for (index, column) in columns.iter().enumerate() {
        if column.len() != dimension {
            return Err(SolverError::DimensionMismatch {
                expected: dimension,
                got: column.len(),
            });
        }
        if !column.iter().all(|value| value.is_finite()) {
            return Err(SolverError::OperationFailed {
                operation: "subspace orthonormalization",
                reason: format!("column {index} contains non-finite entries"),
            });
        }
    }

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(columns.len().min(dimension));
    for column in columns {
        if basis.len() == dimension {
            break;
        }
        let mut residual = column.clone();
        if !normalize(&mut residual, 0.0) {
            continue;
        }
        for _ in 0..2 {
            for kept in &basis {
                let projection = dot(kept, &residual);
                for (r, &q) in residual.iter_mut().zip(kept.iter()) {
                    *r -= projection * q;
                }
            }
        }
        if normalize(&mut residual, drop_tolerance) {
            basis.push(residual);
        }
    }
    if basis.is_empty() {
        return Err(SolverError::OperationFailed {
            operation: "subspace orthonormalization",
            reason: "all columns are numerically dependent below the drop tolerance".to_string(),
        });
    }
    // Allow rounding error from normalization and length-dimension dot products.
    let gram_tolerance = 8.0 * dimension as f64 * f64::EPSILON;
    for (index, column) in basis.iter().enumerate() {
        if (dot(column, column) - 1.0).abs() > gram_tolerance
            || basis[..index]
                .iter()
                .any(|kept| dot(column, kept).abs() > gram_tolerance)
        {
            return Err(SolverError::OperationFailed {
                operation: "subspace orthonormalization",
                reason: "normalized basis is not numerically orthonormal".to_string(),
            });
        }
    }
    Ok(basis)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn normalize(column: &mut [f64], minimum_norm: f64) -> bool {
    let scale = column.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return false;
    }
    for value in &mut *column {
        *value /= scale;
    }
    let scaled_norm = dot(column, column).sqrt();
    if scaled_norm <= minimum_norm / scale {
        return false;
    }
    for value in column {
        *value /= scaled_norm;
    }
    true
}

/// Root-mean-square sine of the principal angles between two subspaces.
///
/// Both column sets are orthonormalized internally, so raw eigenvector
/// output (arbitrary scale, sign, and in-subspace rotation) is accepted
/// directly. The distance is 0 for identical subspaces and 1 when every
/// principal angle is 90 degrees.
///
/// Angles are Euclidean. For generalized modes of `K x = lambda M x`, apply
/// `M^{1/2}` to every column first (see the module-level note); otherwise
/// the returned value measures Euclidean angles of `M`-modes, which are not
/// the physically meaningful principal angles.
///
/// # Errors
///
/// Returns [`SolverError`] when the two sets span different ambient
/// dimensions, hold different numbers of vectors, or are numerically
/// rank-deficient.
pub fn subspace_distance(
    a_columns: &[Vec<f64>],
    b_columns: &[Vec<f64>],
) -> Result<f64, SolverError> {
    if a_columns.len() != b_columns.len() {
        return Err(SolverError::DimensionMismatch {
            expected: a_columns.len(),
            got: b_columns.len(),
        });
    }
    // Discard directions with at most this fraction of their original norm
    // left after projection. The distance requires both inputs to retain rank.
    const RELATIVE_RANK_TOLERANCE: f64 = 1.0e-12;
    let basis_a = orthonormal_basis(a_columns, RELATIVE_RANK_TOLERANCE)?;
    let basis_b = orthonormal_basis(b_columns, RELATIVE_RANK_TOLERANCE)?;
    if basis_a[0].len() != basis_b[0].len() {
        return Err(SolverError::DimensionMismatch {
            expected: basis_a[0].len(),
            got: basis_b[0].len(),
        });
    }
    if basis_a.len() != a_columns.len() || basis_b.len() != b_columns.len() {
        return Err(SolverError::OperationFailed {
            operation: "subspace distance",
            reason: "inputs are numerically rank-deficient".to_string(),
        });
    }
    let count = basis_a.len();
    // The Frobenius norm of (I - A A^T) B gives the sum of squared sines
    // without subtracting two nearly equal squared norms for small angles.
    let mut residual = vec![0.0; basis_b[0].len()];
    let mut squared_sines = 0.0;
    for column_b in &basis_b {
        residual.copy_from_slice(column_b);
        for column_a in &basis_a {
            let projection = dot(column_a, column_b);
            for (value, &component) in residual.iter_mut().zip(column_a) {
                *value -= projection * component;
            }
        }
        squared_sines += dot(&residual, &residual);
    }
    Ok((squared_sines / count as f64).sqrt().min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_basis_of_same_subspace_has_zero_distance() {
        let angle = 0.7f64;
        let (sin, cos) = angle.sin_cos();
        let canonical = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let rotated = [vec![cos, sin, 0.0], vec![-sin, cos, 0.0]];
        let distance = subspace_distance(&canonical, &rotated).expect("valid");
        assert!(distance < 1.0e-14, "distance = {distance}");
        // Scaling and in-subspace mixing must not matter either.
        let scaled = [vec![3.0, 0.0, 0.0], vec![1.0, -2.0, 0.0]];
        let distance = subspace_distance(&canonical, &scaled).expect("valid");
        assert!(distance < 1.0e-14, "distance = {distance}");
    }

    #[test]
    fn distance_matches_sine_of_principal_angle() {
        for degrees in [0.0f64, 15.0, 30.0, 45.0, 60.0, 90.0] {
            let theta = degrees.to_radians();
            let distance = subspace_distance(&[vec![1.0, 0.0]], &[vec![theta.cos(), theta.sin()]])
                .expect("valid");
            assert!(
                (distance - theta.sin()).abs() < 1.0e-12,
                "degrees = {degrees}, distance = {distance}"
            );
        }
    }

    #[test]
    fn common_column_scaling_preserves_distance() {
        for scale in [f64::from_bits(1), 1.0e-200, 1.0e200, f64::MAX] {
            let basis = [vec![scale, -scale, 0.0]];
            let reference = [vec![1.0, -1.0, 0.0]];
            assert!(subspace_distance(&basis, &basis).expect("valid") < 1.0e-14);
            assert!(subspace_distance(&reference, &basis).expect("valid") < 1.0e-14);
        }
    }

    #[test]
    fn mixed_column_scaling_preserves_small_principal_angle() {
        let base = [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let theta = 1.0e-9_f64;
        let (sin, cos) = theta.sin_cos();
        let tilted = [
            vec![-1.0e200, 0.0, 0.0],
            vec![0.0, cos * 1.0e-200, sin * 1.0e-200],
        ];
        let distance = subspace_distance(&base, &tilted).expect("valid");
        assert!((distance - sin / 2.0_f64.sqrt()).abs() < 1.0e-15);
    }

    #[test]
    fn numerical_rank_uses_each_columns_relative_residual() {
        let dependent = [vec![1.0e-200, 0.0], vec![1.0e200, 1.0e187]];
        assert_eq!(
            orthonormal_basis(&dependent, 1.0e-12).expect("basis").len(),
            1
        );
        assert!(subspace_distance(&dependent, &dependent).is_err());

        let independent = [vec![1.0e-200, 0.0], vec![1.0e200, 1.0e189]];
        assert_eq!(
            orthonormal_basis(&independent, 1.0e-12)
                .expect("basis")
                .len(),
            2
        );
        assert!(subspace_distance(&independent, &independent).expect("valid") < 1.0e-14);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(subspace_distance(&[], &[]).is_err());
        assert!(subspace_distance(&[vec![1.0]], &[vec![1.0], vec![0.0]]).is_err());
        assert!(subspace_distance(&[vec![1.0, 0.0]], &[vec![f64::NAN, 0.0]]).is_err());
        assert!(subspace_distance(&[vec![1.0, 0.0]], &[vec![1.0]]).is_err());
        assert!(orthonormal_basis(&[vec![1.0, 0.0], vec![2.0, 0.0]], 1.0e-12).is_ok());
        assert!(subspace_distance(&[vec![1.0, 0.0]], &[vec![1.0, 0.0], vec![0.0, 1.0]]).is_err());
    }
}
