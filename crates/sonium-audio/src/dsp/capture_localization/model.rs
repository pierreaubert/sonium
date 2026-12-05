use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_direct::cholesky_factorize;

use super::consts::MIN_MODEL_DISTANCE_M;

/// Euclidean model distance; callers treat values at/below
/// [`MIN_MODEL_DISTANCE_M`] (and NaN) as collapsed.
pub(super) fn model_distance(position: &[f64; 3], mic: &[f64; 3]) -> f64 {
    let dx = position[0] - mic[0];
    let dy = position[1] - mic[1];
    let dz = position[2] - mic[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Unit Jacobian row (source-to-microphone direction). `None` on collapse.
pub(super) fn unit_jacobian(position: &[f64; 3], mic: &[f64; 3]) -> Option<[f64; 3]> {
    let distance = model_distance(position, mic);
    if distance.is_nan() || distance <= MIN_MODEL_DISTANCE_M {
        return None;
    }
    Some([
        (position[0] - mic[0]) / distance,
        (position[1] - mic[1]) / distance,
        (position[2] - mic[2]) / distance,
    ])
}

pub(super) fn norm(point: [f64; 3]) -> f64 {
    point[0].hypot(point[1]).hypot(point[2])
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Marginal variances from independent solves against the normal matrix.
pub(super) fn inverse_diagonal(normal: &DenseMatrix<f64>) -> Option<Vec<f64>> {
    let factor = cholesky_factorize(normal).ok()?;
    let mut basis = vec![0.0; normal.nrows()];
    let mut column = basis.clone();
    let mut diagonal = Vec::with_capacity(basis.len());
    for axis in 0..basis.len() {
        basis[axis] = 1.0;
        factor.solve_into(&basis, &mut column).ok()?;
        diagonal.push(column[axis]);
        basis[axis] = 0.0;
    }
    Some(diagonal)
}
