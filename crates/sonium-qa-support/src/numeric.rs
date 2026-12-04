use num_traits::{Float, Zero};
use sonium_solvers_core::ComplexField;

pub fn relative_error<T: ComplexField>(a: &[T], b: &[T]) -> T::Real
where
    T::Real: Float + Zero,
{
    if a.len() != b.len() || a.is_empty() {
        return T::Real::infinity();
    }

    let mut num_sqr = T::Real::zero();
    let mut den_sqr = T::Real::zero();
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        let diff_sqr = diff.norm_sqr();
        let reference_sqr = b[i].norm_sqr();
        if !diff_sqr.is_finite() || !reference_sqr.is_finite() {
            return T::Real::infinity();
        }
        num_sqr += diff_sqr;
        den_sqr += reference_sqr;
        if !num_sqr.is_finite() || !den_sqr.is_finite() {
            return T::Real::infinity();
        }
    }

    if den_sqr <= T::Real::epsilon() {
        if num_sqr <= T::Real::epsilon() {
            T::Real::zero()
        } else {
            T::Real::infinity()
        }
    } else {
        (num_sqr / den_sqr).sqrt()
    }
}

/// Relative L2 error for a field sampled over weighted surface elements.
///
/// `weights` are typically element areas. Invalid dimensions, non-finite
/// samples, negative weights, and a zero total weight fail closed by returning
/// infinity so a conventional `error <= tolerance` QA gate cannot pass them.
pub fn weighted_relative_l2_error<T: ComplexField>(
    computed: &[T],
    reference: &[T],
    weights: &[T::Real],
) -> T::Real
where
    T::Real: Float + Zero,
{
    if computed.len() != reference.len() || computed.len() != weights.len() || computed.is_empty() {
        return T::Real::infinity();
    }

    let mut numerator = T::Real::zero();
    let mut denominator = T::Real::zero();
    let mut total_weight = T::Real::zero();
    for i in 0..computed.len() {
        let weight = weights[i];
        let difference_sqr = (computed[i] - reference[i]).norm_sqr();
        let reference_sqr = reference[i].norm_sqr();
        if !weight.is_finite()
            || weight < T::Real::zero()
            || !difference_sqr.is_finite()
            || !reference_sqr.is_finite()
        {
            return T::Real::infinity();
        }

        numerator += weight * difference_sqr;
        denominator += weight * reference_sqr;
        total_weight += weight;
        if !numerator.is_finite() || !denominator.is_finite() || !total_weight.is_finite() {
            return T::Real::infinity();
        }
    }

    if total_weight <= T::Real::epsilon() {
        return T::Real::infinity();
    }
    if denominator <= T::Real::epsilon() {
        if numerator <= T::Real::epsilon() {
            T::Real::zero()
        } else {
            T::Real::infinity()
        }
    } else {
        (numerator / denominator).sqrt()
    }
}
pub fn l2_norm<T: ComplexField>(a: &[T]) -> T::Real
where
    T::Real: Float + Zero,
{
    let mut sum = T::Real::zero();
    for i in 0..a.len() {
        sum += a[i].norm_sqr();
    }
    sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_error_zero_reference_zero_computed_is_zero() {
        let a = vec![0.0, 0.0];
        let b = vec![0.0, 0.0];
        let err: f64 = relative_error(&a, &b);
        assert_eq!(err, 0.0);
    }

    #[test]
    fn relative_error_zero_reference_nonzero_computed_is_infinite() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 0.0];
        let err: f64 = relative_error(&a, &b);
        assert!(err.is_infinite());
    }

    #[test]
    fn relative_error_rejects_mismatched_lengths() {
        let err: f64 = relative_error(&[1.0], &[1.0, 2.0]);
        assert!(err.is_infinite());
    }

    #[test]
    fn relative_error_rejects_nonfinite_samples() {
        let nan_err: f64 = relative_error(&[f64::NAN], &[1.0]);
        let infinite_err: f64 = relative_error(&[1.0], &[f64::INFINITY]);
        assert!(nan_err.is_infinite());
        assert!(infinite_err.is_infinite());
    }

    #[test]
    fn weighted_relative_l2_error_uses_surface_weights() {
        use num_complex::Complex64;

        let computed = [Complex64::new(2.0, 0.0), Complex64::new(1.0, 0.0)];
        let reference = [Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)];
        let weights = [4.0, 1.0];
        let err = weighted_relative_l2_error(&computed, &reference, &weights);

        assert!((err - 0.8_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn weighted_relative_l2_error_rejects_invalid_inputs() {
        use num_complex::Complex64;

        let values = [Complex64::new(1.0, 0.0)];
        assert!(weighted_relative_l2_error(&values, &values, &[]).is_infinite());
        assert!(weighted_relative_l2_error(&values, &values, &[-1.0]).is_infinite());
        assert!(weighted_relative_l2_error(&values, &values, &[f64::NAN]).is_infinite());
    }
}
