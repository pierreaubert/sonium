use num_traits::{Float, NumCast, ToPrimitive, Zero};
use sonium_solvers_core::ComplexField;

/// Accumulates a sum of squares in units of 2^(2 * exponent).
#[derive(Default)]
struct ScaledSquares {
    exponent: i32,
    sum: f64,
}

impl ScaledSquares {
    fn add(&mut self, component: f64, weight_fraction: f64, weight_exponent: i32) {
        if component == 0.0 {
            return;
        }
        let (fraction, exponent) = libm::frexp(component);
        let exponent = exponent + weight_exponent;
        let mut term = fraction * weight_fraction;
        if self.sum == 0.0 {
            self.exponent = exponent;
        } else if exponent > self.exponent {
            self.sum = libm::scalbn(self.sum, 2 * (self.exponent - exponent));
            self.exponent = exponent;
        } else {
            term = libm::scalbn(term, exponent - self.exponent);
        }
        self.sum += term * term;
    }
}

/// Returns the L2 error relative to the reference field.
///
/// Empty, mismatched or non-finite inputs return infinity. Against an exactly
/// zero reference, the result is zero for an exact match and infinity otherwise.
pub fn relative_error<T: ComplexField>(a: &[T], b: &[T]) -> T::Real {
    relative_l2(a, b, std::iter::repeat(1.0))
}

/// Returns the relative L2 error for a field sampled over weighted surface elements.
///
/// Invalid dimensions, non-finite samples, negative weights and all-zero weights
/// return infinity. A zero reference norm requires an exact weighted match.
pub fn weighted_relative_l2_error<T: ComplexField>(
    computed: &[T],
    reference: &[T],
    weights: &[T::Real],
) -> T::Real {
    if weights.len() != computed.len() {
        return T::Real::infinity();
    }
    relative_l2(
        computed,
        reference,
        weights.iter().map(|w| w.to_f64().unwrap_or(f64::NAN)),
    )
}

fn relative_l2<T: ComplexField>(
    computed: &[T],
    reference: &[T],
    weights: impl Iterator<Item = f64>,
) -> T::Real {
    if computed.len() != reference.len() {
        return T::Real::infinity();
    }
    let mut numerator = ScaledSquares::default();
    let mut denominator = ScaledSquares::default();
    let mut positive_weight = false;
    for ((a, b), weight) in computed.iter().zip(reference).zip(weights) {
        if !weight.is_finite() || weight < 0.0 {
            return T::Real::infinity();
        }
        positive_weight |= weight > 0.0;
        let (fraction, exponent) = libm::frexp(weight.sqrt());
        for (a, b) in [(a.re(), b.re()), (a.im(), b.im())] {
            let (a, b) = (
                a.to_f64().unwrap_or(f64::NAN),
                b.to_f64().unwrap_or(f64::NAN),
            );
            if !a.is_finite() || !b.is_finite() {
                return T::Real::infinity();
            }
            if weight == 0.0 {
                continue;
            }
            denominator.add(b, fraction, exponent);
            let difference = a - b;
            if difference.is_finite() {
                numerator.add(difference, fraction, exponent);
            } else {
                numerator.add(0.5 * a - 0.5 * b, fraction, exponent + 1);
            }
        }
    }
    if !positive_weight || (denominator.sum == 0.0 && numerator.sum != 0.0) {
        return T::Real::infinity();
    }
    if numerator.sum == 0.0 {
        return T::Real::zero();
    }
    NumCast::from(libm::scalbn(
        (numerator.sum / denominator.sum).sqrt(),
        numerator.exponent - denominator.exponent,
    ))
    .unwrap_or_else(T::Real::infinity)
}

pub fn l2_norm<T: ComplexField>(a: &[T]) -> T::Real {
    a.iter()
        .fold(T::Real::zero(), |norm, value| norm.hypot(value.norm()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_norms_cover_the_floating_point_range() {
        for value in [f64::from_bits(1), 1e-200, 1e-9, 1e200, f64::MAX] {
            assert_eq!(relative_error(&[0.0], &[value]), 1.0);
            assert_eq!(relative_error(&[-value], &[value]), 2.0);
            for weight in [f64::from_bits(1), 1.0, f64::MAX] {
                assert_eq!(weighted_relative_l2_error(&[0.0], &[value], &[weight]), 1.0);
            }
        }
        for scale in [1e-300, 1.0, 1e300] {
            let error =
                weighted_relative_l2_error(&[0.0_f64, 2.0], &[2.0, 2.0], &[scale, 3.0 * scale]);
            assert!((error - 0.5_f64).abs() < 1e-15);
        }
        assert_eq!(relative_error(&[0.0_f32], &[1e-30_f32]), 1.0);
        assert!(weighted_relative_l2_error(&[0.0_f64], &[1.0], &[0.0]).is_infinite());
        assert_eq!(
            weighted_relative_l2_error(&[10.0, 0.0], &[1.0, 0.0], &[0.0, 1.0]),
            0.0
        );
        assert!((l2_norm(&[3e200_f64, 4e200]) / 5e200 - 1.0).abs() <= f64::EPSILON);
    }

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
