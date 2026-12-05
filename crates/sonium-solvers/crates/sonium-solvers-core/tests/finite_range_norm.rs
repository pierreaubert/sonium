use half::f16;
use num_complex::{Complex32, Complex64};
use sonium_solvers_core::blas_helpers::{inner_product, vector_norm};
use sonium_solvers_core::traits::ComplexField;

/// The checked wrappers across the solvers stack validate vectors with
/// `value.norm().is_finite()`. That check must accept every finite scalar,
/// including top-of-range magnitudes where a naive `sqrt(re*re + im*im)`
/// would overflow to infinity and raise a false positive.
#[test]
fn top_of_range_finite_scalars_pass_norm_finiteness() {
    assert!(f64::MAX.norm().is_finite());
    assert!(f32::MAX.norm().is_finite());
    assert!(f16::MAX.norm().is_finite());

    // Magnitudes above sqrt(MAX) where squaring first would overflow.
    assert!(1.0e200f64.norm().is_finite());
    assert!(1.0e30f32.norm().is_finite());
    assert!(Complex64::new(1.0e200, -1.0e200).norm().is_finite());
    assert!(Complex32::new(1.0e30, 1.0e30).norm().is_finite());
    assert!(Complex64::new(f64::MAX, 0.0).norm().is_finite());
}

#[test]
fn genuinely_non_finite_scalars_fail_norm_finiteness() {
    assert!(!f64::INFINITY.norm().is_finite());
    assert!(!f64::NAN.norm().is_finite());
    assert!(!f32::NEG_INFINITY.norm().is_finite());
    assert!(!Complex64::new(1.0, f64::INFINITY).norm().is_finite());
    assert!(!Complex64::new(f64::NAN, 0.0).norm().is_finite());
    assert!(!Complex32::new(0.0, f32::NAN).norm().is_finite());
    assert!(!f16::INFINITY.norm().is_finite());
}

#[test]
fn independent_extreme_scale_columns_normalize_to_an_orthonormal_block() {
    let large = 1.0e200;
    let small = 1.0e-200;
    let raw = [
        [Complex64::new(large, large), Complex64::new(large, -large)],
        [Complex64::new(small, small), Complex64::new(-small, small)],
    ];
    let mut normalized = raw;
    for (index, column) in normalized.iter_mut().enumerate() {
        let norm = vector_norm(column);
        let scale = if index == 0 { large } else { small };
        // The four real components have unit absolute value after scaling.
        let expected_norm = scale * 2.0;
        assert!((norm / expected_norm - 1.0).abs() < 1.0e-14);
        for (value, original) in column.iter_mut().zip(raw[index]) {
            *value = Complex64::new(original.re / norm, original.im / norm);
            let oracle = Complex64::new(original.re / scale, original.im / scale) * 0.5;
            assert!((*value - oracle).norm() < 1.0e-14);
        }
    }
    for (i, a) in normalized.iter().enumerate() {
        for (j, b) in normalized.iter().enumerate() {
            assert!((inner_product(a, b) - f64::from(i == j)).norm() < 1.0e-14);
        }
    }
}
