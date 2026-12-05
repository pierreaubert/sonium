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

/// Independent norm oracle: prescale by the max magnitude, then accumulate.
/// This is deliberately not the library's hypot fold or running `dlassq`
/// recurrence, so agreement cross-checks both algorithms.
fn prescaled_norm(x: &[f64]) -> f64 {
    let max = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max == 0.0 {
        return 0.0;
    }
    max * x.iter().map(|v| (v / max).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn mixed_dynamic_range_columns_match_prescaled_oracle() {
    // Length-8 columns whose entries span ~160 orders of magnitude within
    // one column. Column scales 1e140 / 1e-140 keep squared norms finite
    // (3e281 / 3e-279), exercising vec_norm_sqr away from its inf contract.
    // The second pattern is pair-rotated, hence orthogonal to the first.
    let pattern_a = [1.0, 1e-40, 2.0, 1e-80, 3.0, 1e-120, 4.0, 1e-160];
    let pattern_b = [1e-40, -1.0, 1e-80, -2.0, 1e-120, -3.0, 1e-160, -4.0];
    let columns: [Vec<f64>; 2] = [
        pattern_a.iter().map(|v| v * 1e140).collect(),
        pattern_b.iter().map(|v| v * 1e-140).collect(),
    ];

    let mut normalized: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for (index, column) in columns.iter().enumerate() {
        let oracle_norm = prescaled_norm(column);
        let norm = vector_norm(column);
        assert!(
            (norm / oracle_norm - 1.0).abs() < 1e-14,
            "vector_norm {norm:e} vs oracle {oracle_norm:e}"
        );
        let norm_sqr = f64::vec_norm_sqr(column);
        let oracle_sqr = oracle_norm * oracle_norm;
        assert!(
            (norm_sqr / oracle_sqr - 1.0).abs() < 1e-13,
            "vec_norm_sqr {norm_sqr:e} vs oracle {oracle_sqr:e}"
        );

        normalized[index] = column.iter().map(|v| v / norm).collect();
        // Reconstruction residual ||raw - norm * normalized|| / norm, with
        // the residual norm itself evaluated by the prescaled oracle.
        let residual: Vec<f64> = column
            .iter()
            .zip(&normalized[index])
            .map(|(raw, unit)| raw - norm * unit)
            .collect();
        assert!(
            prescaled_norm(&residual) / oracle_norm < 1e-14,
            "reconstruction residual too large for column {index}"
        );
    }

    for (i, a) in normalized.iter().enumerate() {
        for (j, b) in normalized.iter().enumerate() {
            let gram = inner_product(a, b);
            assert!(
                (gram - f64::from(i == j)).abs() < 1e-14,
                "Gram[{i}][{j}] = {gram:e}"
            );
        }
    }
}
