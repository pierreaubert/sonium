// Rust guideline compliant 2026-10-09

use crate::autodiff::tensor::NdArray;
use num_complex::Complex;

/// Cached coefficient set for a [`Biquad`](super::Biquad) module (computed in `f64`).
#[derive(Debug, Clone)]
pub(super) struct BiquadCoeffCache {
    pub(super) b: NdArray<Complex<f64>>,
    pub(super) a: NdArray<Complex<f64>>,
    pub(super) db_dparam: NdArray<f64>,
    pub(super) da_dparam: NdArray<f64>,
}

/// Cached coefficient set for a [`ParallelBiquad`](super::ParallelBiquad) module (computed in `f64`).
#[derive(Debug, Clone)]
pub(super) struct ParallelBiquadCoeffCache {
    pub(super) b: NdArray<Complex<f64>>,
    pub(super) a: NdArray<Complex<f64>>,
    pub(super) db_dparam: NdArray<f64>,
    pub(super) da_dparam: NdArray<f64>,
}
