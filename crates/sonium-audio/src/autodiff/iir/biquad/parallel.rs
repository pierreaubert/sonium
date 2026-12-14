// Rust guideline compliant 2026-10-09

use crate::autodiff::error::AutodiffError;
use crate::autodiff::module::Scalar;
use crate::autodiff::tensor::NdArray;

pub(super) fn parallel_biquad_param_view<T: Scalar>(
    param: &NdArray<T>,
    expected_sections: usize,
    expected_params: usize,
) -> Result<&NdArray<T>, AutodiffError> {
    let shape = param.shape();
    if shape.len() != 3 {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected 3-D parameter tensor, got shape {:?}",
            shape
        )));
    }
    if shape[0] != expected_sections || shape[1] != expected_params {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected param shape ({}, {}, N), got {:?}",
            expected_sections, expected_params, shape
        )));
    }
    if shape[2] == 0 {
        return Err(AutodiffError::Message(
            "ParallelBiquad: channel count must be greater than 0".to_string(),
        ));
    }
    Ok(param)
}

pub(super) fn parallel_biquad_param_grad_view_mut<'a, T: Scalar>(
    param_grad: &'a mut NdArray<T>,
    expected_shape: &[usize],
) -> Result<&'a mut NdArray<T>, AutodiffError> {
    let shape = param_grad.shape();
    if shape != expected_shape {
        return Err(AutodiffError::Message(format!(
            "ParallelBiquad: expected param_grad shape {:?}, got {:?}",
            expected_shape, shape
        )));
    }
    Ok(param_grad)
}
