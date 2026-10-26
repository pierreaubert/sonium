//! GPU-specific eligibility for precision-preserving cuBLAS FP64 emulation.

// Rust guideline compliant 2026-02-21
use super::{check_cublas, cublas_sys};
use crate::error::OomError;

#[path = "fp64_profile.rs"]
mod profile;
#[doc(inline)]
pub use profile::CudaGpuMathProfile;

/// Selects FP64 cuBLAS arithmetic for one CUDA backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaFp64MathPolicy {
    /// Permit accurate emulation on supported GPU/library combinations when faster.
    #[default]
    Auto,
    /// Use the ordinary cuBLAS math mode, without opting into emulation.
    Native,
}

/// Reports the FP64 policy installed on a backend's cuBLAS handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaFp64MathInfo {
    /// Hardware family used to determine emulation eligibility.
    pub profile: CudaGpuMathProfile,
    /// Loaded cuBLAS component version, rather than the CUDA toolkit version.
    pub cublas_version: i32,
    /// Whether cuBLAS may choose accurate emulation for supported operations.
    ///
    /// This does not imply that every operation uses Tensor Cores: cuBLAS
    /// still selects native FP64 when it is faster or precision requires it.
    pub emulation_enabled: bool,
}

/// Configure a newly created handle before it is shared or used for operations.
///
/// # Safety
/// `handle` must be a live cuBLAS handle exclusively owned by this initializer.
pub(super) unsafe fn configure(
    handle: cublas_sys::cublasHandle_t,
    capability: Option<(i32, i32)>,
    policy: CudaFp64MathPolicy,
) -> Result<CudaFp64MathInfo, OomError> {
    let mut version = 0;
    // SAFETY: the caller owns a live handle; version is a writable output slot.
    check_cublas("cublasGetVersion_v2", unsafe {
        cublas_sys::cublasGetVersion_v2(handle, &mut version)
    })?;
    let mut info = CudaFp64MathInfo {
        profile: CudaGpuMathProfile::from_capability(capability),
        cublas_version: version,
        emulation_enabled: false,
    };
    if policy == CudaFp64MathPolicy::Native || !info.profile.supports_emulation(version) {
        return Ok(info);
    }

    // These APIs are absent from our cudarc bindings. Resolve them from the
    // SAME resident library as the handle, and fall back if they are missing.
    // Explicit dynamic mantissa control prevents NVIDIA's fixed-bit environment
    // overrides from silently lowering accuracy. A zero offset keeps ADP's
    // native-FP64 accuracy target. PERFORMANT permits native FP64 dispatch on
    // H100 and other GPUs/shapes where emulation offers no benefit.
    type SetMantissa = unsafe extern "C" fn(
        cublas_sys::cublasHandle_t,
        cublas_sys::cudaEmulationMantissaControl_t,
    ) -> cublas_sys::cublasStatus_t;
    type SetOffset =
        unsafe extern "C" fn(cublas_sys::cublasHandle_t, i32) -> cublas_sys::cublasStatus_t;
    // SAFETY: cudarc retains the library for the lifetime of all its handles.
    let library = unsafe { cublas_sys::culib() };
    // SAFETY: the function signatures match NVIDIA's cublas_api.h declarations.
    let controls = unsafe {
        (
            library.get::<SetMantissa>(b"cublasSetFixedPointEmulationMantissaControl\0"),
            library.get::<SetOffset>(b"cublasSetFixedPointEmulationMantissaBitOffset\0"),
        )
    };
    let (Ok(set_mantissa), Ok(set_offset)) = controls else {
        log::debug!("cuBLAS FP64 precision controls unavailable; retaining native math");
        return Ok(info);
    };
    // SAFETY: the caller exclusively owns the live handle; enum values and
    // the zero accuracy offset are valid for the resolved NVIDIA APIs.
    unsafe {
        check_cublas(
            "cublasSetFixedPointEmulationMantissaControl",
            set_mantissa(
                handle,
                cublas_sys::cudaEmulationMantissaControl_t::CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC,
            ),
        )?;
        check_cublas(
            "cublasSetFixedPointEmulationMantissaBitOffset",
            set_offset(handle, 0),
        )?;
        check_cublas(
            "cublasSetEmulationStrategy",
            cublas_sys::cublasSetEmulationStrategy(
                handle,
                cublas_sys::cublasEmulationStrategy_t::CUBLAS_EMULATION_STRATEGY_PERFORMANT,
            ),
        )?;
    }
    // SAFETY: the handle remains exclusively owned. This FP64-only flag does
    // not opt FP32 into reduced-precision TF32 multiplication.
    let status = unsafe {
        cublas_sys::cublasSetMathMode(
            handle,
            cublas_sys::cublasMath_t::CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH,
        )
    };
    match status {
        cublas_sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
        | cublas_sys::cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE => {
            log::debug!(
                "cuBLAS rejected FP64 emulation for {:?}; retaining native math",
                info.profile
            );
        }
        _ => {
            check_cublas("cublasSetMathMode", status)?;
            info.emulation_enabled = true;
        }
    }
    log::debug!("CUDA FP64 math: {info:?}");
    Ok(info)
}
