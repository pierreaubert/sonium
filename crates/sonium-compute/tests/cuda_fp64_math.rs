//! FP64 cuBLAS policy and precision regressions on real CUDA hardware.

#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_compute::cuda::{CudaFp64MathPolicy, CudaGpuMathProfile};
use sonium_compute::{Backend, CudaBackend, DeviceScalar, MemoryPool, MemoryPoolConfig, Transpose};

fn cuda_backend(policy: CudaFp64MathPolicy) -> Option<CudaBackend> {
    // Keep the existing no-driver skip boundary; explicitly forced CUDA runs
    // must fail rather than report a successful skipped precision check.
    match CudaBackend::new(0) {
        Ok(backend) if policy == CudaFp64MathPolicy::Auto => Some(backend),
        Ok(_) => Some(CudaBackend::try_new_with_fp64_math(0, policy).unwrap()),
        Err(error) => {
            assert_ne!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref(),
                Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("CUDA unavailable; skipping FP64 math test: {error}");
            None
        }
    }
}

fn matrix<T: DeviceScalar<Real = f64>>(n: usize, make: impl Fn(f64, f64) -> T) -> Vec<T> {
    // Preserve 53 random mantissa bits so a plain f32/TF32 substitution cannot
    // pass the f64 error bound. No external random-number dependency is needed.
    let mut state = 0x652c_d3a8_e729_4b01_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 11) as f64 * 2.0_f64.powi(-53) - 0.5
    };
    (0..n * n).map(|_| make(next(), next())).collect()
}

fn gemm<T: DeviceScalar<Real = f64>>(backend: CudaBackend, a: &[T], n: usize) -> Vec<T> {
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(128 << 20)).unwrap();
    let mut input = pool.try_alloc::<T>(a.len()).unwrap();
    let mut output = pool.try_alloc::<T>(a.len()).unwrap();
    pool.backend().try_copy_h2d(a, input.raw_mut()).unwrap();
    pool.backend().try_copy_h2d(a, output.raw_mut()).unwrap();
    // Include a transpose, nonzero beta, and full-precision alpha. Complex
    // input retains nonzero imaginary components through ZGEMM.
    pool.backend()
        .try_gemm(
            Transpose::Trans,
            Transpose::NoTrans,
            n,
            n,
            n,
            T::from_real(1.0 + 2.0_f64.powi(-35)),
            input.raw(),
            n,
            input.raw(),
            n,
            T::from_real(-0.125),
            output.raw_mut(),
            n,
        )
        .unwrap();
    let mut result = vec![T::zero(); a.len()];
    pool.backend()
        .try_copy_d2h(output.raw(), &mut result)
        .unwrap();
    result
}

fn check_precision<T: DeviceScalar<Real = f64>>(make: impl Fn(f64, f64) -> T) {
    let Some(auto) = cuda_backend(CudaFp64MathPolicy::Auto) else {
        return;
    };
    let native = cuda_backend(CudaFp64MathPolicy::Native).unwrap();
    assert!(!native.fp64_math_info().emulation_enabled);
    let info = auto.fp64_math_info();
    eprintln!("FP64 cuBLAS precision test: {info:?}");
    if info.profile == CudaGpuMathProfile::BlackwellRtx && info.cublas_version >= 130_600 {
        assert!(
            info.emulation_enabled,
            "supported RTX Blackwell must permit FP64 emulation"
        );
    }
    let n = 1024;
    let input = matrix(n, make);
    let expected = gemm(native, &input, n);
    let got = gemm(auto, &input, n);
    let error: f64 = got
        .iter()
        .zip(&expected)
        .map(|(&x, &y)| (x - y).norm_sqr())
        .sum();
    let norm: f64 = expected.iter().map(DeviceScalar::norm_sqr).sum();
    let relative_error = (error / norm).sqrt();
    eprintln!("relative Frobenius error against native FP64: {relative_error:e}");
    assert!(
        relative_error <= 2e-13,
        "FP64 GEMM error: {relative_error:e}"
    );
}

#[test]
fn cuda_fp64_math_preserves_dgemm_precision() {
    check_precision(|real, _| real);
}

#[test]
fn cuda_fp64_math_preserves_zgemm_precision() {
    check_precision(Complex64::new);
}
