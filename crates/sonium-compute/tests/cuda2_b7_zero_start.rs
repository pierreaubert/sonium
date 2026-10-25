//! A zero initial guess must ignore nonfinite contents of reused output storage.

// Rust guideline compliant 2026-02-21
use sonium_compute::gmres::{
    GmresBackendConfig, IdentityBackendPreconditioner, gmres_backend_preconditioned,
};
use sonium_compute::{Backend, BackendResult, CpuBackend, DeviceOperator, DeviceScalar};

struct Identity;
impl<B: Backend, T: DeviceScalar> DeviceOperator<B, T> for Identity {
    fn n(&self) -> usize {
        2
    }
    fn apply(&self, backend: &B, input: &B::Buffer<T>, output: &mut B::Buffer<T>) {
        self.try_apply(backend, input, output)
            .expect("identity transfer");
    }
    fn try_apply(
        &self,
        backend: &B,
        input: &B::Buffer<T>,
        output: &mut B::Buffer<T>,
    ) -> BackendResult<()> {
        backend.try_copy_d2d(input, output)
    }
}

fn check<B: Backend>(backend: &B) {
    let mut rhs = backend.raw_alloc::<f64>(2).unwrap();
    let mut output = backend.raw_alloc::<f64>(2).unwrap();
    backend.try_copy_h2d(&[1.0, 2.0], &mut rhs).unwrap();
    backend
        .try_copy_h2d(&[f64::NAN, f64::INFINITY], &mut output)
        .unwrap();
    let status = gmres_backend_preconditioned(
        backend,
        &Identity,
        &IdentityBackendPreconditioner,
        &rhs,
        None,
        &mut output,
        &GmresBackendConfig {
            max_iterations: 2,
            tolerance: 1e-12,
        },
    )
    .expect("zero start ignores old output");
    assert!(status.converged);
    let mut actual = [0.0; 2];
    backend.try_copy_d2h(&output, &mut actual).unwrap();
    assert!(
        actual
            .iter()
            .zip([1.0, 2.0])
            .all(|(a, b)| (*a - b).abs() < 1e-12)
    );
}

fn check_complex<B: Backend>(backend: &B) {
    use num_complex::Complex64;
    let expected = [Complex64::new(1.0, -0.2), Complex64::new(2.0, 0.3)];
    let mut rhs = backend.raw_alloc::<Complex64>(2).unwrap();
    let mut output = backend.raw_alloc::<Complex64>(2).unwrap();
    backend.try_copy_h2d(&expected, &mut rhs).unwrap();
    backend
        .try_copy_h2d(
            &[
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(0.0, f64::INFINITY),
            ],
            &mut output,
        )
        .unwrap();
    let status = gmres_backend_preconditioned(
        backend,
        &Identity,
        &IdentityBackendPreconditioner,
        &rhs,
        None,
        &mut output,
        &GmresBackendConfig {
            max_iterations: 2,
            tolerance: 1e-12,
        },
    )
    .expect("complex zero start ignores old output");
    assert!(status.converged);
    let mut actual = [Complex64::default(); 2];
    backend.try_copy_d2h(&output, &mut actual).unwrap();
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (*a - b).norm() < 1e-12)
    );
}

#[test]
fn cpu_zero_initial_guess_ignores_nonfinite_old_output() {
    let backend = CpuBackend::new();
    check(&backend);
    check_complex(&backend);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_zero_initial_guess_ignores_nonfinite_old_output() {
    match sonium_compute::CudaBackend::new(0) {
        Ok(backend) => {
            check(&backend);
            check_complex(&backend);
        }
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "required CUDA backend unavailable: {error}"
            );
            eprintln!("SKIP native zero-start regression: {error}");
        }
    }
}
