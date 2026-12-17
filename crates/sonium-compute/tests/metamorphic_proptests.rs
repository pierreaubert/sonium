//! Metamorphic and algebraic property tests for `sonium-compute` CPU kernels.
//!
//! Covers BLAS-1, BLAS-2, BLAS-3 (`gemm`, `syrk`, `trsm`), CSR SpMV/SpMM,
//! segmented reductions, and 2D matrix transpose using `proptest`.

// Rust guideline compliant 2026-10-09

use num_complex::{Complex32, Complex64};
use proptest::prelude::*;
use sonium_compute::backend::Transpose;
use sonium_compute::cpu::blas1;
use sonium_compute::cpu::blas2::{gemv_c32, gemv_c64, gemv_f32, gemv_f64};
use sonium_compute::cpu::blas3::syrk::{syrk_c32, syrk_c64, syrk_f32, syrk_f64};
use sonium_compute::cpu::blas3::trsm::{
    TrsmSide, TrsmUplo, trsm_c32, trsm_c64, trsm_f32, trsm_f64,
};
use sonium_compute::cpu::blas3::{gemm_c32, gemm_c64, gemm_f32, gemm_f64};
use sonium_compute::{
    AdjointDeviceCsr, Backend, CpuBackend, DeviceAdjointOperator, DeviceCsr, HostCsrRef,
    PersistentDeviceCsr, segmented_sum, transpose_2d,
};

fn small_f64() -> impl Strategy<Value = f64> {
    (-50_i32..=50_i32).prop_map(|k| f64::from(k) * 0.25)
}

fn small_f32() -> impl Strategy<Value = f32> {
    (-32_i32..=32_i32).prop_map(|k| (k as f32) * 0.25)
}

fn small_c64() -> impl Strategy<Value = Complex64> {
    (small_f64(), small_f64()).prop_map(|(re, im)| Complex64::new(re, im))
}

fn small_c32() -> impl Strategy<Value = Complex32> {
    (small_f32(), small_f32()).prop_map(|(re, im)| Complex32::new(re, im))
}

fn transpose_strategy() -> impl Strategy<Value = Transpose> {
    prop_oneof![
        Just(Transpose::NoTrans),
        Just(Transpose::Trans),
        Just(Transpose::ConjTrans),
    ]
}

fn uplo_strategy() -> impl Strategy<Value = TrsmUplo> {
    prop_oneof![Just(TrsmUplo::Lower), Just(TrsmUplo::Upper)]
}

fn side_strategy() -> impl Strategy<Value = TrsmSide> {
    prop_oneof![Just(TrsmSide::Left), Just(TrsmSide::Right)]
}

fn assert_close_f64(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    let tol = abs_tol + rel_tol * expected.abs().max(actual.abs());
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:e}, expected={expected:e}, diff={diff:e}, tol={tol:e}"
    );
}

fn assert_close_f32(actual: f32, expected: f32, rel_tol: f32, abs_tol: f32, ctx: &str) {
    let diff = (actual - expected).abs();
    let tol = abs_tol + rel_tol * expected.abs().max(actual.abs());
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:e}, expected={expected:e}, diff={diff:e}, tol={tol:e}"
    );
}

fn assert_close_c64(actual: Complex64, expected: Complex64, rel_tol: f64, abs_tol: f64, ctx: &str) {
    let diff = (actual - expected).norm();
    let tol = abs_tol + rel_tol * expected.norm().max(actual.norm());
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:?}, expected={expected:?}, diff={diff:e}, tol={tol:e}"
    );
}

fn assert_close_c32(actual: Complex32, expected: Complex32, rel_tol: f32, abs_tol: f32, ctx: &str) {
    let diff = (actual - expected).norm();
    let tol = abs_tol + rel_tol * expected.norm().max(actual.norm());
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:?}, expected={expected:?}, diff={diff:e}, tol={tol:e}"
    );
}

// ---------- BLAS-1 metamorphic & extreme-scale properties ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn blas1_f64_simd_scalar_parity_and_identities(
        len in 0usize..=67,
        alpha in small_f64(),
        beta in small_f64(),
        x in prop::collection::vec(small_f64(), 67),
        y in prop::collection::vec(small_f64(), 67),
    ) {
        let x = &x[..len];
        let y = &y[..len];

        // SIMD vs scalar parity for dot and nrm2.
        let d_simd = blas1::dot_f64(x, y);
        let d_scalar = blas1::scalar::dot_f64(x, y);
        assert_close_f64(d_simd, d_scalar, 1e-12, 1e-12, "dot_f64 parity");

        let nx_simd = blas1::nrm2_f64(x);
        let nx_scalar = blas1::scalar::nrm2_f64(x);
        assert_close_f64(nx_simd, nx_scalar, 1e-12, 1e-12, "nrm2_f64 parity");

        // Cauchy-Schwarz: |dot(x, y)| <= ||x|| * ||y||.
        let ny = blas1::nrm2_f64(y);
        assert!(d_simd.abs() <= nx_simd * ny + 1e-11 * (nx_simd * ny + 1.0));

        // Homogeneity: ||alpha * x|| == |alpha| * ||x||.
        let mut sx = x.to_vec();
        blas1::scal_f64(alpha, &mut sx);
        assert_close_f64(blas1::nrm2_f64(&sx), alpha.abs() * nx_simd, 1e-12, 1e-12, "nrm2_f64 homogeneity");

        // axpy linearity: (alpha + beta)*x + y == beta*x + (alpha*x + y).
        let mut y_combined = y.to_vec();
        blas1::axpy_f64(alpha + beta, x, &mut y_combined);
        let mut y_staged = y.to_vec();
        blas1::axpy_f64(alpha, x, &mut y_staged);
        blas1::axpy_f64(beta, x, &mut y_staged);
        let mut y_scalar = y.to_vec();
        blas1::scalar::axpy_f64(alpha + beta, x, &mut y_scalar);
        for i in 0..len {
            assert_close_f64(y_combined[i], y_staged[i], 1e-12, 1e-12, "axpy_f64 linearity");
            assert_close_f64(y_combined[i], y_scalar[i], 1e-12, 1e-12, "axpy_f64 parity");
        }
    }

    #[test]
    fn blas1_f32_simd_scalar_parity_and_identities(
        len in 0usize..=67,
        alpha in small_f32(),
        x in prop::collection::vec(small_f32(), 67),
        y in prop::collection::vec(small_f32(), 67),
    ) {
        let x = &x[..len];
        let y = &y[..len];

        let d_simd = blas1::dot_f32(x, y);
        let d_scalar = blas1::scalar::dot_f32(x, y);
        assert_close_f32(d_simd, d_scalar, 1e-5, 1e-5, "dot_f32 parity");

        let nx_simd = blas1::nrm2_f32(x);
        let nx_scalar = blas1::scalar::nrm2_f32(x);
        assert_close_f32(nx_simd, nx_scalar, 1e-5, 1e-5, "nrm2_f32 parity");

        let mut sx = x.to_vec();
        blas1::scal_f32(alpha, &mut sx);
        assert_close_f32(blas1::nrm2_f32(&sx), alpha.abs() * nx_simd, 1e-5, 1e-5, "nrm2_f32 homogeneity");

        let mut y_simd = y.to_vec();
        let mut y_scalar = y.to_vec();
        blas1::axpy_f32(alpha, x, &mut y_simd);
        blas1::scalar::axpy_f32(alpha, x, &mut y_scalar);
        for i in 0..len {
            assert_close_f32(y_simd[i], y_scalar[i], 1e-5, 1e-5, "axpy_f32 parity");
        }
    }

    #[test]
    fn blas1_c64_sesquilinearity_symmetry_and_parity(
        len in 0usize..=67,
        alpha in small_c64(),
        x in prop::collection::vec(small_c64(), 67),
        y in prop::collection::vec(small_c64(), 67),
    ) {
        let x = &x[..len];
        let y = &y[..len];

        // Conjugate symmetry: dotc(x, y) == conj(dotc(y, x)).
        let d_xy = blas1::dotc_c64(x, y);
        let d_yx = blas1::dotc_c64(y, x);
        let d_scalar = blas1::scalar::dotc_c64(x, y);
        assert_close_c64(d_xy, d_yx.conj(), 1e-12, 1e-12, "dotc_c64 conj symmetry");
        assert_close_c64(d_xy, d_scalar, 1e-12, 1e-12, "dotc_c64 parity");

        // Sesquilinearity: dotc(alpha*x, y) == conj(alpha) * dotc(x, y)
        // and dotc(x, alpha*y) == alpha * dotc(x, y).
        let mut ax = x.to_vec();
        blas1::scal_c64(alpha, &mut ax);
        assert_close_c64(blas1::dotc_c64(&ax, y), alpha.conj() * d_xy, 1e-11, 1e-11, "dotc_c64 antilinear left");
        let mut ay = y.to_vec();
        blas1::scal_c64(alpha, &mut ay);
        assert_close_c64(blas1::dotc_c64(x, &ay), alpha * d_xy, 1e-11, 1e-11, "dotc_c64 linear right");

        // Cauchy-Schwarz & nrm2 homogeneity.
        let nx = blas1::nrm2_c64(x);
        let ny = blas1::nrm2_c64(y);
        assert!(d_xy.norm() <= nx * ny + 1e-11 * (nx * ny + 1.0));
        assert_close_f64(blas1::nrm2_c64(&ax), alpha.norm() * nx, 1e-12, 1e-12, "nrm2_c64 homogeneity");
        assert_close_f64(nx, blas1::scalar::nrm2_c64(x), 1e-12, 1e-12, "nrm2_c64 parity");
    }

    #[test]
    fn blas1_c32_sesquilinearity_symmetry_and_parity(
        len in 0usize..=67,
        alpha in small_c32(),
        x in prop::collection::vec(small_c32(), 67),
        y in prop::collection::vec(small_c32(), 67),
    ) {
        let x = &x[..len];
        let y = &y[..len];

        let d_xy = blas1::dotc_c32(x, y);
        let d_yx = blas1::dotc_c32(y, x);
        let d_scalar = blas1::scalar::dotc_c32(x, y);
        assert_close_c32(d_xy, d_yx.conj(), 1e-4, 1e-4, "dotc_c32 conj symmetry");
        assert_close_c32(d_xy, d_scalar, 1e-4, 1e-4, "dotc_c32 parity");

        let mut ax = x.to_vec();
        blas1::scal_c32(alpha, &mut ax);
        assert_close_c32(blas1::dotc_c32(&ax, y), alpha.conj() * d_xy, 1e-4, 1e-4, "dotc_c32 antilinear left");

        let nx = blas1::nrm2_c32(x);
        assert_close_f32(blas1::nrm2_c32(&ax), alpha.norm() * nx, 1e-4, 1e-4, "nrm2_c32 homogeneity");
        assert_close_f32(nx, blas1::scalar::nrm2_c32(x), 1e-4, 1e-4, "nrm2_c32 parity");
    }
}

#[test]
fn blas1_nrm2_extreme_scales_and_nonfinite() {
    // f64 extreme scales (overflow/underflow if unscaled).
    for &scale in &[1e-160_f64, 1e-300_f64, 1e160_f64, 1e300_f64] {
        let v = vec![3.0 * scale, 4.0 * scale];
        let expected = 5.0 * scale;
        assert_close_f64(
            blas1::nrm2_f64(&v),
            expected,
            1e-14,
            0.0,
            "nrm2_f64 extreme",
        );
        assert_close_f64(
            blas1::scalar::nrm2_f64(&v),
            expected,
            1e-14,
            0.0,
            "scalar nrm2_f64 extreme",
        );

        let vc = vec![Complex64::new(3.0 * scale, 4.0 * scale)];
        assert_close_f64(
            blas1::nrm2_c64(&vc),
            expected,
            1e-14,
            0.0,
            "nrm2_c64 extreme",
        );
        assert_close_f64(
            blas1::scalar::nrm2_c64(&vc),
            expected,
            1e-14,
            0.0,
            "scalar nrm2_c64 extreme",
        );
    }

    // f32 extreme scales (overflow/underflow if unscaled).
    for &scale in &[1e-20_f32, 1e-35_f32, 1e20_f32, 1e35_f32] {
        let v = vec![3.0 * scale, 4.0 * scale];
        let expected = 5.0 * scale;
        assert_close_f32(blas1::nrm2_f32(&v), expected, 1e-6, 0.0, "nrm2_f32 extreme");
        assert_close_f32(
            blas1::scalar::nrm2_f32(&v),
            expected,
            1e-6,
            0.0,
            "scalar nrm2_f32 extreme",
        );

        let vc = vec![Complex32::new(3.0 * scale, 4.0 * scale)];
        assert_close_f32(
            blas1::nrm2_c32(&vc),
            expected,
            1e-6,
            0.0,
            "nrm2_c32 extreme",
        );
    }

    // NaN / Inf propagation.
    assert!(blas1::nrm2_f64(&[f64::INFINITY, f64::NAN]).is_nan());
    assert!(blas1::nrm2_f64(&[f64::NEG_INFINITY, 1.0]).is_infinite());
    assert!(blas1::nrm2_f32(&[f32::INFINITY, f32::NAN]).is_nan());
    assert!(blas1::nrm2_f32(&[f32::INFINITY, 1.0]).is_infinite());
    assert!(blas1::nrm2_c64(&[Complex64::new(f64::INFINITY, f64::NAN)]).is_nan());
    assert!(blas1::nrm2_c32(&[Complex32::new(f32::INFINITY, 1.0)]).is_infinite());
}

// ---------- BLAS-2 metamorphic properties ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn blas2_gemv_f64_adjoint_linearity_strided_and_beta_zero_nan(
        m in 0usize..=25,
        n in 0usize..=25,
        pad in 0usize..=5,
        a_flat in prop::collection::vec(small_f64(), 30 * 30),
        x in prop::collection::vec(small_f64(), 25),
        z in prop::collection::vec(small_f64(), 25),
        y in prop::collection::vec(small_f64(), 25),
    ) {
        let lda = n + pad;
        let a = &a_flat[..m * lda];
        let x = &x[..n];
        let z = &z[..n];
        let y = &y[..m];

        // beta == 0 with NaN-initialized output must not poison result.
        let mut ax = vec![f64::NAN; m];
        gemv_f64(Transpose::NoTrans, m, n, 1.0, a, lda, x, 0.0, &mut ax);
        for &v in &ax {
            assert!(v.is_finite(), "beta==0 with NaN y poisoned output");
        }

        // Linearity: A(x + z) == A x + A z.
        let mut az = vec![f64::NAN; m];
        gemv_f64(Transpose::NoTrans, m, n, 1.0, a, lda, z, 0.0, &mut az);
        let x_plus_z: Vec<f64> = x.iter().zip(z).map(|(a, b)| a + b).collect();
        let mut a_xz = vec![f64::NAN; m];
        gemv_f64(Transpose::NoTrans, m, n, 1.0, a, lda, &x_plus_z, 0.0, &mut a_xz);
        for i in 0..m {
            assert_close_f64(a_xz[i], ax[i] + az[i], 1e-11, 1e-11, "gemv_f64 linearity");
        }

        // Adjoint identity: <A x, y> == <x, A^T y>.
        let mut aty = vec![f64::NAN; n];
        if m > 0 {
            gemv_f64(Transpose::Trans, n, m, 1.0, a, lda, y, 0.0, &mut aty);
        } else {
            gemv_f64(Transpose::Trans, n, 0, 1.0, &[], lda.max(n), &[], 0.0, &mut aty);
        }
        let lhs = blas1::dot_f64(&ax, y);
        let rhs = blas1::dot_f64(x, &aty);
        assert_close_f64(lhs, rhs, 1e-11, 1e-11, "gemv_f64 adjoint");
    }

    #[test]
    fn blas2_gemv_c64_adjoint_and_beta_zero_nan(
        m in 0usize..=20,
        n in 0usize..=20,
        pad in 0usize..=4,
        a_flat in prop::collection::vec(small_c64(), 25 * 25),
        x in prop::collection::vec(small_c64(), 20),
        y in prop::collection::vec(small_c64(), 20),
    ) {
        let lda = n + pad;
        let a = &a_flat[..m * lda];
        let x = &x[..n];
        let y = &y[..m];
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        let nan_c = Complex64::new(f64::NAN, f64::NAN);

        let mut ax = vec![nan_c; m];
        gemv_c64(Transpose::NoTrans, m, n, one, a, lda, x, zero, &mut ax);
        for &v in &ax {
            assert!(v.re.is_finite() && v.im.is_finite(), "c64 beta==0 NaN poisoned");
        }

        // Adjoint identity: <A x, y> == <x, A^H y> (where dotc(u, v) = conj(u)^T v).
        let mut ahy = vec![nan_c; n];
        if m > 0 {
            gemv_c64(Transpose::ConjTrans, n, m, one, a, lda, y, zero, &mut ahy);
        } else {
            gemv_c64(Transpose::ConjTrans, n, 0, one, &[], lda.max(n), &[], zero, &mut ahy);
        }
        let lhs = blas1::dotc_c64(&ax, y);
        let rhs = blas1::dotc_c64(x, &ahy);
        assert_close_c64(lhs, rhs, 1e-11, 1e-11, "gemv_c64 Hermitian adjoint");
    }

    #[test]
    fn blas2_gemv_f32_and_c32_adjoint(
        m in 1usize..=19,
        n in 1usize..=19,
        pad in 0usize..=3,
        af in prop::collection::vec(small_f32(), 22 * 22),
        xf in prop::collection::vec(small_f32(), 19),
        yf in prop::collection::vec(small_f32(), 19),
        ac in prop::collection::vec(small_c32(), 22 * 22),
        xc in prop::collection::vec(small_c32(), 19),
        yc in prop::collection::vec(small_c32(), 19),
    ) {
        let lda = n + pad;
        let mut axf = vec![f32::NAN; m];
        gemv_f32(Transpose::NoTrans, m, n, 1.0, &af[..m * lda], lda, &xf[..n], 0.0, &mut axf);
        let mut atyf = vec![f32::NAN; n];
        gemv_f32(Transpose::Trans, n, m, 1.0, &af[..m * lda], lda, &yf[..m], 0.0, &mut atyf);
        assert_close_f32(
            blas1::dot_f32(&axf, &yf[..m]),
            blas1::dot_f32(&xf[..n], &atyf),
            1e-4,
            1e-4,
            "gemv_f32 adjoint",
        );

        let one = Complex32::new(1.0, 0.0);
        let zero = Complex32::new(0.0, 0.0);
        let nan_c = Complex32::new(f32::NAN, f32::NAN);
        let mut axc = vec![nan_c; m];
        gemv_c32(Transpose::NoTrans, m, n, one, &ac[..m * lda], lda, &xc[..n], zero, &mut axc);
        let mut ahyc = vec![nan_c; n];
        gemv_c32(Transpose::ConjTrans, n, m, one, &ac[..m * lda], lda, &yc[..m], zero, &mut ahyc);
        assert_close_c32(
            blas1::dotc_c32(&axc, &yc[..m]),
            blas1::dotc_c32(&xc[..n], &ahyc),
            1e-4,
            1e-4,
            "gemv_c32 adjoint",
        );
    }
}

// ---------- BLAS-3 (gemm, syrk, trsm) metamorphic & reference properties ----------

#[expect(clippy::too_many_arguments, reason = "standard BLAS GEMM signature")]
fn ref_gemm_f64(
    ta: Transpose,
    tb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                let av = match ta {
                    Transpose::NoTrans => a[i * lda + p],
                    Transpose::Trans | Transpose::ConjTrans => a[p * lda + i],
                };
                let bv = match tb {
                    Transpose::NoTrans => b[p * ldb + j],
                    Transpose::Trans | Transpose::ConjTrans => b[j * ldb + p],
                };
                sum += av * bv;
            }
            let base = if beta == 0.0 {
                0.0
            } else {
                beta * c[i * ldc + j]
            };
            c[i * ldc + j] = alpha * sum + base;
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "standard BLAS GEMM signature")]
fn ref_gemm_c64(
    ta: Transpose,
    tb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex64,
    a: &[Complex64],
    lda: usize,
    b: &[Complex64],
    ldb: usize,
    beta: Complex64,
    c: &mut [Complex64],
    ldc: usize,
) {
    let zero = Complex64::new(0.0, 0.0);
    for i in 0..m {
        for j in 0..n {
            let mut sum = zero;
            for p in 0..k {
                let av = match ta {
                    Transpose::NoTrans => a[i * lda + p],
                    Transpose::Trans => a[p * lda + i],
                    Transpose::ConjTrans => a[p * lda + i].conj(),
                };
                let bv = match tb {
                    Transpose::NoTrans => b[p * ldb + j],
                    Transpose::Trans => b[j * ldb + p],
                    Transpose::ConjTrans => b[j * ldb + p].conj(),
                };
                sum += av * bv;
            }
            let base = if beta == zero {
                zero
            } else {
                beta * c[i * ldc + j]
            };
            c[i * ldc + j] = alpha * sum + base;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn blas3_gemm_f64_matches_reference_awkward_sizes(
        ta in transpose_strategy(),
        tb in transpose_strategy(),
        m in 0usize..=23,
        n in 0usize..=23,
        k in 0usize..=23,
        pad_a in 0usize..=3,
        pad_b in 0usize..=3,
        pad_c in 0usize..=3,
        alpha in small_f64(),
        beta_is_zero in any::<bool>(),
        beta_nonzero in small_f64(),
        a_pool in prop::collection::vec(small_f64(), 27 * 27),
        b_pool in prop::collection::vec(small_f64(), 27 * 27),
        c_pool in prop::collection::vec(small_f64(), 27 * 27),
    ) {
        let (a_rows, a_cols) = if matches!(ta, Transpose::NoTrans) { (m, k) } else { (k, m) };
        let (b_rows, b_cols) = if matches!(tb, Transpose::NoTrans) { (k, n) } else { (n, k) };
        let lda = a_cols + pad_a;
        let ldb = b_cols + pad_b;
        let ldc = n + pad_c;
        let a = &a_pool[..a_rows * lda];
        let b = &b_pool[..b_rows * ldb];
        let beta = if beta_is_zero { 0.0 } else { beta_nonzero };

        let mut c_got = if beta_is_zero {
            vec![f64::NAN; m * ldc]
        } else {
            c_pool[..m * ldc].to_vec()
        };
        let mut c_ref = c_got.clone();

        gemm_f64(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, &mut c_got, ldc);
        ref_gemm_f64(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, &mut c_ref, ldc);

        for i in 0..m {
            for j in 0..n {
                assert_close_f64(c_got[i * ldc + j], c_ref[i * ldc + j], 1e-11, 1e-11, "gemm_f64 ref");
            }
        }
    }

    #[test]
    fn blas3_gemm_c64_matches_reference_awkward_sizes(
        ta in transpose_strategy(),
        tb in transpose_strategy(),
        m in 0usize..=19,
        n in 0usize..=19,
        k in 0usize..=19,
        pad_a in 0usize..=2,
        pad_b in 0usize..=2,
        pad_c in 0usize..=2,
        alpha in small_c64(),
        beta_is_zero in any::<bool>(),
        beta_nonzero in small_c64(),
        a_pool in prop::collection::vec(small_c64(), 22 * 22),
        b_pool in prop::collection::vec(small_c64(), 22 * 22),
        c_pool in prop::collection::vec(small_c64(), 22 * 22),
    ) {
        let (a_rows, a_cols) = if matches!(ta, Transpose::NoTrans) { (m, k) } else { (k, m) };
        let (b_rows, b_cols) = if matches!(tb, Transpose::NoTrans) { (k, n) } else { (n, k) };
        let lda = a_cols + pad_a;
        let ldb = b_cols + pad_b;
        let ldc = n + pad_c;
        let a = &a_pool[..a_rows * lda];
        let b = &b_pool[..b_rows * ldb];
        let beta = if beta_is_zero { Complex64::new(0.0, 0.0) } else { beta_nonzero };

        let mut c_got = if beta_is_zero {
            vec![Complex64::new(f64::NAN, f64::NAN); m * ldc]
        } else {
            c_pool[..m * ldc].to_vec()
        };
        let mut c_ref = c_got.clone();

        gemm_c64(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, &mut c_got, ldc);
        ref_gemm_c64(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, &mut c_ref, ldc);

        for i in 0..m {
            for j in 0..n {
                assert_close_c64(c_got[i * ldc + j], c_ref[i * ldc + j], 1e-11, 1e-11, "gemm_c64 ref");
            }
        }
    }

    #[test]
    fn blas3_gemm_associativity_and_adjoint_identity(
        m in 1usize..=11,
        k1 in 1usize..=11,
        k2 in 1usize..=11,
        n in 1usize..=11,
        a in prop::collection::vec(small_c64(), 11 * 11),
        b in prop::collection::vec(small_c64(), 11 * 11),
        c in prop::collection::vec(small_c64(), 11 * 11),
    ) {
        let a = &a[..m * k1];
        let b = &b[..k1 * k2];
        let c = &c[..k2 * n];
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);

        // (A B) C == A (B C)
        let mut ab = vec![zero; m * k2];
        gemm_c64(Transpose::NoTrans, Transpose::NoTrans, m, k2, k1, one, a, k1, b, k2, zero, &mut ab, k2);
        let mut ab_c = vec![zero; m * n];
        gemm_c64(Transpose::NoTrans, Transpose::NoTrans, m, n, k2, one, &ab, k2, c, n, zero, &mut ab_c, n);

        let mut bc = vec![zero; k1 * n];
        gemm_c64(Transpose::NoTrans, Transpose::NoTrans, k1, n, k2, one, b, k2, c, n, zero, &mut bc, n);
        let mut a_bc = vec![zero; m * n];
        gemm_c64(Transpose::NoTrans, Transpose::NoTrans, m, n, k1, one, a, k1, &bc, n, zero, &mut a_bc, n);

        for idx in 0..m * n {
            assert_close_c64(ab_c[idx], a_bc[idx], 1e-10, 1e-10, "gemm_c64 associativity");
        }

        // (A B)^H == B^H A^H
        let mut bh_ah = vec![zero; k2 * m];
        gemm_c64(Transpose::ConjTrans, Transpose::ConjTrans, k2, m, k1, one, b, k2, a, k1, zero, &mut bh_ah, m);
        for i in 0..m {
            for j in 0..k2 {
                assert_close_c64(ab[i * k2 + j].conj(), bh_ah[j * m + i], 1e-11, 1e-11, "(AB)^H == B^H A^H");
            }
        }
    }

    #[test]
    fn blas3_gemm_f32_and_c32_beta_zero_and_adjoint(
        m in 1usize..=15,
        n in 1usize..=15,
        k in 0usize..=15,
        af in prop::collection::vec(small_f32(), 15 * 15),
        bf in prop::collection::vec(small_f32(), 15 * 15),
        ac in prop::collection::vec(small_c32(), 15 * 15),
        bc in prop::collection::vec(small_c32(), 15 * 15),
    ) {
        let mut cf = vec![f32::NAN; m * n];
        gemm_f32(Transpose::NoTrans, Transpose::NoTrans, m, n, k, 1.0, &af[..m * k], k, &bf[..k * n], n, 0.0, &mut cf, n);
        let mut cf_t = vec![f32::NAN; n * m];
        gemm_f32(Transpose::Trans, Transpose::Trans, n, m, k, 1.0, &bf[..k * n], n, &af[..m * k], k, 0.0, &mut cf_t, m);
        for i in 0..m {
            for j in 0..n {
                assert_close_f32(cf[i * n + j], cf_t[j * m + i], 1e-4, 1e-4, "gemm_f32 (AB)^T");
            }
        }

        let one = Complex32::new(1.0, 0.0);
        let zero = Complex32::new(0.0, 0.0);
        let nan_c = Complex32::new(f32::NAN, f32::NAN);
        let mut cc = vec![nan_c; m * n];
        gemm_c32(Transpose::NoTrans, Transpose::NoTrans, m, n, k, one, &ac[..m * k], k, &bc[..k * n], n, zero, &mut cc, n);
        let mut cc_h = vec![nan_c; n * m];
        gemm_c32(Transpose::ConjTrans, Transpose::ConjTrans, n, m, k, one, &bc[..k * n], n, &ac[..m * k], k, zero, &mut cc_h, m);
        for i in 0..m {
            for j in 0..n {
                assert_close_c32(cc[i * n + j].conj(), cc_h[j * m + i], 1e-4, 1e-4, "gemm_c32 (AB)^H");
            }
        }
    }

    #[test]
    fn blas3_syrk_matches_gemm_f64_f32_c64_c32(
        uplo in uplo_strategy(),
        trans in prop_oneof![Just(Transpose::NoTrans), Just(Transpose::Trans)],
        n in 0usize..=17,
        k in 0usize..=17,
        alpha in small_f64(),
        beta_zero in any::<bool>(),
        a_pool in prop::collection::vec(small_f64(), 17 * 17),
        ac_pool in prop::collection::vec(small_c64(), 17 * 17),
    ) {
        let (a_rows, a_cols) = if matches!(trans, Transpose::NoTrans) { (n, k) } else { (k, n) };
        let lda = a_cols;
        let a = &a_pool[..a_rows * lda];
        let beta = if beta_zero { 0.0 } else { 0.5 };
        let mut c_syrk = if beta_zero { vec![f64::NAN; n * n] } else { vec![1.25; n * n] };
        let mut c_gemm = c_syrk.clone();

        syrk_f64(uplo, trans, n, k, alpha, a, lda, beta, &mut c_syrk, n);
        let tb = if matches!(trans, Transpose::NoTrans) { Transpose::Trans } else { Transpose::NoTrans };
        gemm_f64(trans, tb, n, n, k, alpha, a, lda, a, lda, beta, &mut c_gemm, n);

        for i in 0..n {
            for j in 0..n {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j <= i,
                    TrsmUplo::Upper => j >= i,
                };
                if in_tri {
                    assert_close_f64(c_syrk[i * n + j], c_gemm[i * n + j], 1e-11, 1e-11, "syrk_f64");
                }
            }
        }

        // f32 spot check.
        let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let mut cf_syrk = vec![f32::NAN; n * n];
        let mut cf_gemm = vec![f32::NAN; n * n];
        syrk_f32(uplo, trans, n, k, alpha as f32, &af, lda, 0.0, &mut cf_syrk, n);
        gemm_f32(trans, tb, n, n, k, alpha as f32, &af, lda, &af, lda, 0.0, &mut cf_gemm, n);
        for i in 0..n {
            for j in 0..n {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j <= i,
                    TrsmUplo::Upper => j >= i,
                };
                if in_tri {
                    assert_close_f32(cf_syrk[i * n + j], cf_gemm[i * n + j], 1e-4, 1e-4, "syrk_f32");
                }
            }
        }

        // c64 and c32 spot checks (symmetric A*A^T / A^T*A).
        let ac = &ac_pool[..a_rows * lda];
        let alpha_c = Complex64::new(alpha, 0.25);
        let zero_c = Complex64::new(0.0, 0.0);
        let mut cc_syrk = vec![Complex64::new(f64::NAN, f64::NAN); n * n];
        let mut cc_gemm = cc_syrk.clone();
        syrk_c64(uplo, trans, n, k, alpha_c, ac, lda, zero_c, &mut cc_syrk, n);
        gemm_c64(trans, tb, n, n, k, alpha_c, ac, lda, ac, lda, zero_c, &mut cc_gemm, n);
        for i in 0..n {
            for j in 0..n {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j <= i,
                    TrsmUplo::Upper => j >= i,
                };
                if in_tri {
                    assert_close_c64(cc_syrk[i * n + j], cc_gemm[i * n + j], 1e-11, 1e-11, "syrk_c64");
                }
            }
        }

        let ac32: Vec<Complex32> = ac.iter().map(|z| Complex32::new(z.re as f32, z.im as f32)).collect();
        let alpha_c32 = Complex32::new(alpha as f32, 0.25);
        let zero_c32 = Complex32::new(0.0, 0.0);
        let mut cc32_syrk = vec![Complex32::new(f32::NAN, f32::NAN); n * n];
        let mut cc32_gemm = cc32_syrk.clone();
        syrk_c32(uplo, trans, n, k, alpha_c32, &ac32, lda, zero_c32, &mut cc32_syrk, n);
        gemm_c32(trans, tb, n, n, k, alpha_c32, &ac32, lda, &ac32, lda, zero_c32, &mut cc32_gemm, n);
        for i in 0..n {
            for j in 0..n {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j <= i,
                    TrsmUplo::Upper => j >= i,
                };
                if in_tri {
                    assert_close_c32(cc32_syrk[i * n + j], cc32_gemm[i * n + j], 1e-4, 1e-4, "syrk_c32");
                }
            }
        }
    }

    #[test]
    fn blas3_trsm_residual_f64_f32_c64_c32(
        side in side_strategy(),
        uplo in uplo_strategy(),
        trans in transpose_strategy(),
        unit in any::<bool>(),
        m in 1usize..=13,
        n in 1usize..=13,
        alpha in small_f64(),
        a_pool in prop::collection::vec(small_f64(), 13 * 13),
        b_pool in prop::collection::vec(small_f64(), 13 * 13),
        ac_pool in prop::collection::vec(small_c64(), 13 * 13),
        bc_pool in prop::collection::vec(small_c64(), 13 * 13),
    ) {
        let dim = match side {
            TrsmSide::Left => m,
            TrsmSide::Right => n,
        };
        // Construct a well-conditioned diagonally dominant triangular matrix.
        let mut a = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j < i,
                    TrsmUplo::Upper => j > i,
                };
                if i == j {
                    a[i * dim + j] = if unit { 1.0 } else { 4.0 + (a_pool[i * dim + j]).abs() * 0.1 };
                } else if in_tri {
                    a[i * dim + j] = a_pool[i * dim + j] * 0.05;
                }
            }
        }
        let b0 = b_pool[..m * n].to_vec();
        let mut x = b0.clone();
        trsm_f64(side, uplo, trans, unit, m, n, alpha, &a, dim, &mut x, n);

        // Verify residual: op(A) * X == alpha * B (Left) or X * op(A) == alpha * B (Right).
        let mut prod = vec![0.0_f64; m * n];
        match side {
            TrsmSide::Left => {
                gemm_f64(trans, Transpose::NoTrans, m, n, m, 1.0, &a, dim, &x, n, 0.0, &mut prod, n);
            }
            TrsmSide::Right => {
                gemm_f64(Transpose::NoTrans, trans, m, n, n, 1.0, &x, n, &a, dim, 0.0, &mut prod, n);
            }
        }
        for idx in 0..m * n {
            assert_close_f64(prod[idx], alpha * b0[idx], 1e-11, 1e-11, "trsm_f64 residual");
        }

        // f32 twin.
        let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let bf0: Vec<f32> = b0.iter().map(|&v| v as f32).collect();
        let mut xf = bf0.clone();
        trsm_f32(side, uplo, trans, unit, m, n, alpha as f32, &af, dim, &mut xf, n);
        let mut prodf = vec![0.0_f32; m * n];
        match side {
            TrsmSide::Left => {
                gemm_f32(trans, Transpose::NoTrans, m, n, m, 1.0, &af, dim, &xf, n, 0.0, &mut prodf, n);
            }
            TrsmSide::Right => {
                gemm_f32(Transpose::NoTrans, trans, m, n, n, 1.0, &xf, n, &af, dim, 0.0, &mut prodf, n);
            }
        }
        for idx in 0..m * n {
            assert_close_f32(prodf[idx], (alpha as f32) * bf0[idx], 1e-4, 1e-4, "trsm_f32 residual");
        }

        // Complex64 & Complex32 twins.
        let mut ac = vec![Complex64::new(0.0, 0.0); dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let in_tri = match uplo {
                    TrsmUplo::Lower => j < i,
                    TrsmUplo::Upper => j > i,
                };
                if i == j {
                    ac[i * dim + j] = if unit {
                        Complex64::new(1.0, 0.0)
                    } else {
                        Complex64::new(4.0 + ac_pool[i * dim + j].re.abs() * 0.1, 0.5)
                    };
                } else if in_tri {
                    ac[i * dim + j] = ac_pool[i * dim + j] * 0.05;
                }
            }
        }
        let alpha_c = Complex64::new(alpha, 0.25);
        let bc0 = bc_pool[..m * n].to_vec();
        let mut xc = bc0.clone();
        trsm_c64(side, uplo, trans, unit, m, n, alpha_c, &ac, dim, &mut xc, n);
        let mut prodc = vec![Complex64::new(0.0, 0.0); m * n];
        let one_c = Complex64::new(1.0, 0.0);
        let zero_c = Complex64::new(0.0, 0.0);
        match side {
            TrsmSide::Left => {
                gemm_c64(trans, Transpose::NoTrans, m, n, m, one_c, &ac, dim, &xc, n, zero_c, &mut prodc, n);
            }
            TrsmSide::Right => {
                gemm_c64(Transpose::NoTrans, trans, m, n, n, one_c, &xc, n, &ac, dim, zero_c, &mut prodc, n);
            }
        }
        for idx in 0..m * n {
            assert_close_c64(prodc[idx], alpha_c * bc0[idx], 1e-11, 1e-11, "trsm_c64 residual");
        }

        let ac32: Vec<Complex32> = ac.iter().map(|z| Complex32::new(z.re as f32, z.im as f32)).collect();
        let bc32_0: Vec<Complex32> = bc0.iter().map(|z| Complex32::new(z.re as f32, z.im as f32)).collect();
        let alpha_c32 = Complex32::new(alpha as f32, 0.25);
        let mut xc32 = bc32_0.clone();
        trsm_c32(side, uplo, trans, unit, m, n, alpha_c32, &ac32, dim, &mut xc32, n);
        let mut prodc32 = vec![Complex32::new(0.0, 0.0); m * n];
        let one_c32 = Complex32::new(1.0, 0.0);
        let zero_c32 = Complex32::new(0.0, 0.0);
        match side {
            TrsmSide::Left => {
                gemm_c32(trans, Transpose::NoTrans, m, n, m, one_c32, &ac32, dim, &xc32, n, zero_c32, &mut prodc32, n);
            }
            TrsmSide::Right => {
                gemm_c32(Transpose::NoTrans, trans, m, n, n, one_c32, &xc32, n, &ac32, dim, zero_c32, &mut prodc32, n);
            }
        }
        for idx in 0..m * n {
            assert_close_c32(prodc32[idx], alpha_c32 * bc32_0[idx], 1e-4, 1e-4, "trsm_c32 residual");
        }
    }
}

// ---------- CSR SpMV / SpMM vs dense GEMV / GEMM ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn csr_spmv_and_spmm_match_dense_including_empty_rows_and_adjoint(
        rows in 1usize..=12,
        cols in 1usize..=12,
        rhs in 1usize..=4,
        mask in prop::collection::vec(any::<bool>(), 12 * 12),
        vals in prop::collection::vec(small_c64(), 12 * 12),
        x_pool in prop::collection::vec(small_c64(), 12 * 4),
        y_pool in prop::collection::vec(small_c64(), 12),
    ) {
        let mut dense = vec![Complex64::new(0.0, 0.0); rows * cols];
        let mut row_ptr_i32 = vec![0_i32];
        let mut row_ptr_usize = vec![0_usize];
        let mut col_idx_i32 = Vec::new();
        let mut col_idx_usize = Vec::new();
        let mut csr_vals = Vec::new();

        for r in 0..rows {
            // Deliberately leave some rows empty when mask is all-false.
            for c in 0..cols {
                let idx = r * cols + c;
                if mask[idx] && vals[idx] != Complex64::new(0.0, 0.0) {
                    dense[idx] = vals[idx];
                    col_idx_i32.push(c as i32);
                    col_idx_usize.push(c);
                    csr_vals.push(vals[idx]);
                }
            }
            row_ptr_i32.push(col_idx_i32.len() as i32);
            row_ptr_usize.push(col_idx_usize.len());
        }

        let backend = CpuBackend::new();
        let csr = DeviceCsr::try_from_host(&backend, rows, cols, &row_ptr_i32, &col_idx_i32, &csr_vals)
            .expect("valid CSR upload");
        let persistent = PersistentDeviceCsr::try_from_device_csr(&backend, csr)
            .expect("valid CSR prebake");

        // SpMV (NoTrans) vs dense gemv_c64.
        let x = &x_pool[..cols];
        let mut x_buf = backend.raw_alloc::<Complex64>(cols).unwrap();
        let mut y_buf = backend.raw_alloc::<Complex64>(rows).unwrap();
        backend.copy_h2d(x, &mut x_buf);
        persistent.try_apply(&backend, &x_buf, &mut y_buf).expect("SpMV");
        let mut y_csr = vec![Complex64::new(0.0, 0.0); rows];
        backend.copy_d2h(&y_buf, &mut y_csr);

        let mut y_dense = vec![Complex64::new(0.0, 0.0); rows];
        gemv_c64(
            Transpose::NoTrans,
            rows,
            cols,
            Complex64::new(1.0, 0.0),
            &dense,
            cols,
            x,
            Complex64::new(0.0, 0.0),
            &mut y_dense,
        );
        for i in 0..rows {
            assert_close_c64(y_csr[i], y_dense[i], 1e-12, 1e-12, "CSR SpMV vs dense");
        }

        // SpMM (col-major RHS) vs dense gemm_c64.
        let x_cm = &x_pool[..cols * rhs];
        let mut x_cm_buf = backend.raw_alloc::<Complex64>(cols * rhs).unwrap();
        let mut y_cm_buf = backend.raw_alloc::<Complex64>(rows * rhs).unwrap();
        backend.copy_h2d(x_cm, &mut x_cm_buf);
        persistent
            .try_apply_colmajor(&backend, rhs, &x_cm_buf, &mut y_cm_buf)
            .expect("SpMM");
        let mut y_cm = vec![Complex64::new(0.0, 0.0); rows * rhs];
        backend.copy_d2h(&y_cm_buf, &mut y_cm);

        // Convert col-major X (cols x rhs) to row-major for gemm_c64.
        let mut x_rm = vec![Complex64::new(0.0, 0.0); cols * rhs];
        for col_r in 0..rhs {
            for r in 0..cols {
                x_rm[r * rhs + col_r] = x_cm[col_r * cols + r];
            }
        }
        let mut y_rm = vec![Complex64::new(0.0, 0.0); rows * rhs];
        gemm_c64(
            Transpose::NoTrans,
            Transpose::NoTrans,
            rows,
            rhs,
            cols,
            Complex64::new(1.0, 0.0),
            &dense,
            cols,
            &x_rm,
            rhs,
            Complex64::new(0.0, 0.0),
            &mut y_rm,
            rhs,
        );
        for col_r in 0..rhs {
            for r in 0..rows {
                assert_close_c64(
                    y_cm[col_r * rows + r],
                    y_rm[r * rhs + col_r],
                    1e-12,
                    1e-12,
                    "CSR SpMM vs dense",
                );
            }
        }

        // Trans (via HostCsrRef::try_transpose) vs dense Trans.
        let host = HostCsrRef::new(rows, cols, &row_ptr_usize, &col_idx_usize, &csr_vals);
        let transposed = host.try_transpose().expect("CSR transpose");
        let t_csr = DeviceCsr::try_from_host_csr_ref(&backend, transposed.as_ref()).expect("T upload");
        let t_pers = PersistentDeviceCsr::try_from_device_csr(&backend, t_csr).expect("T prebake");
        let y_in = &y_pool[..rows];
        let mut yt_in_buf = backend.raw_alloc::<Complex64>(rows).unwrap();
        let mut yt_out_buf = backend.raw_alloc::<Complex64>(cols).unwrap();
        backend.copy_h2d(y_in, &mut yt_in_buf);
        t_pers.try_apply(&backend, &yt_in_buf, &mut yt_out_buf).expect("T SpMV");
        let mut yt_csr = vec![Complex64::new(0.0, 0.0); cols];
        backend.copy_d2h(&yt_out_buf, &mut yt_csr);

        let mut yt_dense = vec![Complex64::new(0.0, 0.0); cols];
        gemv_c64(
            Transpose::Trans,
            cols,
            rows,
            Complex64::new(1.0, 0.0),
            &dense,
            cols,
            y_in,
            Complex64::new(0.0, 0.0),
            &mut yt_dense,
        );
        for j in 0..cols {
            assert_close_c64(yt_csr[j], yt_dense[j], 1e-12, 1e-12, "CSR Trans vs dense");
        }

        // ConjTrans (via AdjointDeviceCsr) for square matrices.
        if rows == cols {
            let adjoint = AdjointDeviceCsr::try_from_host_csr_ref(&backend, host).expect("adjoint upload");
            let mut yh_out_buf = backend.raw_alloc::<Complex64>(cols).unwrap();
            adjoint
                .try_apply_hermitian(&backend, &yt_in_buf, &mut yh_out_buf)
                .expect("adjoint apply");
            let mut yh_csr = vec![Complex64::new(0.0, 0.0); cols];
            backend.copy_d2h(&yh_out_buf, &mut yh_csr);

            let mut yh_dense = vec![Complex64::new(0.0, 0.0); cols];
            gemv_c64(
                Transpose::ConjTrans,
                cols,
                rows,
                Complex64::new(1.0, 0.0),
                &dense,
                cols,
                y_in,
                Complex64::new(0.0, 0.0),
                &mut yh_dense,
            );
            for j in 0..cols {
                assert_close_c64(yh_csr[j], yh_dense[j], 1e-12, 1e-12, "CSR ConjTrans vs dense");
            }
        }
    }
}

// ---------- Segmented reductions & 2D transpose properties ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn transpose_2d_round_trip_arbitrary_shapes(
        rows in 0usize..=40,
        cols in 0usize..=40,
        extra in 0usize..=7,
    ) {
        let len = rows * cols;
        let input: Vec<u64> = (0..len as u64).map(|k| k.wrapping_mul(2654435761)).collect();
        let mut mid = vec![u64::MAX; len + extra];
        let mut back = vec![u64::MAX; len + extra];

        transpose_2d(&input, &mut mid, rows, cols).expect("forward transpose");
        transpose_2d(&mid[..len], &mut back, cols, rows).expect("reverse transpose");

        assert_eq!(&back[..len], &input[..]);
        assert!(mid[len..].iter().all(|&v| v == u64::MAX));
        assert!(back[len..].iter().all(|&v| v == u64::MAX));
    }

    #[test]
    fn segmented_sum_exactness_and_split_additivity(
        values in prop::collection::vec(small_f64(), 0..=64),
        raw_cuts in prop::collection::vec(0usize..=64, 1..=16),
    ) {
        let n = values.len();
        let mut offsets: Vec<i32> = Vec::with_capacity(raw_cuts.len() + 2);
        offsets.push(0);
        for c in raw_cuts {
            offsets.push((c % (n + 1)) as i32);
        }
        offsets.push(n as i32);
        offsets.sort_unstable();

        let n_seg = offsets.len() - 1;
        let mut output = vec![f64::NAN; n_seg];
        segmented_sum(&values, &offsets, &mut output).expect("valid segmented_sum");

        // Exact agreement with direct per-segment sum.
        for seg in 0..n_seg {
            let s = offsets[seg] as usize;
            let e = offsets[seg + 1] as usize;
            let expected: f64 = values[s..e].iter().copied().sum();
            assert_eq!(output[seg], expected, "segment {seg} mismatch");
        }

        // Splitting any segment into two preserves the sum.
        if n_seg > 0 {
            let s = offsets[0];
            let e = offsets[1];
            let mid = s + (e - s) / 2;
            let mut split_offsets = offsets.clone();
            split_offsets.insert(1, mid);
            let mut split_out = vec![f64::NAN; n_seg + 1];
            segmented_sum(&values, &split_offsets, &mut split_out).expect("split segmented_sum");
            assert_close_f64(split_out[0] + split_out[1], output[0], 1e-14, 1e-14, "split additivity");
            assert_eq!(&split_out[2..], &output[1..]);
        }
    }
}
