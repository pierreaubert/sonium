//! Deterministic adversarial / fuzz-regression suite for `sonium-wave`.
//!
//! Exercises thousands of hostile and boundary inputs (Rayleigh `ka -> 1e-12`,
//! geometric `ka -> 1e3`, poles, coincident points, NaN/Inf, zero-length slices,
//! extreme coordinates) to ensure checked APIs fail cleanly with typed errors
//! and numerical paths never panic or silently emit NaN on valid inputs.

// Rust guideline compliant 2026-10-09

use sonium_wave::Point;
use sonium_wave::analytical::{
    FluidCylinderTransmission2d, FluidSphereTransmission3d, suggested_cylinder_terms,
    suggested_sphere_terms, try_cylinder_directivity_2d, try_cylinder_scattering_2d,
    try_cylinder_scattering_cross_section_2d, try_damped_wave_1d, try_helmholtz_1d_mode,
    try_plane_wave_1d, try_plane_wave_2d, try_pulsating_sphere_3d, try_rigid_duct_1d_mode,
    try_soft_sphere_scattering_3d, try_sphere_scattering_3d, try_standing_wave_1d,
};
use sonium_wave::special::helmholtz::{
    try_all_kernels_3d, try_greens_function_2d, try_greens_function_3d,
    try_greens_function_adjoint_derivative_3d, try_greens_function_gradient_2d,
    try_greens_function_gradient_3d, try_greens_function_hypersingular_3d,
    try_greens_function_normal_derivative_3d, try_laplace_greens_function_2d,
    try_laplace_greens_function_3d,
};
use sonium_wave::special::{
    try_associated_legendre, try_associated_legendre_single, try_legendre_p,
    try_legendre_p_derivative, try_legendre_polynomials, try_legendre_polynomials_derivative,
    try_normalized_associated_legendre,
};
use sonium_wave::special::spherical::{
    try_spherical_bessel_j, try_spherical_bessel_j_batch_into, try_spherical_bessel_j_derivative,
    try_spherical_bessel_j_into, try_spherical_bessel_y, try_spherical_bessel_y_derivative,
    try_spherical_hankel_first_kind,
};
use std::f64::consts::PI;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

const ADVERSARIAL_SCALARS: &[f64] = &[
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    0.0,
    -0.0,
    -1.0,
    -1e-12,
    f64::MIN_POSITIVE,
    1e-300,
    1e-15,
    1e-12,
    1e-8,
    1e-4,
    1.0,
    PI,
    1e3,
    1e100,
    f64::MAX,
];

#[test]
fn fuzz_spherical_special_functions_adversarial_matrix() {
    let mut workspace = Vec::new();
    let mut output = vec![0.0; 64];

    for &x in ADVERSARIAL_SCALARS {
        for &order in &[0usize, 1, 2, 5, 16, 40] {
            let _ = try_spherical_bessel_j(order, x);
            let _ = try_spherical_bessel_y(order, x);
            let _ = try_spherical_bessel_j_derivative(order, x);
            let _ = try_spherical_bessel_y_derivative(order, x);
            for &sign in &[-1.0, 0.0, 1.0, f64::NAN, f64::INFINITY] {
                let _ = try_spherical_hankel_first_kind(order, x, sign);
            }
            if order <= output.len() {
                let _ = try_spherical_bessel_j_into(order, x, &mut output[..order], &mut workspace);
            }
            let _ = try_spherical_bessel_j_batch_into(order, &[x, 1.0], &mut output, &mut workspace);
            let _ = try_spherical_bessel_j_batch_into(order, &[], &mut [], &mut workspace);
        }
    }

    // Extreme ka sweep from 1e-12 to 1e3: j_n and j_n' must remain finite for all valid x.
    let mut rng = SplitMix64::new(0x50a1_0001);
    for _ in 0..500 {
        let log_x = -12.0 + 15.0 * rng.next_unit();
        let x = 10.0_f64.powf(log_x);
        let order = 1 + (rng.next_u64() as usize % 30);
        let j = try_spherical_bessel_j(order, x).expect("j_n finite for 1e-12..=1e3");
        let jd = try_spherical_bessel_j_derivative(order, x).expect("j_n' finite for 1e-12..=1e3");
        assert!(j.iter().all(|v| v.is_finite()));
        assert!(jd.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn fuzz_legendre_adversarial_matrix() {
    let pole_scalars = [
        -1.0 - 1e-12,
        -1.0,
        -1.0 + 1e-15,
        -1.0 + 1e-12,
        -1.0 + 1e-8,
        0.0,
        1.0 - 1e-8,
        1.0 - 1e-12,
        1.0 - 1e-15,
        1.0,
        1.0 + 1e-12,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e50,
    ];
    for &x in &pole_scalars {
        for &order in &[0usize, 1, 2, 10, 25] {
            let p = try_legendre_polynomials(order, x);
            let dp = try_legendre_polynomials_derivative(order, x);
            if order >= 1 && x.is_finite() && x.abs() <= 1.0 {
                let pv = p.expect("P_n finite on [-1, 1]");
                let dpv = dp.expect("P'_n finite on [-1, 1]");
                assert!(pv.iter().all(|v| v.is_finite()));
                assert!(dpv.iter().all(|v| v.is_finite()));
            }
            let _ = try_legendre_p(order, x);
            let _ = try_legendre_p_derivative(order, x);
            for m in [0usize, 1, 2, order, order + 1] {
                let _ = try_associated_legendre(order, m, x);
                let _ = try_normalized_associated_legendre(order, m, x);
                let _ = try_associated_legendre_single(order, m, x);
            }
        }
    }
}

#[test]
fn fuzz_greens_functions_adversarial_matrix() {
    let mut rng = SplitMix64::new(0x50a1_0002);
    for &r in ADVERSARIAL_SCALARS {
        for &k in ADVERSARIAL_SCALARS {
            let _ = try_greens_function_3d(r, k);
            let _ = try_greens_function_2d(r, k);
        }
        let _ = try_laplace_greens_function_3d(r);
        let _ = try_laplace_greens_function_2d(r);
    }

    // Coincident, NaN/Inf, and extreme-coordinate point pairs.
    let bad_points = [
        Point::new_3d(0.0, 0.0, 0.0),
        Point::new_3d(f64::NAN, 0.0, 0.0),
        Point::new_3d(f64::INFINITY, 1.0, 0.0),
        Point::new_3d(1e200, -1e200, 1e200),
        Point::new_3d(1e-16, 0.0, 0.0),
    ];
    let normals = [[1.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0], [f64::INFINITY, 0.0, 0.0]];

    for p1 in &bad_points {
        for p2 in &bad_points {
            for n in &normals {
                for &k in &[0.0, 1.0, -1.0, f64::NAN, f64::INFINITY, 1e3] {
                    let _ = try_greens_function_gradient_3d(p1, p2, k);
                    let _ = try_greens_function_normal_derivative_3d(p1, p2, n, k);
                    let _ = try_greens_function_adjoint_derivative_3d(p1, p2, n, k);
                    let _ = try_greens_function_hypersingular_3d(p1, p2, n, n, k);
                    let _ = try_all_kernels_3d(p1, p2, n, n, k);
                    let _ = try_greens_function_gradient_2d(&[p1.x, p1.y], &[p2.x, p2.y], k);
                }
            }
        }
    }

    // 500 random valid pairs must always succeed with finite results.
    for _ in 0..500 {
        let p1 = Point::new_3d(rng.next_unit() * 10.0, rng.next_unit() * 10.0, rng.next_unit() * 10.0);
        let p2 = Point::new_3d(
            p1.x + 1e-6 + rng.next_unit() * 10.0,
            p1.y + rng.next_unit() * 10.0,
            p1.z + rng.next_unit() * 10.0,
        );
        let k = 10.0_f64.powf(-6.0 + 9.0 * rng.next_unit());
        let (g, dny, dnx, d2) =
            try_all_kernels_3d(&p1, &p2, &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], k)
                .expect("valid 3D pair must succeed");
        assert!(g.re.is_finite() && dny.re.is_finite() && dnx.re.is_finite() && d2.re.is_finite());
    }
}

#[test]
fn fuzz_scattering_and_1d_2d_3d_checked_apis() {
    // 1D checked APIs with adversarial inputs
    for &k in ADVERSARIAL_SCALARS {
        for &x_min in &[-1e10, 0.0, 1.0, f64::NAN, f64::INFINITY] {
            for &x_max in &[-1.0, 0.0, 1.0, 1e10, f64::NAN] {
                for &n in &[0usize, 1, 2, 5] {
                    let _ = try_plane_wave_1d(k, x_min, x_max, n);
                    let _ = try_standing_wave_1d(k, x_min, x_max, n);
                    let _ = try_damped_wave_1d(k, 0.1, x_min, x_max, n);
                }
            }
        }
        let _ = try_helmholtz_1d_mode(k, PI, 1, 5);
        let _ = try_rigid_duct_1d_mode(k, 1, 5);
    }

    // 2D & 3D scattering with Rayleigh ka -> 1e-12 up to moderate/high ka,
    // plus adversarial NaN/Inf/empty/interior grids.
    for &ka in &[1e-12, 1e-9, 1e-6, 1e-3, 0.1, 1.0, 10.0, 50.0] {
        let a = 1.0;
        let k = ka / a;
        let n_sph = suggested_sphere_terms(ka).min(120);
        let sph = try_sphere_scattering_3d(k, a, n_sph, vec![a, 2.0 * a], vec![0.0, PI / 2.0, PI])
            .unwrap_or_else(|e| panic!("rigid sphere failed at ka={ka}: {e}"));
        assert!(sph.pressure.iter().all(|p| p.re.is_finite() && p.im.is_finite()));

        let soft =
            try_soft_sphere_scattering_3d(k, a, n_sph, vec![a, 2.0 * a], vec![0.0, PI / 2.0, PI])
                .unwrap_or_else(|e| panic!("soft sphere failed at ka={ka}: {e}"));
        assert!(soft.pressure.iter().all(|p| p.re.is_finite() && p.im.is_finite()));

        if (1e-6..=50.0).contains(&ka) {
            let n_cyl = suggested_cylinder_terms(ka).min(120);
            let cyl = try_cylinder_scattering_2d(
                k,
                a,
                n_cyl,
                vec![a, 2.0 * a],
                vec![0.0, PI / 2.0, PI],
            )
            .unwrap_or_else(|e| panic!("cylinder failed at ka={ka}: {e}"));
            assert!(cyl.pressure.iter().all(|p| p.re.is_finite() && p.im.is_finite()));
        }
    }

    // Hostile grids & parameters must return Err, never panic.
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert!(try_sphere_scattering_3d(bad, 1.0, 10, vec![2.0], vec![0.0]).is_err());
        assert!(try_sphere_scattering_3d(1.0, bad, 10, vec![2.0], vec![0.0]).is_err());
        assert!(try_cylinder_scattering_2d(bad, 1.0, 10, vec![2.0], vec![0.0]).is_err());
        assert!(try_cylinder_directivity_2d(bad, 1.0, 10, vec![0.0]).is_err());
        assert!(try_cylinder_scattering_cross_section_2d(bad, 1.0, 10).is_err());
        assert!(try_plane_wave_2d(bad, 0.0, vec![0.0], vec![0.0]).is_err());
        assert!(try_pulsating_sphere_3d(bad, 1.0, 1.0, 343.0, 1.21, vec![2.0]).is_err());
        assert!(FluidCylinderTransmission2d::try_new(bad, 1.0, 1.5, 1.2, 2.0, 10).is_err());
        assert!(FluidSphereTransmission3d::try_new(bad, 1.0, 1.5, 1.2, 2.0, 10).is_err());
    }

    // Empty slices and interior points must return Err.
    assert!(try_sphere_scattering_3d(1.0, 1.0, 10, vec![], vec![0.0]).is_err());
    assert!(try_sphere_scattering_3d(1.0, 1.0, 10, vec![2.0], vec![]).is_err());
    assert!(try_sphere_scattering_3d(1.0, 1.0, 10, vec![0.5], vec![0.0]).is_err());
    assert!(try_sphere_scattering_3d(1.0, 1.0, 0, vec![2.0], vec![0.0]).is_err());
    assert!(try_cylinder_scattering_2d(1.0, 1.0, 10, vec![], vec![0.0]).is_err());
    assert!(try_cylinder_scattering_2d(1.0, 1.0, 10, vec![0.5], vec![0.0]).is_err());
    assert!(try_plane_wave_2d(1.0, 0.0, vec![], vec![0.0]).is_err());
}
