//! Independent graded-Duffy certification of fixed discrete panel potentials.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::integration::gauss::gauss_legendre;
use sonium_bem::core::postprocess::pressure::prepared::{
    FieldQuadratureConfig, try_adaptive_field_coefficients, try_seven_point_field_coefficients,
};

// A target-projected fan with an exponential radial chart resolves d/h=0.001
// independently of the production four-way geometric subdivision.
fn direct(x: [f64; 3], k: f64, order: usize) -> [Complex64; 8] {
    let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let anchor = [x[0], x[1], 0.];
    let delta = x[2].abs();
    let (nodes, weights) = gauss_legendre(order);
    let mut out = [Complex64::new(0., 0.); 8];
    for edge in 0..3 {
        let a: [f64; 3] = std::array::from_fn(|i| vertices[edge][i] - anchor[i]);
        let b: [f64; 3] = std::array::from_fn(|i| vertices[(edge + 1) % 3][i] - anchor[i]);
        let jac = (a[0] * b[1] - a[1] * b[0]).abs();
        if jac == 0. {
            continue;
        }
        let edge_vector = [b[0] - a[0], b[1] - a[1]];
        let edge_length2 = edge_vector.iter().map(|v| v * v).sum::<f64>();
        let foot = (-(a[0] * edge_vector[0] + a[1] * edge_vector[1]) / edge_length2).clamp(0., 1.);
        let closest = [a[0] + foot * edge_vector[0], a[1] + foot * edge_vector[1]];
        let angular_scale = ((closest[0] * closest[0] + closest[1] * closest[1] + delta * delta)
            / edge_length2)
            .sqrt();
        for (span, sign) in [(foot, -1.), (1. - foot, 1.)] {
            if span == 0. {
                continue;
            }
            let angular_length = (span / angular_scale).asinh();
            for (&v, &wv) in nodes.iter().zip(&weights) {
                let angular_z = (v + 1.) * 0.5 * angular_length;
                let s = foot + sign * angular_scale * angular_z.sinh();
                let ds = 0.5 * angular_length * angular_scale * angular_z.cosh();
                let direction = std::array::from_fn::<_, 3, _>(|i| (1. - s) * a[i] + s * b[i]);
                let direction_norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
                let radial_scale = delta / direction_norm;
                let radial_length = (1. / radial_scale).asinh();
                for (&u, &wu) in nodes.iter().zip(&weights) {
                    let z = (u + 1.) * 0.5 * radial_length;
                    let t = radial_scale * z.sinh();
                    let dt = 0.5 * radial_length * radial_scale * z.cosh();
                    let y = std::array::from_fn::<_, 3, _>(|i| anchor[i] + t * direction[i]);
                    let rvec = std::array::from_fn::<_, 3, _>(|i| y[i] - x[i]);
                    let r = rvec.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let unit = rvec.map(|v| v / r);
                    let g = Complex64::new((k * r).cos(), (k * r).sin())
                        / (4. * std::f64::consts::PI * r);
                    let z1 = Complex64::new(-1. / r, k);
                    let z2 = Complex64::new(2. / (r * r) - k * k, -2. * k / r);
                    let weight = wu * wv * jac * t * dt * ds;
                    out[0] += g * z1 * unit[2] * weight;
                    out[1] += g * weight;
                    for axis in 0..3 {
                        let normal = if axis == 2 { 1. } else { 0. };
                        out[2 + 2 * axis] += -g
                            * (z2 * unit[2] * unit[axis]
                                + z1 * (normal - unit[2] * unit[axis]) / r)
                            * weight;
                        out[3 + 2 * axis] += -g * z1 * unit[axis] * weight;
                    }
                }
            }
        }
    }
    out
}
fn relative(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt()
        / b.iter()
            .map(|b| b.norm_sqr())
            .sum::<f64>()
            .sqrt()
            .max(1e-30)
}

#[test]
fn near_centers_edges_vertices_and_high_phase_are_certified() {
    let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    // Pressure-integral budget is 1e-6, distinct from the 1e-2 physical target.
    for k in [0.5, 20.] {
        for anchor in [[1. / 3., 1. / 3.], [0.5, 0.], [0., 0.], [0.499, 0.499]] {
            for distance in [10., 1., 0.1, 0.01, 0.001] {
                let x = [anchor[0], anchor[1], distance];
                let r48 = direct(x, k, 48);
                let r72 = direct(x, k, 72);
                let reference_error = relative(&r48, &r72);
                assert!(
                    reference_error < 1e-8,
                    "reference k={k} x={x:?} error={reference_error}"
                );
                let actual = try_adaptive_field_coefficients(
                    triangle,
                    x,
                    k,
                    true,
                    FieldQuadratureConfig::default(),
                )
                .unwrap();
                // Certify pressure and derivative channels separately so a large
                // near derivative cannot mask an inaccurate pressure potential.
                let pressure_error = relative(&actual.values[..2], &r72[..2]);
                let gradient_error = relative(&actual.values[2..], &r72[2..]);
                println!(
                    "B6_REFERENCE,k={k},d={distance},x={},y={},leaves={},pressure={pressure_error:e},gradient={gradient_error:e},reference={reference_error:e}",
                    anchor[0], anchor[1], actual.leaves
                );
                assert!(
                    pressure_error < 1e-6,
                    "potential k={k} x={x:?}: {pressure_error}"
                );
                assert!(
                    gradient_error < 1e-6,
                    "gradient k={k} x={x:?}: {gradient_error}"
                );
            }
        }
    }
}

#[test]
fn exhaustion_and_boundary_limits_never_publish_partial_panels() {
    let v = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let tight = FieldQuadratureConfig {
        maximum_leaves: 1,
        ..Default::default()
    };
    assert!(try_adaptive_field_coefficients(v, [0.3, 0.3, 0.001], 1., true, tight).is_err());
    assert!(
        try_adaptive_field_coefficients(v, [0.3, 0.3, 0.], 1., true, Default::default()).is_err()
    );
    assert!(try_seven_point_field_coefficients(v, [0., 0., 0.], 1., false).is_err());
}

#[test]
fn analytic_gradient_matches_independent_pressure_difference() {
    let v = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let x = [0.3, 0.3, 0.01];
    let actual = try_adaptive_field_coefficients(v, x, 2., true, Default::default()).unwrap();
    for axis in 0..3 {
        let step = 1e-6;
        let mut plus = x;
        plus[axis] += step;
        let mut minus = x;
        minus[axis] -= step;
        let a = direct(plus, 2., 72);
        let b = direct(minus, 2., 72);
        for layer in 0..2 {
            let finite = (a[layer] - b[layer]) / (2. * step);
            assert!(
                (finite - actual.values[2 + 2 * axis + layer]).norm() < 1e-6 * (1. + finite.norm())
            );
        }
    }
}
