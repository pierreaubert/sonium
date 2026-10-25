//! Independent graded-Duffy certification of fixed discrete panel potentials.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_bem::core::integration::gauss::gauss_legendre;
use sonium_bem::core::postprocess::pressure::prepared::{
    FieldQuadratureConfig, try_adaptive_field_coefficients, try_seven_point_field_coefficients,
};

// A target-projected fan with an exponential radial chart resolves d/h=0.001
// independently of the production four-way geometric subdivision.
fn direct_rule(x: [f64; 3], k: f64, order: usize, subtract: bool) -> [Complex64; 8] {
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
                    if subtract {
                        let (a, b) = helmholtz_remainders(k * r);
                        let scale = weight / (4. * std::f64::consts::PI);
                        out[0] += b * unit[2] * scale / (r * r);
                        for axis in 0..3 {
                            let normal = if axis == 2 { 1. } else { 0. };
                            out[2 + 2 * axis] -=
                                (a * unit[2] * unit[axis] + b * normal) * scale / (r * r * r);
                        }
                    } else {
                        out[0] += g * z1 * unit[2] * weight;
                    }
                    out[1] += g * weight;
                    for axis in 0..3 {
                        let normal = if axis == 2 { 1. } else { 0. };
                        if !subtract {
                            out[2 + 2 * axis] += -g
                                * (z2 * unit[2] * unit[axis]
                                    + z1 * (normal - unit[2] * unit[axis]) / r)
                                * weight;
                        }
                        out[3 + 2 * axis] += -g * z1 * unit[axis] * weight;
                    }
                }
            }
        }
    }
    if subtract {
        let (potential, gradient) = laplace_double_layer(x);
        out[0] += Complex64::new(potential, 0.);
        for axis in 0..3 {
            out[2 + 2 * axis] += Complex64::new(gradient[axis], 0.);
        }
    }
    out
}
fn direct(x: [f64; 3], k: f64, order: usize) -> [Complex64; 8] {
    direct_rule(x, k, order, false)
}

// Closed-form oriented solid angle and its analytic target derivative.
// At an interior projection the denominator stays O(h^3), so this avoids
// cancellation of O(1/d) terms in the Laplace double-layer gradient.
fn laplace_double_layer(x: [f64; 3]) -> (f64, [f64; 3]) {
    let v = [
        [-x[0], -x[1], -x[2]],
        [1. - x[0], -x[1], -x[2]],
        [-x[0], 1. - x[1], -x[2]],
    ];
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f64>();
    let r = v.map(|v| dot(v, v).sqrt());
    let d = [dot(v[0], v[1]), dot(v[1], v[2]), dot(v[2], v[0])];
    let denominator = r[0] * r[1] * r[2] + d[0] * r[2] + d[1] * r[0] + d[2] * r[1];
    let determinant = -x[2];
    let gradient = std::array::from_fn(|axis| {
        let dr = std::array::from_fn::<_, 3, _>(|j| -v[j][axis] / r[j]);
        let mut derivative = dr[0] * r[1] * r[2] + r[0] * dr[1] * r[2] + r[0] * r[1] * dr[2];
        for j in 0..3 {
            let next = (j + 1) % 3;
            let opposite = (j + 2) % 3;
            derivative += -(v[j][axis] + v[next][axis]) * r[opposite] + d[j] * dr[opposite];
        }
        let dd = if axis == 2 { -1. } else { 0. };
        -(denominator * dd - determinant * derivative)
            / (2. * std::f64::consts::PI * (denominator * denominator + determinant * determinant))
    });
    (
        -determinant.atan2(denominator) / (2. * std::f64::consts::PI),
        gradient,
    )
}
fn helmholtz_remainders(z: f64) -> (Complex64, Complex64) {
    if z.abs() < 0.25 {
        let mut term = Complex64::new(1., 0.);
        let mut a = Complex64::new(0., 0.);
        let mut b = a;
        for n in 1..=20 {
            term *= Complex64::new(0., z) / n as f64;
            if n >= 2 {
                b += term * (n as f64 - 1.);
                a += term * (n as f64 - 1.) * (n as f64 - 3.);
            }
        }
        (a, b)
    } else {
        let e = Complex64::from_polar(1., z);
        (
            e * Complex64::new(3. - z * z, -3. * z) - 3.,
            e * Complex64::new(-1., z) + 1.,
        )
    }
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
                let x = [anchor[0], anchor[1], distance * 2.0_f64.sqrt()];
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
                let mut layer_error = 0.0_f64;
                for layer in 0..2 {
                    let potential =
                        (actual.values[layer] - r72[layer]).norm() / r72[layer].norm().max(1e-30);
                    let a: Vec<_> = (0..3)
                        .map(|axis| actual.values[2 + 2 * axis + layer])
                        .collect();
                    let b: Vec<_> = (0..3).map(|axis| r72[2 + 2 * axis + layer]).collect();
                    let derivative = relative(&a, &b);
                    layer_error = layer_error.max(potential).max(derivative);
                }
                assert!(
                    layer_error < 1e-6,
                    "separate D/S layers k={k} x={x:?}: {layer_error}"
                );
                println!(
                    "B6_REFERENCE,k={k},d={distance},x={},y={},leaves={},pressure={pressure_error:e},gradient={gradient_error:e},layers={layer_error:e},reference={reference_error:e}",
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

#[cfg(feature = "cuda")]
#[test]
fn native_prepared_pressure_gradient_reuse_and_invalidation() {
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::CudaBemPreparedFieldWorkspace;
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, DeviceBufferLike, MemoryPool, MemoryPoolConfig};
    // Native requirement: an unavailable device is a failure, never a skip.
    let backend = CudaBackend::new_default().expect("B6 requires native CUDA");
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(128 << 20)).unwrap();
    let mut element = generate_icosphere_mesh(1., 0).elements.remove(0);
    element.connectivity = vec![0, 1, 2];
    element.dof_addresses = vec![0];
    let prescribed = Complex64::new(0.0003, -0.0001);
    let admittance = Complex64::new(0.0001, 0.0002);
    element.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
        velocity: vec![prescribed],
        admittance,
    };
    let nodes = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let points = [
        [0.3, 0.3, 0.001],
        [0.5, 0., 0.001],
        [0., 0., 0.001],
        [0.3, 0.3, 10.],
    ];
    let physics = PhysicsParams::new(20. * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[element.clone()],
        &nodes,
        &points,
        &physics,
        true,
        Default::default(),
        100,
    )
    .unwrap();
    assert_eq!(field.correction_pairs(), 4); // high phase also corrects the far pair
    let mut pressure = pool.try_alloc::<Complex64>(1).unwrap();
    for value in [Complex64::new(0.8, 0.3), Complex64::new(-0.2, 0.7)] {
        pool.backend()
            .try_copy_h2d(&[value], pressure.raw_mut())
            .unwrap();
        let before = pool.backend().begin_runtime_stats();
        let result = field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .unwrap();
        let stats = pool.backend().runtime_stats_since(before);
        assert_eq!(stats.allocation_operations, 0);
        assert_eq!(stats.transfer.h2d_bytes, 0);
        assert!(stats.transfer.d2h_bytes <= 32, "{stats:?}");
        let mut actual = vec![Complex64::new(0., 0.); 16];
        pool.backend().try_copy_d2h(result, &mut actual).unwrap();
        for (row, &point) in points.iter().enumerate() {
            let reference = direct(point, 20., 72);
            let velocity = prescribed + admittance * value;
            for channel in 0..4 {
                let expected = reference[2 * channel] * value
                    - Complex64::new(0., physics.pressure_factor)
                        * reference[2 * channel + 1]
                        * velocity;
                assert!(
                    (actual[4 * row + channel] - expected).norm() < 1e-6 * (1. + expected.norm()),
                    "row{row} channel{channel}: {} != {expected}",
                    actual[4 * row + channel]
                );
            }
        }
    }
    pool.backend()
        .try_copy_h2d(&[Complex64::new(f64::NAN, 0.)], pressure.raw_mut())
        .unwrap();
    assert!(
        field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .is_err()
    );
    pool.backend()
        .try_copy_h2d(&[Complex64::new(-0.2, 0.7)], pressure.raw_mut())
        .unwrap();
    assert!(
        field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .is_ok()
    );
    let changed = PhysicsParams::new(physics.frequency * 1.01, 343., 1.21, false);
    assert!(
        field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &changed)
            .is_err()
    );
    let interior = PhysicsParams::new(physics.frequency, 343., 1.21, true);
    assert!(
        field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &interior)
            .is_err()
    );
    assert!(
        CudaBemPreparedFieldWorkspace::try_new(
            &pool,
            &[element.clone()],
            &nodes,
            &[[0.3, 0.3, 0.]],
            &physics,
            false,
            Default::default(),
            100
        )
        .is_err()
    );
    assert!(
        CudaBemPreparedFieldWorkspace::try_new(
            &pool,
            &[element.clone()],
            &nodes,
            &points,
            &physics,
            false,
            Default::default(),
            0
        )
        .is_err()
    );
    let mut empty = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[element.clone()],
        &nodes,
        &[],
        &physics,
        false,
        Default::default(),
        0,
    )
    .unwrap();
    assert!(
        empty
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .unwrap()
            .is_empty()
    );
    let mut changed_element = element.clone();
    changed_element.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0., 0.)]);
    let mut changed_field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[changed_element],
        &nodes,
        &[points[3]],
        &physics,
        false,
        Default::default(),
        100,
    )
    .unwrap();
    let out = changed_field
        .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
        .unwrap();
    let mut actual = [Complex64::new(0., 0.)];
    pool.backend().try_copy_d2h(out, &mut actual).unwrap();
    let reference = direct(points[3], 20., 72);
    assert!((actual[0] - reference[0] * Complex64::new(-0.2, 0.7)).norm() < 1e-8);
}

#[cfg(feature = "cuda")]
#[test]
fn native_prepared_narrow_gap_preserves_pressure_gradient_cancellation() {
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::CudaBemPreparedFieldWorkspace;
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    let pool = MemoryPool::new(
        CudaBackend::new_default().expect("B6 requires native CUDA"),
        MemoryPoolConfig::with_cap(128 << 20),
    )
    .unwrap();
    let mut lower = generate_icosphere_mesh(1., 0).elements.remove(0);
    lower.connectivity = vec![0, 1, 2];
    lower.dof_addresses = vec![0];
    lower.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0., 0.)]);
    let mut upper = lower.clone();
    upper.connectivity = vec![3, 5, 4];
    upper.dof_addresses = vec![1];
    let nodes = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 0.002],
        [1., 0., 0.002],
        [0., 1., 0.002],
    ];
    let points = [[0.3, 0.3, 0.001], [0.5, 0., 0.001], [0., 0., 0.001]];
    let physics = PhysicsParams::new(20. * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[lower, upper],
        &nodes,
        &points,
        &physics,
        true,
        Default::default(),
        6,
    )
    .unwrap();
    assert_eq!(field.correction_pairs(), 6);
    let mut pressure = pool.try_alloc::<Complex64>(2).unwrap();
    for traces in [
        [Complex64::new(0.8, 0.3), Complex64::new(-0.2, 0.7)],
        [Complex64::new(0.8, 0.3); 2],
    ] {
        pool.backend()
            .try_copy_h2d(&traces, pressure.raw_mut())
            .unwrap();
        let output = field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .unwrap();
        let mut actual = vec![Complex64::new(0., 0.); 12];
        pool.backend().try_copy_d2h(output, &mut actual).unwrap();
        for (row, &point) in points.iter().enumerate() {
            let reference = direct(point, 20., 72);
            for channel in 0..4 {
                let sum = if channel == 3 {
                    traces[0] - traces[1]
                } else {
                    traces[0] + traces[1]
                };
                let expected = reference[2 * channel] * sum;
                assert!(
                    (actual[4 * row + channel] - expected).norm() < 1e-6 * (1. + expected.norm()),
                    "narrow gap row{row} channel{channel}: {} vs {expected}",
                    actual[4 * row + channel]
                );
            }
        }
    }
}

#[test]
fn deep_near_coefficients_match_solid_angle_subtracted_duffy_reference() {
    let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let quadrature = FieldQuadratureConfig {
        diameter_distance_ratio: 0.03125,
        maximum_leaves: 1_000_000,
        maximum_depth: 32,
        ..Default::default()
    };
    for ratio in [1e-5, 1e-6] {
        let point = [0.333333333333333, 0.333333333333333, ratio * 2.0_f64.sqrt()];
        let reference48 = direct_rule(point, 0.5, 48, true);
        let reference72 = direct_rule(point, 0.5, 72, true);
        let reference_change = relative(&reference48, &reference72);
        assert!(
            reference_change < 1e-8,
            "deep independent reference ratio{ratio}: {reference_change}"
        );
        let actual =
            try_adaptive_field_coefficients(triangle, point, 0.5, true, quadrature).unwrap();
        let mut maximum = 0.0_f64;
        for layer in 0..2 {
            maximum = maximum.max(
                (actual.values[layer] - reference72[layer]).norm() / reference72[layer].norm(),
            );
            let a: Vec<_> = (0..3)
                .map(|axis| actual.values[2 + 2 * axis + layer])
                .collect();
            let b: Vec<_> = (0..3)
                .map(|axis| reference72[2 + 2 * axis + layer])
                .collect();
            maximum = maximum.max(relative(&a, &b));
        }
        println!(
            "B6_DEEP,d={ratio},reference={reference_change:e},layers={maximum:e},leaves={}",
            actual.leaves
        );
        assert!(maximum < 1e-6, "deep coefficients ratio{ratio}: {maximum}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn native_deep_near_gradients_match_independent_subtracted_reference() {
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::CudaBemPreparedFieldWorkspace;
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    let pool = MemoryPool::new(
        CudaBackend::new_default().expect("native CUDA required"),
        MemoryPoolConfig::with_cap(128 << 20),
    )
    .unwrap();
    let mut element = generate_icosphere_mesh(1., 0).elements.remove(0);
    element.connectivity = vec![0, 1, 2];
    element.dof_addresses = vec![0];
    let physics = PhysicsParams::new(0.5 * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    // p=0 returns S; p=1 returns D+S, so two resident applications certify
    // the independent single- and double-layer channels without huge subtraction.
    element.boundary_condition =
        BoundaryCondition::Velocity(vec![Complex64::new(0., 1. / physics.pressure_factor)]);
    let triangle = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let points = [
        [0.333333333333333, 0.333333333333333, 1e-5 * 2.0_f64.sqrt()],
        [0.333333333333333, 0.333333333333333, 1e-6 * 2.0_f64.sqrt()],
    ];
    let quadrature = FieldQuadratureConfig {
        diameter_distance_ratio: 0.03125,
        maximum_leaves: 1_000_000,
        maximum_depth: 32,
        ..Default::default()
    };
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[element],
        &triangle,
        &points,
        &physics,
        true,
        quadrature,
        2,
    )
    .unwrap();
    let mut pressure = pool.try_alloc::<Complex64>(1).unwrap();
    let mut results = Vec::new();
    for value in [0., 1.] {
        pool.backend()
            .try_copy_h2d(&[Complex64::new(value, 0.)], pressure.raw_mut())
            .unwrap();
        let out = field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .unwrap();
        let mut host = vec![Complex64::new(0., 0.); 8];
        pool.backend().try_copy_d2h(out, &mut host).unwrap();
        results.push(host);
    }
    for (row, &point) in points.iter().enumerate() {
        let reference = direct_rule(point, 0.5, 72, true);
        for layer in 0..2 {
            let observed: Vec<_> = (0..4)
                .map(|channel| {
                    if layer == 0 {
                        results[1][4 * row + channel] - results[0][4 * row + channel]
                    } else {
                        results[0][4 * row + channel]
                    }
                })
                .collect();
            assert!((observed[0] - reference[layer]).norm() / reference[layer].norm() < 1e-6);
            let gradient: Vec<_> = (0..3).map(|axis| reference[2 + 2 * axis + layer]).collect();
            let error = relative(&observed[1..], &gradient);
            assert!(error < 1e-6, "deep native row{row} layer{layer}: {error}");
        }
    }
    let delta = 1e-6 * 2.0_f64.sqrt();
    let mut lower = generate_icosphere_mesh(1., 0).elements.remove(0);
    lower.connectivity = vec![0, 1, 2];
    lower.dof_addresses = vec![0];
    lower.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0., 0.)]);
    let mut upper = lower.clone();
    upper.connectivity = vec![3, 5, 4];
    upper.dof_addresses = vec![1];
    let gap_nodes = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 2. * delta],
        [1., 0., 2. * delta],
        [0., 1., 2. * delta],
    ];
    let gap_point = [[0.333333333333333, 0.333333333333333, delta]];
    let gap_boundary = [lower, upper];
    let bounded = FieldQuadratureConfig {
        maximum_leaves: 100,
        ..quadrature
    };
    assert!(
        CudaBemPreparedFieldWorkspace::try_new(
            &pool,
            &gap_boundary,
            &gap_nodes,
            &gap_point,
            &physics,
            true,
            bounded,
            2
        )
        .is_err(),
        "exhaustion must return an error, never a partial panel"
    );
    let mut gap = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &gap_boundary,
        &gap_nodes,
        &gap_point,
        &physics,
        true,
        quadrature,
        2,
    )
    .unwrap();
    let mut gap_pressure = pool.try_alloc::<Complex64>(2).unwrap();
    pool.backend()
        .try_copy_h2d(&[Complex64::new(1., 0.); 2], gap_pressure.raw_mut())
        .unwrap();
    let output = gap
        .try_evaluate_scattered(pool.backend(), gap_pressure.raw(), &physics)
        .unwrap();
    let mut actual = [Complex64::new(0., 0.); 4];
    pool.backend().try_copy_d2h(output, &mut actual).unwrap();
    let reference = direct_rule(gap_point[0], 0.5, 72, true);
    assert!((actual[0] - 2. * reference[0]).norm() < 1e-6);
    assert!(
        actual[3].norm() < 1e-6,
        "deep opposing-panel normal gradients must cancel: {}",
        actual[3]
    );
}

#[cfg(feature = "cuda")]
#[test]
fn native_uncorrected_far_base_preserves_large_propagation_phase() {
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::CudaBemPreparedFieldWorkspace;
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    let pool = MemoryPool::new(
        CudaBackend::new_default().expect("native CUDA required"),
        MemoryPoolConfig::with_cap(128 << 20),
    )
    .unwrap();
    let mut element = generate_icosphere_mesh(1., 0).elements.remove(0);
    element.connectivity = vec![0, 1, 2];
    element.dof_addresses = vec![0];
    let physics = PhysicsParams::new(20. * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    element.boundary_condition =
        BoundaryCondition::Velocity(vec![Complex64::new(0., 1. / physics.pressure_factor)]);
    let scale = 0.01;
    let triangle = [[0., 0., 0.], [scale, 0., 0.], [0., scale, 0.]];
    let points = [
        [scale / 3., scale / 3., 100.],
        [scale / 3., scale / 3., 200.],
    ];
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[element],
        &triangle,
        &points,
        &physics,
        true,
        Default::default(),
        0,
    )
    .unwrap();
    assert_eq!(
        field.correction_pairs(),
        0,
        "exercise native seven-sample arithmetic, not CPU replacements"
    );
    let mut pressure = pool.try_alloc::<Complex64>(1).unwrap();
    let mut results = Vec::new();
    for value in [0., 1.] {
        pool.backend()
            .try_copy_h2d(&[Complex64::new(value, 0.)], pressure.raw_mut())
            .unwrap();
        let output = field
            .try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)
            .unwrap();
        let mut host = vec![Complex64::new(0., 0.); 8];
        pool.backend().try_copy_d2h(output, &mut host).unwrap();
        results.push(host);
    }
    for (row, point) in points.into_iter().enumerate() {
        let scaled = point.map(|x| x / scale);
        let a = direct(scaled, 20. * scale, 48);
        let b = direct(scaled, 20. * scale, 72);
        assert!(relative(&a, &b) < 1e-8);
        for layer in 0..2 {
            let actual: Vec<_> = (0..4)
                .map(|c| {
                    if layer == 0 {
                        results[1][4 * row + c] - results[0][4 * row + c]
                    } else {
                        results[0][4 * row + c]
                    }
                })
                .collect();
            let pressure_reference = b[layer] * if layer == 0 { 1. } else { scale };
            let gradient_reference: Vec<_> = (0..3)
                .map(|axis| b[2 + 2 * axis + layer] * if layer == 0 { 1. / scale } else { 1. })
                .collect();
            assert!((actual[0] - pressure_reference).norm() / pressure_reference.norm() < 1e-6);
            assert!((actual[0] * pressure_reference.conj()).arg().abs() < 1e-6);
            assert!(relative(&actual[1..], &gradient_reference) < 1e-6);
        }
    }
}
