//! Exact polynomial, progressive/standing-wave and invalid-data field checks.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    guide::{GuideElement, GuideMesh, GuideNode},
    guide_field::GuideField,
};
use std::collections::BTreeMap;

fn mesh(degree: usize, h: f64) -> GuideMesh {
    let mut nodes = vec![[0., 0.], [h, 0.], [0., h]];
    if degree == 2 {
        nodes.extend([[h / 2., 0.], [h / 2., h / 2.], [0., h / 2.]]);
    }
    GuideMesh {
        elements: vec![GuideElement {
            nodes: (0..nodes.len()).collect(),
            metadata: BTreeMap::new(),
        }],
        nodes: nodes
            .into_iter()
            .map(|[x, y]| GuideNode { x, y, z: 0. })
            .collect(),
        metadata: BTreeMap::new(),
    }
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 5e-11 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn affine_complex_pressure_has_exact_gradient_euler_velocity_and_rms_intensity() {
    let mesh = mesh(1, 0.02);
    let p: Vec<_> = mesh
        .nodes
        .iter()
        .map(|n| [1. + 2. * n.x + 3. * n.y, -2. + 5. * n.x - 7. * n.y])
        .collect();
    let rho = 1.21;
    let f = 1800.;
    let rw = rho * std::f64::consts::TAU * f;
    let field = GuideField::new(&mesh, &p, 1, f, rho).unwrap();
    for bary in [[1., 0., 0.], [0.2, 0.3, 0.5], [1. / 3.; 3]] {
        let s = field.sample(0, bary).unwrap();
        let [r, z] = s.position_rz_m;
        near(s.pressure_rms_pa[0], 1. + 2. * r + 3. * z);
        near(s.pressure_rms_pa[1], -2. + 5. * r - 7. * z);
        for (axis, g) in [[2., 5.], [3., -7.]].into_iter().enumerate() {
            for (c, value) in g.into_iter().enumerate() {
                near(s.pressure_gradient_pa_per_m[axis][c], value);
            }
            let v = s.velocity_rms_m_per_s[axis];
            near(v[0], -g[1] / rw);
            near(v[1], g[0] / rw);
            near(-rw * v[1] + g[0], 0.);
            near(rw * v[0] + g[1], 0.);
            // RMS p*conj(v): no factor 1/2 and no magnitude-only product.
            near(
                s.complex_intensity_w_per_m2[axis][0],
                s.pressure_rms_pa[0] * v[0] + s.pressure_rms_pa[1] * v[1],
            );
            near(
                s.complex_intensity_w_per_m2[axis][1],
                s.pressure_rms_pa[1] * v[0] - s.pressure_rms_pa[0] * v[1],
            );
        }
    }
}

#[test]
fn quadratic_cross_terms_use_all_six_pressure_nodes_in_solver_edge_order() {
    let mesh = mesh(2, 0.03);
    let polynomial = |r: f64, z: f64| {
        [
            1. + 2. * r - 3. * z + 4. * r * r + 5. * r * z + 6. * z * z,
            -2. - 7. * r + 8. * z - 9. * r * r + 10. * r * z - 11. * z * z,
        ]
    };
    let p: Vec<_> = mesh.nodes.iter().map(|n| polynomial(n.x, n.y)).collect();
    let field = GuideField::new(&mesh, &p, 2, 5000., 1.21).unwrap();
    for bary in [[1., 0., 0.], [0., 0.5, 0.5], [0.2, 0.3, 0.5], [1. / 3.; 3]] {
        let s = field.sample(0, bary).unwrap();
        let [r, z] = s.position_rz_m;
        for c in 0..2 {
            near(s.pressure_rms_pa[c], polynomial(r, z)[c]);
        }
        for (axis, g) in [
            [2. + 8. * r + 5. * z, -7. - 18. * r + 10. * z],
            [-3. + 5. * r + 12. * z, 8. + 10. * r - 22. * z],
        ]
        .into_iter()
        .enumerate()
        {
            for (c, value) in g.into_iter().enumerate() {
                near(s.pressure_gradient_pa_per_m[axis][c], value);
            }
        }
    }
}

#[test]
fn progressive_wave_has_positive_axial_work_and_pressure_degree_refinement() {
    let rho = 1.21;
    let c = 343.;
    let f = 1000.;
    let k = std::f64::consts::TAU * f / c;
    let amplitude = 3.;
    for degree in [1, 2] {
        let mut errors = vec![];
        for h in [0.03, 0.015, 0.0075] {
            let mesh = mesh(degree, h);
            let p: Vec<_> = mesh
                .nodes
                .iter()
                .map(|n| [amplitude * (k * n.y).cos(), -amplitude * (k * n.y).sin()])
                .collect();
            let s = GuideField::new(&mesh, &p, degree, f, rho)
                .unwrap()
                .sample(0, [1. / 3.; 3])
                .unwrap();
            let expected = [
                amplitude * (k * s.position_rz_m[1]).cos() / (rho * c),
                -amplitude * (k * s.position_rz_m[1]).sin() / (rho * c),
            ];
            errors.push(
                (s.velocity_rms_m_per_s[1][0] - expected[0])
                    .hypot(s.velocity_rms_m_per_s[1][1] - expected[1])
                    / (amplitude / (rho * c)),
            );
            near(s.velocity_rms_m_per_s[0][0], 0.);
            near(s.velocity_rms_m_per_s[0][1], 0.);
            assert!(s.complex_intensity_w_per_m2[1][0] > 0.);
            assert!(
                (s.complex_intensity_w_per_m2[1][0] / (amplitude * amplitude / (rho * c)) - 1.)
                    .abs()
                    < 0.06
            );
        }
        let ratio = if degree == 1 { 0.6 } else { 0.3 };
        assert!(
            errors.windows(2).all(|e| e[1] < ratio * e[0]),
            "P{degree}: {errors:?}"
        );
        assert!(errors[2] < if degree == 1 { 0.03 } else { 0.002 });
    }
}

#[test]
fn standing_wave_and_uniform_pressure_do_not_fake_active_energy_flow() {
    let rho = 1.21;
    let c = 343.;
    let f = 1000.;
    let k = std::f64::consts::TAU * f / c;
    let a = 3.;
    let standing_mesh = mesh(2, 0.003);
    let p: Vec<_> = standing_mesh
        .nodes
        .iter()
        .map(|n| [2. * a * (k * n.y).cos(), 0.])
        .collect();
    let s = GuideField::new(&standing_mesh, &p, 2, f, rho)
        .unwrap()
        .sample(0, [1. / 3.; 3])
        .unwrap();
    near(s.complex_intensity_w_per_m2[1][0], 0.);
    let z = s.position_rz_m[1];
    let expected = 4. * a * a * (k * z).cos() * (k * z).sin() / (rho * c);
    assert!(s.complex_intensity_w_per_m2[1][1] > 0.);
    assert!((s.complex_intensity_w_per_m2[1][1] / expected - 1.).abs() < 0.001);
    for degree in [1, 2] {
        let mesh = mesh(degree, 0.02);
        let p = vec![[3., -4.]; mesh.nodes.len()];
        let s = GuideField::new(&mesh, &p, degree, f, rho)
            .unwrap()
            .sample(0, [1. / 3.; 3])
            .unwrap();
        for v in s
            .velocity_rms_m_per_s
            .iter()
            .flatten()
            .chain(s.complex_intensity_w_per_m2.iter().flatten())
        {
            near(*v, 0.);
        }
    }
}

#[test]
fn malformed_geometry_fields_parameters_and_exterior_points_fail_closed() {
    let original = mesh(2, 0.02);
    let p = vec![[1., 0.]; 6];
    for change in 0..5 {
        let mut bad = original.clone();
        match change {
            0 => bad.nodes[3].x += 1e-6,
            1 => bad.nodes[0].x = -1.,
            2 => bad.nodes[0].z = 1.,
            3 => bad.elements[0].nodes.swap(1, 2),
            4 => bad.elements[0].nodes[5] = 99,
            _ => unreachable!(),
        }
        assert!(GuideField::new(&bad, &p, 2, 1000., 1.21).is_err());
    }
    assert!(GuideField::new(&original, &p[..5], 2, 1000., 1.21).is_err());
    assert!(GuideField::new(&original, &p, 0, 1000., 1.21).is_err());
    assert!(GuideField::new(&original, &[[f64::NAN, 0.]; 6], 2, 1000., 1.21).is_err());
    for (f, rho) in [(0., 1.21), (1000., 0.), (f64::NAN, 1.21), (1e-320, 1e-320)] {
        assert!(GuideField::new(&original, &p, 2, f, rho).is_err());
    }
    let field = GuideField::new(&original, &p, 2, 1000., 1.21).unwrap();
    assert!(field.sample(1, [1. / 3.; 3]).is_err());
    for bary in [[-0.1, 0.5, 0.6], [0.2; 3], [f64::NAN, 0., 1.]] {
        assert!(field.sample(0, bary).is_err());
    }
}

#[test]
fn global_phase_rotation_preserves_intensity_and_axis_regular_fields_have_zero_radial_velocity() {
    let mesh = mesh(2, 0.03);
    let p: Vec<_> = mesh
        .nodes
        .iter()
        .map(|n| [1. + n.x * n.x + 2. * n.y, -2. + 3. * n.x - 4. * n.y * n.y])
        .collect();
    let rotated: Vec<_> = p.iter().map(|p| [-p[1], p[0]]).collect();
    let original = GuideField::new(&mesh, &p, 2, 1000., 1.21)
        .unwrap()
        .sample(0, [1. / 3.; 3])
        .unwrap();
    let changed = GuideField::new(&mesh, &rotated, 2, 1000., 1.21)
        .unwrap()
        .sample(0, [1. / 3.; 3])
        .unwrap();
    for axis in 0..2 {
        near(
            changed.velocity_rms_m_per_s[axis][0],
            -original.velocity_rms_m_per_s[axis][1],
        );
        near(
            changed.velocity_rms_m_per_s[axis][1],
            original.velocity_rms_m_per_s[axis][0],
        );
        for component in 0..2 {
            near(
                changed.complex_intensity_w_per_m2[axis][component],
                original.complex_intensity_w_per_m2[axis][component],
            );
        }
    }
    let symmetric: Vec<_> = mesh
        .nodes
        .iter()
        .map(|n| [n.x * n.x + n.y * n.y, 0.])
        .collect();
    let axis = GuideField::new(&mesh, &symmetric, 2, 1000., 1.21)
        .unwrap()
        .sample(0, [0.5, 0., 0.5])
        .unwrap();
    near(axis.position_rz_m[0], 0.);
    near(axis.velocity_rms_m_per_s[0][0], 0.);
    near(axis.velocity_rms_m_per_s[0][1], 0.);
    let tiny = GuideField::new(&mesh, &p, 2, 1000., 1e-320).unwrap();
    assert!(tiny.sample(0, [1. / 3.; 3]).is_err());
}

#[test]
fn axial_power_integrates_rms_intensity_with_the_full_axisymmetric_area_measure() {
    for degree in [1, 2] {
        let h = 0.02;
        let mesh = mesh(degree, h);
        let rho = 1.21;
        let f = 1000.;
        let z = 0.3 * h;
        let p: Vec<_> = mesh
            .nodes
            .iter()
            .map(|n| [2. + 3. * n.y, 1. - 4. * n.y])
            .collect();
        let field = GuideField::new(&mesh, &p, degree, f, rho).unwrap();
        let flux = field.axial_power(z).unwrap();
        let pressure = [2. + 3. * z, 1. - 4. * z];
        let rw = rho * std::f64::consts::TAU * f;
        let velocity = [4. / rw, 3. / rw];
        let intensity = [
            pressure[0] * velocity[0] + pressure[1] * velocity[1],
            pressure[1] * velocity[0] - pressure[0] * velocity[1],
        ];
        let area = std::f64::consts::PI * (h - z).powi(2);
        assert_eq!(flux.intersected_elements, 1);
        for (component, value) in intensity.into_iter().enumerate() {
            let expected = area * value;
            assert!(
                (flux.complex_positive_z_w[component] - expected).abs() < 1e-12 * expected.abs()
            );
        }
        assert!(field.axial_power(0.).is_err());
        assert!(field.axial_power(2. * h).is_err());
        assert!(field.axial_power(f64::NAN).is_err());
        if degree == 2 {
            assert!(field.axial_power(h / 2.).is_err());
        }
    }
}

#[test]
fn physical_probe_location_excludes_ambiguous_faces_and_detects_overlapping_elements() {
    for degree in [1, 2] {
        let mut mesh = mesh(degree, 0.03);
        let p = vec![[1., 0.]; mesh.nodes.len()];
        let field = GuideField::new(&mesh, &p, degree, 5000., 1.21).unwrap();
        let (id, bary) = field.locate_strict([0.006, 0.009]).unwrap().unwrap();
        assert_eq!(id, 0);
        let sample = field.sample(id, bary).unwrap();
        near(sample.position_rz_m[0], 0.006);
        near(sample.position_rz_m[1], 0.009);
        for point in [[0., 0.], [0.015, 0.015], [0.04, 0.04], [-0.01, 0.]] {
            assert!(field.locate_strict(point).unwrap().is_none());
        }
        assert!(field.locate_strict([f64::NAN, 0.]).is_err());
        mesh.elements.push(mesh.elements[0].clone());
        assert!(
            GuideField::new(&mesh, &p, degree, 5000., 1.21)
                .unwrap()
                .locate_strict([0.006, 0.009])
                .is_err()
        );
    }
}
