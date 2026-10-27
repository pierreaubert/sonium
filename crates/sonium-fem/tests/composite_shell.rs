//! Independent limits and coordinate invariance for laminated shells.

// Rust guideline compliant 2026-02-21

use sonium_fem::{
    mesh::Point,
    physics::solid::{
        composites::{Laminate, OrthotropicPly},
        shell::{
            ShellElement, ShellSection,
            composite::{CompositeShellElement, CompositeShellSection},
        },
    },
};

fn ply(angle: f64) -> OrthotropicPly {
    OrthotropicPly {
        e1: 135e9,
        e2: 9e9,
        g12: 5e9,
        nu12: 0.28,
        thickness: 0.0001,
        angle_rad: angle,
    }
}

fn points() -> [Point; 3] {
    [
        Point::new_3d(0.0, 0.0, 0.0),
        Point::new_3d(0.1, 0.0, 0.0),
        Point::new_3d(0.02, 0.08, 0.0),
    ]
}

fn section(plies: Vec<OrthotropicPly>) -> CompositeShellSection {
    let rho = vec![1600.0; plies.len()];
    CompositeShellSection::new(Laminate { plies }, &rho).unwrap()
}

fn energy(k: &[f64], x: &[f64]) -> f64 {
    (0..x.len())
        .map(|i| {
            (0..x.len())
                .map(|j| x[i] * k[i * x.len() + j] * x[j])
                .sum::<f64>()
        })
        .sum()
}

#[test]
fn isotropic_limit_matches_existing_cst_dkt_shell() {
    let e = 70e9;
    let nu = 0.3;
    let t = 0.0004;
    let s = section(vec![OrthotropicPly {
        e1: e,
        e2: e,
        g12: e / (2.0 * (1.0 + nu)),
        nu12: nu,
        thickness: t,
        angle_rad: 0.72,
    }]);
    let p = points();
    let composite = CompositeShellElement::from_points([0, 1, 2], &p, s, [1.0, 0.0, 0.0]).unwrap();
    let isotropic = ShellElement::from_points(
        [0, 1, 2],
        &p[0],
        &p[1],
        &p[2],
        ShellSection::new(e, nu, t, 1600.0),
    );
    for (actual, expected) in composite
        .stiffness_global()
        .iter()
        .zip(isotropic.stiffness_global())
    {
        assert!(
            (actual - expected).abs() < 1e-7 + expected.abs() * 1e-12,
            "{actual} != {expected}"
        );
    }
    for (actual, expected) in composite.mass_global().iter().zip(isotropic.mass_global()) {
        assert!((actual - expected).abs() < 1e-16 + expected.abs() * 1e-12);
    }
}

#[test]
fn unsymmetric_layup_couples_extension_and_bending_and_reverses_sign() {
    let element = |plies| {
        CompositeShellElement::from_points([0, 1, 2], &points(), section(plies), [1.0, 0.0, 0.0])
            .unwrap()
    };
    let forward = element(vec![ply(0.0), ply(std::f64::consts::FRAC_PI_2)]);
    let backward = element(vec![ply(std::f64::consts::FRAC_PI_2), ply(0.0)]);
    let k = forward.stiffness_local();
    let kr = backward.stiffness_local();
    assert!(forward.stiffness_abd().b[0][0].abs() > 100.0);
    let membrane = [0, 1, 6, 7, 12, 13];
    let bending = [2, 3, 4, 8, 9, 10, 14, 15, 16];
    let mut coupling_norm = 0.0;
    for i in membrane {
        for j in bending {
            coupling_norm += k[i * 18 + j].abs();
            assert!((k[i * 18 + j] + kr[i * 18 + j]).abs() < 1e-8);
        }
    }
    assert!(coupling_norm > 1.0);
    for i in 0..18 {
        for j in 0..18 {
            assert!((k[i * 18 + j] - k[j * 18 + i]).abs() < 1e-7);
        }
    }
    for seed in 1..20 {
        let q: Vec<_> = (0..18)
            .map(|j| ((seed * 31 + j * 17) as f64).sin())
            .collect();
        assert!(energy(&k, &q) > 0.0);
    }
    let symmetric = element(vec![ply(0.0), ply(0.4), ply(0.4), ply(0.0)]);
    assert!(
        symmetric
            .stiffness_abd()
            .b
            .iter()
            .flatten()
            .all(|v| v.abs() < 1e-10)
    );
}

#[test]
fn anisotropic_energy_is_invariant_to_triangle_cyclic_numbering() {
    let p = points();
    let s = section(vec![ply(0.37), ply(-0.12)]);
    let a = CompositeShellElement::from_points([0, 1, 2], &p, s.clone(), [1.0, 0.0, 0.0]).unwrap();
    let b = CompositeShellElement::from_points([1, 2, 0], &[p[1], p[2], p[0]], s, [1.0, 0.0, 0.0])
        .unwrap();
    let q: Vec<_> = (0..18).map(|i| (i as f64 * 0.8).cos()).collect();
    let qb: Vec<_> = [1, 2, 0]
        .iter()
        .flat_map(|&n| q[n * 6..n * 6 + 6].iter().copied())
        .collect();
    let ea = energy(&a.stiffness_global(), &q);
    let eb = energy(&b.stiffness_global(), &qb);
    assert!((ea - eb).abs() / ea < 1e-11, "{ea} vs {eb}");
}

#[test]
fn rigid_translation_and_tilt_have_zero_elastic_energy() {
    let p = points();
    let a = CompositeShellElement::from_points(
        [0, 1, 2],
        &p,
        section(vec![ply(0.3), ply(-0.6)]),
        [1.0, 0.0, 0.0],
    )
    .unwrap();
    let q: Vec<_> = p
        .iter()
        .flat_map(|p| [0.02, 0.04, 0.7 + 0.2 * p.x - 0.3 * p.y, -0.3, -0.2, 0.0])
        .collect();
    assert!(energy(&a.stiffness_global(), &q).abs() < 1e-8);
}

#[test]
fn global_rotation_preserves_anisotropic_stiffness_and_inertia_energy() {
    let rotate = |v: [f64; 3]| {
        let (s, c) = 0.47_f64.sin_cos();
        let w = [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]];
        let (s, c) = 0.31_f64.sin_cos();
        [c * w[0] - s * w[1], s * w[0] + c * w[1], w[2]]
    };
    let p = points();
    let rotated = p.map(|p| {
        let q = rotate([p.x, p.y, p.z]);
        Point::new_3d(q[0] + 0.2, q[1] - 0.1, q[2] + 0.3)
    });
    let s = section(vec![ply(0.37), ply(-0.12)]);
    let a = CompositeShellElement::from_points([0, 1, 2], &p, s.clone(), [1.0, 0.0, 0.0]).unwrap();
    let b = CompositeShellElement::from_points([0, 1, 2], &rotated, s, rotate([1.0, 0.0, 0.0]))
        .unwrap();
    let q: Vec<_> = (0..18).map(|i| (i as f64 * 0.8).cos()).collect();
    let qr: Vec<_> = q
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|v| rotate([v[0], v[1], v[2]]))
        .collect();
    for (ka, kb) in [
        (a.stiffness_global(), b.stiffness_global()),
        (a.mass_global(), b.mass_global()),
    ] {
        let ea = energy(&ka, &q);
        let eb = energy(&kb, &qr);
        assert!((ea - eb).abs() / ea.abs() < 1e-11, "{ea} vs rotated {eb}");
    }
}

#[test]
fn density_first_moment_is_preserved_in_inertia() {
    let s = CompositeShellSection::new(
        Laminate {
            plies: vec![ply(0.0), ply(0.0)],
        },
        &[1000.0, 2000.0],
    )
    .unwrap();
    let [m0, m1, m2] = s.density_moments();
    assert!((m0 - 0.3).abs() < 1e-15);
    assert!((m1 - 5e-6).abs() < 1e-18);
    assert!((m2 - 1e-9).abs() < 1e-21);
    let a = CompositeShellElement::from_points([0, 1, 2], &points(), s, [1.0, 0.0, 0.0]).unwrap();
    let mass = a.mass_global();
    assert!((mass[4] - a.geometry().area * m1 / 3.0).abs() < 1e-20);
    assert!((mass[18 + 3] + a.geometry().area * m1 / 3.0).abs() < 1e-20);
}

#[test]
fn invalid_materials_and_geometry_fail_closed() {
    assert!(CompositeShellSection::new(Laminate { plies: vec![] }, &[]).is_err());
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut p = ply(0.0);
        p.e1 = value;
        assert!(CompositeShellSection::new(Laminate { plies: vec![p] }, &[1600.0]).is_err());
    }
    let mut p = ply(0.0);
    p.nu12 = 20.0;
    assert!(CompositeShellSection::new(Laminate { plies: vec![p] }, &[1600.0]).is_err());
    let s = section(vec![ply(0.0)]);
    assert!(
        CompositeShellElement::from_points([0, 1, 2], &points(), s.clone(), [0.0, 0.0, 1.0])
            .is_err()
    );
    let p = [Point::new_3d(0.0, 0.0, 0.0); 3];
    assert!(CompositeShellElement::from_points([0, 1, 2], &p, s, [1.0, 0.0, 0.0]).is_err());
}
