//! Corpus replay and deterministic adversarial fuzz regression tests for `sonium-bem`.
//!
//! Replays checked-in fuzz corpus seeds under `fuzz/corpus/config_parser/` and
//! exercises degenerate/sliver/zero-area triangles, coincident source/field
//! points, extreme/zero/non-finite wavenumbers, and empty/malformed meshes.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_bem::core::{
    BasisOrder, BemProblem, BoundaryCondition, ElementType, IncidentField, PhysicsParams,
    integration::{
        QuadratureParams, duffy_self_triangle, duffy_self_triangle_constant, regular_integration,
        regular_integration_adaptive_checked, singular_integration,
        singular_integration_with_params,
    },
    io::native::{ConfigFormat, parse_config, serialize_config},
    postprocess::pressure::compute_scattered_field_checked,
};
use sonium_solvers::dense::DenseMatrix;
use std::path::Path;

/// Simple deterministic xorshift64 PRNG so fuzz regressions are 100% reproducible.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() as f64) / (u64::MAX as f64)
    }
}

fn tri_matrix(verts: [[f64; 3]; 3]) -> DenseMatrix<f64> {
    let mut m = DenseMatrix::<f64>::zeros(3, 3);
    for i in 0..3 {
        for d in 0..3 {
            m[[i, d]] = verts[i][d];
        }
    }
    m
}

#[test]
fn replay_config_parser_fuzz_corpus() {
    let corpus_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus/config_parser");
    assert!(corpus_dir.is_dir(), "expected fuzz corpus at {corpus_dir:?}");

    let mut count = 0usize;
    for entry in std::fs::read_dir(&corpus_dir).expect("read corpus dir") {
        let path = entry.expect("dir entry").path();
        if !path.is_file() {
            continue;
        }
        count += 1;
        let bytes = std::fs::read(&path).expect("read corpus seed");
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        for (src, dst) in [
            (ConfigFormat::Json, ConfigFormat::Toml),
            (ConfigFormat::Toml, ConfigFormat::Json),
        ] {
            if let Ok(cfg) = parse_config(text, src)
                && let Ok(physics) = cfg.try_to_physics_params()
            {
                assert!(physics.wave_number.is_finite());
                if let Ok(encoded) = serialize_config(&cfg, dst) {
                    let reloaded =
                        parse_config(&encoded, dst).expect("reparse serialized corpus config");
                    assert_eq!(cfg.mesh.elements, reloaded.mesh.elements);
                }
            }
        }
    }
    assert!(count >= 3, "expected at least 3 corpus seeds, found {count}");
}

#[test]
fn adversarial_config_parser_mutations_never_panic() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
    let seed = include_str!("../fuzz/corpus/config_parser/velocity.json").as_bytes();

    for _ in 0..200 {
        let mut mutated = seed.to_vec();
        let edits = (rng.next_u64() % 6 + 1) as usize;
        for _ in 0..edits {
            if !mutated.is_empty() {
                let idx = (rng.next_u64() as usize) % mutated.len();
                mutated[idx] = (rng.next_u64() & 0xFF) as u8;
            }
        }
        if let Ok(text) = std::str::from_utf8(&mutated) {
            for fmt in [ConfigFormat::Json, ConfigFormat::Toml] {
                if let Ok(cfg) = parse_config(text, fmt) {
                    let _ = cfg.try_to_physics_params();
                }
            }
        }
    }
}

#[test]
fn degenerate_and_sliver_triangles_produce_no_nans_or_panics() {
    let physics_cases = [
        PhysicsParams::new(0.0, 343.0, 1.21, false),
        PhysicsParams::new(1.0e-10, 343.0, 1.21, false),
        PhysicsParams::new(1000.0, 343.0, 1.21, false),
        PhysicsParams::new(50000.0, 343.0, 1.21, false),
    ];

    type DegenerateCase<'a> = (&'a str, [[f64; 3]; 3], [f64; 3]);
    let degenerate_triangles: &[DegenerateCase<'_>] = &[
        // All three vertices identical (zero area, zero edge lengths)
        ("collapsed_point", [[1.0, 2.0, 3.0]; 3], [1.0, 2.0, 3.0]),
        // Collinear vertices (zero area, non-zero edges)
        (
            "collinear",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [1.0, 0.0, 0.0],
        ),
        // Two coincident vertices (zero-length edge)
        (
            "duplicate_vertex",
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            [0.3, 0.3, 0.0],
        ),
        // Extreme sliver triangle (aspect ratio 10^8 : 1)
        (
            "extreme_sliver",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0e-8, 0.0]],
            [0.5, 3.0e-9, 0.0],
        ),
        // Coincident source at vertex 0 of a valid triangle
        (
            "source_at_vertex",
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [0.0, 0.0, 0.0],
        ),
    ];

    let normal = [0.0, 0.0, 1.0];
    for physics in &physics_cases {
        for &(name, verts, source) in degenerate_triangles {
            let coords = tri_matrix(verts);

            let duffy_c = duffy_self_triangle_constant(&source, &normal, &coords, physics, 6);
            assert!(
                duffy_c.g_integral.is_finite()
                    && duffy_c.dg_dn_integral.is_finite()
                    && duffy_c.dg_dnx_integral.is_finite()
                    && duffy_c.d2g_dnxdny_integral.is_finite(),
                "duffy_self_triangle_constant produced non-finite for {name} (k={}): {duffy_c:?}",
                physics.wave_number
            );

            let duffy_l = duffy_self_triangle(&source, &normal, &coords, physics, 3, 6);
            for (b, br) in duffy_l.basis_results.iter().enumerate() {
                assert!(
                    br.g_integral.is_finite() && br.dg_dn_integral.is_finite(),
                    "duffy_self_triangle basis {b} non-finite for {name}"
                );
            }

            let sing = singular_integration(
                &source,
                &normal,
                &coords,
                ElementType::Tri3,
                physics,
                None,
                0,
                false,
            );
            assert!(
                sing.g_integral.is_finite()
                    && sing.dg_dn_integral.is_finite()
                    && sing.dg_dnx_integral.is_finite()
                    && sing.d2g_dnxdny_integral.is_finite(),
                "singular_integration produced non-finite for {name} (k={}): {sing:?}",
                physics.wave_number
            );

            let sing_hi = singular_integration_with_params(
                &source,
                &normal,
                &coords,
                ElementType::Tri3,
                physics,
                None,
                0,
                false,
                &QuadratureParams::high_accuracy(),
                None,
            );
            assert!(
                sing_hi.g_integral.is_finite() && sing_hi.d2g_dnxdny_integral.is_finite(),
                "singular_integration(high_accuracy) non-finite for {name}"
            );

            // Checked adaptive regular integration must fail closed (Ok(finite) or Err) without panicking.
            if let Ok(est) = regular_integration_adaptive_checked(
                &source,
                &normal,
                &coords,
                ElementType::Tri3,
                1.0e-12,
                physics,
                3,
                4,
                1.0e-3,
                1.0e-2,
            ) {
                assert!(
                    est.g_integral.is_finite()
                        && est.dg_dn_integral.is_finite()
                        && est.dg_dnx_integral.is_finite()
                        && est.d2g_dnxdny_integral.is_finite(),
                    "regular_integration_adaptive_checked produced non-finite for {name}"
                );
            }

            // Separated regular integration on degenerate/sliver triangles must stay finite.
            let separated_src = [source[0] + 1.0, source[1] + 1.0, source[2] + 1.0];
            let reg = regular_integration(
                &separated_src,
                &normal,
                &coords,
                ElementType::Tri3,
                1.0e-12,
                physics,
                None,
                0,
                false,
            );
            assert!(
                reg.g_integral.is_finite()
                    && reg.dg_dn_integral.is_finite()
                    && reg.dg_dnx_integral.is_finite()
                    && reg.d2g_dnxdny_integral.is_finite(),
                "regular_integration produced non-finite for {name} (k={}): {reg:?}",
                physics.wave_number
            );
        }
    }
}

#[test]
fn burton_miller_beta_guards_zero_and_non_finite_wavenumber() {
    for freq in [0.0, -10.0, f64::NAN, f64::INFINITY] {
        assert!(
            PhysicsParams::try_new(freq, 343.0, 1.21, false).is_err(),
            "try_new must reject frequency={freq}"
        );
        let raw = PhysicsParams::new(freq, 343.0, 1.21, false);
        assert!(raw.burton_miller_beta().is_finite());
        assert!(raw.burton_miller_beta_wavenumber_derivative().is_finite());
        assert!(raw.burton_miller_beta_scaled(2.0).is_finite());
        assert!(raw.burton_miller_beta_floored(50.0, 5.0).is_finite());
        assert!(raw.burton_miller_beta_bounded(1.0).is_finite());
        assert!(raw.burton_miller_beta_optimal(0.1).is_finite());
        let (beta_adapt, scale) = raw.burton_miller_beta_adaptive(0.1);
        assert!(beta_adapt.is_finite() && scale.is_finite());
    }
}

#[test]
fn checked_field_evaluation_and_problem_validation_fail_closed() {
    let physics = PhysicsParams::new(1000.0, 343.0, 1.21, false);

    // Empty boundary fails closed
    let empty_err = compute_scattered_field_checked(
        &[[0.0, 0.0, 1.0]],
        &[],
        &[],
        &[],
        None,
        &physics,
        BasisOrder::Constant,
    );
    assert!(empty_err.is_err(), "empty mesh must return Err");

    // Empty BemProblem fails validation
    let mut problem = BemProblem::rigid_sphere_scattering_custom(0.1, 1000.0, 343.0, 1.21, 4, 8);
    problem.mesh.nodes.clear();
    problem.mesh.elements.clear();
    problem.incident_field = IncidentField::plane_wave_z();
    assert!(problem.validate().is_err(), "empty BemProblem must fail validation");

    // Non-finite node coordinates fail closed in checked field evaluation
    let mut sphere = BemProblem::rigid_sphere_scattering_custom(0.1, 1000.0, 343.0, 1.21, 4, 8);
    sphere.mesh.nodes[0][0] = f64::NAN;
    let p_surf = vec![Complex64::new(1.0, 0.0); sphere.mesh.elements.len()];
    assert!(
        compute_scattered_field_checked(
            &[[0.0, 0.0, 0.5]],
            &sphere.mesh.elements,
            &sphere.mesh.nodes,
            &p_surf,
            None,
            &physics,
            BasisOrder::Constant,
        )
        .is_err(),
        "NaN node coordinate must return Err"
    );

    // Non-finite evaluation point fails closed
    let mut sphere2 = BemProblem::rigid_sphere_scattering_custom(0.1, 1000.0, 343.0, 1.21, 4, 8);
    for e in &mut sphere2.mesh.elements {
        e.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0.0, 0.0)]);
    }
    assert!(
        compute_scattered_field_checked(
            &[[f64::INFINITY, 0.0, 0.5]],
            &sphere2.mesh.elements,
            &sphere2.mesh.nodes,
            &p_surf,
            None,
            &physics,
            BasisOrder::Constant,
        )
        .is_err(),
        "Inf evaluation point must return Err"
    );
}

#[test]
fn randomized_adversarial_duffy_triangles_remain_finite() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0u64);
    let physics = PhysicsParams::new(500.0, 343.0, 1.21, false);
    let normal = [0.0, 0.0, 1.0];

    for _ in 0..100 {
        let mut verts = [[0.0; 3]; 3];
        for v in &mut verts {
            for c in v.iter_mut() {
                *c = (rng.next_f64() - 0.5) * 2.0;
            }
        }
        // Randomly collapse a vertex or make coordinates extreme
        if rng.next_u64().is_multiple_of(5) {
            verts[2] = verts[0];
        }
        let source = [
            (verts[0][0] + verts[1][0] + verts[2][0]) / 3.0,
            (verts[0][1] + verts[1][1] + verts[2][1]) / 3.0,
            (verts[0][2] + verts[1][2] + verts[2][2]) / 3.0,
        ];
        let coords = tri_matrix(verts);
        let res = duffy_self_triangle_constant(&source, &normal, &coords, &physics, 6);
        assert!(res.g_integral.is_finite());
    }
}
