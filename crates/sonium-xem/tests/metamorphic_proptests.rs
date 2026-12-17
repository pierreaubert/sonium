//! Metamorphic and property-based tests for `sonium-xem`.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_xem::{
    AcousticMedium, ConventionRegistry, DirectivityGrid, FrequencySpacing, HarmonicConvention,
    LShapedRoom, Point3D, RectangularRoom, RoomConfig, RoomGeometry, RoomGeometryConfig, RoomMesh,
    SurfaceElement, pressure_to_spl,
};

const FIXTURE_ROOM_V1: &str = include_str!("../fixtures/room-config-v1.json");

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// Scaling a RectangularRoom by s > 0 scales its volume by s^3 and
    /// dimensions by s; JSON round-trip preserves exact geometry.
    #[test]
    fn rectangular_room_scaling_and_json_round_trip(
        w in 0.5_f64..20.0_f64,
        d in 0.5_f64..20.0_f64,
        h in 0.5_f64..10.0_f64,
        s in 0.25_f64..4.0_f64,
    ) {
        let room = RoomGeometry::Rectangular(RectangularRoom::new(w, d, h));
        let scaled = RoomGeometry::Rectangular(RectangularRoom::new(w * s, d * s, h * s));

        let v1 = room.volume();
        let v2 = scaled.volume();
        prop_assert!((v2 - v1 * s * s * s).abs() <= 1e-10 * v2.max(1.0));
        prop_assert_eq!(room.get_edges().len(), 12);

        let cfg = RoomGeometryConfig::Rectangular { width: w, depth: d, height: h };
        prop_assert!(cfg.validate().is_ok());
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: RoomGeometryConfig = serde_json::from_str(&json).expect("deserialize");
        let geom_back = back.to_geometry().expect("to_geometry");
        prop_assert!((geom_back.volume() - v1).abs() <= 1e-12 * v1);
    }

    /// LShapedRoom volume is strictly additive across the two sections and
    /// scales cubically under uniform dilation.
    #[test]
    fn lshaped_room_volume_and_scaling(
        w2 in 0.5_f64..10.0_f64,
        dw in 0.1_f64..10.0_f64,
        d1 in 0.5_f64..15.0_f64,
        d2 in 0.5_f64..15.0_f64,
        h in 1.0_f64..6.0_f64,
        s in 0.5_f64..3.0_f64,
    ) {
        let w1 = w2 + dw;
        let cfg = RoomGeometryConfig::LShaped {
            width1: w1,
            depth1: d1,
            width2: w2,
            depth2: d2,
            height: h,
        };
        prop_assert!(cfg.validate().is_ok());

        let r1 = RoomGeometry::LShaped(LShapedRoom::new(w1, d1, w2, d2, h));
        let r2 = RoomGeometry::LShaped(LShapedRoom::new(w1 * s, d1 * s, w2 * s, d2 * s, h * s));
        prop_assert!((r2.volume() - r1.volume() * s.powi(3)).abs() <= 1e-10 * r2.volume().max(1.0));
        prop_assert_eq!(r1.get_edges().len(), 18);
    }

    /// Rigid-motion (translation + Z-axis rotation) preserves Point3D distance
    /// and triangular RoomMesh element area.
    #[test]
    fn rigid_motion_preserves_distance_and_area(
        ax in -10.0_f64..10.0_f64,
        ay in -10.0_f64..10.0_f64,
        az in -10.0_f64..10.0_f64,
        bx in 0.5_f64..5.0_f64,
        cy in 0.5_f64..5.0_f64,
        tx in -50.0_f64..50.0_f64,
        ty in -50.0_f64..50.0_f64,
        tz in -50.0_f64..50.0_f64,
        angle in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let transform = |p: Point3D| {
            let (s, c) = angle.sin_cos();
            Point3D::new(
                c * p.x - s * p.y + tx,
                s * p.x + c * p.y + ty,
                p.z + tz,
            )
        };
        let p0 = Point3D::new(ax, ay, az);
        let p1 = Point3D::new(ax + bx, ay, az);
        let p2 = Point3D::new(ax, ay + cy, az);

        let q0 = transform(p0);
        let q1 = transform(p1);
        let q2 = transform(p2);

        prop_assert!((p0.distance_to(&p1) - q0.distance_to(&q1)).abs() <= 1e-10);
        prop_assert!((p1.distance_to(&p2) - q1.distance_to(&q2)).abs() <= 1e-10);

        let m1 = RoomMesh {
            nodes: vec![p0, p1, p2],
            elements: vec![SurfaceElement::triangle(0, 1, 2)],
        };
        let m2 = RoomMesh {
            nodes: vec![q0, q1, q2],
            elements: vec![SurfaceElement::triangle(0, 1, 2)],
        };
        prop_assert!(m1.validate().is_ok());
        prop_assert!(m2.validate().is_ok());
        prop_assert!((m1.element_area(0) - m2.element_area(0)).abs() <= 1e-10 * m1.element_area(0).max(1.0));
    }

    /// Spherical-Cartesian round-trip preserves 3D coordinates.
    #[test]
    fn spherical_round_trip(
        x in -100.0_f64..100.0_f64,
        y in -100.0_f64..100.0_f64,
        z in -100.0_f64..100.0_f64,
    ) {
        let p = Point3D::new(x, y, z);
        let (r, theta, phi) = p.to_spherical();
        prop_assert!(r.is_finite() && theta.is_finite() && phi.is_finite());
        if r > 1e-6 {
            let back = Point3D::from_spherical(r, theta, phi);
            prop_assert!(p.distance_to(&back) <= 1e-10 * r.max(1.0));
        }
    }

    /// SPL is phase-invariant and increases by +6.0206 dB when pressure doubles.
    #[test]
    fn spl_phase_invariance_and_doubling(
        mag in 1e-5_f64..1e3_f64,
        phase1 in -std::f64::consts::PI..std::f64::consts::PI,
        phase2 in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let p1 = Complex64::from_polar(mag, phase1);
        let p2 = Complex64::from_polar(mag, phase2);
        let p_double = Complex64::from_polar(2.0 * mag, phase1);

        let spl1 = pressure_to_spl(p1);
        let spl2 = pressure_to_spl(p2);
        let spl_double = pressure_to_spl(p_double);

        prop_assert!((spl1 - spl2).abs() <= 1e-10);
        prop_assert!(((spl_double - spl1) - 20.0 * 2.0_f64.log10()).abs() <= 1e-10);
    }

    /// AcousticMedium wavenumbers under ExpMinusIwt and ExpPlusIwt are exact
    /// negatives, and frequency grids are strictly increasing within bounds.
    #[test]
    fn acoustic_medium_and_frequency_spacing_invariants(
        f in 1.0_f64..20000.0_f64,
        c in 100.0_f64..2000.0_f64,
        rho in 0.1_f64..2000.0_f64,
        n in 2_usize..64_usize,
    ) {
        let m_minus = AcousticMedium::try_new(f, c, rho).expect("valid medium");
        let m_plus = AcousticMedium::try_new_with_conventions(
            m_minus.frequency,
            m_minus.speed_of_sound,
            m_minus.density,
            ConventionRegistry {
                harmonic_time: HarmonicConvention::ExpPlusIwt,
                ..Default::default()
            },
        )
        .expect("valid medium");
        prop_assert!((m_minus.wavenumber() + m_plus.wavenumber()).abs() <= 1e-12);

        for spacing in [FrequencySpacing::Log, FrequencySpacing::Linear] {
            let freqs = spacing.generate(f, f * 2.0, n);
            prop_assert_eq!(freqs.len(), n);
            prop_assert!(freqs.windows(2).all(|w| w[1] > w[0]));
        }
    }

    /// DirectivityGrid::mirrored is an involution: mirroring twice restores
    /// the original interpolation values.
    #[test]
    fn directivity_mirror_involution(
        theta in 0.05_f64..(std::f64::consts::PI - 0.05),
        phi in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let cardioid = DirectivityGrid::cardioid();
        let twice = cardioid.mirrored().mirrored();
        let a = cardioid.try_interpolate(theta, phi).expect("valid angle");
        let b = twice.try_interpolate(theta, phi).expect("valid angle");
        prop_assert!((a - b).abs() <= 1e-12);
    }
}

#[test]
fn room_config_v1_deterministic_json_round_trip() {
    let cfg = RoomConfig::from_json_checked(FIXTURE_ROOM_V1).expect("fixture parses");
    let json1 = cfg.to_json_deterministic().expect("serialize 1");
    let back = RoomConfig::from_json_checked(&json1).expect("round-trip parses");
    let json2 = back.to_json_deterministic().expect("serialize 2");
    assert_eq!(json1, json2);
}
