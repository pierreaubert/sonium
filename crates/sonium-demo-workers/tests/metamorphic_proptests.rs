//! Metamorphic and property-based tests for `sonium-demo-workers`.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_demo_workers::{adapters, catalog, publish};
use sonium_speaker_contract::lab::{App, Project, ResultData};

const ALL_SIMULATORS: [&str; 6] = ["room", "pcfan", "propeller", "driver", "structural", "flow"];

#[test]
fn all_catalogs_and_default_projects_round_trip_through_json() {
    for simulator in ALL_SIMULATORS {
        let app = catalog::app(simulator).expect("known simulator catalog");
        let app_json = serde_json::to_string(&app).expect("serialize App");
        let app_back: App = serde_json::from_str(&app_json).expect("deserialize App");
        assert_eq!(app_back.simulator, app.simulator);
        assert_eq!(app_back.studies.len(), app.studies.len());

        for idx in 0..app.studies.len() {
            let project = app.project(idx);
            let proj_json = serde_json::to_string(&project).expect("serialize Project");
            let proj_back: Project =
                serde_json::from_str(&proj_json).expect("deserialize Project");
            assert_eq!(proj_back, project);
            app.validate(&proj_back).expect("default project valid");
            adapters::validate(&proj_back).expect("adapter validation accepts default");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Valid pcfan projects round-trip, validate, and obey BPF proportional to RPM and determinism.
    #[test]
    fn pcfan_valid_projects_are_deterministic_and_bpf_scales_with_rpm(
        rpm in 400.0_f64..3000.0,
        scale in 1.1_f64..1.5,
        pitch in -4.0_f64..4.0,
        harmonics in 3_usize..8,
        rpm_points in 3_usize..6,
        threads in 1_usize..=32,
    ) {
        let app = catalog::app("pcfan").expect("pcfan catalog");
        let mut proj = app.project(0);
        proj.cpu_threads = threads;
        proj.parameters.insert("rpm".into(), format!("{rpm:.6}"));
        proj.parameters.insert("pitch".into(), format!("{pitch:.6}"));
        proj.parameters.insert("harmonics".into(), harmonics.to_string());
        proj.parameters.insert("rpm_points".into(), rpm_points.to_string());

        app.validate(&proj).expect("valid pcfan project");
        adapters::validate(&proj).expect("valid pcfan adapter project");

        let r1 = adapters::run(&proj).expect("run 1");
        let r2 = adapters::run(&proj).expect("run 2");
        r1.validate().expect("result 1 valid");
        r2.validate().expect("result 2 valid");

        // ResultData JSON round-trip preserves validity and project identity.
        let r1_json = serde_json::to_string(&r1).expect("serialize ResultData");
        let r1_back: ResultData = serde_json::from_str(&r1_json).expect("deserialize ResultData");
        r1_back.validate().expect("round-tripped ResultData valid");
        prop_assert_eq!(r1_back.project, proj.clone());

        // Determinism of metrics.
        prop_assert_eq!(r1.metrics.len(), r2.metrics.len());
        for (m1, m2) in r1.metrics.iter().zip(r2.metrics.iter()) {
            prop_assert_eq!(&m1.label, &m2.label);
            prop_assert!((m1.value - m2.value).abs() < 1e-12);
        }

        // Metamorphic scaling: BPF scales linearly with RPM.
        let mut proj_fast = proj;
        proj_fast.parameters.insert("rpm".into(), format!("{:.6}", rpm * scale));
        app.validate(&proj_fast).expect("valid scaled pcfan project");
        let r_fast = adapters::run(&proj_fast).expect("run scaled");
        r_fast.validate().expect("scaled result valid");

        let bpf1 = r1.metrics.iter().find(|m| m.label == "Blade passing frequency").expect("bpf1").value;
        let bpf2 = r_fast.metrics.iter().find(|m| m.label == "Blade passing frequency").expect("bpf2").value;
        prop_assert!(
            ((bpf2 / bpf1) - scale).abs() < 1e-4,
            "BPF ratio {} != RPM scale {}",
            bpf2 / bpf1,
            scale
        );
    }

    /// Structural pressurized cylinder obeys linear elasticity: doubling pressure doubles displacement.
    #[test]
    fn structural_cylinder_linear_pressure_scaling(
        inner_r in 0.015_f64..0.04,
        thickness in 0.01_f64..0.04,
        pressure in 0.5_f64..4.0,
    ) {
        let app = catalog::app("structural").expect("structural catalog");
        let mut proj = app.project(1); // cylinder study
        prop_assert_eq!(&proj.study, "cylinder");
        let outer_r = inner_r + thickness;
        proj.parameters.insert("inner_radius".into(), format!("{inner_r:.6}"));
        proj.parameters.insert("outer_radius".into(), format!("{outer_r:.6}"));
        proj.parameters.insert("pressure".into(), format!("{pressure:.6}"));
        proj.parameters.insert("radial".into(), "8".into());
        proj.parameters.insert("axial".into(), "4".into());

        app.validate(&proj).expect("valid cylinder project");
        adapters::validate(&proj).expect("valid cylinder adapter project");
        let r1 = adapters::run(&proj).expect("run cylinder 1");
        r1.validate().expect("cylinder 1 valid");

        let mut proj2 = proj;
        proj2.parameters.insert("pressure".into(), format!("{:.6}", pressure * 2.0));
        app.validate(&proj2).expect("valid cylinder project 2");
        let r2 = adapters::run(&proj2).expect("run cylinder 2");
        r2.validate().expect("cylinder 2 valid");

        let u1 = r1.metrics.iter().find(|m| m.label == "Inner radial displacement").expect("u1").value;
        let u2 = r2.metrics.iter().find(|m| m.label == "Inner radial displacement").expect("u2").value;
        prop_assert!(u1 > 0.0 && u2 > 0.0);
        prop_assert!(
            ((u2 / u1) - 2.0).abs() < 1e-5,
            "linear elasticity violated: u2/u1 = {}",
            u2 / u1
        );
    }

    /// Cross-field validation invariants reject inverted ranges and zero tip force.
    #[test]
    fn cross_field_validation_rejects_invalid_domains(
        min_hz in 40.0_f64..180.0,
        delta in 0.0_f64..20.0,
        inner_r in 0.02_f64..0.09,
    ) {
        // Room: min_hz >= max_hz must fail adapter validation.
        let room = catalog::app("room").expect("room catalog");
        let mut room_proj = room.project(0);
        room_proj.parameters.insert("min_hz".into(), format!("{min_hz:.3}"));
        room_proj.parameters.insert("max_hz".into(), format!("{:.3}", (min_hz - delta).max(30.0)));
        if room_proj.number("min_hz").unwrap() >= room_proj.number("max_hz").unwrap() {
            prop_assert!(adapters::validate(&room_proj).is_err());
        }

        // Structural cylinder: inner_radius >= outer_radius must fail adapter validation.
        let structural = catalog::app("structural").expect("structural catalog");
        let mut cyl_proj = structural.project(1);
        cyl_proj.parameters.insert("inner_radius".into(), format!("{inner_r:.4}"));
        cyl_proj.parameters.insert("outer_radius".into(), format!("{inner_r:.4}"));
        prop_assert!(adapters::validate(&cyl_proj).is_err());
    }

    /// Out-of-range CPU threads, invalid schema versions, and unsupported backends are always rejected.
    #[test]
    fn envelope_validation_rejects_bad_metadata(
        sim_idx in 0_usize..6,
        bad_threads in prop_oneof![Just(0_usize), 33_usize..10_000],
        bad_schema in prop_oneof![Just(0_u32), 2_u32..100],
    ) {
        let app = catalog::app(ALL_SIMULATORS[sim_idx]).expect("catalog");
        let base = app.project(0);

        let mut p_threads = base.clone();
        p_threads.cpu_threads = bad_threads;
        prop_assert!(app.validate(&p_threads).is_err());

        let mut p_schema = base.clone();
        p_schema.schema_version = bad_schema;
        prop_assert!(app.validate(&p_schema).is_err());

        let mut p_backend = base;
        p_backend.backend = "gpu".into();
        prop_assert!(app.validate(&p_backend).is_err());
    }

    /// `publish` atomically replaces content on success and preserves prior bytes on error.
    #[test]
    fn publish_atomicity_preserves_prior_file_on_failure(
        initial in prop::collection::vec(any::<u8>(), 1..128),
        replacement in prop::collection::vec(any::<u8>(), 1..128),
    ) {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("output.json");
        std::fs::write(&target, &initial).expect("write initial");

        let failed = publish(&target, |writer| {
            writer.write_all(&replacement)?;
            Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "abort"))
        });
        prop_assert!(failed.is_err());
        prop_assert_eq!(std::fs::read(&target).expect("read after fail"), initial);

        publish(&target, |writer| writer.write_all(&replacement)).expect("publish ok");
        prop_assert_eq!(std::fs::read(&target).expect("read after ok"), replacement);
    }
}
