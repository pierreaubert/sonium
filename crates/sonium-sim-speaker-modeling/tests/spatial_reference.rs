//! Actual export checks for the explicit whole-speaker spatial companion.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::{
    axisymmetric_linear::{AxisymmetricLinearConfig, AxisymmetricLinearModel},
    resolved_acoustics::{ResolvedAcousticConfig, ResolvedAcousticModel},
};
use sonium_speaker_contract::{spatial_reference, studio_whole::File};

#[test]
fn original_companion_exports_validate_and_refuse_spliced_or_promoted_diagnostics() {
    let source = AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: 7,
        structural_axial_cells: 2,
        acoustic_axial_cells: 2,
        ..Default::default()
    })
    .unwrap();
    let mut config = ResolvedAcousticConfig {
        diaphragm_radius_m: source.config.diaphragm_radius_m,
        cells_per_physical_interval: 4,
        pml_cells: 12,
        radial_pml_thickness_m: 0.2,
        upper_pml_thickness_m: 0.2,
        lower_pml_thickness_m: 0.2,
        ..Default::default()
    };
    config.fluid.density = source.config.fluid_density_kg_per_m3;
    config.fluid.speed_of_sound = source.config.sound_speed_m_per_s;
    config.configure_pml_for_sweep(100., 1e-6).unwrap();
    let fluid = ResolvedAcousticModel::build(config).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut events = Vec::new();
    let (report, paths) = sonium_sim_speaker_modeling::spatial_reference::export(
        &source,
        &fluid,
        &[100., 250.],
        1.,
        directory.path(),
        |n, t, f| events.push((n, t, f)),
    )
    .unwrap();
    assert_eq!(
        events,
        [(1, 4, 100.), (2, 4, 100.), (3, 4, 250.), (4, 4, 250.)]
    );
    assert_eq!(paths.len(), 24);
    let files = paths
        .iter()
        .map(|p| {
            let b = std::fs::read(p).unwrap();
            File {
                name: p.file_name().unwrap().to_str().unwrap().into(),
                offset: 0,
                bytes: b.len() as u64,
                sha256: format!("{:x}", Sha256::digest(b)),
            }
        })
        .collect::<Vec<_>>();
    report.validate(&[100., 250.], 1., &files).unwrap();
    assert!(report.points.iter().any(|p| !p.radiation.within_tolerance));
    assert_eq!(report.schema_version, 3);
    for point in &report.points {
        let operating = point.operating.as_ref().unwrap();
        operating
            .validate(1., point.current_rms_a, point.solid_dofs / 2)
            .unwrap();
        let mut changed = report.clone();
        changed.points[0]
            .operating
            .as_mut()
            .unwrap()
            .peak_axial_excursion_m *= 2.;
        assert!(changed.validate(&[100., 250.], 1., &files).is_err());
        let mut changed = report.clone();
        changed.points[0].operating = None;
        assert!(changed.validate(&[100., 250.], 1., &files).is_err());
        let mut changed = report.clone();
        changed.schema_version = 2;
        assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    }
    let encoded = serde_json::to_string(&report).unwrap();
    assert_eq!(
        report,
        serde_json::from_str::<spatial_reference::Report>(&encoded).unwrap()
    );
    let mut changed = report.clone();
    changed.qualification = "validated".into();
    assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    let mut changed = report.clone();
    changed.points[0].original_block_residuals[0] = f64::NAN;
    assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    let mut changed = report.clone();
    changed.points[0].radiation.within_tolerance = true;
    assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    let mut changed = report.clone();
    changed.points.swap(0, 1);
    assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    let mut changed = report.clone();
    changed.points[0].acoustic_work_w[0] += 1.;
    assert!(changed.validate(&[100., 250.], 1., &files).is_err());
    assert!(report.validate(&[100., 250.], 2., &files).is_err());
    assert!(report.validate(&[100., 250.], 1., &files[1..]).is_err());
    let equation: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join(&report.points[0].equations_file)).unwrap(),
    )
    .unwrap();
    assert_eq!(
        equation["matrix"]["rows"].as_u64().unwrap() as usize,
        report.points[0].fluid_dofs + report.points[0].solid_dofs + 1
    );
    assert_eq!(
        equation["x"].as_array().unwrap().len(),
        equation["rhs"].as_array().unwrap().len()
    );
}

#[test]
fn frozen_native_companion_intent_maps_to_cli_without_changing_existing_controls() {
    use sonium_speaker_contract::document::StudyInputs;
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.json");
    std::fs::write(&config,r#"{"study":"whole_speaker","execution":"local","whole_speaker":{"frequencies_hz":[100,250],"voltage_rms_v":1,"quick":true,"spatial_reference":true}}"#).unwrap();
    let document = sonium_sim_speaker_modeling::studio_whole::freeze(&config).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &document.studies[0].inputs else {
        panic!("Frozen native whole-speaker request missing")
    };
    assert!(request.settings().unwrap().spatial_reference);
    let args =
        sonium_sim_speaker_modeling::studio_whole::arguments(request, directory.path()).unwrap();
    assert!(args.iter().any(|a| a == "--spatial-reference"));
    assert!(args.iter().any(|a| a == "--quick"));
    assert!(!args.iter().any(|a| a == "--no-acoustic-feedback"));
    assert!(args.windows(2).any(|a| a == ["--frequencies", "100,250"]));
    let mut controls = request.controls().unwrap();
    controls.pml_reference_hz = Some(80.);
    controls.acoustic_cells_per_interval = Some(14);
    controls.structural_radial_cells = Some(12);
    controls.structural_axial_cells = Some(2);
    let edited = request
        .with_controls(&controls, &document.imports[0].original_json)
        .unwrap();
    let explicit =
        sonium_sim_speaker_modeling::studio_whole::arguments(&edited, directory.path()).unwrap();
    assert!(
        explicit
            .windows(2)
            .any(|a| a == ["--pml-reference-frequency", "80"])
    );
    assert!(
        explicit
            .windows(2)
            .any(|a| a == ["--acoustic-interval-cells", "14"])
    );
    assert!(
        explicit
            .windows(2)
            .any(|a| a == ["--structural-radial-cells", "12"])
    );
    assert!(
        explicit
            .windows(2)
            .any(|a| a == ["--structural-axial-cells", "2"])
    );
    assert!(!args.iter().any(|a| a == "--structural-radial-cells"));
    assert!(!args.iter().any(|a| a == "--pml-reference-frequency"));
    let old = request
        .source_json
        .replace(",\"spatial_reference\":true", "");
    std::fs::write(&config, old).unwrap();
    let legacy = sonium_sim_speaker_modeling::studio_whole::freeze(&config).unwrap();
    let Some(StudyInputs::StudioWholeSpeaker { request }) = &legacy.studies[0].inputs else {
        panic!("Frozen legacy request missing")
    };
    assert!(!request.settings().unwrap().spatial_reference);
    assert!(
        !sonium_sim_speaker_modeling::studio_whole::arguments(request, directory.path())
            .unwrap()
            .iter()
            .any(|a| a == "--spatial-reference")
    );
}

#[test]
fn explicit_axisymmetric_export_declaration_refuses_nonplanar_geometry_and_sectors() {
    use sonium_sim_speaker_modeling::{
        conventions::StudyMetadata,
        field_export::{FieldExportError, SpeakerFieldBundle, SpeakerFieldExporter},
    };
    use sonium_speaker_contract::studio_field::CoordinateSystem;
    let source = AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: 5,
        structural_axial_cells: 1,
        acoustic_axial_cells: 2,
        ..Default::default()
    })
    .unwrap();
    let fields = SpeakerFieldBundle::new();
    let metadata = StudyMetadata::new("Explicit coordinates without a name heuristic");
    let exporter = SpeakerFieldExporter::new(&source.structural_mesh, metadata.clone(), &fields)
        .with_coordinate_system(CoordinateSystem::AxisymmetricRz);
    exporter.validate().unwrap();
    assert_eq!(
        exporter.manifest().coordinate_system,
        Some(CoordinateSystem::AxisymmetricRz)
    );
    let mut bad = source.structural_mesh.clone();
    bad.nodes[0].z = 0.1;
    assert!(matches!(
        SpeakerFieldExporter::new(&bad, metadata.clone(), &fields)
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
            .validate(),
        Err(FieldExportError::InvalidAxisymmetricGeometry)
    ));
    let mut sector = metadata;
    sector.sector_angle_degrees = Some(30.);
    assert!(matches!(
        SpeakerFieldExporter::new(&source.structural_mesh, sector, &fields)
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz)
            .validate(),
        Err(FieldExportError::InvalidAxisymmetricGeometry)
    ));
}
