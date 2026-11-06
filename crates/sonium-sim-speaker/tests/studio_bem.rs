//! Native Studio lowering, asset freezing and cancellation boundaries.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker::{simulation::SimulationControl, studio_bem};

#[test]
fn original_model_freezes_and_replays_without_external_files() {
    let directory = tempfile::tempdir().unwrap();
    let model = directory.path().join("model.mlg");
    let config = directory.path().join("studio.json");
    std::fs::write(&model, include_str!("../examples/two_way_speaker.mlg")).unwrap();
    std::fs::write(&config,r#"{"schema_version":1,"study":"product_bem","execution":"local","product_bem":{"model_path":"model.mlg","frequency_start_hz":200,"frequency_end_hz":300,"frequency_points":3,"evaluation_distance_m":1.3,"solver":{"tolerance":0.000002,"max_iterations":450,"hmatrix_threshold":4900,"parallel_frequency_sweep":false,"max_frequency_lanes":1}}}"#).unwrap();
    let request = studio_bem::freeze(&config).unwrap();
    let (resolved, solver, point) = studio_bem::prepare(&request).unwrap();
    assert_eq!(solver.max_iterations, 450);
    assert_eq!(solver.max_frequency_lanes, Some(1));
    assert!(!solver.parallel_frequency_sweep);
    assert_eq!(resolved.simulation.max_mesh_frequency, Some(300.));
    assert_eq!(point, [0., 0., 1.44]);
    std::fs::remove_file(config).unwrap();
    std::fs::remove_file(model).unwrap();
    let preview = studio_bem::preview(&request, "frozen").unwrap();
    assert!(!preview.geometry.triangles.is_empty());
    let frozen = sonium_speaker_contract::studio_bem::document(request.clone()).unwrap();
    let reopened = sonium_speaker_contract::document::ProjectDocument::decode(
        &serde_json::to_string(&frozen).unwrap(),
    )
    .unwrap();
    assert_eq!(reopened, frozen);
    let control = SimulationControl::new(3);
    control.cancel();
    let error =
        studio_bem::execute(&request, &"a".repeat(64), "frozen", Some(&control)).unwrap_err();
    assert!(error.contains("simulation cancelled"), "{error}");
    assert_eq!(control.progress().completed, 0);
}

#[cfg(unix)]
#[test]
fn symlink_target_location_and_extension_match_original_python_resolution() {
    let directory = tempfile::tempdir().unwrap();
    let actual = directory.path().join("actual");
    std::fs::create_dir(&actual).unwrap();
    std::fs::write(
        actual.join("model.MLG"),
        include_str!("../examples/two_way_speaker.mlg"),
    )
    .unwrap();
    std::os::unix::fs::symlink(actual.join("model.MLG"), actual.join("looks-like.json")).unwrap();
    std::fs::write(
        actual.join("studio.json"),
        r#"{"product_bem":{"model_path":"looks-like.json"}}"#,
    )
    .unwrap();
    std::os::unix::fs::symlink(
        actual.join("studio.json"),
        directory.path().join("studio.json"),
    )
    .unwrap();
    let request = studio_bem::freeze(&directory.path().join("studio.json")).unwrap();
    assert_eq!(
        request.model_encoding,
        sonium_speaker_contract::studio_bem::Encoding::Mlg
    );
    assert_eq!(
        request.model_source_path,
        actual.join("model.MLG").to_str().unwrap()
    );
    let (model, _, _) = studio_bem::prepare(&request).unwrap();
    std::fs::write(
        actual.join("model.json"),
        serde_json::to_string(&model).unwrap(),
    )
    .unwrap();
    std::fs::write(
        actual.join("studio.json"),
        r#"{"product_bem":{"model_path":"model.json"}}"#,
    )
    .unwrap();
    let json_request = studio_bem::freeze(&actual.join("studio.json")).unwrap();
    assert_eq!(
        json_request.model_encoding,
        sonium_speaker_contract::studio_bem::Encoding::Json
    );
    assert_eq!(
        serde_json::to_value(studio_bem::prepare(&json_request).unwrap().0).unwrap(),
        serde_json::to_value(model).unwrap()
    );
}
