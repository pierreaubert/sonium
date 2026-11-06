use sonium_speaker_contract::{
    speaker_lab::Project,
    speaker_lab_result::{Dataset, Design, LegacyExport, MeasuredResponse, Mesh},
};

fn mesh() -> Mesh {
    Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[0, 1, 2]],
        regions: vec![0.0],
    }
}

fn dataset_for(project: &Project) -> Dataset {
    let low = project.frequency_start_hz.ln();
    let high = project.frequency_end_hz.ln();
    let frequencies_hz: Vec<f64> = (0..project.frequency_points)
        .map(|i| {
            let t = i as f64 / (project.frequency_points - 1) as f64;
            (low + t * (high - low)).exp()
        })
        .collect();
    let nf = frequencies_hz.len();
    let design = |name: &str| Design {
        impedance_label: "test impedance".into(),
        tweeter_impedance_ohm: Vec::new(),
        driver_velocity_peak_m_s: Vec::new(),
        name: name.into(),
        description: "fixture".into(),
        mesh: mesh(),
        pressure_rms: vec![vec![[0.0, 0.0]; 3]; nf],
        on_axis_spl_db: vec![80.0; nf],
        impedance_ohm: vec![[6.0, 0.5]; nf],
        directivity_spl_db: Vec::new(),
    };
    Dataset {
        schema_version: 1,
        provenance: "legacy export fixture".into(),
        frequencies_hz,
        slice: mesh(),
        pressure_range_pa: 1.0,
        designs: vec![design("A"), design("B")],
        directivity_angles_deg: Vec::new(),
    }
}

fn measured() -> MeasuredResponse {
    MeasuredResponse {
        schema_version: 1,
        name: "fixture measurement".into(),
        receiver_distance_m: 1.0,
        drive_description: "2.83 Vrms".into(),
        frequencies_hz: vec![100.0, 200.0, 400.0],
        spl_db: vec![80.0, 81.0, 82.0],
    }
}

#[test]
fn legacy_export_round_trips_and_validates() {
    let project = Project::default();
    let export = LegacyExport {
        schema_version: 1,
        project: Some(project.clone()),
        job_id: Some("browser-job-1".into()),
        dataset: dataset_for(&project),
        measured_response: Some(measured()),
    };
    export.validate().unwrap();
    let raw = serde_json::to_string(&export).unwrap();
    let back: LegacyExport = serde_json::from_str(&raw).unwrap();
    assert_eq!(back, export);
    back.validate().unwrap();
}

#[test]
fn legacy_export_rejects_grid_and_overlay_mismatch() {
    let project = Project::default();
    let mut export = LegacyExport {
        schema_version: 1,
        project: Some(project.clone()),
        job_id: None,
        dataset: dataset_for(&project),
        measured_response: None,
    };
    export.dataset.frequencies_hz[1] *= 1.01;
    assert!(export.validate().is_err());

    let mut export = LegacyExport {
        schema_version: 1,
        project: Some(project.clone()),
        job_id: None,
        dataset: dataset_for(&project),
        measured_response: Some(measured()),
    };
    export.measured_response.as_mut().unwrap().spl_db.pop();
    assert!(export.validate().is_err());
    export.schema_version = 2;
    assert!(export.validate().is_err());
}

#[test]
fn legacy_export_without_inputs_still_checks_dataset() {
    let project = Project::default();
    let mut export = LegacyExport {
        schema_version: 1,
        project: None,
        job_id: None,
        dataset: dataset_for(&project),
        measured_response: None,
    };
    export.validate().unwrap();
    export.dataset.designs.pop();
    assert!(export.validate().is_err());
}
