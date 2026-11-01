//! Integration gate for the Phase C2 held-out campaign fixtures.
//!
//! Verifies the frozen manifest against the measured files on disk
//! and re-derives the Mechano23 outcome from the checked-in bundle:
//! real ASR Klippel planes in, frozen predictions in, budgets and
//! campaign verdicts out. The campaign is expected to be incomplete
//! (two speaker models and the room dataset do not exist yet); the
//! test pins that incompleteness so it can never pass by shrinking.

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker::held_out_validation::{
    CampaignManifest, DatasetOutcome, SpeakerOutcome, attest_speaker_predictions,
    evaluate_campaign, speaker_pressure_budgets, verify_measured_files,
};
use sonium_sim_speaker::measurement_reference::{
    SampleRole, SpeakerPredictionSet, compare_speaker_measurements,
};
use sonium_sim_speaker::spinorama_ingest::{measurement_set_from_planes, parse_spl_plane};
use sonium_sim_speaker_modeling::IndependentMeasurementMetadata;
use std::path::{Path, PathBuf};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/heldout")
}

fn load_manifest() -> (CampaignManifest, PathBuf) {
    let dir = fixtures_dir();
    let manifest: CampaignManifest =
        serde_json::from_slice(&std::fs::read(dir.join("campaign.json")).unwrap()).unwrap();
    (manifest, dir)
}

#[test]
fn frozen_manifest_validates_and_measured_files_match_hashes() {
    let (manifest, dir) = load_manifest();
    manifest.validate().unwrap();
    assert_eq!(manifest.required_held_out_speakers, 3);
    assert_eq!(manifest.required_held_out_rooms, 1);
    assert!(manifest.model_freeze.tuned_on_dataset_ids.is_empty());
    for dataset in &manifest.datasets {
        verify_measured_files(dataset, &dir).unwrap();
    }
}

#[test]
fn acquired_klippel_fixtures_parse_as_complete_planes() {
    let (manifest, dir) = load_manifest();
    for dataset in manifest.datasets.iter().filter(|dataset| {
        dataset.kind == sonium_sim_speaker::held_out_validation::DatasetKind::Speaker
    }) {
        for name in ["SPL Horizontal.txt", "SPL Vertical.txt"] {
            let file = dataset
                .measured_files
                .iter()
                .find(|file| file.path.ends_with(name))
                .unwrap();
            let plane =
                parse_spl_plane(&std::fs::read_to_string(dir.join(&file.path)).unwrap()).unwrap();
            assert_eq!(plane.angles_deg.len(), 36, "{} {name}", dataset.dataset_id);
            assert!(plane.frequencies_hz.len() > 100);
            assert!(plane.frequencies_hz[0] < 25.0);
            assert!(*plane.frequencies_hz.last().unwrap() > 19_000.0);
            // On-axis 1 kHz SPL of a real bookshelf speaker at
            // 2.83 V/1 m sits in a broad physical range.
            let on_axis_1k = plane.spl_db_at(0, 1000.0).unwrap();
            assert!(
                (60.0..=100.0).contains(&on_axis_1k),
                "{} {name} on-axis 1 kHz = {on_axis_1k} dB",
                dataset.dataset_id
            );
        }
    }
}

#[test]
fn mechano23_bundle_reproduces_held_out_budgets_and_gaps() {
    let (manifest, dir) = load_manifest();
    let dataset = manifest
        .datasets
        .iter()
        .find(|dataset| dataset.dataset_id == "asr-mechano23")
        .unwrap();
    let bundle = dir.join("bundle/asr-mechano23");
    let predicted: SpeakerPredictionSet =
        serde_json::from_slice(&std::fs::read(bundle.join("predictions.json")).unwrap()).unwrap();
    assert!(
        predicted
            .provenance
            .contains(&manifest.model_freeze.model_input_sha256),
        "bundle predictions must carry the frozen model hash"
    );
    let plane = |name: &str| {
        let file = dataset
            .measured_files
            .iter()
            .find(|file| file.path.ends_with(name))
            .unwrap();
        parse_spl_plane(&std::fs::read_to_string(dir.join(&file.path)).unwrap()).unwrap()
    };
    let horizontal = plane("SPL Horizontal.txt");
    let vertical = plane("SPL Vertical.txt");
    assert_eq!(horizontal.angles_deg.len(), 36);
    assert_eq!(vertical.angles_deg.len(), 36);

    let mut frequencies: Vec<f64> = Vec::new();
    for prediction in &predicted.observations {
        if !frequencies.contains(&prediction.frequency_hz) {
            frequencies.push(prediction.frequency_hz);
        }
    }
    assert_eq!(frequencies.len(), 17);
    let measured = measurement_set_from_planes(
        &horizontal,
        &vertical,
        &dataset.geometry_id,
        IndependentMeasurementMetadata {
            dataset_id: dataset.dataset_id.clone(),
            source: dataset.source.clone(),
            acquisition_method: "Klippel NFS spinorama text export (magnitude-only SPL)".into(),
        },
        SampleRole::Validation,
        2.83,
        1.0,
        &frequencies,
        0.0,
        0.122_018_454_301_963_3,
    )
    .unwrap();
    assert_eq!(measured.observations.len(), 72 * 17);
    assert_eq!(predicted.observations.len(), 72 * 17);

    let measurement_report = compare_speaker_measurements(&measured, &predicted).unwrap();
    // Magnitude-only spinorama data cannot produce complete-speaker
    // evidence; pinning this keeps the claim boundary honest.
    assert!(!measurement_report.complete_speaker_passed);
    assert!(!measurement_report.missing_validation_observables.is_empty());

    let pressure_budgets = speaker_pressure_budgets(&measured, &predicted).unwrap();
    assert_eq!(pressure_budgets.held_out.samples, 72 * 17);
    assert_eq!(pressure_budgets.calibration.samples, 0);
    // Tier B (October 2026) measured a broadband sensitivity offset
    // near -2.4 dB on the aggregated curves; the per-angle pooled
    // offset must be in the same class, not silently near zero.
    let offset = pressure_budgets.held_out.broadband_offset_db;
    assert!(
        (-6.0..=0.0).contains(&offset),
        "unexpected broadband offset {offset} dB"
    );
    // Bands cover the 17-point grid from 50 Hz to 4 kHz; the grid
    // happens to skip the 100, 400, and 2000 Hz bands.
    let centers: Vec<f64> = pressure_budgets
        .held_out
        .raw
        .iter()
        .map(|band| band.center_hz)
        .collect();
    assert_eq!(centers.len(), 17);
    assert!(centers.contains(&50.0) && centers.contains(&4000.0));
    assert!(!centers.contains(&100.0));

    let outcome = DatasetOutcome::Speaker(Box::new(SpeakerOutcome {
        attestation: attest_speaker_predictions(
            &dataset.dataset_id,
            &manifest.model_freeze.model_input_sha256,
            &predicted,
        )
        .unwrap(),
        measurement_report,
        pressure_budgets,
        curve_budgets: Vec::new(),
        mesh_convergence: None,
    }));
    let report = evaluate_campaign(&manifest, &[outcome]).unwrap();
    assert_eq!(report.held_out_speakers_present, 1);
    assert_eq!(report.held_out_rooms_present, 0);
    assert!(!report.campaign_complete);
    assert!(!report.campaign_passed);
    assert!(!report.complete_speaker_evidence);
    let mechano = &report.datasets[0];
    assert!(mechano.worst_p90_abs_db.is_some());
    // This evaluation submits only the Mechano23 outcome; the other
    // three declared datasets must stay visible as missing, not drop.
    let pending: Vec<_> = report.datasets[1..]
        .iter()
        .filter(|dataset| dataset.outcome.is_none())
        .collect();
    assert_eq!(
        pending.len(),
        3,
        "C-Note, S2000, and room stay missing in a Mechano-only submission"
    );
    assert!(pending.iter().all(|dataset| {
        dataset
            .missing_evidence
            .iter()
            .any(|gap| gap.contains("no predictions submitted"))
    }));
}

#[test]
fn room_and_cnote_bundles_attest_against_manifest_overrides() {
    use sonium_sim_speaker::held_out_validation::{PredictionAttestation, sha256_hex};
    let (manifest, dir) = load_manifest();
    let room = manifest
        .datasets
        .iter()
        .find(|dataset| dataset.dataset_id == "genelec-8340a-badroom")
        .expect("room dataset declared");
    let room_bundle = dir.join("bundle/genelec-8340a-badroom");
    let attestation: PredictionAttestation =
        serde_json::from_slice(&std::fs::read(room_bundle.join("attestation.json")).unwrap())
            .unwrap();
    assert_eq!(
        attestation.model_input_sha256,
        room.expected_model_hash(&manifest)
    );
    assert_ne!(
        attestation.model_input_sha256, manifest.model_freeze.model_input_sha256,
        "room must use its per-dataset freeze, not the speaker freeze"
    );
    assert_eq!(
        attestation.prediction_sha256,
        sha256_hex(&std::fs::read(room_bundle.join("curves.csv")).unwrap())
    );

    let cnote = manifest
        .datasets
        .iter()
        .find(|dataset| dataset.dataset_id == "asr-c-note")
        .unwrap();
    let predicted: SpeakerPredictionSet = serde_json::from_slice(
        &std::fs::read(dir.join("bundle/asr-c-note/predictions.json")).unwrap(),
    )
    .unwrap();
    assert!(
        predicted
            .provenance
            .contains(cnote.expected_model_hash(&manifest)),
        "C-Note predictions must carry their per-dataset frozen hash"
    );
    assert_eq!(predicted.observations.len(), 72 * 17);
}
