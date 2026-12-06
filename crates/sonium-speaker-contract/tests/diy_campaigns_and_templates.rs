//! Contract validation, routing, E-series snapping, and round-trip tests for DIY templates.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    diy_campaigns::StandardSeries,
    document::{ProjectDocument, StudyInputs},
    job::WorkerKind,
    templates,
};

#[test]
fn all_starter_templates_validate_roundtrip_and_route_every_study() {
    for entry in templates::catalog() {
        let doc = templates::by_id(entry.id).expect("template must exist");
        doc.validate()
            .unwrap_or_else(|e| panic!("template {} failed validate: {e}", entry.id));

        let json = serde_json::to_string_pretty(&doc).expect("serialize template");
        let decoded = ProjectDocument::decode(&json).expect("decode template");
        assert_eq!(doc, decoded, "round-trip equality for {}", entry.id);

        for spec in &decoded.studies {
            if spec.study.enabled {
                let worker = decoded
                    .execution_worker(&spec.study.id)
                    .unwrap_or_else(|e| panic!("{} study {} routing failed: {e}", entry.id, spec.study.id));
                match spec.inputs.as_ref().expect("enabled template study has inputs") {
                    StudyInputs::PortFlareOptimisation { .. }
                    | StudyInputs::LargeSignalSystem { .. }
                    | StudyInputs::Breakup { .. }
                    | StudyInputs::MotorField { .. }
                    | StudyInputs::PassiveSystem { .. } => {
                        assert_eq!(worker, WorkerKind::Modeling);
                    }
                    StudyInputs::PassiveRadiation { .. }
                    | StudyInputs::CoupledCrossoverOptimisation { .. }
                    | StudyInputs::WaveguideBaffleOptimisation { .. }
                    | StudyInputs::CabinetVibroacoustic { .. } => {
                        assert_eq!(worker, WorkerKind::Product);
                    }
                    other => panic!("unexpected starter template study input: {other:?}"),
                }
            }
        }
    }
}

#[test]
fn standard_series_snaps_to_iec_decade_values() {
    assert!((StandardSeries::E12.snap(0.000_005_4) - 0.000_005_6).abs() < 1e-12);
    assert!((StandardSeries::E24.snap(0.001_58) - 0.001_6).abs() < 1e-12);
    assert!((StandardSeries::Exact.snap(0.001_58) - 0.001_58).abs() < 1e-12);
}
