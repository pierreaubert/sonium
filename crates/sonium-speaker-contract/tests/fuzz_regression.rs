//! Adversarial and fuzz-regression tests for `sonium-speaker-contract`.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::frequency_grid::FrequencySpacing;
use sonium_speaker_contract::legacy::UiDrive;
use sonium_speaker_contract::templates;

#[test]
fn malformed_project_json_decoders_return_err_never_panic() {
    let inputs = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        "{\"schema_version\": 999}",
        "{\"schema_version\": 2, \"name\": \"x\", \"product\": {}, \"studies\": []}",
        "{\"unknown_field\": 123}",
        "\0\x01\x02",
        "{\"schema_version\": -1}",
    ];
    for input in inputs {
        assert!(ProjectDocument::decode(input).is_err());
        assert!(ProjectDocument::from_legacy_json(input).is_err());
        assert!(ProjectDocument::from_driver_lab_json(input).is_err());
        assert!(ProjectDocument::from_speaker_lab_json(input).is_err());
        let _ = ProjectDocument::from_studio_json(input);
    }
    for bad_studio in ["", " ", "[]", "null", "\0\x01\x02"] {
        assert!(ProjectDocument::from_studio_json(bad_studio).is_err());
    }
}

#[test]
fn adversarial_frequency_grid_and_document_mutations_rejected() {
    let bad_drives = [
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 0.0,
            end_hz: 100.0,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: -10.0,
            end_hz: 100.0,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 100.0,
            end_hz: 100.0,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 200.0,
            end_hz: 100.0,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: f64::NAN,
            end_hz: 100.0,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 10.0,
            end_hz: f64::INFINITY,
            points: 10,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 10.0,
            end_hz: 100.0,
            points: 0,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 10.0,
            end_hz: 100.0,
            points: 1,
        },
        UiDrive {
            voltage_vrms: 2.83,
            start_hz: 10.0,
            end_hz: 100.0,
            points: 100_000,
        },
    ];
    for drive in &bad_drives {
        assert!(FrequencySpacing::Linear.frequencies(drive).is_err());
        assert!(FrequencySpacing::Logarithmic.frequencies(drive).is_err());
    }

    // Mutate a valid template with non-finite / non-positive chamber volume.
    for bad_vol in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        let mut doc = templates::by_id("two-way-sealed").expect("template");
        doc.product.chambers[0].volume_m3 = bad_vol;
        assert!(doc.validate().is_err());
    }
}
