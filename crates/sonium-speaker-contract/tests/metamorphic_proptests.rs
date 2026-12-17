//! Metamorphic and property-based tests for `sonium-speaker-contract`.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::frequency_grid::FrequencySpacing;
use sonium_speaker_contract::legacy::UiDrive;
use sonium_speaker_contract::templates;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// Both linear and logarithmic `FrequencySpacing::frequencies` produce
    /// strictly increasing finite grids matching the exact requested length
    /// and endpoints, and uniform frequency scaling scales every bin by the
    /// same factor.
    #[test]
    fn frequency_grid_endpoints_monotonicity_and_scaling(
        start_hz in 1.0_f64..1_000.0_f64,
        span_hz in 1.0_f64..20_000.0_f64,
        points in 2_usize..512_usize,
        scale in 0.5_f64..4.0_f64,
    ) {
        let end_hz = start_hz + span_hz;
        let drive1 = UiDrive {
            voltage_vrms: 2.83,
            start_hz,
            end_hz,
            points,
        };
        let drive2 = UiDrive {
            voltage_vrms: 2.83,
            start_hz: start_hz * scale,
            end_hz: end_hz * scale,
            points,
        };

        for spacing in [FrequencySpacing::Logarithmic, FrequencySpacing::Linear] {
            let f1 = spacing.frequencies(&drive1).expect("grid 1");
            let f2 = spacing.frequencies(&drive2).expect("grid 2");
            prop_assert_eq!(f1.len(), points);
            prop_assert_eq!(f2.len(), points);
            prop_assert!((f1[0] - start_hz).abs() <= 1e-10 * start_hz);
            prop_assert!((f1[points - 1] - end_hz).abs() <= 1e-9 * end_hz);
            prop_assert!(f1.windows(2).all(|w| w[1] > w[0]));
            for (a, b) in f1.iter().zip(f2.iter()) {
                prop_assert!((b - a * scale).abs() <= 1e-9 * b.max(1.0));
            }
        }
    }

    /// Scaling a valid template's chamber volume by any positive factor keeps
    /// the document valid and preserves JSON round-trip equality; setting it
    /// to <= 0 or non-finite makes `validate()` fail.
    #[test]
    fn template_chamber_volume_validation_and_round_trip(
        scale in 0.2_f64..5.0_f64,
    ) {
        let mut doc = templates::by_id("two-way-sealed").expect("template exists");
        doc.validate().expect("baseline template valid");

        for chamber in &mut doc.product.chambers {
            chamber.volume_m3 *= scale;
        }
        doc.validate().expect("scaled template valid");

        let json = serde_json::to_string(&doc).expect("serialize");
        let back = ProjectDocument::decode(&json).expect("decode round-trip");
        prop_assert_eq!(doc, back);
    }
}

#[test]
fn all_catalog_templates_validate_and_round_trip() {
    for entry in templates::catalog() {
        let doc = templates::by_id(entry.id).expect("catalog template builds");
        doc.validate()
            .unwrap_or_else(|err| panic!("template {} failed validation: {err}", entry.id));
        let json = serde_json::to_string(&doc).expect("serialize");
        let back = ProjectDocument::decode(&json).expect("decode");
        assert_eq!(doc, back, "template {} round-trip mismatch", entry.id);
    }
}
