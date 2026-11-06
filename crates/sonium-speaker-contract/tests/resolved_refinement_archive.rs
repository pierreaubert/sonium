//! Original-byte portability and false-refinement rejection over native runs.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::resolved_refinement_archive::Archive;

fn original(name: &str) -> (String, String) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/resolved-convergence-qa-v1")
        .join(name);
    (
        std::fs::read_to_string(root.join("cases.jsonl")).unwrap(),
        std::fs::read_to_string(root.join("execution.json")).unwrap(),
    )
}

#[test]
fn complete_original_runs_reopen_without_source_paths_and_keep_distinct_refinement_results() {
    for (name, within) in [
        ("covariant-recovered", true),
        ("physical-refinement", false),
        ("near-two-gib", false),
    ] {
        let (events, receipt) = original(name);
        let archive = Archive::from_run(events.clone(), receipt.clone()).unwrap();
        let source = serde_json::to_string_pretty(&archive).unwrap();
        let reopened = Archive::decode(&source).unwrap();
        assert_eq!(reopened.events(), events);
        assert_eq!(reopened.receipt(), receipt);
        let report = reopened.report().unwrap();
        assert!(!report.assessments.is_empty());
        assert!(
            report
                .assessments
                .iter()
                .all(|(_, a)| a.within_requested_criteria == within)
        );
    }
}

#[test]
fn partial_failed_mixed_or_false_assessments_cannot_be_published_as_complete_evidence() {
    let (events, receipt) = original("physical-refinement");
    let rows = events
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    let encode = |values: Vec<serde_json::Value>| {
        values
            .iter()
            .map(|row| serde_json::to_string(row).unwrap() + "\n")
            .collect::<String>()
    };
    for mutation in [
        "truncated",
        "false-pass",
        "source",
        "producer",
        "point",
        "extra-case",
        "missing-case",
        "controls",
    ] {
        let mut changed = rows.clone();
        match mutation {
            "truncated" => {
                changed.pop();
            }
            "false-pass" => {
                changed.last_mut().unwrap()["assessment"]["within_requested_criteria"] = true.into()
            }
            "source" => changed[0]["sha256"] = "0".repeat(64).into(),
            "producer" => changed[0]["producer_sha256"] = "0".repeat(64).into(),
            "point" => {
                let row = changed
                    .iter_mut()
                    .find(|row| row["type"] == "point")
                    .unwrap();
                row["point"]["far_field_pressure_rms_pa"][0] = 123.0.into();
            }
            "extra-case" => changed.push(
                changed
                    .iter()
                    .find(|row| row["type"] == "case-start")
                    .unwrap()
                    .clone(),
            ),
            "missing-case" => {
                let index = changed
                    .iter()
                    .position(|row| row["type"] == "case-completed")
                    .unwrap();
                changed.remove(index);
            }
            "controls" => {
                let row = changed
                    .iter_mut()
                    .find(|row| row["type"] == "case-start")
                    .unwrap();
                row["controls"]["pml_cells"] = 1.into();
            }
            _ => unreachable!(),
        }
        assert!(
            Archive::from_run(encode(changed), receipt.clone()).is_err(),
            "{mutation}"
        );
    }
    let mut failed: serde_json::Value = serde_json::from_str(&receipt).unwrap();
    failed["returncode"] = (-6).into();
    assert!(Archive::from_run(events.clone(), serde_json::to_string(&failed).unwrap()).is_err());
    let mut changed = events;
    changed.push_str("{\"type\":\"point\"");
    assert!(Archive::from_run(changed, receipt).is_err());
}
