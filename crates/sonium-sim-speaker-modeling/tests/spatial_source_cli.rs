//! Canonical policy lowering and actual CLI admission preserve explicit intent.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::{studio_whole::arguments, whole_speaker};
use sonium_speaker_contract::{spatial_source::Policy, studio_whole::Request};
use std::{collections::BTreeMap, path::Path};

#[test]
fn canonical_cli_arguments_keep_legacy_omitted_and_lower_each_consistent_policy() {
    let original=Request {schema_version:1,config_source_path:"/retained/studio.json".into(),source_json:r#"{"schema_version":1,"name":"source CLI","study":"whole_speaker","execution":"local","whole_speaker":{"spatial_reference":true}}"#.into(),assets:BTreeMap::new()};
    for policy in [Policy::LegacyP1, Policy::ConsistentP1, Policy::ConsistentP2] {
        let mut controls = original.controls().unwrap();
        controls.spatial_source = policy;
        let request = original
            .with_controls(&controls, &original.source_json)
            .unwrap();
        let args = arguments(&request, Path::new("/retained/new-output")).unwrap();
        let position = args.iter().position(|s| s == "--spatial-source");
        if policy.is_legacy() {
            assert!(position.is_none());
        } else {
            assert_eq!(args[position.unwrap() + 1], policy.argument());
        }
        assert!(args.iter().any(|s| s == "--spatial-reference"));
    }
}

#[test]
fn actual_cli_rejects_unknown_source_or_inactive_companion_before_execution() {
    for args in [
        vec!["--spatial-source", "consistent_p3"],
        vec!["--spatial-source", "consistent_p2"],
    ] {
        assert!(
            whole_speaker::execute(args.into_iter().map(String::from).collect(), None).is_err()
        );
    }
}
