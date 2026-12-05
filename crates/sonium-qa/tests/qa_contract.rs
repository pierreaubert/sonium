#[allow(dead_code)]
#[path = "support/qa_contract.rs"]
mod support;
use std::collections::BTreeSet;
use std::fs;
use std::process::Command;
use support::*;

#[test]
fn every_qa_source_is_a_registered_binary() {
    let registered: BTreeSet<_> = registered_bins().into_keys().collect();
    let sources = qa_source_files();
    assert_eq!(
        sources, registered,
        "every standalone QA source must be registered; remove obsolete sources instead of silently excluding them"
    );
}

#[test]
fn deprecated_monolithic_fem_qa_is_retired() {
    let legacy_source = manifest_dir().join("bin/fem_old_qa.rs");
    let registered = registered_bins();

    assert!(
        !legacy_source.exists(),
        "the deprecated monolithic FEM QA duplicates focused qa-fem-* binaries, takes more than five minutes, and accepts 20-100% relative errors; remove it instead of weakening qa-full"
    );
    assert!(
        !registered.contains_key(&legacy_source)
            && !registered.values().any(|name| name == "qa-old-fem"),
        "qa-old-fem must not remain registered after its obsolete source is retired"
    );
}

#[test]
fn every_registered_binary_has_a_machine_checkable_output_contract() {
    let mut violations = Vec::new();
    let fem_3d_runner_path = manifest_dir().join("../sonium-fem/tests/support/fem_physics_3d.rs");
    assert!(
        fem_3d_runner_path.exists(),
        "shared FEM 3D QA runner {} is missing: thin qa-fem-* binaries delegate \
         their SUCCESS/FAILED contract to it, so restore the runner instead of \
         weakening this contract test",
        fem_3d_runner_path.display()
    );
    let fem_3d_runner = fs::read_to_string(&fem_3d_runner_path)
        .expect("shared FEM 3D QA runner exists but is unreadable; check file permissions");
    let fem_3d_contract = fem_3d_runner.contains("SUCCESS")
        && fem_3d_runner.contains("FAILED")
        && fem_3d_runner.contains("process::exit(1)");
    // The OpenCourant parity binaries delegate publication to the shared
    // rad gate, which prints SUCCESS/FAILED/SKIPPED and exits accordingly.
    // Accept that delegation only while the gate itself carries the full
    // contract, mirroring the FEM 3D runner exception above.
    let rad_gate_path = manifest_dir().join("src/rad_gate.rs");
    assert!(
        rad_gate_path.exists(),
        "shared rad gate {} is missing: qa-fem-opencourant-* binaries delegate \
         their SUCCESS/FAILED contract to it, so restore the gate instead of \
         weakening this contract test",
        rad_gate_path.display()
    );
    let rad_gate = fs::read_to_string(&rad_gate_path)
        .expect("shared rad gate exists but is unreadable; check file permissions");
    let rad_gate_contract = rad_gate.contains("SUCCESS")
        && rad_gate.contains("FAILED")
        && rad_gate.contains("process::exit(1)");
    for (source_path, name) in registered_bins() {
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        // The 3D FEM entries are intentionally thin production-form wrappers.
        // Their shared runner owns the structured record and process contract;
        // accepting the wrapper only when that exact runner has the complete
        // contract keeps the check strict without duplicating boilerplate in
        // every physics binary.
        let uses_fem_3d_runner = source.contains("fem_physics_3d::run_");
        let uses_rad_gate = source.contains("rad::gate::publish_and_exit");
        // A registered binary may also be a thin wrapper over a sibling
        // source pulled in with #[path]; the included file then owns the
        // output contract.
        let path_included_contract = source
            .lines()
            .filter_map(|line| {
                let start = line.find("#[path = \"")? + "#[path = \"".len();
                let rest = &line[start..];
                let end = rest.find('"')?;
                Some(rest[..end].to_string())
            })
            .filter_map(|included| {
                let included_path = source_path.parent()?.join(included);
                fs::read_to_string(included_path).ok()
            })
            .any(|included| {
                let publishes_success = source.contains("SUCCESS")
                    || included.contains("SUCCESS")
                    || included.contains("QaResult::passed");
                let publishes_failure = source.contains("FAILED")
                    || included.contains("FAILED")
                    || included.contains("QaResult::failed");
                let exits_on_failure = source.contains("ExitCode::FAILURE")
                    || included.contains("ExitCode::FAILURE")
                    || included.contains("process::exit(1)");
                source.contains("::main(")
                    && publishes_success
                    && publishes_failure
                    && exits_on_failure
            });
        let delegated_contract = (uses_fem_3d_runner && fem_3d_contract)
            || (uses_rad_gate && rad_gate_contract)
            || path_included_contract;
        let is_compile_only_contract = source.contains("Compile-only");
        let has_success = source.contains("SUCCESS")
            || source.contains("QaResult::passed")
            || is_compile_only_contract
            || delegated_contract;
        let has_failed = source.contains("FAILED")
            || source.contains("QaResult::failed")
            || is_compile_only_contract
            || delegated_contract;
        let has_failure_path = source.contains("process::exit(1)")
            || source.contains("ExitCode::FAILURE")
            || source.contains("return Err(")
            || source.contains("assert!(")
            || source.contains("assert_eq!(")
            || is_compile_only_contract
            || delegated_contract;
        if !has_success {
            violations.push(format!("{name}: missing SUCCESS marker"));
        }
        if !has_failed {
            violations.push(format!("{name}: missing FAILED marker"));
        }
        if !has_failure_path {
            violations.push(format!("{name}: missing non-zero failure path"));
        }
    }

    assert!(
        violations.is_empty(),
        "QA output-contract violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn full_runner_is_manifest_driven_and_rejects_any_failure_marker() {
    let justfile_path = workspace_justfile();
    let justfile = fs::read_to_string(&justfile_path).expect("read sonium-qa Justfile");

    assert!(
        justfile
            .lines()
            .any(|line| line.starts_with("qa-full:") && line.ends_with("_qa-run-all")),
        "qa-full must be driven from all [[bin]] targets, including BLR and application QA"
    );
    assert!(
        justfile.contains("if \"FAILED\" in result.stdout:"),
        "the runner must reject every FAILED diagnostic, including indented solver failures"
    );
    assert!(
        justfile.contains("SONIUM_OUTPUT_DIR"),
        "the runner must route generated artifacts to a known writable directory"
    );
    assert!(
        !justfile.contains("line.strip() == \"FAILED\""),
        "line-anchored failure detection can hide per-case non-convergence"
    );
    assert!(
        justfile.contains("unsupported QA result status"),
        "the runner must fail closed on unknown structured-result statuses"
    );
    assert!(
        justfile.contains("if \"SUCCESS\" not in result.stdout and embedded_status != \"passed\":"),
        "the runner must accept a passing structured result without requiring a legacy SUCCESS marker"
    );
    assert!(
        justfile.contains("from qa_result_policy import select_run_record")
            && justfile.contains("select_run_record(output, case_id, bool(expected_case_id))"),
        "the runner must use the shared structured result parser"
    );
    let legacy_result = Command::new("python3")
        .current_dir(justfile_path.with_file_name("scripts"))
        .args([
            "-c",
            r#"
import json
from qa_result_policy import select_run_record

record = {"schema_version": 1, "case_id": "legacy", "status": "passed"}
assert select_run_record(json.dumps(record), "legacy", True) == record
"#,
        ])
        .status()
        .expect("run the shared structured result parser");
    assert!(
        legacy_result.success(),
        "the shared parser must recognize legacy bare structured QA result lines"
    );
    assert!(
        justfile.contains("case_policy or {\"id\": structured.get(\"case_id\")}"),
        "unmanifested binaries must validate their own structured result identity"
    );
    assert!(
        justfile.contains("threshold_directions")
            && justfile.contains("unsatisfied or ambiguous QA threshold"),
        "the runner must evaluate explicit structured threshold directions"
    );
}

#[test]
fn release_runner_carries_manifest_evidence_into_archived_records() {
    let justfile = fs::read_to_string(workspace_justfile()).expect("read sonium-qa Justfile");

    for field in [
        "case_metadata",
        "reference_checksum",
        "formulation",
        "base_evidence",
        "artifact_checksums",
        "evidence_errors",
    ] {
        assert!(
            justfile.contains(field),
            "release runner must preserve manifest/evidence field {field:?}"
        );
    }
    assert!(
        justfile.contains("case.get(\"id\") == expected_case_id"),
        "explicit case IDs must receive manifest provenance even when the binary name is ambiguous"
    );
}

#[test]
fn manifest_inventory_is_generated_and_checked_by_the_qa_recipe() {
    let root = manifest_dir();
    let readme = fs::read_to_string(root.join("README.md")).expect("read QA README");
    let inventory = fs::read_to_string(root.join("manifest-inventory.md"))
        .expect("read generated QA manifest inventory");
    let justfile = fs::read_to_string(workspace_justfile()).expect("read workspace Justfile");

    assert!(
        readme.contains("[manifest inventory](manifest-inventory.md)"),
        "the QA README must link to the generated manifest inventory instead of hard-coding counts"
    );
    assert!(
        inventory.contains("Generated by scripts/generate_qa_inventory.py"),
        "the inventory must declare its generator"
    );
    assert!(
        justfile.contains("qa-inventory:")
            && justfile.contains("python3 scripts/generate_qa_inventory.py"),
        "the workspace Justfile must expose the stale-inventory check"
    );
    let status = Command::new("python3")
        .arg(
            workspace_justfile()
                .parent()
                .expect("workspace root")
                .join("scripts/generate_qa_inventory.py"),
        )
        .status()
        .expect("run the manifest-inventory freshness check");
    assert!(status.success(), "the generated QA inventory is stale");
}

#[test]
fn native_speaker_workflow_requires_native_aarch64_reference_before_x86() {
    let workflow = fs::read_to_string(
        workspace_justfile()
            .parent()
            .expect("workspace root")
            .join(".gitea/workflows/sonium-sim-speaker-x86.yml"),
    )
    .expect("read native speaker workflow");

    for contract in [
        "native-aarch64-reference:",
        "runs-on: [self-hosted, macos, metal]",
        "test \"$(uname -m)\" = \"arm64\"",
        "test \"$(rustc -vV | sed -n 's/^host: //p')\" = \"aarch64-apple-darwin\"",
        "SONIUM_AARCH64_REFERENCE_ONLY: \"1\"",
        "name: sonium-speaker-native-aarch64-reference",
        "native-x86-64:",
        "needs: native-aarch64-reference",
        "SONIUM_REQUIRE_AARCH64_GOLDEN: \"1\"",
    ] {
        assert!(
            workflow.contains(contract),
            "native speaker workflow is missing required contract {contract:?}"
        );
    }
    assert_eq!(
        workflow.matches("timeout-minutes: 20").count(),
        2,
        "both native speaker workflow jobs must have a bounded timeout"
    );
    assert!(
        workflow.contains(
            "jq -e '(.dispatch | contains([\"simd=neon\"])) and any(.dispatch[]; startswith(\"vendor=\") and (.[7:] | length > 0) and ((.[7:] | ascii_downcase) != \"unknown\"))'"
        ),
        "the native speaker workflow must validate non-placeholder aarch64 dispatch metadata"
    );
}

#[test]
fn accelerator_workflow_consumes_the_current_native_speaker_schema() {
    let workflow = fs::read_to_string(
        workspace_justfile()
            .parent()
            .expect("workspace root")
            .join(".gitea/workflows/compute-accelerators.yml"),
    )
    .expect("read accelerator workflow");

    assert!(
        workflow.contains(
            "test \"$(jq -r .schema_version target/sonium-aarch64-speaker-evidence/speaker_native_x86_golden.json)\" = \"3\""
        ),
        "the accelerator fan-in must validate the current schema-v3 native speaker artifact"
    );
    assert!(
        workflow.contains("sha256sum -c speaker_native_x86_golden.json.sha256"),
        "the accelerator fan-in must verify the accepted native speaker artifact checksum"
    );
    assert!(
        workflow.contains("command -v sha256sum")
            && workflow.contains("shasum -a 256 speaker_native_x86_golden.json")
            && workflow.contains("shasum -a 256 -c speaker_native_x86_golden.json.sha256"),
        "the native macOS speaker producer must fall back to shasum when sha256sum is unavailable"
    );
    assert!(
        workflow.contains(
            "test \"$(jq -r '.projected_driver_model_reference.schema_version' target/sonium-aarch64-speaker-evidence/speaker_native_x86_golden.json)\" = \"2\""
        ),
        "the accelerator fan-in must validate projected DriverModel promotion evidence"
    );
    assert!(
        workflow.contains(
            "jq -e '(.dispatch | contains([\"simd=neon\"])) and any(.dispatch[]; startswith(\"vendor=\") and (.[7:] | length > 0) and ((.[7:] | ascii_downcase) != \"unknown\"))'"
        ),
        "the native aarch64 lane must validate NEON dispatch and a real CPU identity"
    );
    for contract in [
        "test \"$(jq -r .schema_version \"$artifact\")\" = \"3\"",
        "test \"$(jq -r .target_arch \"$artifact\")\" = \"x86_64\"",
        "contains([\"avx2=true\"])",
        "contains([\"fma=true\"])",
    ] {
        assert!(
            workflow.contains(contract),
            "the accelerator x86 speaker lane is missing artifact identity contract {contract:?}"
        );
    }
}

#[test]
fn release_evidence_records_reproducible_artifact_checksums() {
    let justfile_path = workspace_justfile();
    let justfile = fs::read_to_string(&justfile_path).expect("read sonium-qa Justfile");

    assert!(
        justfile.contains("hashlib.sha256"),
        "release evidence must use a cryptographic digest"
    );
    assert!(
        justfile.contains("artifact_checksums"),
        "release evidence must index structured artifacts"
    );
    assert!(
        justfile.contains("checksums.sha256"),
        "release evidence must emit a verifiable checksum inventory"
    );
    assert!(
        justfile.contains("checksum_errors"),
        "checksum failures must be visible in release evidence"
    );
    assert!(
        justfile.contains("nonpassing_required_cases"),
        "release evidence must record required cases that did not pass"
    );
    assert!(
        justfile.contains("threshold_failures"),
        "release evidence must record metrics that violate declared thresholds"
    );
    assert!(
        justfile.contains("SONIUM_OUTPUT_DIR")
            && justfile.contains("artifact_dir = output / \"artifacts\""),
        "release evidence must route result-declared artifacts into its durable bundle"
    );
    assert!(
        justfile.contains("declared artifact is missing")
            && justfile.contains("artifact path escapes bundle")
            && justfile.contains("artifact_errors"),
        "release evidence must fail closed on missing or escaping result-declared artifacts"
    );
}

#[test]
fn release_runner_supports_bounded_parallel_case_execution() {
    let justfile = fs::read_to_string(workspace_justfile()).expect("read workspace Justfile");
    assert!(
        justfile.contains("SONIUM_QA_PARALLELISM")
            && justfile.contains("ThreadPoolExecutor")
            && justfile.contains("as_completed"),
        "release runner must expose bounded parallel case execution"
    );
    assert!(
        justfile.contains("stdout=subprocess.PIPE") && justfile.contains("print(output, end=\"\")"),
        "parallel release runner must preserve deterministic case output"
    );
}

#[test]
fn release_runner_scopes_room_correlation_resource_defaults_to_the_child() {
    let justfile = fs::read_to_string(workspace_justfile()).expect("read workspace Justfile");
    assert!(
        justfile.contains("case[\"bin\"] == \"qa-room-cross-backend-correlation\"")
            && justfile.contains("case_env.setdefault(\"RUST_MIN_STACK\", \"33554432\")")
            && justfile.contains("case_env.setdefault(\"RAYON_NUM_THREADS\", \"2\")")
            && justfile.contains("env=case_env"),
        "RoomSim fan-in resource defaults must be child-local and override-preserving"
    );
}

#[test]
fn release_runner_preserves_declared_features_for_manifest_cases() {
    let justfile = fs::read_to_string(workspace_justfile()).expect("read workspace Justfile");
    let manifest: toml::Value = fs::read_to_string(manifest_dir().join("validation-manifest.toml"))
        .expect("read validation manifest")
        .parse()
        .expect("parse validation manifest");
    let packages = targets::packages()
        .into_iter()
        .map(|(_, manifest)| {
            (
                manifest["package"]["name"].as_str().unwrap().to_owned(),
                manifest,
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();

    assert!(
        justfile.contains("features = case.get(\"features\", [])")
            && justfile.contains("_qa-run-features")
            && justfile.contains("\",\".join(features)"),
        "qa-release-critical must execute optional-dependency cases through the feature-aware runner"
    );

    for case in manifest["case"]
        .as_array()
        .expect("manifest must contain cases")
    {
        let Some(features) = case.get("features") else {
            continue;
        };
        for feature in features.as_array().expect("case features array") {
            let feature = feature.as_str().expect("case feature name");
            assert!(
                packages[case["crate"].as_str().unwrap()]["features"]
                    .get(feature)
                    .is_some(),
                "{} declares unknown Cargo feature {feature}",
                case["id"].as_str().unwrap_or("<unknown>")
            );
        }
    }
}

#[test]
fn registered_binary_paths_are_safe_relative_rust_sources() {
    for path in registered_bins().into_keys() {
        assert_eq!(path.extension(), Some(std::ffi::OsStr::new("rs")));
        assert!(path.starts_with(targets::workspace().join("crates")));
        assert!(!path.components().any(|part| part.as_os_str() == ".."));
    }
}

#[test]
fn rigid_sphere_field_pattern_is_manifest_backed_with_aligned_release_contract() {
    let manifest = fs::read_to_string(manifest_dir().join("validation-manifest.toml"))
        .expect("read validation manifest");
    let value: toml::Value = manifest.parse().expect("parse validation manifest");
    let case = value["case"]
        .as_array()
        .expect("manifest cases")
        .iter()
        .find(|case| case["id"].as_str() == Some("bem.sphere-field-pattern-mie.v1"))
        .expect("manifest rigid-sphere field-pattern case");

    assert_eq!(case["bin"].as_str(), Some("qa-bem-sphere-field-pattern"));
    assert_eq!(
        case["reference"].as_str(),
        Some(
            "sonium-wave::analytical::sphere_scattering_3d independent rigid-sphere Mie field pattern"
        )
    );
    assert_eq!(
        case["reference_checksum"].as_str(),
        Some("sonium-wave::analytical::sphere_scattering_3d:rigid-sphere-neumann:v1")
    );
    assert_eq!(
        case["dimension"].as_str(),
        Some("3D rigid sphere, 7 far-field polar samples at r=max(12R,R+1m), ka=0.5")
    );
    assert_eq!(
        case["tolerance"].as_str(),
        Some("l2_relative_error <= 1.5e-1; max_pointwise_relative_error <= 2.5e-1")
    );
    assert_eq!(case["required_hardware"].as_str(), Some("cpu"));
    assert_eq!(case["tier"].as_str(), Some("physics-gate"));
}

#[test]
fn qa_sources_do_not_certify_double_digit_relative_errors() {
    let forbidden = [
        "error < 10.0",
        "error < 15.0",
        "error < 20.0",
        "error < 25.0",
        "error < 50.0",
        "error < 0.10",
        "error < 0.15",
        "error < 0.20",
        "error < 0.25",
        "error < 0.30",
        "error < 0.35",
        "error < 0.40",
        "error < 0.50",
        "rel_err < 0.1",
        "rel_error < 0.10",
        "max_rel_error < 0.20",
        "max_rel_error < 0.30",
        "max_rel_error < 0.35",
        "max_rel_error < 0.5",
    ];
    let mut violations = Vec::new();

    for source_path in qa_source_files() {
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        for pattern in forbidden {
            if source.contains(pattern) {
                violations.push(format!("{}: `{pattern}`", source_path.display()));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Double-digit relative-error gates cannot certify accuracy:\n{}",
        violations.join("\n")
    );
}

#[test]
fn qa_sources_do_not_use_generic_five_percent_escape_hatches() {
    let mut violations = Vec::new();

    for source_path in qa_source_files() {
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        for (line_index, line) in source.lines().enumerate() {
            // Documentation cannot act as a gate; only code can.
            if line.trim_start().starts_with("//") {
                continue;
            }
            let compact: String = line
                .chars()
                .filter(|character| !character.is_whitespace() && *character != '_')
                .collect();
            let normalized = compact.to_ascii_lowercase();
            let names_an_error = !normalized.contains("outerradius")
                && (["err", "error", "reldiff", "tolerance", "threshold"]
                    .iter()
                    .any(|name| normalized.contains(name))
                    || (normalized.contains("rel") && !normalized.contains("relaxation")));
            // Match the exact 5% literal, not longer decimals that merely
            // start with it (0.0508186), scientific notation (5.0e-3 is
            // 0.5%, 5.0e-5 is 0.005%), or a percentage already spelled out.
            let has_exact_five_percent = compact.match_indices("0.05").any(|(index, _)| {
                let before_ok = index == 0
                    || !compact.as_bytes()[index - 1].is_ascii_digit()
                        && compact.as_bytes()[index - 1] != b'.';
                let after = &compact[index + 4..];
                let after_ok = !after
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit() || c == 'e' || c == 'E');
                before_ok && after_ok
            });
            let has_bare_five_comparison = ["<5.0", "<=5.0"].iter().any(|needle| {
                compact.match_indices(needle).any(|(index, _)| {
                    !compact[index + needle.len()..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit() || c == 'e' || c == 'E' || c == '.')
                })
            });
            let is_five_percent_comparison =
                (has_exact_five_percent && !compact.contains("0.05%")) || has_bare_five_comparison;
            if names_an_error && is_five_percent_comparison {
                violations.push(format!(
                    "{}:{}: `{}`",
                    source_path.display(),
                    line_index + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Generic 5% gates are too loose to certify convergence; use a measured physics-specific bound or a refinement contract:\n{}",
        violations.join("\n")
    );
}

#[test]
fn qa_vtu_artifacts_do_not_write_to_the_repository_root() {
    let mut violations = Vec::new();
    for source_path in qa_source_files() {
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
        for (line_index, line) in source.lines().enumerate() {
            if line.contains(".write(\"") && line.contains(".vtu\"") {
                violations.push(format!(
                    "{}:{}: `{}`",
                    source_path.display(),
                    line_index + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "VTU artifacts must use binary_output_dir/SONIUM_OUTPUT_DIR:\n{}",
        violations.join("\n")
    );
}

#[test]
fn partial_implementations_solve_or_declare_their_scope() {
    let modal = fs::read_to_string(case_source("room_modal_validation.rs"))
        .expect("read room modal validation");
    assert!(
        modal.contains("SCOPE: analytical reference only"),
        "room modal validation must declare its reference-only scope"
    );

    for filename in ["fem_axisym.rs", "fem_crash_shells.rs", "fem_foam_laws.rs"] {
        let source = fs::read_to_string(case_source(filename))
            .unwrap_or_else(|error| panic!("read {filename}: {error}"));
        assert!(
            source.contains("integrity-only"),
            "{filename}: golden audit must declare its integrity-only scope"
        );
    }
}
