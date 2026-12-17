//! Deterministic adversarial and fuzz regression tests for `sonium-demo-workers`.

// Rust guideline compliant 2026-10-09

use sonium_demo_workers::{adapters, catalog};
use sonium_speaker_contract::lab::{Project, ResultData};
use std::process::Command;

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_ascii_string(&mut self, max_len: usize) -> String {
        let len = (self.next() as usize) % (max_len + 1);
        let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789{}[]\":,.-+eEnNaAiIfF/\\ \n\t\r";
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let idx = (self.next() as usize) % alphabet.len();
            out.push(alphabet[idx] as char);
        }
        out
    }
}

#[test]
fn fuzz_catalog_and_project_deserialization_never_panic() {
    let corpus = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        r#"{"schema_version":1,"simulator":"pcfan","study":"operating","name":"x","cpu_threads":1,"backend":"cpu","parameters":{},"extra":1}"#,
        r#"{"schema_version":1,"simulator":"unknown","study":"x","name":"x","cpu_threads":1,"backend":"cpu","parameters":{}}"#,
        &"{".repeat(128),
    ];

    for payload in corpus {
        let _ = catalog::app(payload);
        if let Ok(proj) = serde_json::from_str::<Project>(payload) {
            if let Ok(app) = catalog::app(&proj.simulator) {
                let _ = app.validate(&proj);
            }
            let _ = adapters::validate(&proj);
        }
    }

    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
    for _ in 0..300 {
        let payload = rng.next_ascii_string(180);
        let _ = catalog::app(&payload);
        if let Ok(proj) = serde_json::from_str::<Project>(&payload) {
            if let Ok(app) = catalog::app(&proj.simulator) {
                let _ = app.validate(&proj);
            }
            let _ = adapters::validate(&proj);
        }
    }
}

#[test]
fn adapter_validate_rejects_nan_inf_and_invalid_direct_projects() {
    // NaN / Inf in room sweep bounds.
    let room = catalog::app("room").expect("room catalog");
    for bad in ["NaN", "inf", "-inf", "abc", ""] {
        let mut p = room.project(0);
        p.parameters.insert("min_hz".into(), bad.into());
        assert!(room.validate(&p).is_err());
        assert!(adapters::validate(&p).is_err());
    }

    // Room slice_height out of room bounds must be caught at validation time.
    let mut p_slice = room.project(0);
    p_slice.parameters.insert("slice_height".into(), "99.0".into());
    assert!(adapters::validate(&p_slice).is_err());
    p_slice.parameters.insert("slice_height".into(), "0.0".into());
    assert!(adapters::validate(&p_slice).is_err());
    p_slice.parameters.insert("slice_height".into(), "NaN".into());
    assert!(adapters::validate(&p_slice).is_err());

    // Bracket NaN and zero tip force must be rejected.
    let structural = catalog::app("structural").expect("structural catalog");
    for bad in ["0", "0.0", "-0.0", "NaN", "inf"] {
        let mut p = structural.project(0);
        p.parameters.insert("force".into(), bad.into());
        assert!(adapters::validate(&p).is_err());
    }

    // Cylinder NaN and inverted radii must be rejected.
    for bad in ["NaN", "inf", "0.05", "0.08"] {
        let mut p = structural.project(1);
        p.parameters.insert("inner_radius".into(), bad.into());
        assert!(adapters::validate(&p).is_err());
    }

    // Unknown study names in flow/structural return Err instead of misrouting.
    let mut bad_flow = catalog::app("flow").expect("flow").project(0);
    bad_flow.study = "nonexistent".into();
    assert!(adapters::run(&bad_flow).is_err());

    let mut bad_struct = structural.project(0);
    bad_struct.study = "nonexistent".into();
    assert!(adapters::run(&bad_struct).is_err());

    // Direct call with degenerate sample count (< 2) returns Err instead of panicking.
    let mut bad_fan = catalog::app("pcfan").expect("pcfan").project(0);
    bad_fan.parameters.insert("rpm_points".into(), "1".into());
    assert!(adapters::run(&bad_fan).is_err());
    bad_fan.parameters.insert("rpm_points".into(), "0".into());
    assert!(adapters::run(&bad_fan).is_err());
}

#[test]
fn result_data_validate_rejects_corrupt_envelopes() {
    let app = catalog::app("pcfan").expect("pcfan catalog");
    let base = adapters::run(&app.project(0)).expect("baseline pcfan result");
    base.validate().expect("baseline valid");

    // Non-finite elapsed_s
    let mut bad = base.clone();
    bad.elapsed_s = f64::NAN;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.elapsed_s = -0.1;
    assert!(bad.validate().is_err());

    // Unknown association
    let mut bad = base.clone();
    bad.surfaces[0].association = "edge".into();
    assert!(bad.validate().is_err());

    // Non-monotonic curve x-axis
    let mut bad = base.clone();
    bad.curves[0].x.reverse();
    assert!(bad.validate().is_err());

    // Non-positive x with log_x = true
    let mut bad = base.clone();
    bad.curves[0].log_x = true;
    bad.curves[0].x[0] = 0.0;
    assert!(bad.validate().is_err());

    // Degenerate triangle
    let mut bad = base.clone();
    bad.surfaces[0].mesh.triangles[0] = [0, 0, 0];
    assert!(bad.validate().is_err());

    // Deserializing garbage into ResultData fails cleanly without panic
    assert!(serde_json::from_str::<ResultData>("{}").is_err());
}

#[test]
fn worker_cli_handles_malformed_requests_with_graceful_errors_and_no_panics() {
    let worker = env!("CARGO_BIN_EXE_sonium-demo-workers");
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. No arguments
    let out = Command::new(worker).output().expect("spawn worker");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked at"), "unexpected panic: {stderr}");

    // 2. Unknown --catalog simulator
    let out = Command::new(worker)
        .args(["--catalog", "does_not_exist"])
        .output()
        .expect("spawn worker");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked at"), "unexpected panic: {stderr}");

    // 3. Malformed JSON input file
    let bad_input = dir.path().join("bad.json");
    let output_path = dir.path().join("out.json");
    std::fs::write(&bad_input, b"{not valid json").expect("write bad json");
    let out = Command::new(worker)
        .arg(&bad_input)
        .arg(&output_path)
        .arg("--validate")
        .env_remove("SONIUM_JOB_PARENT")
        .output()
        .expect("spawn worker");
    assert!(!out.status.success());
    assert!(!output_path.exists());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked at"), "unexpected panic: {stderr}");

    // 4. Valid JSON but invalid domain parameter with --validate
    let app = catalog::app("room").expect("room");
    let mut bad_proj = app.project(0);
    bad_proj.parameters.insert("min_hz".into(), "200.0".into());
    bad_proj.parameters.insert("max_hz".into(), "50.0".into());
    let invalid_input = dir.path().join("invalid_domain.json");
    std::fs::write(
        &invalid_input,
        serde_json::to_vec(&bad_proj).expect("serialize"),
    )
    .expect("write invalid domain");
    let out = Command::new(worker)
        .arg(&invalid_input)
        .arg(&output_path)
        .arg("--validate")
        .env_remove("SONIUM_JOB_PARENT")
        .output()
        .expect("spawn worker");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked at"), "unexpected panic: {stderr}");
}
