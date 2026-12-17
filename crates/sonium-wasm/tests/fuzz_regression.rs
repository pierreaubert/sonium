//! Deterministic adversarial and fuzz regression tests for `sonium-roomsim` (`sonium-wasm`).

// Rust guideline compliant 2026-10-09

use sonium_roomsim::{
    AdaptiveState, BrowserCaptureContract, Point3D, RoomSimulatorWasm, acoustics,
    compute_impulse_response, create_default_config, critical_distance, get_room_modes, get_rt60,
    get_schroeder_frequency, interpolate_measurement, parse_measurement_bundle_json,
    parse_measurement_csv, room_modes, rt60_eyring, rt60_sabine, validate_config,
};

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
fn fuzz_json_entrypoints_never_panic_and_return_valid_json() {
    let corpus = [
        "",
        " ",
        "{}",
        "[]",
        "null",
        "123",
        "\"quoted\"",
        "{\"room\": \"bad\"}",
        "{\"frequencies\": \"not-an-array\"}",
        "{\"frequencies\": [20.0], \"magnitudes\": [1.0], \"phases\": [0.0]}",
        "{\"frequencies\": [20.0], \"magnitudes\": [-1.0], \"phases\": [0.0]}",
        "{\"frequencies\": [100.0, 20.0], \"magnitudes\": [1.0, 1.0], \"phases\": [0.0, 0.0]}",
        "{\"frequencies\": [20.0], \"magnitudes\": [1e308], \"phases\": [0.0], \"config\": {\"sample_rate\": 0.0}}",
        "{\"frequencies\": [20.0], \"magnitudes\": [1.0], \"phases\": [0.0], \"config\": {\"fft_size\": 3}}",
        "{\"frequencies\": [20.0], \"magnitudes\": [1.0], \"phases\": [0.0], \"config\": {\"duration\": 1e9}}",
        &"[".repeat(256),
        &"{".repeat(256),
    ];

    for payload in corpus {
        let val_out = validate_config(payload);
        let val_json: serde_json::Value =
            serde_json::from_str(&val_out).expect("validate_config must return valid JSON");
        assert_eq!(val_json["valid"].as_bool(), Some(false));

        assert!(RoomSimulatorWasm::new(payload).is_err());

        let ir_out = compute_impulse_response(payload);
        let ir_json: serde_json::Value = serde_json::from_str(&ir_out)
            .expect("compute_impulse_response must always return valid JSON");
        assert!(ir_json.is_object());

        let adaptive = AdaptiveState::new(payload);
        let adaptive_json: serde_json::Value =
            serde_json::from_str(&adaptive.to_json()).expect("AdaptiveState::to_json valid");
        assert!(adaptive_json.is_object());

        let _ = BrowserCaptureContract::from_json(payload);
        let _ = parse_measurement_csv(payload);
        let _ = parse_measurement_bundle_json(payload);
        let _ = interpolate_measurement(payload);
    }

    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);
    for _ in 0..200 {
        let payload = rng.next_ascii_string(160);
        let val_out = validate_config(&payload);
        let _: serde_json::Value =
            serde_json::from_str(&val_out).expect("validate_config must return valid JSON");
        let _ = RoomSimulatorWasm::new(&payload);

        let ir_out = compute_impulse_response(&payload);
        let _: serde_json::Value = serde_json::from_str(&ir_out)
            .expect("compute_impulse_response must return valid JSON");

        let _ = AdaptiveState::new(&payload);
        let _ = BrowserCaptureContract::from_json(&payload);
        let _ = parse_measurement_csv(&payload);
        let _ = parse_measurement_bundle_json(&payload);
        let _ = interpolate_measurement(&payload);
    }
}

#[test]
fn adversarial_numeric_extremes_never_panic_or_produce_nan() {
    let weird = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1e300,
        -1.0,
        -0.0,
        0.0,
        f64::MIN_POSITIVE,
        1.0,
        1e300,
    ];

    for &a in &weird {
        for &b in &weird {
            let sab = rt60_sabine(a, b);
            assert!(!sab.is_nan(), "rt60_sabine({a}, {b}) returned NaN");

            let eyr = rt60_eyring(a, b, 0.2);
            assert!(!eyr.is_nan(), "rt60_eyring({a}, {b}, 0.2) returned NaN");

            let eyr2 = rt60_eyring(50.0, 80.0, a);
            assert!(!eyr2.is_nan(), "rt60_eyring(50, 80, {a}) returned NaN");

            let rc = critical_distance(a, b);
            assert!(!rc.is_nan(), "critical_distance({a}, {b}) returned NaN");

            let fs = get_schroeder_frequency(a, b);
            assert!(
                !fs.is_nan() && fs >= 0.0,
                "get_schroeder_frequency({a}, {b}) = {fs}"
            );

            let ra = acoustics::calculate_room_acoustics(a, b, 10.0, 343.0);
            assert!(!ra.rt60_sabine.is_nan());
            assert!(!ra.rt60_eyring.is_nan());
            assert!(!ra.schroeder_frequency.is_nan());
            assert!(!ra.critical_distance.is_nan());

            let modes_json = get_room_modes(a, b, 3.0, 343.0, 200.0);
            let _: serde_json::Value =
                serde_json::from_str(&modes_json).expect("get_room_modes valid JSON");

            let rt60_json = get_rt60(a, b, 3.0, 0.2);
            let _: serde_json::Value =
                serde_json::from_str(&rt60_json).expect("get_rt60 valid JSON");

            let p = room_modes::calculate_modal_pressure(
                &Point3D::new(1.0, 1.0, 1.0),
                &Point3D::new(2.0, 2.0, 1.5),
                a,
                b,
                4.0,
                3.0,
                343.0,
                2,
                0.02,
            );
            assert!(
                p.re.is_finite() && p.im.is_finite(),
                "calculate_modal_pressure({a}, {b}) produced non-finite {p:?}"
            );

            let w = room_modes::hybrid_crossover_weight(a, b, 1.0);
            assert!(w.is_finite() && (0.0..=1.0).contains(&w));
        }
    }
}

#[test]
fn adaptive_state_ignores_negative_and_non_finite_frame_times() {
    let mut state = AdaptiveState::new(
        r#"{"quality_mode":"medium","auto_adjust":true,"target_frame_time_ms":16.0}"#,
    );
    for _ in 0..20 {
        state.report_frame_time(f64::NAN);
        state.report_frame_time(f64::INFINITY);
        state.report_frame_time(f64::NEG_INFINITY);
        state.report_frame_time(-5.0);
    }
    assert_eq!(state.get_quality_mode(), "medium");
}

#[test]
fn rigid_room_with_impulse_response_enabled_succeeds_without_infinite_duration_error() {
    let mut cfg: serde_json::Value =
        serde_json::from_str(&create_default_config()).expect("default config");
    let rigid = serde_json::json!({
        "type": "custom",
        "name": "Rigid",
        "absorption": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    });
    for wall in ["left", "right", "front", "back", "floor", "ceiling"] {
        cfg["wall_materials"][wall] = rigid.clone();
    }
    cfg["frequencies"]["num_points"] = serde_json::json!(8);
    cfg["solver"]["method"] = serde_json::json!("direct");
    cfg["visualization"]["generate_slices"] = serde_json::json!(false);
    cfg["visualization"]["generate_impulse_response"] = serde_json::json!(true);
    cfg["visualization"]["impulse_response"]["fft_size"] = serde_json::json!(256);

    let sim = RoomSimulatorWasm::new(&cfg.to_string()).expect("rigid room simulator");
    let out = sim
        .run_simulation()
        .expect("rigid room IR simulation should fall back to finite duration");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid output JSON");
    assert!(parsed["impulse_response"].is_object());
}

#[test]
fn chunked_compute_handles_zero_huge_and_cancelled_requests_gracefully() {
    let mut cfg: serde_json::Value =
        serde_json::from_str(&create_default_config()).expect("default config");
    cfg["frequencies"]["num_points"] = serde_json::json!(6);
    cfg["solver"]["method"] = serde_json::json!("direct");
    let mut sim = RoomSimulatorWasm::new(&cfg.to_string()).expect("simulator");

    // Zero chunk size returns error JSON without mutating state.
    let zero_out: serde_json::Value =
        serde_json::from_str(&sim.compute_chunk(0)).expect("valid json");
    assert!(zero_out["error"].is_string());

    // Partial chunk then cancel preserves partial prefix and rejects further chunks.
    sim.init_chunked_compute();
    let first: serde_json::Value =
        serde_json::from_str(&sim.compute_chunk(2)).expect("valid json");
    assert_eq!(first["frequencies_completed"].as_u64(), Some(2));
    assert_eq!(first["done"].as_bool(), Some(false));

    sim.cancel_chunked_compute();
    let after_cancel: serde_json::Value =
        serde_json::from_str(&sim.compute_chunk(2)).expect("valid json");
    assert_eq!(after_cancel["cancelled"].as_bool(), Some(true));

    let finalized: serde_json::Value =
        serde_json::from_str(&sim.finalize_chunked_compute()).expect("valid json");
    assert_eq!(finalized["cancelled"].as_bool(), Some(true));
    assert_eq!(finalized["partial_spl"].as_array().map(Vec::len), Some(2));

    // Re-initializing with usize::MAX chunk size clamps safely and completes.
    sim.init_chunked_compute();
    let all: serde_json::Value =
        serde_json::from_str(&sim.compute_chunk(usize::MAX)).expect("valid json");
    assert_eq!(all["done"].as_bool(), Some(true));
    assert_eq!(all["frequencies_completed"].as_u64(), Some(6));
}
