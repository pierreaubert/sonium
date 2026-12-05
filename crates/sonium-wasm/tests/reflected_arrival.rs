//! Rectangular-room transfer measured through the browser's frequency-point API.
use num_complex::Complex64;
use serde_json::{Value, json};
use sonium_roomsim::{RoomSimulatorWasm, create_default_config};
use std::f64::consts::{PI, TAU};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn first_wall_image_has_its_geometric_delay_and_spreading() {
    let mut config: Value = serde_json::from_str(&create_default_config()).unwrap();
    config["room"] = json!({"type":"rectangular","width":5.0,"depth":4.0,"height":3.0});
    config["sources"] = json!([{
        "name":"monopole", "position":{"x":1.0,"y":1.0,"z":1.0}, "amplitude":1.0,
        "orientation":{"x":0.0,"y":1.0,"z":0.0},"directivity":{"type":"omnidirectional"}
    }]);
    config["listening_positions"] = json!([{"x":3.0,"y":1.0,"z":1.0}]);
    config["frequencies"] =
        json!({"min_freq":500.0,"max_freq":501.0,"num_points":2,"spacing":"linear"});
    config["solver"]["method"] = "image-source-1".into();
    config["solver"]["speed_of_sound"] = 343.0.into();
    config["solver"]["air_absorption"] = false.into();
    for wall in ["left", "right", "front", "back", "floor", "ceiling"] {
        let absorption = if wall == "left" { 0.0 } else { 1.0 };
        config["wall_materials"][wall] =
            json!({"type":"custom","name":wall,"absorption":vec![absorption;6]});
    }
    let simulator = RoomSimulatorWasm::new(&config.to_string()).unwrap();
    let path = |r: f64, f: f64| Complex64::from_polar(1.0 / (4.0 * PI * r), TAU * f * r / 343.0);
    let reflected = [500., 501.].map(|f| {
        let value: Value = serde_json::from_str(
            &simulator
                .compute_frequency_point((f - 500.) as usize)
                .unwrap(),
        )
        .unwrap();
        let pressure = Complex64::new(
            value["pressure_real"].as_f64().unwrap(),
            value["pressure_imag"].as_f64().unwrap(),
        );
        let echo = pressure - path(2.0, f);
        // The left wall mirrors x=1 to x=-1, four metres from the receiver.
        assert!(
            (echo - path(4.0, f)).norm() < 1e-12,
            "reflected pressure at {f} Hz: {echo}"
        );
        echo
    });
    let delay_s = (reflected[1] / reflected[0]).arg() / TAU;
    assert!((delay_s - 4.0 / 343.0).abs() < 1e-12);
}
