//! Metamorphic and property-based tests for `sonium-roomsim` (`sonium-wasm`).

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_roomsim::{
    BrowserCaptureContract, BrowserCaptureScreenshot, BrowserCaptureViewport,
    BROWSER_CAPTURE_CONTRACT_SCHEMA_V1, ImpulseResponseConfig, MeasurementData, Point3D,
    Point3DConfig, RoomGeometryConfig, RoomSimulatorWasm, SimulationConfig, WallMaterial,
    acoustics, calculate_impulse_response, create_default_config, critical_distance,
    get_schroeder_frequency, interpolate_measurement, room_modes, rt60_eyring, rt60_sabine,
    validate_config,
};

fn default_sim_config() -> SimulationConfig {
    serde_json::from_str(&create_default_config()).expect("default config must deserialize")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Valid rectangular room configurations round-trip through JSON and pass validation.
    #[test]
    fn valid_rectangular_config_round_trips_and_validates(
        width in 2.0_f64..20.0,
        depth in 2.0_f64..20.0,
        height in 2.0_f64..8.0,
        sx_frac in 0.1_f64..0.9,
        sy_frac in 0.1_f64..0.9,
        sz_frac in 0.1_f64..0.9,
        lx_frac in 0.1_f64..0.9,
        ly_frac in 0.1_f64..0.9,
        lz_frac in 0.1_f64..0.9,
        min_freq in 20.0_f64..100.0,
        span_freq in 10.0_f64..400.0,
        num_points in 2_usize..32,
        amplitude in 0.0_f64..10.0,
        delay_ms in 0.0_f64..50.0,
    ) {
        let mut config = default_sim_config();
        config.room = RoomGeometryConfig::Rectangular { width, depth, height };
        config.sources.truncate(1);
        config.sources[0].position = Point3DConfig {
            x: width * sx_frac,
            y: depth * sy_frac,
            z: height * sz_frac,
        };
        config.sources[0].amplitude = amplitude;
        config.sources[0].delay_ms = delay_ms;
        config.listening_positions = vec![Point3DConfig {
            x: width * lx_frac,
            y: depth * ly_frac,
            z: height * lz_frac,
        }];
        config.frequencies.min_freq = min_freq;
        config.frequencies.max_freq = min_freq + span_freq;
        config.frequencies.num_points = num_points;
        config.visualization.generate_slices = false;
        config.visualization.generate_impulse_response = false;
        config.visualization.binaural.enabled = false;
        config.solver.method = "direct".to_string();

        let json = serde_json::to_string(&config).expect("serialize config");
        let reparsed: SimulationConfig = serde_json::from_str(&json).expect("deserialize config");
        let json2 = serde_json::to_string(&reparsed).expect("re-serialize config");
        prop_assert_eq!(json.clone(), json2);

        let validation: serde_json::Value =
            serde_json::from_str(&validate_config(&json)).expect("valid validation JSON");
        prop_assert_eq!(validation["valid"].as_bool(), Some(true), "validation: {}", validation);
    }

    /// Out-of-room source or listener positions are always rejected by `validate_config`.
    #[test]
    fn out_of_room_positions_are_rejected(
        width in 2.0_f64..10.0,
        depth in 2.0_f64..10.0,
        height in 2.0_f64..5.0,
        overshoot in 0.05_f64..5.0,
        move_listener in any::<bool>(),
    ) {
        let mut config = default_sim_config();
        config.room = RoomGeometryConfig::Rectangular { width, depth, height };
        config.sources.truncate(1);
        config.sources[0].position = Point3DConfig { x: width * 0.5, y: depth * 0.5, z: height * 0.5 };
        config.listening_positions = vec![Point3DConfig { x: width * 0.5, y: depth * 0.5, z: height * 0.5 }];
        if move_listener {
            config.listening_positions[0].x = width + overshoot;
        } else {
            config.sources[0].position.y = -overshoot;
        }

        let json = serde_json::to_string(&config).expect("serialize config");
        let validation: serde_json::Value =
            serde_json::from_str(&validate_config(&json)).expect("valid validation JSON");
        prop_assert_eq!(validation["valid"].as_bool(), Some(false));
        prop_assert!(RoomSimulatorWasm::new(&json).is_err());
    }

    /// `BrowserCaptureContract` round-trips through JSON and preserves validation.
    #[test]
    fn browser_capture_contract_round_trips(
        width in 320_u32..3840,
        height in 240_u32..2160,
        device_scale in 1_u32..4,
        use_wait_for in any::<bool>(),
    ) {
        let contract = BrowserCaptureContract {
            schema: BROWSER_CAPTURE_CONTRACT_SCHEMA_V1.to_string(),
            entrypoint: "index.html".to_string(),
            viewport: BrowserCaptureViewport { width, height },
            device_scale,
            ready_selector: "#ready".to_string(),
            failure_selector: "#error".to_string(),
            required_figures: vec!["figures/spl.svg".to_string()],
            screenshots: vec![BrowserCaptureScreenshot {
                name: "overview".to_string(),
                wait_for: use_wait_for.then(|| "#plot".to_string()),
                selector: (!use_wait_for).then(|| "#canvas".to_string()),
            }],
            note: "Proptest capture contract".to_string(),
        };

        let bytes = contract.to_json().expect("serialize valid contract");
        let text = String::from_utf8(bytes).expect("utf-8 json");
        let decoded = BrowserCaptureContract::from_json(&text).expect("parse contract");
        prop_assert_eq!(decoded, contract);
    }

    /// Wall material interpolation stays within band bounds and preserves reflection magnitude in [0, 1].
    #[test]
    fn wall_material_reflection_bounded(
        bands in prop::array::uniform6(0.0_f64..=1.0),
        freq in 10.0_f64..10_000.0,
    ) {
        let material = WallMaterial::new("Test", bands);
        let alpha = material.absorption_at_frequency(freq);
        let min_band = bands.iter().copied().fold(f64::INFINITY, f64::min);
        let max_band = bands.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        prop_assert!(alpha >= min_band - 1e-12 && alpha <= max_band + 1e-12);

        let refl = material.reflection_at_frequency(freq);
        prop_assert!(refl.is_finite());
        prop_assert!((0.0..=1.0 + 1e-12).contains(&refl));
        let expected = (1.0 - alpha.clamp(0.0, 1.0)).sqrt();
        prop_assert!((refl - expected).abs() < 1e-12);
    }

    /// Acoustics formulas obey physical scaling, ordering, and module consistency.
    #[test]
    fn acoustics_scaling_and_consistency(
        volume in 10.0_f64..500.0,
        surface_area in 20.0_f64..400.0,
        alpha in 0.05_f64..0.95,
        scale in 1.2_f64..4.0,
    ) {
        let total_abs = surface_area * alpha;
        let t_sab = rt60_sabine(volume, total_abs);
        let t_eyr = rt60_eyring(volume, surface_area, alpha);

        // Eyring RT60 is always <= Sabine RT60 because -ln(1 - a) >= a for a in (0, 1).
        prop_assert!(t_sab.is_finite() && t_eyr.is_finite());
        prop_assert!(t_eyr <= t_sab + 1e-12);
        prop_assert!((t_sab - acoustics::rt60_sabine(volume, total_abs)).abs() < 1e-12);
        prop_assert!((t_eyr - acoustics::rt60_eyring(volume, surface_area, alpha)).abs() < 1e-12);

        // Scaling volume by `scale` scales RT60 linearly.
        let t_sab_scaled = rt60_sabine(volume * scale, total_abs);
        prop_assert!((t_sab_scaled - t_sab * scale).abs() / t_sab_scaled < 1e-12);

        // Critical distance agrees between crate root and `acoustics` module and scales as sqrt(V).
        let rc = critical_distance(volume, t_eyr);
        let rc_mod = acoustics::critical_distance(volume, t_eyr);
        prop_assert!((rc - rc_mod).abs() < 1e-12);
        let rc_scaled = critical_distance(volume * scale, t_eyr);
        prop_assert!((rc_scaled - rc * scale.sqrt()).abs() / rc_scaled < 1e-12);

        // Schroeder frequency scales as sqrt(RT60 / V) and matches `acoustics::calculate_room_acoustics`.
        let fs = get_schroeder_frequency(volume, t_eyr);
        let fs_scaled = get_schroeder_frequency(volume * scale, t_eyr);
        prop_assert!((fs_scaled - fs / scale.sqrt()).abs() / fs < 1e-12);

        let room_ac = acoustics::calculate_room_acoustics(volume, surface_area, total_abs, 343.0);
        let chosen_rt60 = if alpha > 0.1 { t_eyr } else { t_sab };
        let expected_fs = get_schroeder_frequency(volume, chosen_rt60);
        prop_assert!(
            (room_ac.schroeder_frequency - expected_fs).abs() / expected_fs.max(1.0) < 1e-12,
            "acoustics::calculate_room_acoustics schroeder_frequency mismatch: {} vs {}",
            room_ac.schroeder_frequency,
            expected_fs
        );
    }

    /// Room modes scale linearly with speed of sound and inversely with uniform room scaling.
    #[test]
    fn room_modes_scaling_and_ordering(
        lx in 2.5_f64..8.0,
        ly in 2.5_f64..8.0,
        lz in 2.2_f64..4.5,
        c in 300.0_f64..380.0,
        scale in 1.1_f64..3.0,
    ) {
        let max_freq = 300.0;
        let base = room_modes::calculate_room_modes(lx, ly, lz, c, max_freq, 4);
        prop_assert!(!base.is_empty());

        // Sorted ascending and bounded by max_freq.
        for pair in base.windows(2) {
            prop_assert!(pair[0].frequency <= pair[1].frequency);
        }
        prop_assert!(base.iter().all(|m| m.frequency > 0.0 && m.frequency <= max_freq + 1e-12));

        // Scaling room dimensions by `scale` divides all mode frequencies by `scale`.
        let scaled = room_modes::calculate_room_modes(
            lx * scale,
            ly * scale,
            lz * scale,
            c,
            max_freq / scale + 1e-9,
            4,
        );
        prop_assert_eq!(base.len(), scaled.len());
        for (m0, m1) in base.iter().zip(scaled.iter()) {
            prop_assert!((m0.frequency / scale - m1.frequency).abs() < 1e-9);
        }
    }

    /// Modal pressure obeys acoustic reciprocity p(src -> dst) == p(dst -> src).
    #[test]
    fn modal_pressure_reciprocity(
        lx in 3.0_f64..8.0,
        ly in 3.0_f64..8.0,
        lz in 2.2_f64..4.0,
        sx in 0.1_f64..0.9,
        sy in 0.1_f64..0.9,
        sz in 0.1_f64..0.9,
        dx in 0.1_f64..0.9,
        dy in 0.1_f64..0.9,
        dz in 0.1_f64..0.9,
        freq in 30.0_f64..250.0,
        damping in 0.005_f64..0.1,
    ) {
        let src = Point3D::new(lx * sx, ly * sy, lz * sz);
        let dst = Point3D::new(lx * dx, ly * dy, lz * dz);
        let p_fwd = room_modes::calculate_modal_pressure(&src, &dst, freq, lx, ly, lz, 343.0, 3, damping);
        let p_rev = room_modes::calculate_modal_pressure(&dst, &src, freq, lx, ly, lz, 343.0, 3, damping);
        prop_assert!(p_fwd.re.is_finite() && p_fwd.im.is_finite());
        prop_assert!((p_fwd - p_rev).norm() <= 1e-10 * p_fwd.norm().max(1.0));
    }

    /// Hybrid crossover weight is bounded in [0, 1], monotonic in frequency, and 0.5 at Schroeder frequency.
    #[test]
    fn hybrid_crossover_weight_invariants(
        f1 in 20.0_f64..1000.0,
        df in 0.0_f64..1000.0,
        schroeder in 50.0_f64..800.0,
        width in 0.1_f64..4.0,
    ) {
        let w1 = room_modes::hybrid_crossover_weight(f1, schroeder, width);
        let w2 = room_modes::hybrid_crossover_weight(f1 + df, schroeder, width);
        let w_mid = room_modes::hybrid_crossover_weight(schroeder, schroeder, width);
        prop_assert!((0.0..=1.0).contains(&w1));
        prop_assert!((0.0..=1.0).contains(&w2));
        prop_assert!(w2 >= w1 - 1e-12);
        prop_assert!((w_mid - 0.5).abs() < 1e-12);
    }

    /// Pure-Rust simulation obeys determinism, mirror symmetry, and amplitude scaling (+20*log10(k) dB).
    #[test]
    fn simulator_determinism_symmetry_and_amplitude_scaling(
        width in 4.0_f64..8.0,
        depth in 3.5_f64..7.0,
        height in 2.4_f64..4.0,
        sx_frac in 0.15_f64..0.45,
        sy_frac in 0.15_f64..0.45,
        ly_frac in 0.55_f64..0.85,
        amp_scale in 1.5_f64..4.0,
    ) {
        let make_cfg = |src_x: f64, amplitude: f64| {
            let mut cfg = default_sim_config();
            cfg.room = RoomGeometryConfig::Rectangular { width, depth, height };
            cfg.sources.truncate(1);
            cfg.sources[0].position = Point3DConfig {
                x: src_x,
                y: depth * sy_frac,
                z: height * 0.5,
            };
            cfg.sources[0].amplitude = amplitude;
            cfg.listening_positions = vec![Point3DConfig {
                x: width * 0.5,
                y: depth * ly_frac,
                z: height * 0.5,
            }];
            cfg.frequencies.min_freq = 40.0;
            cfg.frequencies.max_freq = 240.0;
            cfg.frequencies.num_points = 6;
            cfg.solver.method = "image-source-1".to_string();
            cfg.visualization.generate_slices = false;
            cfg.visualization.generate_impulse_response = false;
            cfg.visualization.binaural.enabled = false;
            // Make left/right walls identical so x-reflection is an exact symmetry.
            cfg.wall_materials.right = cfg.wall_materials.left.clone();
            serde_json::to_string(&cfg).expect("serialize config")
        };

        let left_json = make_cfg(width * sx_frac, 1.0);
        let right_json = make_cfg(width * (1.0 - sx_frac), 1.0);
        let scaled_json = make_cfg(width * sx_frac, amp_scale);

        let sim_a = RoomSimulatorWasm::new(&left_json).expect("sim_a");
        let sim_b = RoomSimulatorWasm::new(&left_json).expect("sim_b");
        let sim_mirror = RoomSimulatorWasm::new(&right_json).expect("sim_mirror");
        let sim_scaled = RoomSimulatorWasm::new(&scaled_json).expect("sim_scaled");

        prop_assert_eq!(sim_a.get_model_hash(), sim_b.get_model_hash());

        let out_a: serde_json::Value =
            serde_json::from_str(&sim_a.run_simulation().expect("run a")).expect("json a");
        let out_b: serde_json::Value =
            serde_json::from_str(&sim_b.run_simulation().expect("run b")).expect("json b");
        let out_m: serde_json::Value =
            serde_json::from_str(&sim_mirror.run_simulation().expect("run mirror")).expect("json m");
        let out_s: serde_json::Value =
            serde_json::from_str(&sim_scaled.run_simulation().expect("run scaled")).expect("json s");

        let spl_a = out_a["frequency_response"].as_array().expect("frequency_response array");
        let spl_b = out_b["frequency_response"].as_array().expect("frequency_response array");
        let spl_m = out_m["frequency_response"].as_array().expect("frequency_response array");
        let spl_s = out_s["frequency_response"].as_array().expect("frequency_response array");

        let expected_delta_db = 20.0 * amp_scale.log10();
        for i in 0..spl_a.len() {
            let a = spl_a[i].as_f64().expect("finite spl a");
            let b = spl_b[i].as_f64().expect("finite spl b");
            let m = spl_m[i].as_f64().expect("finite spl mirror");
            let s = spl_s[i].as_f64().expect("finite spl scaled");
            // Determinism
            prop_assert!((a - b).abs() < 1e-12);
            // Mirror symmetry
            prop_assert!((a - m).abs() < 1e-6, "mirror mismatch at {}: {} vs {}", i, a, m);
            // Amplitude scaling
            prop_assert!(
                ((s - a) - expected_delta_db).abs() < 1e-6,
                "amplitude scaling mismatch at {}: delta={} expected={}",
                i,
                s - a,
                expected_delta_db
            );
        }
    }

    /// `interpolate_measurement` keeps SPL and phase aligned with target frequencies and bounded.
    #[test]
    fn measurement_interpolation_aligns_spl_and_phase(
        spls in prop::collection::vec(-30.0_f64..30.0, 3..8),
        phases in prop::collection::vec(-std::f64::consts::PI..std::f64::consts::PI, 3..8),
        targets in prop::collection::vec(20.0_f64..15000.0, 1..12),
    ) {
        let len = spls.len().min(phases.len());
        let freqs: Vec<f64> = (0..len).map(|i| 20.0 * (2.5_f64).powi(i as i32)).collect();
        let spl_slice = spls[..len].to_vec();
        let phase_slice = phases[..len].to_vec();

        let input = serde_json::json!({
            "measurement": MeasurementData {
                name: "Proptest".to_string(),
                frequency: freqs,
                spl: spl_slice.clone(),
                phase: Some(phase_slice.clone()),
            },
            "target_frequencies": targets.clone(),
        });

        let out_str = interpolate_measurement(&input.to_string()).expect("valid interpolation");
        let out: MeasurementData = serde_json::from_str(&out_str).expect("valid output json");

        prop_assert_eq!(out.frequency.len(), targets.len());
        prop_assert_eq!(out.spl.len(), targets.len());
        let out_phase = out.phase.expect("phase must be preserved");
        prop_assert_eq!(out_phase.len(), targets.len());

        let min_spl = spl_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let max_spl = spl_slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_ph = phase_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let max_ph = phase_slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        for (&s, &p) in out.spl.iter().zip(out_phase.iter()) {
            prop_assert!(s.is_finite() && s >= min_spl - 1e-10 && s <= max_spl + 1e-10);
            prop_assert!(p.is_finite() && p >= min_ph - 1e-10 && p <= max_ph + 1e-10);
        }
    }

    /// Impulse response normalization keeps peak amplitude <= 1.0 and energy decay non-increasing.
    #[test]
    fn impulse_response_normalization_and_decay_monotonicity(
        mag in 0.1_f64..10.0,
        phase in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let freqs = [20.0, 200.0, 2000.0, 10000.0];
        let resp = [Complex64::from_polar(mag, phase); 4];
        let cfg = ImpulseResponseConfig {
            sample_rate: 48_000.0,
            duration: Some(0.01),
            fft_size: Some(64),
            min_freq: 20.0,
            max_freq: None,
        };
        let ir = calculate_impulse_response(&freqs, &resp, &cfg).expect("valid IR");
        prop_assert_eq!(ir.time.len(), 64);
        prop_assert_eq!(ir.amplitude.len(), 64);
        prop_assert_eq!(ir.energy_decay.len(), 64);
        for &a in &ir.amplitude {
            prop_assert!(a.is_finite() && a.abs() <= 1.0 + 1e-12);
        }
        for pair in ir.energy_decay.windows(2) {
            prop_assert!(pair[1] <= pair[0] + 1e-9);
        }
    }
}
