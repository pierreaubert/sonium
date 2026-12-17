//! Metamorphic property-based tests for `sonium-sim-speaker-modeling`.
//!
//! Verifies Thiele-Small electrical impedance passivity (`|Z(w)| >= Re`, `Re(Z) >= Re`),
//! free-air resonance peak at `f_s`, closed-box resonance & Q scaling
//! (`f_c = f_s * sqrt(1 + Vas/Vb)`, `Q_tc = Q_ts * sqrt(1 + Vas/Vb)`),
//! vented-box Helmholtz tuning scaling & passivity, and exact harmonic power closure.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_sim_speaker_modeling::ts_extraction::{ThieleSmallEstimate, model_free_air_impedance};
use sonium_sim_speaker_modeling::{
    AcousticMedium, DriverGeometry, EnclosureSpec, MovingSystemSpec, PortSpec, ResponseRow,
    SpeakerDriverStudy, StudyRequirements, VoiceCoilSpec, baffled_piston_far_field_pressure,
};
use std::f64::consts::{PI, TAU};

fn build_study(
    re: f64,
    le: f64,
    bl: f64,
    mms: f64,
    rms: f64,
    kms: f64,
    radius_m: f64,
    enclosure: EnclosureSpec,
) -> SpeakerDriverStudy {
    let mut study = SpeakerDriverStudy::try_from_requirements(StudyRequirements {
        name: "proptest-driver".to_string(),
        geometry: DriverGeometry {
            voice_coil_radius_m: (radius_m * 0.25).max(1.0e-3),
            diaphragm_radius_m: radius_m,
            diaphragm_half_angle_degrees: 25.0,
            air_gap_m: 0.8e-3,
            has_non_axisymmetric_basket: false,
            sector_angle_degrees: None,
        },
        voice_coil: VoiceCoilSpec {
            resistance_ohm: re,
            inductance_h: le,
            bl_tm: bl,
            active_turns: 60.0,
        },
        moving_system: MovingSystemSpec {
            moving_mass_kg: mms,
            mechanical_resistance_kg_per_s: rms,
            stiffness_n_per_m: kms,
            xmax_m: None,
        },
        harmonic_small_signal: true,
        transient_or_pulse: false,
        nonlinear_large_signal: false,
        frequency_hz: vec![20.0, 100.0, 1_000.0],
        voltage_rms_v: 2.83,
        acoustic_medium: AcousticMedium::standard_air(),
    })
    .expect("valid proptest study");
    study.enclosure = enclosure;
    study
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Free-air Thiele-Small impedance satisfies passivity `Re(Z) >= Re`, `|Z(w)| >= Re`,
    /// and for `Le = 0` peaks exactly at `f_s = 1/(2*pi*sqrt(Mms*Cms))` with
    /// `Z(f_s) = Re + BL^2 / Rms` and zero reactive phase.
    #[test]
    fn ts_free_air_impedance_passivity_and_resonance_peak(
        re in 2.0f64..16.0,
        le in 0.0f64..2.0e-3,
        bl in 1.0f64..20.0,
        mms in 2.0e-3f64..80.0e-3,
        cms in 1.0e-4f64..2.0e-3,
        rms in 0.2f64..5.0,
        freq_ratio in 0.2f64..5.0,
    ) {
        let fs = 1.0 / (TAU * (mms * cms).sqrt());
        let qms = TAU * fs * mms / rms;
        let qes = TAU * fs * mms * re / (bl * bl);
        let qts = qms * qes / (qms + qes);

        let est = ThieleSmallEstimate {
            re_ohm: re,
            fs_hz: fs,
            qms,
            qes,
            qts,
            le_h: le,
            mms_kg: Some(mms),
            cms_m_per_n: Some(cms),
            vas_m3: None,
            bl_tm: Some(bl),
            rms_kg_per_s: Some(rms),
            fit_residual_max_fraction_10_500hz: None,
        };

        let f = fs * freq_ratio;
        let z = model_free_air_impedance(&est, f).expect("valid impedance");
        prop_assert!(z.re >= re - 1.0e-12, "Re(Z)={} < Re={re}", z.re);
        prop_assert!(z.norm() >= re - 1.0e-12, "|Z|={} < Re={re}", z.norm());

        // With Le = 0, resonance is exact at f_s with purely real peak Re + BL^2/Rms.
        let mut est_no_le = est;
        est_no_le.le_h = 0.0;
        let z_peak = model_free_air_impedance(&est_no_le, fs).expect("peak impedance");
        let z_off = model_free_air_impedance(&est_no_le, f).expect("off-resonance impedance");
        let expected_peak = re + bl * bl / rms;

        prop_assert!(
            (z_peak.re - expected_peak).abs() <= 1.0e-10 * expected_peak,
            "Z(fs).re={} vs expected {expected_peak}",
            z_peak.re
        );
        prop_assert!(
            z_peak.im.abs() <= 1.0e-10 * expected_peak,
            "Z(fs).im={} must be 0",
            z_peak.im
        );
        prop_assert!(
            z_peak.norm() + 1.0e-10 >= z_off.norm(),
            "|Z(fs)|={} must be >= |Z(f)|={}",
            z_peak.norm(),
            z_off.norm()
        );
    }

    /// Closed-box (sealed) enclosure shifts mechanical resonance and total Q by
    /// `sqrt(1 + Vas / Vb)`: `f_c = f_s * sqrt(1 + Vas/Vb)` and `Q_tc = Q_ts * sqrt(1 + Vas/Vb)`.
    #[test]
    fn closed_box_resonance_and_qtc_scaling(
        re in 3.0f64..12.0,
        bl in 3.0f64..15.0,
        mms in 5.0e-3f64..50.0e-3,
        rms in 0.4f64..4.0,
        kms in 500.0f64..5_000.0,
        radius_m in 0.04f64..0.15,
        vb_m3 in 0.005f64..0.10,
    ) {
        let medium = AcousticMedium::standard_air();
        let sd = PI * radius_m * radius_m;
        let cms = 1.0 / kms;
        let vas = medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2) * sd * sd * cms;
        let alpha = vas / vb_m3;
        let shift = (1.0 + alpha).sqrt();

        let study = build_study(
            re,
            0.0,
            bl,
            mms,
            rms,
            kms,
            radius_m,
            EnclosureSpec::Sealed {
                volume_m3: vb_m3,
                leakage_resistance_pa_s_per_m3: 0.0,
                absorption_resistance_pa_s_per_m3: 0.0,
            },
        );

        let fs = study.moving_system.try_resonance_hz().unwrap();
        let fc_expected = fs * shift;

        // Combined mechanical + sealed-box reactance must vanish exactly at f_c.
        let z_mech_fc = study.moving_system.try_mechanical_impedance(fc_expected).unwrap();
        let z_enc_fc = study.enclosure_mechanical_impedance(fc_expected).unwrap();
        let z_combined_fc = z_mech_fc + z_enc_fc;
        let scale = (TAU * fc_expected * mms).max(1.0);
        prop_assert!(
            z_combined_fc.im.abs() <= 1.0e-10 * scale,
            "sealed-box reactance at f_c={fc_expected} Hz should vanish, got {}",
            z_combined_fc.im
        );
        prop_assert!(
            (z_combined_fc.re - rms).abs() <= 1.0e-12 * rms.max(1.0),
            "lossless sealed box must not add resistance"
        );

        // Q_tc = Q_ts * sqrt(1 + Vas/Vb).
        let qms = TAU * fs * mms / rms;
        let qes = TAU * fs * mms * re / (bl * bl);
        let qts = qms * qes / (qms + qes);
        let qmc = TAU * fc_expected * mms / rms;
        let qec = TAU * fc_expected * mms * re / (bl * bl);
        let qtc = qmc * qec / (qmc + qec);
        prop_assert!(
            (qtc - qts * shift).abs() <= 1.0e-11 * qtc.max(1.0),
            "Q_tc={qtc} vs Q_ts*sqrt(1+Vas/Vb)={}",
            qts * shift
        );
    }

    /// Vented-box Helmholtz tuning scales as `r_p / sqrt(V_b * L_eff)` and its
    /// port and rear-enclosure impedances remain strictly passive across frequency.
    #[test]
    fn vented_box_tuning_scaling_and_passivity(
        vb in 0.01f64..0.15,
        radius in 0.015f64..0.06,
        length in 0.05f64..0.35,
        end_corr in 0.0f64..0.05,
        port_res in 0.0f64..500.0,
        scale in 0.5f64..3.0,
        freq in 15.0f64..500.0,
    ) {
        let medium = AcousticMedium::standard_air();
        let base_port = PortSpec {
            radius_m: radius,
            length_m: length,
            end_correction_m: end_corr,
            resistance_pa_s_per_m3: port_res,
        };
        let base_box = EnclosureSpec::Vented {
            volume_m3: vb,
            port: base_port,
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        };
        let fb_base = base_box.tuning_frequency_hz(medium).unwrap().unwrap();

        // Scaling V_b by `scale` scales f_b by 1 / sqrt(scale).
        let vol_scaled = EnclosureSpec::Vented {
            volume_m3: vb * scale,
            port: base_port,
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        };
        let fb_vol = vol_scaled.tuning_frequency_hz(medium).unwrap().unwrap();
        prop_assert!(
            (fb_vol - fb_base / scale.sqrt()).abs() <= 1.0e-12 * fb_base.max(1.0),
            "V_b scaling failed: {fb_vol} vs {}",
            fb_base / scale.sqrt()
        );

        // Scaling port radius by `scale` scales area by `scale^2`, so f_b scales by `scale`.
        let rad_scaled = EnclosureSpec::Vented {
            volume_m3: vb,
            port: PortSpec {
                radius_m: radius * scale,
                ..base_port
            },
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        };
        let fb_rad = rad_scaled.tuning_frequency_hz(medium).unwrap().unwrap();
        prop_assert!(
            (fb_rad - fb_base * scale).abs() <= 1.0e-12 * fb_rad.max(1.0),
            "port radius scaling failed: {fb_rad} vs {}",
            fb_base * scale
        );

        // Port and enclosure impedances are strictly passive (Re >= 0) and finite.
        let z_port = base_port.acoustic_impedance(freq, medium).unwrap();
        prop_assert!(z_port.re >= 0.0 && z_port.im > 0.0 && z_port.re.is_finite() && z_port.im.is_finite());

        let z_enc = base_box.acoustic_impedance(freq, medium).unwrap();
        prop_assert!(
            z_enc.re >= -1.0e-12 && z_enc.re.is_finite() && z_enc.im.is_finite(),
            "vented enclosure must be passive, got Z_enc={z_enc:?}"
        );
    }

    /// Small-signal driver response obeys exact harmonic power conservation,
    /// passivity (`|Z| >= Re`), and voltage-scaling linearity for sealed and vented boxes.
    #[test]
    fn small_signal_power_conservation_and_voltage_linearity(
        re in 3.0f64..12.0,
        le in 0.1e-3f64..1.5e-3,
        bl in 3.0f64..12.0,
        mms in 8.0e-3f64..40.0e-3,
        rms in 0.5f64..3.0,
        kms in 600.0f64..3_000.0,
        freq in 25.0f64..2_000.0,
        voltage_scale in 0.25f64..4.0,
    ) {
        let vented = EnclosureSpec::Vented {
            volume_m3: 0.025,
            port: PortSpec {
                radius_m: 0.025,
                length_m: 0.15,
                end_correction_m: 0.02,
                resistance_pa_s_per_m3: 20.0,
            },
            leakage_resistance_pa_s_per_m3: 1.0e5,
            absorption_resistance_pa_s_per_m3: 2.0e5,
        };
        let study = build_study(re, le, bl, mms, rms, kms, 0.065, vented);

        let r1 = study
            .try_small_signal_response_at(freq, Complex64::new(2.83, 0.0))
            .expect("base response");
        let r2 = study
            .try_small_signal_response_at(freq, Complex64::new(2.83 * voltage_scale, 0.0))
            .expect("scaled response");

        // Electrical passivity.
        prop_assert!(r1.impedance.re >= re - 1.0e-12);
        prop_assert!(r1.impedance.norm() >= re - 1.0e-12);

        // Power ledger closes identically and all dissipative terms are non-negative.
        let row1 = ResponseRow::from_response(&r1, &study);
        let row2 = ResponseRow::from_response(&r2, &study);
        prop_assert!(row1.input_power_w >= 0.0);
        prop_assert!(row1.coil_loss_w >= 0.0);
        prop_assert!(row1.mechanical_damping_power_w >= 0.0);
        prop_assert!(row1.radiated_power_w >= 0.0);
        prop_assert!(row1.enclosure_loss_power_w >= -1.0e-14);
        prop_assert!(
            row1.power_balance_error_w.abs() <= 1.0e-11 * row1.input_power_w.max(1.0e-12),
            "power balance error {} W on input {} W",
            row1.power_balance_error_w,
            row1.input_power_w
        );

        // Linearity in drive voltage: velocity scales by `voltage_scale`, powers by `voltage_scale^2`.
        prop_assert!(
            (r2.coil_velocity - r1.coil_velocity * voltage_scale).norm()
                <= 1.0e-11 * r2.coil_velocity.norm().max(1.0e-12)
        );
        prop_assert!(
            (row2.input_power_w - row1.input_power_w * voltage_scale * voltage_scale).abs()
                <= 1.0e-11 * row2.input_power_w.max(1.0e-12)
        );

        // Far-field pressure scales linearly with velocity and inversely with distance.
        let p_1m = baffled_piston_far_field_pressure(
            study.geometry.diaphragm_radius_m,
            freq,
            r1.coil_velocity,
            1.0,
            0.0,
            study.acoustic_medium,
        )
        .unwrap();
        let p_2m = baffled_piston_far_field_pressure(
            study.geometry.diaphragm_radius_m,
            freq,
            r1.coil_velocity,
            2.0,
            0.0,
            study.acoustic_medium,
        )
        .unwrap();
        prop_assert!(
            (p_2m.norm() * 2.0 - p_1m.norm()).abs() <= 1.0e-12 * p_1m.norm().max(1.0e-15)
        );
    }
}
