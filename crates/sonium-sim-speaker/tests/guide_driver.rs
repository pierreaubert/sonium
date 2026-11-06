//! Loaded-source behavior, independent network equations, and admission failures.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_sim_speaker::guide_driver;
use sonium_sim_speaker_modeling::{
    SpeakerDriverStudy,
    driver_model::{DriveTransferPoint, DriverModel},
};
use sonium_speaker_contract::guide::GuideRun;

fn complex(p: [f64; 2]) -> Complex64 {
    Complex64::new(p[0], p[1])
}
fn close(a: Complex64, b: Complex64) {
    assert!(
        (a - b).norm() <= 1e-11 * a.norm().max(b.norm()).max(1e-30),
        "{a} != {b}"
    );
}
fn fixture() -> (GuideRun, DriverModel) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = root.join("../../../reference/speaker/validation/guide-quadrature-service-v2/jobs/run-6ryZXif1MyUveXuM.json/result.json");
    let basis: GuideRun = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let mut study = SpeakerDriverStudy::detailed_frequency_domain_driver();
    study.geometry.diaphragm_radius_m = (basis.result.source_area_m2 / std::f64::consts::PI).sqrt();
    study.geometry.voice_coil_radius_m = study.geometry.diaphragm_radius_m * 0.5;
    study.frequency_hz = basis.result.study.frequencies_hz.clone();
    let model = DriverModel::from_study(&study).unwrap();
    (basis, model)
}

#[test]
fn loaded_states_satisfy_independent_two_by_two_equations_and_full_work_balance() {
    let (basis, model) = fixture();
    let response = guide_driver::solve(&basis, &model).unwrap();
    assert_eq!(response.points.len(), 6);
    for (p, original) in response.points.iter().zip(&basis.result.points) {
        let ze = complex(p.coil_impedance_ohm);
        let zm = complex(p.intrinsic_mechanical_impedance_n_s_per_m)
            + complex(p.guide_mechanical_impedance_n_s_per_m);
        let voltage = complex(p.terminal_voltage_rms_v);
        let bl = p.force_factor_tm;
        // Cramer's rule on [Ze, BL; BL, -Zm] [I,v] = [V,0].
        let determinant = -ze * zm - bl * bl;
        close(complex(p.current_rms_a), -voltage * zm / determinant);
        close(complex(p.velocity_rms_m_per_s), -voltage * bl / determinant);
        assert!(p.relative_power_closure < 1e-12);
        assert!(p.force_relative_residual < 1e-12);
        assert!(p.voltage_relative_residual < 1e-12);
        assert!(p.electrical_power_w >= p.acoustic.source_power_w);
        assert_eq!(
            p.acoustic.input_impedance_pa_s_per_m3,
            original.input_impedance_pa_s_per_m3
        );
        assert_eq!(
            p.acoustic.mouth_pressure_per_source_velocity_pa_s_per_m,
            original.mouth_pressure_per_source_velocity_pa_s_per_m
        );
        assert_ne!(
            complex(p.velocity_rms_m_per_s),
            model.velocity_at(original.frequency_hz)
        );
    }
}

#[test]
fn complex_drive_scales_all_dimensional_fields_and_powers_without_changing_transfer() {
    let (basis, mut model) = fixture();
    let original = guide_driver::solve(&basis, &model).unwrap();
    // Magnitude two and nonzero phase catches magnitude-only scaling/conjugation.
    let gain = Complex64::new(1.2, 1.6);
    model.drive_transfer = basis
        .result
        .study
        .frequencies_hz
        .iter()
        .map(|&frequency_hz| DriveTransferPoint {
            frequency_hz,
            real: gain.re,
            imag: gain.im,
        })
        .collect();
    let driven = guide_driver::solve(&basis, &model).unwrap();
    assert_eq!(original.basis_sha256, driven.basis_sha256);
    assert_ne!(original.driver_sha256, driven.driver_sha256);
    for (a, b) in original.points.iter().zip(&driven.points) {
        close(
            complex(b.velocity_rms_m_per_s),
            gain * complex(a.velocity_rms_m_per_s),
        );
        close(complex(b.current_rms_a), gain * complex(a.current_rms_a));
        assert_eq!(a.electrical_impedance_ohm, b.electrical_impedance_ohm);
        for (x, y) in a
            .acoustic
            .pressure_rms_pa
            .iter()
            .zip(&b.acoustic.pressure_rms_pa)
        {
            close(complex(*y), gain * complex(*x));
        }
        let ar = a.acoustic.baffled_radiation.as_ref().unwrap();
        let br = b.acoustic.baffled_radiation.as_ref().unwrap();
        for (xs, ys) in [
            (&ar.velocity_rms_m_per_s, &br.velocity_rms_m_per_s),
            (&ar.average_pressure_rms_pa, &br.average_pressure_rms_pa),
            (
                &ar.far_field_pressure_radius_product_pa_m,
                &br.far_field_pressure_radius_product_pa_m,
            ),
        ] {
            for (x, y) in xs.iter().zip(ys) {
                close(complex(*y), gain * complex(*x));
            }
        }
        assert_eq!(
            ar.normalized_impedance_pa_s_per_m,
            br.normalized_impedance_pa_s_per_m
        );
        for (x, y) in [
            (a.electrical_power_w, b.electrical_power_w),
            (a.coil_power_w, b.coil_power_w),
            (
                a.intrinsic_mechanical_power_w,
                b.intrinsic_mechanical_power_w,
            ),
            (a.acoustic.source_power_w, b.acoustic.source_power_w),
            (a.acoustic.mouth_power_w, b.acoustic.mouth_power_w),
            (a.acoustic.wall_power_w, b.acoustic.wall_power_w),
            (ar.radiation_power_w, br.radiation_power_w),
            (ar.far_field_power_w, br.far_field_power_w),
        ] {
            assert!((y - 4. * x).abs() <= 1e-11 * y.abs().max(1e-30));
        }
    }
}

#[test]
fn zero_drive_remains_finite_and_does_not_change_impedance() {
    let (basis, mut model) = fixture();
    let original = guide_driver::solve(&basis, &model).unwrap();
    model.reference_voltage_rms_v = 0.;
    let zero = guide_driver::solve(&basis, &model).unwrap();
    for (a, b) in original.points.iter().zip(zero.points) {
        assert_eq!(a.electrical_impedance_ohm, b.electrical_impedance_ohm);
        assert_eq!(b.velocity_rms_m_per_s, [0., 0.]);
        assert_eq!(b.electrical_power_w, 0.);
        assert_eq!(b.relative_power_closure, 0.);
        assert!(
            b.acoustic
                .pressure_rms_pa
                .iter()
                .flatten()
                .all(|v| *v == 0.)
        );
    }
}

#[test]
fn report_reconstruction_rejects_changed_binding_fields_and_assumptions() {
    let (basis, model) = fixture();
    let report = guide_driver::solve(&basis, &model).unwrap();
    let reopened: guide_driver::Response =
        serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
    guide_driver::verify(&reopened, &basis, &model).unwrap();
    let mut bad = report.clone();
    bad.driver_sha256 = "0".repeat(64);
    assert!(guide_driver::verify(&bad, &basis, &model).is_err());
    let mut bad = report.clone();
    bad.points[0].acoustic.pressure_rms_pa[0][0] += 1.;
    assert!(guide_driver::verify(&bad, &basis, &model).is_err());
    let mut bad = report;
    bad.assumptions.clear();
    assert!(guide_driver::verify(&bad, &basis, &model).is_err());
}

#[test]
fn changing_complex_basis_normalization_does_not_change_loaded_physical_fields() {
    let (mut basis, model) = fixture();
    let original = guide_driver::solve(&basis, &model).unwrap();
    let rotation = Complex64::new(0., 2.);
    let velocity = complex(basis.result.study.source_velocity_rms_m_per_s) * rotation;
    basis.result.study.source_velocity_rms_m_per_s = [velocity.re, velocity.im];
    for p in &mut basis.result.points {
        let mut fields = vec![&mut p.pressure_rms_pa];
        let r = p.baffled_radiation.as_mut().unwrap();
        fields.extend([
            &mut r.velocity_rms_m_per_s,
            &mut r.average_pressure_rms_pa,
            &mut r.far_field_pressure_radius_product_pa_m,
        ]);
        for values in fields {
            for value in values {
                let z = complex(*value) * rotation;
                *value = [z.re, z.im];
            }
        }
        for power in [
            &mut p.source_power_w,
            &mut p.mouth_power_w,
            &mut p.wall_power_w,
            &mut r.radiation_power_w,
            &mut r.far_field_power_w,
        ] {
            *power *= 4.;
        }
    }
    // A manufactured change of basis, exercising complex normalization only.
    let changed = guide_driver::solve(&basis, &model).unwrap();
    for (a, b) in original.points.iter().zip(changed.points) {
        close(
            complex(a.velocity_rms_m_per_s),
            complex(b.velocity_rms_m_per_s),
        );
        for (x, y) in a
            .acoustic
            .pressure_rms_pa
            .iter()
            .zip(b.acoustic.pressure_rms_pa)
        {
            close(complex(*x), complex(y));
        }
        assert!((a.acoustic.source_power_w - b.acoustic.source_power_w).abs() < 1e-12);
    }
}

#[test]
fn archive_gain_preserves_original_model_and_rejects_changed_derivation() {
    let (basis, model) = fixture();
    let basis_json = serde_json::to_string_pretty(&basis).unwrap();
    let driver_json = serde_json::to_string_pretty(&model).unwrap();
    let archive = guide_driver::archive(basis_json, driver_json.clone(), 2.).unwrap();
    guide_driver::verify_archive(&archive).unwrap();
    assert_eq!(
        archive.drive_override.as_ref().unwrap().driver_json,
        driver_json
    );
    let baseline = guide_driver::solve(&basis, &model).unwrap();
    for (a, b) in baseline.points.iter().zip(&archive.response.points) {
        close(
            complex(b.velocity_rms_m_per_s),
            2. * complex(a.velocity_rms_m_per_s),
        );
        assert!((b.electrical_power_w / a.electrical_power_w - 4.).abs() < 1e-12);
    }
    let mut changed = archive.clone();
    changed.drive_override.as_mut().unwrap().voltage_gain = 3.;
    assert!(guide_driver::verify_archive(&changed).is_err());
    let mut changed = archive.clone();
    changed.response.points[0].acoustic.pressure_rms_pa[0][0] += 1.;
    assert!(guide_driver::verify_archive(&changed).is_err());
    let mut changed = archive;
    changed.driver_raw_sha256 = "0".repeat(64);
    assert!(guide_driver::verify_archive(&changed).is_err());
}

#[test]
fn previous_complete_archives_reconstruct_without_changing_the_response() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in ["assumed-baseline", "complex-drive", "zero-drive"] {
        let raw = std::fs::read(root.join(format!(
            "../../../reference/speaker/validation/guide-driver-coupling-v2/{name}.json"
        )))
        .unwrap();
        let archive: sonium_speaker_contract::guide_driver::Archive =
            serde_json::from_slice(&raw).unwrap();
        assert!(archive.drive_override.is_none());
        guide_driver::verify_archive(&archive).unwrap();
    }
}

#[test]
fn mismatched_area_uncovered_tables_and_inconsistent_work_are_rejected() {
    let (basis, model) = fixture();
    let mut bad = model.clone();
    bad.thiele_small.effective_piston_area_m2 *= 1.01;
    assert!(
        guide_driver::solve(&basis, &bad)
            .unwrap_err()
            .to_string()
            .contains("source area")
    );
    let mut bad = model.clone();
    bad.inductance_curve.remove(0);
    assert!(
        guide_driver::solve(&basis, &bad)
            .unwrap_err()
            .to_string()
            .contains("inductance")
    );
    let mut bad = model.clone();
    bad.intrinsic_mechanical_impedance.pop();
    assert!(
        guide_driver::solve(&basis, &bad)
            .unwrap_err()
            .to_string()
            .contains("mechanical impedance")
    );
    let mut bad = model.clone();
    bad.drive_transfer = vec![DriveTransferPoint {
        frequency_hz: 5000.,
        real: 1.,
        imag: 0.,
    }];
    assert!(
        guide_driver::solve(&basis, &bad)
            .unwrap_err()
            .to_string()
            .contains("drive-transfer")
    );
    let mut bad = model.clone();
    for p in &mut bad.bl_curve {
        p.displacement_m += 1.;
    }
    assert!(
        guide_driver::solve(&basis, &bad)
            .unwrap_err()
            .to_string()
            .contains("zero displacement")
    );
    let mut bad_basis = basis.clone();
    bad_basis.result.points[0].input_impedance_pa_s_per_m3[0] *= 2.;
    assert!(
        guide_driver::solve(&bad_basis, &model)
            .unwrap_err()
            .to_string()
            .contains("RMS work")
    );
    let mut bad_basis = basis.clone();
    bad_basis.result.points[0].input_impedance_pa_s_per_m3[0] *= -1.;
    assert!(guide_driver::solve(&bad_basis, &model).is_err());
    let mut bad = model.clone();
    bad.reference_voltage_rms_v = f64::MAX;
    assert!(guide_driver::solve(&basis, &bad).is_err());
}
