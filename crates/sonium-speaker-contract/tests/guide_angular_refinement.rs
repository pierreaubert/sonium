//! Annular Rayleigh limits, independent surface integration and saved-grid reconstruction.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    guide::GuideRun,
    guide_angular_refinement::{AnnularFarField, GuideAngularRefinement},
    guide_report::GuideReportBundle,
};

fn near(a: [f64; 2], b: [f64; 2], relative: f64) {
    assert!(
        (a[0] - b[0]).hypot(a[1] - b[1]) <= relative * b[0].hypot(b[1]).max(1e-300),
        "{a:?} != {b:?}"
    );
}

#[test]
fn rms_on_axis_area_phase_and_uniform_piston_limit_are_exact() {
    let r = 0.04;
    let rho = 1.21;
    let c = 343.;
    let frequency = c / (std::f64::consts::TAU * r);
    let annuli = [[0., r]];
    let v = [[0.2, -0.3]];
    let field = AnnularFarField::new(frequency, rho, c, &annuli, &v).unwrap();
    let factor = std::f64::consts::TAU * frequency * rho * r * r / 2.;
    let axis = [0.3 * factor, 0.2 * factor];
    near(field.coefficient(0.).unwrap(), axis, 1e-14);
    // Independent tabulated J1(1), not a call to the production Bessel routine.
    let directivity = 2. * 0.4400505857449335;
    near(
        field.coefficient(90.).unwrap(),
        axis.map(|x| x * directivity),
        1e-14,
    );
    assert_eq!(
        field.coefficient(-45.).unwrap(),
        field.coefficient(45.).unwrap()
    );
}

fn azimuth_average(qr: f64) -> f64 {
    (0..256)
        .map(|i| (qr * (std::f64::consts::TAU * (i as f64 + 0.5) / 256.).cos()).cos())
        .sum::<f64>()
        / 256.
}

#[test]
fn complex_disjoint_annuli_agree_with_independent_rayleigh_surface_quadrature() {
    let annuli = [[0., 0.011], [0.014, 0.04]];
    let v = [[0.2, -0.4], [-0.1, 0.3]];
    let frequency = 12000.;
    let rho = 1.21;
    let c = 343.;
    let rw = std::f64::consts::TAU * frequency * rho;
    let field = AnnularFarField::new(frequency, rho, c, &annuli, &v).unwrap();
    for theta in [0_f64, 13., 67., 90.] {
        let q = std::f64::consts::TAU * frequency / c * theta.to_radians().sin();
        let mut sum = [0.; 2];
        for (&[a, b], velocity) in annuli.iter().zip(&v) {
            let h = (b - a) / 512.;
            let integral = (0..=512)
                .map(|i| {
                    let r = a + h * i as f64;
                    let weight = if i == 0 || i == 512 {
                        1.
                    } else if i % 2 == 1 {
                        4.
                    } else {
                        2.
                    };
                    weight * r * azimuth_average(q * r)
                })
                .sum::<f64>()
                * h
                / 3.;
            for j in 0..2 {
                sum[j] += integral * velocity[j]
            }
        }
        near(
            field.coefficient(theta).unwrap(),
            [-rw * sum[1], rw * sum[0]],
            2e-9,
        );
    }
}

#[test]
fn small_argument_and_thin_annuli_avoid_disk_difference_cancellation() {
    let annuli = [[0.04, 0.040000000004]];
    let v = [[0.2, -0.4]];
    let frequency = 22000.;
    let rho = 1.21;
    let c = 343.;
    let rw = std::f64::consts::TAU * frequency * rho;
    let field = AnnularFarField::new(frequency, rho, c, &annuli, &v).unwrap();
    let [a, b] = annuli[0];
    let area = (b - a) * (b + a) / 2.;
    let mid = a + (b - a) / 2.;
    for theta in [0_f64, 0.0001, 30., 90.] {
        // The radial phase span is <2e-9 radians; midpoint radial error is
        // negligible here, while independent azimuth integration supplies J0.
        let q = std::f64::consts::TAU * frequency / c * theta.to_radians().sin();
        let factor = rw * area * azimuth_average(q * mid);
        near(
            field.coefficient(theta).unwrap(),
            [0.4 * factor, 0.2 * factor],
            1e-11,
        );
    }
}

#[test]
fn invalid_apertures_medium_angles_and_nonfinite_values_fail_closed() {
    assert!(AnnularFarField::new(5000., 1.21, 343., &[[0., 1e-200]], &[[1., 0.]]).is_err());
    assert!(AnnularFarField::new(0., 1.21, 343., &[[0., 0.04]], &[[1., 0.]]).is_err());
    assert!(AnnularFarField::new(5000., 1.21, 343., &[], &[]).is_err());
    assert!(
        AnnularFarField::new(
            5000.,
            1.21,
            343.,
            &[[0., 0.04], [0.03, 0.05]],
            &[[1., 0.]; 2]
        )
        .is_err()
    );
    assert!(AnnularFarField::new(5000., 1.21, 343., &[[0., 0.04]], &[[f64::NAN, 0.]]).is_err());
    assert!(AnnularFarField::new(5000., 1.21, 343., &[[0., 0.04]], &[]).is_err());
    assert!(AnnularFarField::new(f64::MAX, 1.21, 343., &[[0., 0.04]], &[[1., 0.]]).is_err());
    let field = AnnularFarField::new(5000., 1.21, 343., &[[0., 0.04]], &[[1., 0.]]).unwrap();
    for angle in [-91., 91., f64::NAN] {
        assert!(field.coefficient(angle).is_err());
    }
}

#[test]
fn original_ring_reconstruction_preserves_grids_and_exposes_changed_saved_coefficients() {
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../reference/speaker/validation/native-guide-campaign-workspace-v1/speaker-guide-bundle.json");
    let bundle: GuideReportBundle = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    bundle.validate().unwrap();
    let mut run: GuideRun = serde_json::from_str(&bundle.result_json).unwrap();
    let report = GuideAngularRefinement::from_run(&run).unwrap();
    assert_eq!(
        report
            .levels
            .iter()
            .map(|l| l.angle_intervals)
            .collect::<Vec<_>>(),
        vec![90, 180, 360]
    );
    assert!(
        report
            .saved_grid_reconstruction
            .iter()
            .all(|r| r.reconstruction_criterion_met)
    );
    for level in &report.levels {
        assert_eq!(level.directivity.points.len(), 6);
        assert_eq!(level.coefficients_pa_m_rms.len(), 6);
        assert!(
            level
                .coefficients_pa_m_rms
                .iter()
                .all(|r| r.len() == level.angle_intervals + 1)
        );
    }
    assert!(report.successive_changes.iter().all(|step| step.len() == 6));
    assert_eq!(
        bundle.discretization.as_ref().unwrap().pressure.status(),
        "met"
    );
    assert_eq!(
        bundle.discretization.as_ref().unwrap().velocity.status(),
        "failed"
    );
    // Manufactured corruption only: original archived bytes are untouched.
    run.result.points[5]
        .baffled_radiation
        .as_mut()
        .unwrap()
        .far_field_pressure_radius_product_pa_m[10][0] += 0.1;
    let changed = GuideAngularRefinement::from_run(&run).unwrap();
    assert!(!changed.saved_grid_reconstruction[5].reconstruction_criterion_met);
    assert_eq!(changed.levels, report.levels);
}
