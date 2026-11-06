//! Threshold interpolation, sidelobes, missing references and angular sampling checks.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    angular_response::RelativePressure,
    guide_directivity::{GuideBeamwidth, GuideDirectivity},
};

#[test]
fn first_magnitude_crossing_keeps_bracket_and_additional_sampled_lobes() {
    let angles = [0., 10., 30., 45., 60., 90.];
    let row = vec![
        [1., 0.],
        [0.8, 0.],
        [0.2, 0.],
        [0., 0.],
        [0.7, 0.],
        [0.1, 0.],
    ];
    let map = GuideDirectivity::from_samples(&[22000.], &angles, &[row]).unwrap();
    let point = &map.points[0];
    let expected = 2. * (10. + (0.8 - 10_f64.powf(-0.3)) / 0.6 * 20.);
    match point.beamwidth {
        GuideBeamwidth::Crossing {
            full_degrees,
            half_angle_bracket_degrees,
        } => {
            assert!((full_degrees - expected).abs() < 1e-12);
            assert_eq!(half_angle_bracket_degrees, [10., 30.]);
        }
        _ => panic!("Expected a retained magnitude crossing"),
    }
    assert_eq!(point.additional_above_threshold_regions, Some(1));
    assert_eq!(point.levels[3], RelativePressure::ZeroPressure);
    let map = GuideDirectivity::from_samples(
        &[1800.],
        &[0., 30., 60., 90.],
        &[vec![[1., 0.], [2., 0.], [0., 0.], [1.5, 0.]]],
    )
    .unwrap();
    assert_eq!(map.points[0].peak_polar_angle_degrees, 30.);
    assert!((map.points[0].peak_relative_db.unwrap() - 20. * 2_f64.log10()).abs() < 1e-12);
    assert_eq!(map.points[0].additional_above_threshold_regions, Some(1));
}

#[test]
fn missing_crossings_references_nulls_and_extreme_scales_stay_distinct() {
    let a = GuideDirectivity::from_samples(
        &[1000., 2000., 3000.],
        &[0., 45., 90.],
        &[
            vec![[1., 0.]; 3],
            vec![[0., 0.], [1., 0.], [0., 0.]],
            vec![[1e308, 1e308], [1e-308, 0.], [0., 0.]],
        ],
    )
    .unwrap();
    assert_eq!(
        a.points[0].beamwidth,
        GuideBeamwidth::NoCrossingInHemisphere
    );
    assert_eq!(a.points[1].beamwidth, GuideBeamwidth::NoOnAxisReference);
    assert!(
        a.points[1]
            .levels
            .iter()
            .all(|v| *v == RelativePressure::NoReference)
    );
    assert!(
        matches!(a.points[2].levels[1],RelativePressure::Level(v) if v.is_finite() && v < -12000.)
    );
    let row = vec![[1., 0.], [0.2, 0.], [0., 0.]];
    let a = GuideDirectivity::from_samples(&[1000.], &[0., 45., 90.], std::slice::from_ref(&row))
        .unwrap();
    let rotated = row
        .iter()
        .map(|p| [-p[1] * 1e-100, p[0] * 1e-100])
        .collect();
    let b = GuideDirectivity::from_samples(&[1000.], &[0., 45., 90.], &[rotated]).unwrap();
    if let (
        GuideBeamwidth::Crossing {
            full_degrees: a, ..
        },
        GuideBeamwidth::Crossing {
            full_degrees: b, ..
        },
    ) = (&a.points[0].beamwidth, &b.points[0].beamwidth)
    {
        assert!((a - b).abs() < 1e-10)
    } else {
        panic!("Missing scale-invariant crossing")
    }
    // A zero endpoint uses finite linear-magnitude interpolation, not log(0).
    let zero =
        GuideDirectivity::from_samples(&[1000.], &[0., 90.], &[vec![[1., 0.], [0., 0.]]]).unwrap();
    assert!(
        matches!(zero.points[0].beamwidth,GuideBeamwidth::Crossing{full_degrees,..} if (full_degrees-180.*(1.-10_f64.powf(-0.3))).abs()<1e-12)
    );
}

#[test]
fn angular_refinement_approaches_an_analytic_cosine_power_width() {
    let exact = 2. * 10_f64.powf(-0.3 / 4.).acos().to_degrees();
    let mut errors = vec![];
    for intervals in [18, 72, 720] {
        let angles = (0..=intervals)
            .map(|i| 90. * i as f64 / intervals as f64)
            .collect::<Vec<_>>();
        let row = angles
            .iter()
            .map(|a| [a.to_radians().cos().powi(4), 0.])
            .collect();
        let map = GuideDirectivity::from_samples(&[5000.], &angles, &[row]).unwrap();
        if let GuideBeamwidth::Crossing {
            full_degrees,
            half_angle_bracket_degrees,
        } = map.points[0].beamwidth
        {
            assert!(
                (2. * half_angle_bracket_degrees[0]..=2. * half_angle_bracket_degrees[1])
                    .contains(&exact)
            );
            errors.push((full_degrees - exact).abs());
        } else {
            panic!("Missing analytic crossing")
        }
    }
    assert!(errors[2] < errors[0] * 0.01 && errors[2] < 0.001);
}

#[test]
fn malformed_shapes_axes_and_nonfinite_coefficients_fail_closed() {
    for (frequencies, angles, rows) in [
        (vec![], vec![0., 90.], vec![]),
        (vec![1000.], vec![1., 90.], vec![vec![[1., 0.]; 2]]),
        (
            vec![1000.],
            vec![0., 45., 40., 90.],
            vec![vec![[1., 0.]; 4]],
        ),
        (
            vec![1000., 1000.],
            vec![0., 90.],
            vec![vec![[1., 0.]; 2]; 2],
        ),
        (vec![1000.], vec![0., 90.], vec![vec![[f64::NAN, 0.]; 2]]),
        (vec![1000.], vec![0., 90.], vec![vec![[1., 0.]]]),
    ] {
        assert!(GuideDirectivity::from_samples(&frequencies, &angles, &rows).is_err());
    }
}
