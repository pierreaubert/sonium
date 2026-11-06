//! Continuous-field bounds must expose nodal overshoot and preserve unresolved limits.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::field_peak::{Error, Policy, Stop, Verdict, bound};

fn points() -> Vec<[f64; 3]> {
    vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0.5, 0., 0.],
        [0.5, 0.5, 0.],
        [0., 0.5, 0.],
    ]
}
fn cell() -> Vec<Vec<usize>> {
    vec![vec![0, 1, 2, 3, 4, 5]]
}
fn tight() -> Policy {
    Policy {
        absolute_tolerance_m: 1e-8,
        relative_tolerance: 1e-8,
        ..Default::default()
    }
}
fn overshoot() -> Vec<[f64; 2]> {
    vec![
        [0.875, 0.],
        [0.375, 0.],
        [0.375, 0.],
        [0.875, 0.],
        [0.875, 0.],
        [0.875, 0.],
    ]
}
fn eval(v: &[[f64; 2]], x: f64, y: f64) -> [f64; 2] {
    let l = [1. - x - y, x, y];
    let n = [
        l[0] * (2. * l[0] - 1.),
        l[1] * (2. * l[1] - 1.),
        l[2] * (2. * l[2] - 1.),
        4. * l[0] * l[1],
        4. * l[1] * l[2],
        4. * l[2] * l[0],
    ];
    std::array::from_fn(|i| n.iter().zip(v).map(|(n, v)| n * v[i]).sum())
}

#[test]
fn interior_peak_exceeds_every_original_nodal_value() {
    // Exact dyadic nodal data of u=1-(x-1/4)^2-(y-1/4)^2.
    // Its maximum is one at (1/4,1/4), while every P2 node is at most 7/8.
    let b = bound(2, &cell(), &points(), &overshoot(), tight()).unwrap();
    assert_eq!(b.stop, Stop::Tolerance);
    assert!(b.subdivisions > 0);
    assert!(b.lower_peak_m <= 2_f64.sqrt() && b.upper_peak_m >= 2_f64.sqrt());
    assert!(b.upper_peak_m - b.lower_peak_m < 3e-8);
    assert!(0.875 * 2_f64.sqrt() < 1.3);
    assert_eq!(b.assess_limit(1.3).unwrap(), Verdict::Exceeded);
    assert_eq!(b.witness.cell, 0);
    assert_eq!(b.witness.barycentric, [0.5, 0.25, 0.25]);
}

#[test]
fn exhausted_work_and_depth_leave_valid_intervals_and_three_way_verdicts() {
    let b = bound(
        2,
        &cell(),
        &points(),
        &overshoot(),
        Policy {
            max_subdivisions: 0,
            ..tight()
        },
    )
    .unwrap();
    assert_eq!(b.stop, Stop::Budget);
    assert_eq!(b.subdivisions, 0);
    assert!(b.lower_peak_m <= 2_f64.sqrt() && b.upper_peak_m >= 2_f64.sqrt());
    assert_eq!(b.assess_limit(1.3).unwrap(), Verdict::Unresolved);
    assert_eq!(b.assess_limit(3.).unwrap(), Verdict::Within);
    assert_eq!(b.assess_limit(1.).unwrap(), Verdict::Exceeded);
    let depth = bound(
        2,
        &cell(),
        &points(),
        &overshoot(),
        Policy {
            max_depth: 1,
            ..tight()
        },
    )
    .unwrap();
    assert_eq!(depth.stop, Stop::Depth);
    assert!(depth.lower_peak_m <= 2_f64.sqrt() && depth.upper_peak_m >= 2_f64.sqrt());
    let mut previous = b;
    for work in [1, 2, 4, 8, 16, 32] {
        let next = bound(
            2,
            &cell(),
            &points(),
            &overshoot(),
            Policy {
                max_subdivisions: work,
                ..tight()
            },
        )
        .unwrap();
        assert!(next.lower_peak_m >= previous.lower_peak_m);
        assert!(next.upper_peak_m <= previous.upper_peak_m);
        previous = next;
    }
}

#[test]
fn affine_and_zero_fields_need_no_spatial_subdivision() {
    let values = [[0.2, 1.], [1., 0.], [-0.6, 0.8]];
    let b = bound(1, &[vec![0, 1, 2]], &points()[..3], &values, tight()).unwrap();
    let exact = 2_f64.sqrt() * 1.04_f64.sqrt();
    assert_eq!(b.subdivisions, 0);
    assert_eq!(b.stop, Stop::Tolerance);
    assert!(b.lower_peak_m <= exact && b.upper_peak_m >= exact);
    let zero = bound(2, &cell(), &points(), &[[0.; 2]; 6], tight()).unwrap();
    assert_eq!((zero.lower_peak_m, zero.upper_peak_m), (0., 0.));
    assert_eq!(zero.assess_limit(0.).unwrap(), Verdict::Within);
}

#[test]
fn complex_phase_scaling_and_original_field_samples_stay_enclosed() {
    let p = points();
    let values: Vec<_> = p
        .iter()
        .map(|p| {
            [
                2. + p[0] - p[0] * p[0] - p[1] * p[1],
                0.5 - p[0] + p[1] - p[0] * p[1],
            ]
        })
        .collect();
    let b = bound(2, &cell(), &p, &values, tight()).unwrap();
    assert_eq!(b.stop, Stop::Tolerance);
    for ix in 0..=64 {
        for iy in 0..=64 - ix {
            let v = eval(&values, ix as f64 / 64., iy as f64 / 64.);
            assert!(2_f64.sqrt() * v[0].hypot(v[1]) <= b.upper_peak_m);
        }
    }
    let conjugated: Vec<_> = values.iter().map(|v| [v[0], -v[1]]).collect();
    let c = bound(2, &cell(), &p, &conjugated, tight()).unwrap();
    assert!((b.lower_peak_m - c.lower_peak_m).abs() < 1e-12);
    assert!((b.upper_peak_m - c.upper_peak_m).abs() < 1e-12);
    let scaled: Vec<_> = values.iter().map(|v| [2. * v[0], 2. * v[1]]).collect();
    let s = bound(
        2,
        &cell(),
        &p,
        &scaled,
        Policy {
            absolute_tolerance_m: 2e-8,
            ..tight()
        },
    )
    .unwrap();
    assert!((s.lower_peak_m - 2. * b.lower_peak_m).abs() < 1e-12);
    assert!((s.upper_peak_m - 2. * b.upper_peak_m).abs() < 1e-12);
}

#[test]
fn global_original_cell_identity_and_small_fields_are_retained() {
    let mut p = points();
    p.extend(points().iter().map(|p| [p[0] + 2., p[1], p[2]]));
    let mut cells = cell();
    cells.push(vec![6, 7, 8, 9, 10, 11]);
    let mut values = vec![[0.; 2]; 6];
    values.extend(overshoot());
    let b = bound(2, &cells, &p, &values, tight()).unwrap();
    assert_eq!(b.witness.cell, 1);
    assert_eq!(b.witness.coordinates_m, [2.25, 0.25, 0.]);
    assert_eq!(b.original_cells, 2);
    for tiny in [1e-250, 1e-320] {
        let b = bound(2, &cell(), &points(), &[[tiny, tiny]; 6], tight()).unwrap();
        assert!(b.lower_peak_m <= 2. * tiny && b.upper_peak_m >= 2. * tiny);
        assert!(b.upper_peak_m.is_finite() && b.upper_peak_m > 0.);
    }
}

#[test]
fn invalid_geometry_topology_policy_and_arithmetic_fail_closed() {
    let p = points();
    let v = overshoot();
    assert_eq!(bound(3, &cell(), &p, &v, tight()), Err(Error::Field));
    assert!(bound(2, &[vec![0, 1, 2, 3, 4, 99]], &p, &v, tight()).is_err());
    assert!(bound(2, &[vec![0, 1, 2, 3, 4, 4]], &p, &v, tight()).is_err());
    let mut curved = p.clone();
    curved[3][1] += 0.01;
    assert!(bound(2, &cell(), &curved, &v, tight()).is_err());
    let mut nonfinite = v.clone();
    nonfinite[0][0] = f64::NAN;
    assert!(bound(2, &cell(), &p, &nonfinite, tight()).is_err());
    let mut orphan = p.clone();
    orphan.push([2., 2., 0.]);
    let mut extra = v.clone();
    extra.push([0., 0.]);
    assert!(bound(2, &cell(), &orphan, &extra, tight()).is_err());
    for policy in [
        Policy {
            max_depth: 0,
            ..tight()
        },
        Policy {
            max_depth: 33,
            ..tight()
        },
        Policy {
            max_subdivisions: 100_001,
            ..tight()
        },
        Policy {
            relative_tolerance: f64::NAN,
            ..tight()
        },
        Policy {
            absolute_tolerance_m: 0.,
            ..tight()
        },
    ] {
        assert!(bound(2, &cell(), &p, &v, policy).is_err());
    }
    assert_eq!(
        bound(2, &cell(), &p, &[[f64::MAX, f64::MAX]; 6], tight()),
        Err(Error::Arithmetic)
    );
    let b = bound(2, &cell(), &p, &v, tight()).unwrap();
    assert!(b.assess_limit(f64::NAN).is_err());
}

#[test]
fn subdivision_certificates_cover_every_original_cell_without_gaps_or_overlap() {
    let mut p = points();
    p.extend(points().iter().map(|p| [p[0] + 2., p[1], p[2]]));
    let mut cells = cell();
    cells.push(vec![6, 7, 8, 9, 10, 11]);
    let mut values = overshoot();
    values.extend([[0.; 2]; 6]);
    for policy in [
        tight(),
        Policy {
            max_subdivisions: 0,
            ..tight()
        },
        Policy {
            max_depth: 1,
            ..tight()
        },
    ] {
        let b = bound(2, &cells, &p, &values, policy).unwrap();
        assert_eq!(b.certificate.len(), b.original_cells + 3 * b.subdivisions);
        for cell in 0..2 {
            let mut ranges = Vec::new();
            for leaf in b.certificate.iter().filter(|leaf| leaf.cell == cell) {
                assert!(leaf.path.len() <= 32 && leaf.path.iter().all(|&p| p < 4));
                let code = leaf.path.iter().fold(0_u128, |a, &b| a * 4 + u128::from(b));
                let shift = 2 * (32 - leaf.path.len());
                ranges.push((code << shift, (code + 1) << shift));
            }
            ranges.sort();
            let mut end = 0;
            for (lo, hi) in ranges {
                assert_eq!(lo, end);
                assert!(hi > lo);
                end = hi;
            }
            assert_eq!(end, 1_u128 << 64);
        }
    }
}
