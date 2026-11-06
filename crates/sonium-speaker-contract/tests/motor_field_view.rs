//! Analytic curl, topology rejection and original-potential display checks.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::{
    motor_field::ResultData,
    motor_field_view::{self as view, SHAPE},
};

fn fixture() -> ResultData {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-bh/result.json",
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn mesh(result: &ResultData) -> (Vec<[f64; 2]>, Vec<[usize; 3]>, Vec<i32>) {
    let raw: serde_json::Value = serde_json::from_str(&result.field_json).unwrap();
    (
        serde_json::from_value(raw["positions_rz_m"].clone()).unwrap(),
        serde_json::from_value(raw["triangles"].clone()).unwrap(),
        serde_json::from_value(raw["element_markers"].clone()).unwrap(),
    )
}

#[test]
fn affine_theta_potentials_match_closed_form_curl_and_linked_flux_away_axis() {
    let result = fixture();
    let (points, cells, markers) = mesh(&result);
    // Synthetic affine fields test the P1 cylindrical curl, not a solved source.
    let coefficients = [[2., 3.], [-0.2, 0.], [0.4, 0.7]];
    let potentials: Vec<Vec<f64>> = coefficients
        .iter()
        .map(|[a, b]| points.iter().map(|p| a * p[0] + b * p[1]).collect())
        .collect();
    let samples = view::from_fields(
        &result.motor,
        &result.study,
        &result.field_sha256,
        &points,
        &cells,
        &markers,
        [&potentials[0], &potentials[1], &potentials[2]],
    )
    .unwrap();
    for z in 0..SHAPE[1] {
        for r in 0..SHAPE[0] {
            let p = view::sample_point(samples.bounds, r, z);
            let i = z * SHAPE[0] + r;
            for (s, [a, b]) in coefficients.iter().enumerate() {
                let expected = [-*b, 2. * a + b * p[1] / p[0]];
                for (actual, expected) in samples.fields[s].b_rz[i].into_iter().zip(expected) {
                    assert!((actual - expected).abs() <= 1e-10 * expected.abs().max(1.));
                }
                let expected = std::f64::consts::TAU * p[0] * (a * p[0] + b * p[1]);
                assert!((samples.fields[s].flux[i] - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn flux_lines_match_quadratic_field_with_explicit_sample_interpolation_error() {
    let result = fixture();
    let (points, cells, markers) = mesh(&result);
    let a: Vec<_> = points.iter().map(|p| p[0]).collect();
    let samples = view::from_fields(
        &result.motor,
        &result.study,
        &result.field_sha256,
        &points,
        &cells,
        &markers,
        [&a, &a, &a],
    )
    .unwrap();
    let lines = view::contours(&samples, 0).unwrap();
    assert!(!lines.segments.is_empty());
    let dr = (samples.bounds.radius_m[1] - samples.bounds.radius_m[0]) / SHAPE[0] as f64;
    for [a, b] in lines.segments {
        assert!((a[0] - b[0]).abs() < 1e-12);
        // Linear interpolation of2πr² has maximum scalar error2π Δr²/4.
        let error = lines
            .levels
            .iter()
            .map(|level| (std::f64::consts::TAU * a[0] * a[0] - level).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(error <= std::f64::consts::TAU * dr * dr / 4. + 1e-12);
    }
    let zero = vec![0.; points.len()];
    let empty = view::from_fields(
        &result.motor,
        &result.study,
        &result.field_sha256,
        &points,
        &cells,
        &markers,
        [&zero, &zero, &zero],
    )
    .unwrap();
    assert!(view::contours(&empty, 0).unwrap().segments.is_empty());
}

#[test]
fn original_fields_reconstruct_and_tampered_caches_are_refused() {
    let mut result = fixture();
    let expected = view::from_result(&result).unwrap();
    assert_eq!(expected.element_ids.len(), 128 * 96);
    assert!(expected.fields[0].b_rz.iter().any(|b| b[0].abs() > 0.01));
    result.field_view = Some(expected.clone());
    assert_eq!(view::from_result(&result).unwrap(), expected);
    result.field_view.as_mut().unwrap().fields[0].b_rz[100][0] += 1.;
    assert!(view::from_result(&result).unwrap_err().contains("cache"));
    result.field_view = Some(expected);
    result.field_view.as_mut().unwrap().fields[0].flux.pop();
    assert!(view::from_result(&result).is_err());
}

#[test]
fn corrupt_topology_missing_nodes_and_nonfinite_fields_refuse_display() {
    let result = fixture();
    let (points, cells, markers) = mesh(&result);
    let a = vec![0.; points.len()];
    let mut duplicate = cells.clone();
    duplicate[0] = duplicate[1];
    assert!(
        view::from_fields(
            &result.motor,
            &result.study,
            &result.field_sha256,
            &points,
            &duplicate,
            &markers,
            [&a, &a, &a]
        )
        .is_err()
    );
    let mut missing = cells.clone();
    missing[0][0] = usize::MAX;
    assert!(
        view::from_fields(
            &result.motor,
            &result.study,
            &result.field_sha256,
            &points,
            &missing,
            &markers,
            [&a, &a, &a]
        )
        .is_err()
    );
    let mut invalid = points.clone();
    invalid[0] = invalid[1];
    assert!(
        view::from_fields(
            &result.motor,
            &result.study,
            &result.field_sha256,
            &invalid,
            &cells,
            &markers,
            [&a, &a, &a]
        )
        .is_err()
    );
    let mut invalid = a.clone();
    invalid[0] = f64::NAN;
    assert!(
        view::from_fields(
            &result.motor,
            &result.study,
            &result.field_sha256,
            &points,
            &cells,
            &markers,
            [&invalid, &a, &a]
        )
        .is_err()
    );
}

#[test]
fn cartesian_face_probes_use_the_lowest_containing_element_across_adjacent_cells() {
    let result = fixture();
    let (mut points, cells, markers) = mesh(&result);
    let bounds = view::from_result(&result).unwrap().bounds;
    let target = view::sample_point(bounds, 0, 0);
    let first_radial = points
        .iter()
        .map(|p| p[0])
        .filter(|r| *r > 0.)
        .fold(f64::INFINITY, f64::min);
    assert!(target[0] < first_radial);
    // Move one internal mesh line onto a display probe. This synthetic mesh/field
    // tests a discontinuous P1 gradient; it is not a physical source solve.
    for p in &mut points {
        if p[0] == first_radial {
            p[0] = target[0];
        }
    }
    let a: Vec<_> = points.iter().map(|p| p[0] * p[0]).collect();
    let expected = cells
        .iter()
        .position(|t| {
            let q = t.map(|i| points[i]);
            let e1 = [q[1][0] - q[0][0], q[1][1] - q[0][1]];
            let e2 = [q[2][0] - q[0][0], q[2][1] - q[0][1]];
            let d = [target[0] - q[0][0], target[1] - q[0][1]];
            let det = e1[0] * e2[1] - e1[1] * e2[0];
            let u = (d[0] * e2[1] - d[1] * e2[0]) / det;
            let v = (e1[0] * d[1] - e1[1] * d[0]) / det;
            [1. - u - v, u, v]
                .iter()
                .all(|w| *w >= -1e-10 && *w <= 1. + 1e-10)
        })
        .unwrap();
    let samples = view::from_fields(
        &result.motor,
        &result.study,
        &result.field_sha256,
        &points,
        &cells,
        &markers,
        [&a, &a, &a],
    )
    .unwrap();
    assert!(samples.one_sided_face_samples > 0);
    assert_eq!(samples.element_ids[0], expected);
    let r = cells[expected].map(|i| points[i][0]);
    let expected_bz = r.into_iter().fold(f64::INFINITY, f64::min)
        + r.into_iter().fold(0_f64, f64::max)
        + target[0];
    assert!((samples.fields[0].b_rz[0][1] - expected_bz).abs() < 1e-11);
}

#[test]
fn assembly_diagnostics_expose_the_maximum_missed_by_the_display_grid() {
    let result = fixture();
    let inspected = view::prepare(&result).unwrap();
    let ranges = inspected.reported_quadrature.as_ref().unwrap();
    assert_eq!(ranges.len(), result.motor.materials.len());
    let plate = ranges.iter().find(|r| r.region == "lower plate").unwrap();
    let image = inspected.samples.fields[0]
        .b_rz
        .iter()
        .map(|b| b[0].hypot(b[1]))
        .fold(0_f64, f64::max);
    assert!(image < 2.2 && plate.sampled_maximum_b_t > 2.2);
    assert!((plate.sampled_maximum_b_t - 2.22631188859554).abs() < 1e-12);
    assert_eq!(plate.supplied_maximum_b_t, 8.);
}

#[test]
fn missing_and_invalid_quadrature_metadata_do_not_replace_original_field_samples() {
    use sha2::{Digest, Sha256};
    let original = fixture();
    let expected = view::from_result(&original).unwrap();
    for alteration in ["missing", "duplicate", "endpoint", "unknown", "malformed"] {
        let mut result = original.clone();
        let mut raw: serde_json::Value = serde_json::from_str(&result.field_json).unwrap();
        match alteration {
            "missing" => {
                raw.as_object_mut().unwrap().remove("material_ranges");
            }
            "duplicate" => {
                let r = raw["material_ranges"][0].clone();
                raw["material_ranges"][1] = r;
            }
            "endpoint" => raw["material_ranges"][0]["supplied_maximum_b_t"] = 9.0.into(),
            "unknown" => raw["material_ranges"][0]["region"] = "unknown region".into(),
            _ => raw["material_ranges"] = "invalid metadata".into(),
        }
        result.field_json = serde_json::to_string(&raw).unwrap();
        result.field_sha256 = format!("{:x}", Sha256::digest(result.field_json.as_bytes()));
        let inspected = view::prepare(&result).unwrap();
        assert_eq!(inspected.samples.fields, expected.fields);
        if alteration == "missing" {
            assert!(inspected.reported_quadrature.unwrap().is_empty());
        } else {
            assert!(inspected.reported_quadrature.is_err(), "{alteration}");
        }
    }
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/canonical-motor-worker-v1/jobs/field-linear/result.json");
    let linear: ResultData = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(
        view::prepare(&linear)
            .unwrap()
            .reported_quadrature
            .unwrap()
            .is_empty()
    );
}
