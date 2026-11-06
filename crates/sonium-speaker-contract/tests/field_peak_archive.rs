//! Saved continuous-field evidence must recompute limits and retain original binding.

// Rust guideline compliant 2026-10-09

use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    field_peak::{Policy, Verdict},
    field_peak_archive::{Archive, Case, Origin},
};
fn hash(raw: &str) -> String {
    format!("{:x}", Sha256::digest(raw.as_bytes()))
}
fn archive() -> Archive {
    Archive {
        schema_version: 1,
        cases: vec![Case {
            label: "Analytical overshoot".into(),
            policy: Policy::default(),
            limit_m: 1.3,
            origin: Origin::Analytical {
                description: "Known quadratic interior maximum; not a speaker solve".into(),
                degree: 2,
                coordinates: vec![
                    [0., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [0.5, 0., 0.],
                    [0.5, 0.5, 0.],
                    [0., 0.5, 0.],
                ],
                cells: vec![vec![0, 1, 2, 3, 4, 5]],
                axial_rms_m: vec![
                    [0.875, 0.],
                    [0.375, 0.],
                    [0.375, 0.],
                    [0.875, 0.],
                    [0.875, 0.],
                    [0.875, 0.],
                ],
            },
        }],
    }
}
#[test]
fn analytical_samples_never_override_continuous_or_unresolved_assessments() {
    let mut a = archive();
    let raw = serde_json::to_string(&a).unwrap();
    let report = Archive::decode(&raw).unwrap().report().unwrap();
    assert!(report[0].nodal_below_limit);
    assert_eq!(report[0].verdict, Verdict::Exceeded);
    a.cases[0].policy.max_subdivisions = 0;
    let b = a.report().unwrap();
    assert!(b[0].nodal_below_limit);
    assert_eq!(b[0].verdict, Verdict::Unresolved);
    let mut changed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    changed["cases"][0]["bounds_override"] = json!(0.);
    assert!(Archive::decode(&changed.to_string()).is_err());
}
#[test]
fn original_coupled_dimensions_degree_bytes_and_equations_are_checked() {
    // Synthetic identity equations exercise the reader's binding checks only.
    let source=json!({"schema_version":1,"degree":1,"quadrature_order":5,
        "mesh":{"nodes":[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],"elements":[{"nodes":[0,1,2],"marker":20}]},
        "dof_coordinates":[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],"interpolation_cells":[[0,1,2]],"constraints":[0,2,4]}).to_string();
    let x = vec![
        [0., 0.],
        [0., 0.],
        [0.1, 0.],
        [0., 0.],
        [0.2, 0.],
        [0., 0.],
        [0.3, 0.],
        [1., 0.],
    ];
    let state=json!({"schema_version":1,"summary":{"degree":1,"frequency_hz":100.,"motion":"distributed_p1","fluid_dofs":1,"solid_dofs":6,"current_rms_a":[1.,0.]},
        "matrix":{"rows":8,"row_ptrs":[0,1,2,3,4,5,6,7,8],"col_indices":[0,1,2,3,4,5,6,7],"values":vec![[1.,0.];8]},"rhs":x,"x":x}).to_string();
    let origin = Origin::Coupled {
        source_sha256: hash(&source),
        source_json: source.clone(),
        equations_sha256: hash(&state),
        equations_json: state.clone(),
    };
    let mut a = archive();
    a.cases[0].origin = origin;
    assert!(a.report().is_ok());
    if let Origin::Coupled { source_json, .. } = &mut a.cases[0].origin {
        source_json.push(' ');
    }
    assert!(a.report().is_err());
    for mode in ["degree", "residual", "dimension"] {
        let mut bad: serde_json::Value = serde_json::from_str(&state).unwrap();
        match mode {
            "degree" => bad["summary"]["degree"] = json!(2),
            "residual" => bad["x"][2] = json!([0.5, 0.]),
            _ => bad["summary"]["solid_dofs"] = json!(8),
        }
        let bad = bad.to_string();
        a.cases[0].origin = Origin::Coupled {
            source_json: source.clone(),
            source_sha256: hash(&source),
            equations_sha256: hash(&bad),
            equations_json: bad,
        };
        assert!(a.report().is_err(), "{mode}");
    }
}
#[test]
fn archive_policies_limits_and_schema_fail_closed() {
    for mode in ["schema", "empty", "limit", "work"] {
        let mut a = archive();
        match mode {
            "schema" => a.schema_version = 2,
            "empty" => a.cases.clear(),
            "limit" => a.cases[0].limit_m = f64::NAN,
            _ => a.cases[0].policy.max_subdivisions = usize::MAX,
        }
        assert!(a.report().is_err(), "{mode}");
    }
}
