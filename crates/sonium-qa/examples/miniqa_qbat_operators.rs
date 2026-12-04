//! Compare native QBAT operators with independent unmodified reference operators.
//!
//! This development diagnostic makes no SMOKE_TEST transient parity claim.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared geometry also provides the separate fabric ISMSTR11 path."
)]
#[path = "../bin/support/qbat_geometry.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Element {
    corners: [[f64; 3]; 4],
    flat: bool,
    geometry: BTreeMap<String, Vec<f64>>,
    gauss_operators: Vec<BTreeMap<String, Vec<f64>>>,
    global_rate_operator: Vec<f64>,
    global_force_operator: Vec<f64>,
    numerical_stress_operator: Vec<f64>,
}
#[derive(Deserialize)]
struct Reference {
    case: String,
    verified: bool,
    elements: Vec<Element>,
}

fn validate(
    reference: &Reference,
) -> Result<BTreeMap<&'static str, f64>, Box<dyn std::error::Error>> {
    if reference.case != "SMOKE_TEST" || reference.verified || reference.elements.len() != 139 {
        return Err("invalid development operator reference coverage".into());
    }
    let mut worst = BTreeMap::<&str, f64>::new();
    for (index, element) in reference.elements.iter().enumerate() {
        let native = native::Geometry::from_corners(element.corners)?;
        if native.is_flat() != element.flat {
            return Err(format!("element {index}: flat classification mismatch").into());
        }
        if element.global_rate_operator.len() != 768 {
            return Err("invalid global strain rate operator length".into());
        }
        for gauss in 0..4 {
            for basis in 0..24 {
                let mut velocity = [[0.; 3]; 4];
                let mut angular = [[0.; 3]; 4];
                let node = basis / 6;
                let axis = basis % 6;
                if axis < 3 {
                    velocity[node][axis] = 1.;
                } else {
                    angular[node][axis - 3] = 1.;
                }
                let rate = native.strain_rates(gauss, velocity, angular)?;
                for component in 0..8 {
                    let a = rate[component];
                    let b = element.global_rate_operator[gauss * 192 + basis * 8 + component];
                    let error = (a - b).abs() / (1. + b.abs());
                    worst
                        .entry("global_strain_rate")
                        .and_modify(|e| *e = e.max(error))
                        .or_insert(error);
                    if error > 1e-12 {
                        return Err(format!("element {index}, global rate [{gauss},{basis},{component}]: {a} vs {b}, error {error}").into());
                    }
                }
            }
        }
        if element.global_force_operator.len() != 768 {
            return Err("invalid global force operator length".into());
        }
        for gauss in 0..4 {
            for basis in 0..8 {
                let mut stress = [[0.; 8]; 4];
                stress[gauss][basis] = 1.;
                let force = native.internal_force(stress, 0.32)?;
                let weight = native.work_weights(gauss, 0.32)?[basis];
                for (component, &a) in force.iter().enumerate() {
                    let b = element.global_force_operator[gauss * 192 + basis * 24 + component];
                    let power_conjugate =
                        weight * element.global_rate_operator[gauss * 192 + component * 8 + basis];
                    if (a - power_conjugate).abs() / (1. + a.abs()) > 1e-12 {
                        return Err(format!(
                            "element {index}: material work/force conjugacy mismatch"
                        )
                        .into());
                    }
                    let error = (a - b).abs() / (1. + b.abs());
                    worst
                        .entry("global_force")
                        .and_modify(|e| *e = e.max(error))
                        .or_insert(error);
                    if error > 1e-12 {
                        return Err(format!("element {index}, global force [{gauss},{basis},{component}]: {a} vs {b}, error {error}").into());
                    }
                }
            }
        }
        if element.numerical_stress_operator.len() != 256 {
            return Err("invalid viscosity operator length".into());
        }
        for gauss in 0..4 {
            for basis in 0..8 {
                let mut rate = [0.; 8];
                rate[basis] = 1.;
                let viscous = native.numerical_stress(
                    gauss,
                    rate,
                    0.000734,
                    (29_000_000_f64 / 0.000734).sqrt(),
                    0.22000001,
                    0.001,
                )?;
                for (component, &a) in viscous.iter().enumerate() {
                    let b = element.numerical_stress_operator[gauss * 64 + basis * 8 + component];
                    let error = (a - b).abs() / (1. + b.abs());
                    worst
                        .entry("numerical_stress")
                        .and_modify(|e| *e = e.max(error))
                        .or_insert(error);
                    if error > 1e-12 {
                        return Err(format!(
                            "element {index}: numerical stress operator mismatch {a} vs {b}"
                        )
                        .into());
                    }
                }
            }
        }
        let mut comparisons = vec![(native.reference_fields(), &element.geometry)];
        if element.gauss_operators.len() != 4 {
            return Err("invalid Gauss operator count".into());
        }
        for (gauss, target) in element.gauss_operators.iter().enumerate() {
            comparisons.push((native.operators(gauss)?.reference_fields(), target));
        }
        for (fields, target_fields) in comparisons {
            for (name, values) in fields {
                let target = target_fields.get(name).ok_or("missing operator field")?;
                if values.len() != target.len() {
                    return Err(format!("element {index}: {name} length mismatch").into());
                }
                for (component, (&a, &b)) in values.iter().zip(target).enumerate() {
                    let error = (a - b).abs() / (1. + b.abs());
                    worst
                        .entry(name)
                        .and_modify(|e| *e = e.max(error))
                        .or_insert(error);
                    if error > 1e-12 {
                        return Err(format!(
                            "element {index}, {name}[{component}]: {a} vs {b}, scaled error {error}"
                        )
                        .into());
                    }
                }
            }
        }
    }
    Ok(worst)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/SMOKE_TEST/qbat_operator_reference.json.gz"
        )
        .into()
    });
    let reference: Reference = serde_json::from_reader(GzDecoder::new(File::open(path)?))?;
    let worst = validate(&reference)?;
    let result = serde_json::json!({
        "case": "SMOKE_TEST", "verified": false,
        "scope": "QBAT geometry, strain, force and numerical viscosity operators; transient remains unverified",
        "original_elements": 123, "geometry_controls": 16,
        "scaled_component_tolerance": 1e-12, "worst_scaled_errors": worst,
    });
    if let Some(output) = std::env::args().nth(2) {
        std::fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{}", result);
    println!("SUCCESS: 123 QBAT element operators and 16 geometry controls; transient unverified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> Reference {
        serde_json::from_reader(GzDecoder::new(
            &include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/qbat_operator_reference.json.gz")
                [..],
        ))
        .unwrap()
    }

    #[test]
    fn all_original_shell_operators_match_independent_reference() {
        validate(&reference()).unwrap();
    }

    #[test]
    fn rigid_translation_and_rotation_have_zero_strain_rates() {
        for element in reference().elements {
            let geometry = native::Geometry::from_corners(element.corners).unwrap();
            for axis in 0..3 {
                let mut angular = [0.; 3];
                angular[axis] = 1.;
                let velocity = element.corners.map(|r| {
                    [
                        0.3 + angular[1] * r[2] - angular[2] * r[1],
                        -0.7 + angular[2] * r[0] - angular[0] * r[2],
                        0.9 + angular[0] * r[1] - angular[1] * r[0],
                    ]
                });
                for gauss in 0..4 {
                    let rate = geometry
                        .strain_rates(gauss, velocity, [angular; 4])
                        .unwrap();
                    assert!(rate.iter().all(|v| v.abs() < 1e-12), "rigid rate: {rate:?}");
                }
            }
        }
    }

    #[test]
    fn altered_coupling_operator_is_rejected() {
        let mut data = reference();
        data.elements[1].gauss_operators[0]
            .get_mut("curvature_translation")
            .unwrap()[0] += 1e-6;
        assert!(validate(&data).is_err());
    }
}
