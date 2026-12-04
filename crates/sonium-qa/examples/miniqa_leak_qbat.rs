//! Original LEAK quadrilateral ISMSTR11 operator development diagnostic.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared kernel also provides damping and work helpers exercised by other diagnostics."
)]
#[path = "../bin/support/qbat_geometry.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_fem::physics::solid::shell::fabric_reference::FabricQuadReference;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Element {
    corners: [[f64; 3]; 4],
    reference: [[f64; 2]; 4],
    unfolded: [[f64; 3]; 4],
    geometry: BTreeMap<String, Vec<f64>>,
    gauss_operators: Vec<BTreeMap<String, Vec<f64>>>,
    global_rate_operator: Vec<f64>,
    global_force_operator: Vec<f64>,
    total_strain: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    commit: String,
    thickness: f64,
    elements: Vec<Element>,
}

fn compare(
    actual: f64,
    expected: f64,
    label: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (actual - expected).abs() / (1. + expected.abs());
    if !actual.is_finite() || !expected.is_finite() || error > 1e-12 {
        return Err(format!(
            "{label}: {actual} != {expected}, scaled error {error}"
        ));
    }
    let entry = worst.entry(label).or_default();
    *entry = entry.max(error);
    Ok(())
}

fn validate(data: &Reference) -> Result<BTreeMap<&'static str, f64>, String> {
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.thickness != 0.3
        || data.elements.len() != 603
    {
        return Err("invalid original LEAK source operator scope".into());
    }
    let mut worst = BTreeMap::new();
    for (id, element) in data.elements.iter().enumerate() {
        if element.gauss_operators.len() != 4
            || element.global_rate_operator.len() != 768
            || element.global_force_operator.len() != 768
            || element.total_strain.len() != 12
        {
            return Err(format!("element {id}: incomplete source operators"));
        }
        let initialized = FabricQuadReference::from_corners(element.corners, element.unfolded, 0)?;
        for (a, b) in initialized
            .local
            .iter()
            .flatten()
            .zip(element.reference.iter().flatten())
        {
            compare(*a, *b, "native reference initialization", &mut worst)?;
        }
        let geometry =
            native::Geometry::from_small_strain_reference(element.corners, initialized.local)?;
        for (field, values) in geometry.reference_fields() {
            let reference = element
                .geometry
                .get(field)
                .ok_or("missing geometry field")?;
            if values.len() != reference.len() {
                return Err(format!("element {id}: invalid {field} size"));
            }
            for (a, b) in values.iter().zip(reference) {
                compare(*a, *b, "geometry", &mut worst)?;
            }
        }
        for gauss in 0..4 {
            for (field, values) in geometry.operators(gauss)?.reference_fields() {
                let reference = element.gauss_operators[gauss]
                    .get(field)
                    .ok_or("missing Gauss operator")?;
                if values.len() != reference.len() {
                    return Err(format!("element {id}: invalid Gauss {field} size"));
                }
                for (a, b) in values.iter().zip(reference) {
                    compare(*a, *b, "Gauss operator", &mut worst)?;
                }
            }
            let total = geometry.small_strain_membrane(gauss, element.corners)?;
            for (component, value) in total.into_iter().enumerate() {
                compare(
                    value,
                    element.total_strain[gauss * 3 + component],
                    "total strain",
                    &mut worst,
                )?;
            }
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
                let rate = geometry.strain_rates(gauss, velocity, angular)?;
                for (component, value) in rate.into_iter().enumerate() {
                    compare(
                        value,
                        element.global_rate_operator[gauss * 192 + basis * 8 + component],
                        "rate operator",
                        &mut worst,
                    )?;
                }
            }
            for component in 0..8 {
                let mut stress = [[0.; 8]; 4];
                stress[gauss][component] = 1.;
                let force = geometry.internal_force(stress, data.thickness)?;
                for (dof, value) in force.into_iter().enumerate() {
                    compare(
                        value,
                        element.global_force_operator[gauss * 192 + component * 24 + dof],
                        "force operator",
                        &mut worst,
                    )?;
                }
            }
        }
    }
    Ok(worst)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args()
        .nth(1)
        .ok_or("expected source operator JSON.gz")?;
    let reference: Reference = serde_json::from_reader(GzDecoder::new(File::open(input)?))?;
    let worst = validate(&reference)?;
    let result = serde_json::json!({
        "full_case_qualified": false,
        "scope": "Original588 quadrilaterals,3 warped and12 evolved controls; ISMSTR11 operator evidence only",
        "elements": reference.elements.len(), "worst_scaled_errors": worst,
        "scaled_component_tolerance": 1e-12,
    });
    if let Some(output) = std::env::args().nth(2) {
        std::fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{result}");
    println!("SUCCESS: original LEAK ISMSTR11 operators; full transient remains unqualified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> Reference {
        serde_json::from_reader(GzDecoder::new(
            &include_bytes!(
                "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/qbat_small_strain_source.json.gz"
            )[..],
        ))
        .unwrap()
    }

    #[test]
    fn original_and_evolved_ismstr11_operators_match_compiled_source() {
        validate(&reference()).unwrap();
    }

    #[test]
    fn changed_membrane_total_strain_is_rejected() {
        let mut data = reference();
        data.elements[600].total_strain[0] += 1e-6;
        assert!(validate(&data).is_err());
    }

    #[test]
    fn frozen_shape_is_flat_even_with_warped_physical_corners() {
        let current = [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.3], [0., 1., 0.]];
        let reference = [[0., 0.], [2., 0.], [2., 1.], [0., 1.]];
        assert!(!native::Geometry::from_corners(current).unwrap().is_flat());
        assert!(
            native::Geometry::from_small_strain_reference(current, reference)
                .unwrap()
                .is_flat()
        );
        assert!(native::Geometry::from_small_strain_reference([[0.; 3]; 4], reference).is_err());
    }
}
