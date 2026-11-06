//! Independent complete LEAK gas, nodal, pressure, shell, and contact accounting.
//!
//! Every signed operator defect remains explicit. No term is obtained by fitting
//! the global residual, and accounted closure does not assert stored-energy conservation.

// Rust guideline compliant 2026-10-09
use serde_json::Value;
use std::collections::BTreeMap;

const ABSOLUTE: f64 = 1e-8;

/// Independently reconstructed physical balance and numerical work components.
#[derive(Debug, serde::Serialize)]
pub(crate) struct Audit {
    pub(crate) raw_reported_physical_balance: f64,
    pub(crate) independently_accounted_numerical_work: f64,
    pub(crate) absolute_accounted_residual: f64,
    pub(crate) absolute_tolerance: f64,
    pub(crate) physical_terms: BTreeMap<&'static str, f64>,
    pub(crate) numerical_components: BTreeMap<&'static str, f64>,
    pub(crate) full_case_qualified: bool,
    pub(crate) physical_work_certified: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn controls() -> Value {
        let bytes =
            include_bytes!("../../decks/leak_mat_original/coupled_work_gate_reference.json");
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "77257c41c14d51f92aabe64bcb084531ad8e83205dd2c63af0be559edcd7589a"
        );
        serde_json::from_slice(bytes).unwrap()
    }

    fn check(run: &Value, summary: &Value) -> Result<Audit, String> {
        validate(
            summary,
            run["law"].as_str().unwrap(),
            40.,
            run["structural_dt"].as_f64().unwrap(),
            run["gas_dt"].as_f64().unwrap(),
        )
    }

    #[test]
    fn all_four_actual_full_trajectories_match_independent_python_accounting() {
        let fixture = controls();
        for run in fixture["runs"].as_array().unwrap() {
            let result = check(run, &run["summary"]).unwrap();
            let expected = &run["independent_python_audit"];
            assert!(result.absolute_accounted_residual <= ABSOLUTE);
            assert_eq!(result.physical_terms.len(), 10);
            assert_eq!(result.numerical_components.len(), 23);
            for (actual, name) in [
                (
                    result.raw_reported_physical_balance,
                    "raw_reported_physical_balance",
                ),
                (
                    result.independently_accounted_numerical_work,
                    "independently_accounted_numerical_work",
                ),
                (
                    result.absolute_accounted_residual,
                    "absolute_accounted_residual",
                ),
            ] {
                assert!(
                    (actual - expected[name].as_f64().unwrap()).abs() < 1e-11,
                    "{name}"
                );
            }
            for (name, value) in result
                .physical_terms
                .iter()
                .chain(&result.numerical_components)
            {
                let group = if result.physical_terms.contains_key(name) {
                    "physical_terms"
                } else {
                    "numerical_components"
                };
                assert!(
                    (value - expected[group][name].as_f64().unwrap()).abs() < 1e-11,
                    "{name}"
                );
            }
            assert!(!result.full_case_qualified);
            assert!(!result.physical_work_certified);
        }
    }

    #[test]
    fn missing_mesh_coverage_roundoff_and_pressure_bridge_terms_are_rejected() {
        let fixture = controls();
        let run = &fixture["runs"][0];
        for path in [
            "/coupled_work/pressure/faces",
            "/coupled_work/shell/terms/elements",
            "/coupled_work/shell/worst_element_count",
            "/gas_work/thermal_arithmetic_work",
            "/coupled_work/pressure/subcycle_endpoint_volume_defect",
        ] {
            let mut summary = run["summary"].clone();
            *summary.pointer_mut(path).unwrap() = Value::Null;
            assert!(check(run, &summary).is_err(), "{path}");
        }
        let mut summary = run["summary"].clone();
        summary["coupled_work"]["contact"]["families"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(check(run, &summary).is_err());
        for path in [
            "/coupled_work/pressure/faces",
            "/coupled_work/shell/terms/elements",
            "/coupled_work/shell/worst_element_count",
            "/coupled_work/contact/steps",
        ] {
            let mut summary = run["summary"].clone();
            let field = summary.pointer_mut(path).unwrap();
            *field = Value::from(field.as_f64().unwrap() - 1.);
            assert!(check(run, &summary).is_err(), "{path}");
        }
    }

    #[test]
    fn changed_endpoint_impulse_or_operator_work_cannot_be_fitted_away() {
        let fixture = controls();
        let run = &fixture["runs"][0];
        for path in [
            "/final_work_state/kinetic_translation",
            "/coupled_work/nodal/impulse/0/0",
            "/coupled_work/pressure/subcycle_load_averaging_defect",
        ] {
            let mut summary = run["summary"].clone();
            let field = summary.pointer_mut(path).unwrap();
            *field = Value::from(field.as_f64().unwrap() + 1e-4);
            assert!(check(run, &summary).is_err(), "{path}");
        }
        let mut summary = run["summary"].clone();
        for key in ["subcycle_load_averaging_defect", "pressure_time_lag_defect"] {
            let field = &mut summary["coupled_work"]["pressure"][key];
            *field = Value::from(field.as_f64().unwrap() + 1e-4);
        }
        assert!(check(run, &summary).is_err());
    }

    #[test]
    fn gas_mass_and_inlet_reporting_controls_remain_independent() {
        let fixture = controls();
        let run = &fixture["runs"][0];
        for key in [
            "reported_injection_enthalpy",
            "worst_accounted_species_mass_error",
            "component_closure",
        ] {
            let mut summary = run["summary"].clone();
            let value = summary["gas_work"][key].as_f64().unwrap() + 1e-4;
            summary["gas_work"][key] = Value::from(value);
            summary["coupled_work"]["gas"][key] = Value::from(value);
            assert!(check(run, &summary).is_err(), "{key}");
        }
        assert_eq!(sum([1e16, 1., -1e16]), 1.);
    }

    #[test]
    fn actual_end40_epoch_rounding_is_bounded_without_changing_physical_tolerances() {
        for (cap, observed) in [
            (3.125e-5, 3.125000000636646e-5),
            (1.5625e-5, 1.562500000318323e-5),
        ] {
            let tolerance = interval_tolerance(40., cap);
            close(observed, cap, tolerance, "rounded interval").unwrap();
            assert!(
                close(
                    cap + 16. * (40_f64.next_up() - 40.),
                    cap,
                    tolerance,
                    "changed cap"
                )
                .is_err()
            );
        }
        assert_eq!(ABSOLUTE, 1e-8);
    }
}

fn number(value: &Value, name: &str) -> Result<f64, String> {
    value[name]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("finite LEAK work component required: {name}"))
}

fn finite(value: &Value) -> bool {
    match value {
        Value::Object(fields) => fields.values().all(finite),
        Value::Array(values) => values.iter().all(finite),
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        _ => false,
    }
}

fn vector(value: &Value, size: usize) -> Result<Vec<f64>, String> {
    let values = value
        .as_array()
        .filter(|v| v.len() == size)
        .ok_or("complete LEAK work vector required")?;
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| "finite LEAK work vector required".to_owned())
        })
        .collect()
}

// Compensate cancellation when physical and numerical terms nearly balance.
fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0_f64, 0_f64);
    for value in values {
        let next = total + value;
        correction += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    total + correction
}

fn close(actual: f64, expected: f64, tolerance: f64, name: &str) -> Result<(), String> {
    if !actual.is_finite() || !expected.is_finite() || (actual - expected).abs() > tolerance {
        return Err(format!("independent LEAK work identity failed: {name}"));
    }
    Ok(())
}

fn maximum(value: f64, limit: f64, name: &str) -> Result<(), String> {
    if !value.is_finite() || value < 0. || value > limit {
        return Err(format!("independent LEAK operator limit failed: {name}"));
    }
    Ok(())
}

fn family_sum(families: &[Value], name: &str) -> Result<f64, String> {
    Ok(sum(families
        .iter()
        .map(|f| number(f, name))
        .collect::<Result<Vec<_>, _>>()?))
}

fn interval_tolerance(end: f64, cap: f64) -> f64 {
    // Adjacent epoch products each round once. Their subtraction is exact by
    // Sterbenz; two endpoint ULPs also cover the final clipped interval.
    (cap * 1e-10).max(2. * (end.next_up() - end))
}

/// Checks all completed gas and mechanical work without throughput-scaled tolerance.
///
/// # Errors
/// Rejects incomplete original scope, missing operators, nonfinite data, or failed identities.
pub(crate) fn validate(
    summary: &Value,
    law: &str,
    end: f64,
    cap: f64,
    gas_cap: f64,
) -> Result<Audit, String> {
    if !matches!(law, "law19" | "law58")
        || !matches!(end, 0.1 | 40.)
        || [cap, gas_cap].iter().any(|v| !v.is_finite() || *v <= 0.)
        || gas_cap > cap
    {
        return Err(
            "original LEAK law and positive independent numerical controls required".into(),
        );
    }
    if interval_tolerance(end, cap) >= cap / 4. {
        return Err("LEAK interval must be resolvable on the actual epoch clock".into());
    }
    let gas = &summary["gas_work"];
    let work = &summary["coupled_work"];
    let first = &summary["initial_work_state"];
    let last = &summary["final_work_state"];
    let steps = number(summary, "structural_steps")?;
    let gas_steps = number(summary, "gas_steps")?;
    if summary["case"] != format!("run2_LAW{}_quads", &law[3..])
        || summary["end"] != end
        || steps != (end / cap).round()
        || gas_steps < end / gas_cap
        || gas_steps > end / gas_cap + steps
        || number(gas, "steps")? != gas_steps
        || summary["full_case_qualified"] != false
        || summary["physical_work_certified"] != false
        || !finite(gas)
        || !finite(work)
        || !finite(first)
        || !finite(last)
        || work["gas"] != *gas
    {
        return Err("complete original LEAK gas and coupled operator accounting required".into());
    }
    maximum(
        number(summary, "maximum_geometry_mismatch")?,
        1e-13,
        "coupling geometry",
    )?;
    close(
        number(summary, "maximum_structural_dt")?,
        cap,
        interval_tolerance(end, cap),
        "active structural cap",
    )?;
    maximum(
        number(gas, "worst_scaled_component_closure")?,
        1e-10,
        "gas local closure",
    )?;
    maximum(
        number(gas, "worst_accounted_species_mass_error")?,
        1e-14,
        "gas species mass",
    )?;
    let mass_error = number(gas, "worst_species_mass_error")?;
    if mass_error < number(gas, "worst_accounted_species_mass_error")?
        || number(gas, "source_mass_roundoff")?.abs() > mass_error + 1e-18
    {
        return Err("original species mass rounding must remain explicit".into());
    }
    maximum(
        number(gas, "component_closure")?.abs(),
        ABSOLUTE,
        "gas cumulative work",
    )?;
    close(
        sum([
            number(gas, "raw_first_law_residual")?,
            -number(gas, "caloric_linearization_defect")?,
            -number(gas, "species_mass_roundoff_work")?,
            -number(gas, "thermal_arithmetic_work")?,
        ]),
        number(gas, "component_closure")?,
        1e-12,
        "caloric, mass and thermal arithmetic components",
    )?;
    close(
        number(gas, "reported_injection_enthalpy")? - number(gas, "injection_enthalpy")?,
        number(gas, "inlet_history_roundoff")?,
        1e-12,
        "prescribed versus reported inlet work",
    )?;
    let n = &work["nodal"];
    let p = &work["pressure"];
    let s = &work["shell"];
    let terms = &s["terms"];
    let families = work["contact"]["families"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or("both original LEAK contact families required")?;
    for name in ["nodal", "pressure", "shell", "contact"] {
        if number(&work[name], "steps")? != steps {
            return Err("every completed LEAK mechanical step requires all operators".into());
        }
    }
    if number(p, "faces")? != steps * 612.
        || number(terms, "elements")? != steps * 612.
        || number(s, "worst_element_count")? != 612.
    {
        return Err("all612 original pressure faces and shell elements required".into());
    }
    for (group, name) in [
        (n, "worst_local_kinetic_defect"),
        (n, "worst_local_impulse_defect"),
        (p, "worst_local_scaled_closure"),
        (p, "worst_gas_to_shell_scaled_closure"),
        (s, "worst_scaled_component_closure"),
    ] {
        maximum(number(group, name)?, 1e-10, name)?;
    }
    for family in families {
        maximum(
            number(family, "worst_local_scaled_closure")?,
            1e-10,
            "contact local work",
        )?;
    }
    let kicks = vector(&n["kick_work"], 6)?;
    let momentum = vector(&n["momentum_change"], 3)?;
    let impulse = n["impulse"]
        .as_array()
        .filter(|v| v.len() == 6)
        .ok_or("all six original LEAK impulse mechanisms required")?
        .iter()
        .map(|v| vector(v, 3))
        .collect::<Result<Vec<_>, _>>()?;
    close(
        number(n, "kinetic_change")?,
        sum(kicks.iter().copied()),
        ABSOLUTE,
        "nodal kinetic work",
    )?;
    for d in 0..3 {
        close(
            momentum[d],
            sum(impulse.iter().map(|r| r[d])),
            1e-10,
            "nodal impulse",
        )?;
    }
    let lag = [
        "subcycle_load_averaging_defect",
        "subcycle_endpoint_volume_defect",
        "subcycle_volume_grid_defect",
        "subcycle_reported_work_rounding",
    ]
    .iter()
    .map(|name| number(p, name))
    .collect::<Result<Vec<_>, _>>()?;
    close(
        sum(lag),
        number(p, "pressure_time_lag_defect")?,
        1e-18,
        "independent gas/pressure bridge",
    )?;
    let kinetic = (number(last, "kinetic_translation")? + number(last, "kinetic_rotation")?)
        - (number(first, "kinetic_translation")? + number(first, "kinetic_rotation")?);
    close(
        kinetic,
        number(n, "kinetic_change")?,
        ABSOLUTE,
        "actual endpoint kinetic energy",
    )?;
    // Original pinned MONVOL/AIRBAG1 ambient pressure in kg/mm/ms.
    let volume_change = number(last, "volume")? - number(first, "volume")?;
    let ambient = 0.00010135 * volume_change;
    let ambient_offset =
        0.00010135 * (volume_change - (number(last, "gas_volume")? - number(first, "gas_volume")?));
    let physical_terms = BTreeMap::from([
        ("kinetic_change", number(n, "kinetic_change")?),
        (
            "shell_reported_change",
            number(s, "reported_energy_change")?,
        ),
        (
            "contact_reported_change",
            family_sum(families, "source_energy_change")?,
        ),
        (
            "gas_internal_change",
            number(gas, "exact_internal_energy_change")?,
        ),
        (
            "negative_injection_enthalpy",
            -number(gas, "injection_enthalpy")?,
        ),
        ("outlet_enthalpy", number(gas, "outlet_enthalpy")?),
        ("ambient_pressure_volume_work", ambient),
        (
            "sampled_contact_damping",
            family_sum(families, "sampled_physical_damping")?,
        ),
        ("negative_support_kick_work", -kicks[4]),
        ("negative_wall_kick_work", -kicks[5]),
    ]);
    let differences = vector(&n["kick_drift_difference"], 6)?;
    let numerical_components = BTreeMap::from([
        (
            "gas_caloric_linearization",
            number(gas, "caloric_linearization_defect")?,
        ),
        (
            "gas_bulk_viscosity_work",
            (number(last, "gas_reported_work")? - number(last, "gas_pressure_work")?)
                - (number(first, "gas_reported_work")? - number(first, "gas_pressure_work")?),
        ),
        (
            "kick_drift_difference",
            sum(differences[..4].iter().copied()),
        ),
        (
            "pressure_coordinate_conversion",
            -number(p, "coordinate_drift_rounding_work")?,
        ),
        (
            "shell_coordinate_conversion",
            -number(s, "coordinate_drift_rounding_work")?,
        ),
        (
            "contact_coordinate_conversion",
            -family_sum(families, "coordinate_drift_rounding_work")?,
        ),
        (
            "pressure_spatial_lumping",
            number(&p["components"], "spatial_lumping_defect")?,
        ),
        (
            "pressure_explicit_time",
            number(&p["components"], "explicit_time_quadrature_defect")?,
        ),
        ("gas_pressure_lag", number(p, "pressure_time_lag_defect")?),
        ("volume_reduction", number(p, "volume_reduction_work")?),
        ("shell_force_lag", number(s, "explicit_force_lag")?),
        (
            "shell_coordinate_work",
            number(s, "coordinate_drift_rounding_work")?,
        ),
        (
            "shell_stress_quadrature",
            number(terms, "material_quadrature")?,
        ),
        ("shell_geometry", number(terms, "geometry_defect")?),
        (
            "shell_hourglass_frame",
            number(terms, "hourglass_frame_defect")?,
        ),
        (
            "shell_reporting_reduction",
            number(s, "reporting_reduction_difference")?,
        ),
        (
            "contact_damping_sampling",
            family_sum(families, "damping_sampling_defect")?,
        ),
        (
            "contact_radial_quadrature",
            family_sum(families, "radial_time_quadrature_defect")?,
        ),
        (
            "contact_geometry_search",
            family_sum(families, "geometry_search_energy_change")?,
        ),
        (
            "contact_energy_rounding",
            family_sum(families, "source_energy_rounding_change")?,
        ),
        ("subcycle_ambient_volume_offset", ambient_offset),
        (
            "gas_species_mass_roundoff_work",
            number(gas, "species_mass_roundoff_work")?,
        ),
        (
            "gas_thermal_arithmetic_work",
            number(gas, "thermal_arithmetic_work")?,
        ),
    ]);
    let raw = sum(physical_terms.values().copied());
    let numerical = sum(numerical_components.values().copied());
    let residual = (raw - numerical).abs();
    maximum(residual, ABSOLUTE, "whole coupled work")?;
    Ok(Audit {
        raw_reported_physical_balance: raw,
        independently_accounted_numerical_work: numerical,
        absolute_accounted_residual: residual,
        absolute_tolerance: ABSOLUTE,
        physical_terms,
        numerical_components,
        full_case_qualified: false,
        physical_work_certified: false,
    })
}
