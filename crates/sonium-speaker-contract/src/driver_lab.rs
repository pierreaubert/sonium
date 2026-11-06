//! Dedicated Driver Lab reader and original bounded study catalog.

// Rust guideline compliant 2026-02-21

use crate::lab::{App, Field, Project, Study};

pub(crate) fn number(key: &str, label: &str, value: f64, min: f64, max: f64) -> Field {
    Field {
        key: key.into(),
        label: label.into(),
        initial: value.to_string(),
        min,
        max,
        integer: false,
        choices: Vec::new(),
    }
}
pub(crate) fn integer(key: &str, label: &str, value: usize, min: usize, max: usize) -> Field {
    let mut f = number(key, label, value as f64, min as f64, max as f64);
    f.integer = true;
    f
}
pub(crate) fn choice(key: &str, label: &str, choices: &[&str]) -> Field {
    Field {
        key: key.into(),
        label: label.into(),
        initial: choices[0].into(),
        min: 0.0,
        max: 0.0,
        integer: false,
        choices: choices.iter().map(|s| (*s).into()).collect(),
    }
}
pub(crate) fn study(id: &str, title: &str, description: &str, fields: Vec<Field>) -> Study {
    Study {
        id: id.into(),
        title: title.into(),
        description: description.into(),
        fields,
    }
}

/// Returns the original Driver Lab study definitions and admission limits.
#[must_use]
pub fn catalog() -> App {
    let common = vec![
        number("voltage", "Input drive (V RMS)", 1.0, 0.001, 10.0),
        number(
            "radius",
            "Effective diaphragm radius (m)",
            0.065,
            0.01,
            0.15,
        ),
        number("re", "Coil Re (ohm)", 6.0, 0.5, 30.0),
        number("le", "Coil Le (H)", 0.0005, 0.0, 0.01),
        number("bl", "Force factor BL (T m)", 6.0, 0.5, 30.0),
        number("mass", "Moving mass (kg)", 0.014, 0.001, 0.1),
        number("cms", "Compliance (m/N)", 0.0005, 0.00001, 0.01),
        number("rms", "Mechanical loss (N s/m)", 1.0, 0.01, 10.0),
        number("min_hz", "Sweep start (Hz)", 20.0, 10.0, 1000.0),
        number("max_hz", "Sweep end (Hz)", 3000.0, 100.0, 10000.0),
        integer("points", "Frequency samples", 32, 8, 128),
        choice(
            "enclosure",
            "Rear enclosure",
            &["free_air", "sealed", "vented"],
        ),
        number("volume_l", "Net chamber volume (litres)", 12.0, 0.1, 100.0),
    ];
    let mut studies = vec![study(
        "linear",
        "Small signal",
        "Native RMS electromechanical model with analytical baffled-piston radiation and lumped enclosure loading.",
        common,
    )];
    let common = studies[0].fields.clone();
    let mut thermal = common.clone();
    thermal.push(number(
        "thermal_resistance",
        "Coil thermal resistance (K/W)",
        3.0,
        0.1,
        20.0,
    ));
    studies.push(study(
        "thermal",
        "Thermal compression",
        "Steady-state coil heating with iterated copper resistance and passive-load power balance.",
        thermal,
    ));
    let mut nonlinear = common;
    nonlinear.retain(|f| !["min_hz", "max_hz", "points"].contains(&f.key.as_str()));
    nonlinear.extend([
        number("tone", "Excitation tone (Hz)", 80.0, 30.0, 300.0),
        number("bl_drop", "BL drop at 5 mm (fraction)", 0.25, 0.0, 0.5),
        number("cubic", "Cubic suspension (N/m³)", 2e8, 0.0, 1e9),
    ]);
    studies.push(study("nonlinear", "Nonlinear transient", "Native lumped transient driver/enclosure model with displacement THD; waveform represents the solved circuit, not spatial port CFD.", nonlinear));
    App {
        simulator: "driver".into(),
        title: "Driver Lab".into(),
        description: "Electromechanical driver, enclosure and large-signal studies".into(),
        studies,
    }
}

/// Return Workbench studies while preserving the original catalog separately.
#[must_use]
pub fn workbench_catalog() -> App {
    let mut catalog = catalog();
    catalog.studies.push(crate::dual_coil_lab::definition());
    catalog
}

/// Validate original and extended Driver Lab domains, including sweep ordering.
///
/// # Errors
/// Rejects other simulators, unsupported schemas/backends/studies, unknown or
/// missing parameters, invalid bounds, and reversed sweep endpoints.
pub fn validate(project: &Project) -> Result<(), String> {
    workbench_catalog().validate(project)?;
    if project.study == "dual_coil" {
        crate::dual_coil_lab::validate(project)?;
    }
    if project.parameters.contains_key("min_hz")
        && project.parameters["min_hz"]
            .parse::<f64>()
            .map_err(|e| e.to_string())?
            >= project.parameters["max_hz"]
                .parse::<f64>()
                .map_err(|e| e.to_string())?
    {
        return Err("Sweep start must be lower than sweep end".into());
    }
    Ok(())
}

/// Reads an original Driver Lab project without inserting scientific defaults.
///
/// # Errors
/// Rejects malformed JSON, unknown fields, and unsupported or invalid settings.
pub fn read(source: &str) -> Result<Project, String> {
    let project: Project = serde_json::from_str(source).map_err(|e| e.to_string())?;
    validate(&project)?;
    Ok(project)
}
