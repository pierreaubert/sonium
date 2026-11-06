//! Strict retained Studio configuration review without scientific lowering.

// Rust guideline compliant 2026-10-09

use serde_json::Value;

/// Configurations contain controls and paths, not embedded scientific artifacts.
pub const MAX_CONFIG_BYTES: usize = 1024 * 1024;
/// Existing Python dataclass defaults, retained for omitted version-one controls.
pub const DEFAULT_JSON: &str = include_str!("studio_defaults.json");
const LARGE_SIGNAL_JSON: &str = include_str!("studio_large_signal_defaults.json");

/// One fully qualified setting retained for migration review.
#[derive(Debug, Clone)]
pub struct Setting {
    pub path: String,
    pub value: Value,
    pub role: &'static str,
    pub unit: &'static str,
}

/// Complete effective values and the classification of every retained leaf.
#[derive(Debug, Clone)]
pub struct Config {
    pub effective: Value,
    pub settings: Vec<Setting>,
}

fn merge(default: &Value, incoming: &Value, path: &str) -> Result<Value, String> {
    if let Some(object) = default.as_object() {
        let given = incoming
            .as_object()
            .ok_or_else(|| format!("{path}: expected an object"))?;
        if let Some(key) = given.keys().find(|key| !object.contains_key(*key)) {
            return Err(format!("{path}.{key}: unknown Studio setting"));
        }
        let mut result = object.clone();
        for (key, value) in given {
            let full = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            let old = &object[key];
            let next = if full == "whole_speaker.large_signal" && !value.is_null() {
                merge(
                    &serde_json::from_str::<Value>(LARGE_SIGNAL_JSON).map_err(|e| e.to_string())?,
                    value,
                    &full,
                )?
            } else if full == "whole_speaker.resolved_geometry" && !value.is_null() {
                let geometry: crate::whole_geometry::Geometry =
                    serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                geometry.validate()?;
                value.clone()
            } else {
                merge(old, value, &full)?
            };
            result.insert(key.clone(), next);
        }
        Ok(result.into())
    } else {
        let optional_string = matches!(
            path,
            "gpui_toolkit_root"
                | "whole_speaker.driver_model_path"
                | "whole_speaker.calibration_data_path"
                | "whole_speaker.calibration_tolerances_path"
                | "whole_speaker.executable_path"
                | "whole_speaker.motor_completion_input_path"
                | "whole_speaker.port_noise_input_path"
                | "remote.identity_file"
        );
        let valid = if optional_string {
            incoming.is_null() || incoming.is_string()
        } else if default.is_boolean() {
            incoming.is_boolean()
        } else if default.is_string() {
            incoming.is_string()
        } else if default.is_array() {
            incoming.is_array()
        } else if default.is_number() {
            incoming.is_number()
        } else {
            incoming.is_null() || incoming.is_number()
        };
        if !valid {
            return Err(format!("{path}: incompatible Studio setting type"));
        }
        Ok(incoming.clone())
    }
}

fn positive(values: &Value, path: &str, integer: bool) -> Result<(), String> {
    let value = path
        .split('.')
        .try_fold(values, |v, k| v.get(k))
        .ok_or_else(|| format!("{path}: missing value"))?;
    if value.as_f64().is_none_or(|v| !v.is_finite() || v <= 0.)
        || (integer && value.as_u64().is_none())
    {
        return Err(format!(
            "{path}: expected a finite positive {}",
            if integer { "integer" } else { "number" }
        ));
    }
    Ok(())
}

impl Config {
    /// Parse all controls, preserving original defaults and refusing unknown settings.
    ///
    /// No paths are resolved, files read, commands run or scientific models inferred.
    ///
    /// # Errors
    /// Rejects unsupported versions/kinds, unknown fields, wrong types and invalid active controls.
    pub fn parse(source: &str) -> Result<Self, String> {
        if source.len() > MAX_CONFIG_BYTES {
            return Err("Studio config exceeds1 MiB".into());
        }
        let input: Value = serde_json::from_str(source).map_err(|e| e.to_string())?;
        let mut defaults: Value = serde_json::from_str(DEFAULT_JSON).map_err(|e| e.to_string())?;
        // An opt-in extension leaves historical effective values/import review unchanged.
        if input["whole_speaker"].get("spatial_source").is_some() {
            defaults["whole_speaker"]["spatial_source"] = "legacy_p1".into();
        }
        if input["whole_speaker"].get("spatial_only").is_some() {
            defaults["whole_speaker"]["spatial_only"] = false.into();
        }
        let v = merge(&defaults, &input, "")?;
        if v["schema_version"] != 1
            || !matches!(v["study"].as_str(), Some("product_bem" | "whole_speaker"))
            || !matches!(v["execution"].as_str(), Some("local" | "remote"))
            || v["name"].as_str().is_none_or(|s| s.trim().is_empty())
        {
            return Err("Unsupported Studio version, study, execution mode or blank name".into());
        }
        if v["study"] == "product_bem" {
            for field in [
                "frequency_start_hz",
                "frequency_end_hz",
                "evaluation_distance_m",
            ] {
                positive(&v, &format!("product_bem.{field}"), false)?;
            }
            positive(&v, "product_bem.frequency_points", true)?;
            if v["product_bem"]["frequency_end_hz"].as_f64()
                < v["product_bem"]["frequency_start_hz"].as_f64()
                || v["product_bem"]["model_path"]
                    .as_str()
                    .is_none_or(|s| s.trim().is_empty())
            {
                return Err("Invalid Studio product BEM frequency bounds/model path".into());
            }
            for field in ["max_iterations", "hmatrix_threshold"] {
                positive(&v, &format!("product_bem.solver.{field}"), true)?;
            }
            positive(&v, "product_bem.solver.tolerance", false)?;
            if !v["product_bem"]["solver"]["max_frequency_lanes"].is_null() {
                positive(&v, "product_bem.solver.max_frequency_lanes", true)?;
            }
            if !v["product_bem"]["field_map_frequency_hz"].is_null() {
                for field in [
                    "field_map_frequency_hz",
                    "field_map_extent_m",
                    "field_map_resolution_m",
                ] {
                    positive(&v, &format!("product_bem.{field}"), false)?;
                }
            }
        } else {
            let frequencies = v["whole_speaker"]["frequencies_hz"]
                .as_array()
                .ok_or("Missing Studio frequencies")?;
            let mut previous = 0.;
            if frequencies.is_empty() {
                return Err("Studio frequencies must not be empty".into());
            }
            for f in frequencies {
                let f = f
                    .as_f64()
                    .filter(|f| f.is_finite() && *f > previous)
                    .ok_or("Studio frequencies must increase and be positive")?;
                previous = f;
            }
            positive(&v, "whole_speaker.voltage_rms_v", false)?;
            if let Some(value) = v["whole_speaker"].get("spatial_source") {
                let policy: crate::spatial_source::Policy =
                    serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                if !policy.is_legacy() && v["whole_speaker"]["spatial_reference"] != true {
                    return Err(
                        "Consistent structural source requires the explicit spatial companion"
                            .into(),
                    );
                }
            }
            if !v["whole_speaker"]["acoustic_cells_per_interval"].is_null() {
                let cells = v["whole_speaker"]["acoustic_cells_per_interval"]
                    .as_u64()
                    .ok_or("Acoustic interval cells must be an integer")?;
                if !(2..=128).contains(&cells) {
                    return Err("Acoustic interval cells must lie in 2..=128".into());
                }
            }
            for (field, minimum, maximum) in [
                ("structural_radial_cells", 5, 128),
                ("structural_axial_cells", 1, 32),
            ] {
                let value = &v["whole_speaker"][field];
                if !value.is_null()
                    && value
                        .as_u64()
                        .is_none_or(|n| !(minimum..=maximum).contains(&n))
                {
                    return Err(format!("Invalid structural mesh count: {field}"));
                }
            }
            for field in [
                "executable_path",
                "motor_completion_input_path",
                "port_noise_input_path",
            ] {
                if let Some(path) = v["whole_speaker"][field].as_str()
                    && (path.trim().is_empty() || path.contains(['\n', '\0']))
                {
                    return Err(format!("whole_speaker.{field}: invalid path"));
                }
            }
            for field in [
                "minimum_impedance_ohm",
                "maximum_excursion_m",
                "pml_reference_hz",
            ] {
                if !v["whole_speaker"][field].is_null() {
                    positive(&v, &format!("whole_speaker.{field}"), false)?;
                }
            }
            let provided = |key: &str| {
                v["whole_speaker"][key]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            };
            if provided("driver_model_path") != provided("calibration_data_path")
                || (provided("calibration_tolerances_path") && !provided("driver_model_path"))
            {
                return Err("Studio calibration inputs must be paired".into());
            }
            if !v["whole_speaker"]["large_signal"].is_null() {
                let signal = &v["whole_speaker"]["large_signal"];
                if signal["schema_version"] != 1 {
                    return Err("Unsupported Studio large-signal version".into());
                }
                for field in ["frequency_hz", "duration_s"] {
                    positive(&v, &format!("whole_speaker.large_signal.{field}"), false)?;
                }
                positive(&v, "whole_speaker.large_signal.samples_per_period", true)?;
                let frequency = signal["frequency_hz"].as_f64().ok_or("Missing frequency")?;
                let samples = signal["samples_per_period"]
                    .as_u64()
                    .ok_or("Missing samples")?;
                if samples < 32
                    || signal["duration_s"].as_f64().ok_or("Missing duration")? * frequency < 2.
                {
                    return Err("Studio large-signal duration/sampling is insufficient".into());
                }
                let mut previous = 0.;
                let voltages = signal["voltages_rms_v"]
                    .as_array()
                    .ok_or("Missing drive levels")?;
                if voltages.is_empty() {
                    return Err("Empty Studio drive levels".into());
                }
                for value in voltages {
                    previous = value
                        .as_f64()
                        .filter(|v| v.is_finite() && *v > previous)
                        .ok_or("Studio drive levels must increase and be positive")?;
                }
                for key in ["port_loss_coefficient", "secondary_voltage_ratio"] {
                    if signal[key]
                        .as_f64()
                        .is_none_or(|v| !v.is_finite() || v < 0.)
                    {
                        return Err(format!("Studio {key} must be nonnegative"));
                    }
                }
                if !signal["secondary_frequency_hz"].is_null() {
                    positive(
                        &v,
                        "whole_speaker.large_signal.secondary_frequency_hz",
                        false,
                    )?;
                    let secondary = signal["secondary_frequency_hz"]
                        .as_f64()
                        .ok_or("Missing secondary frequency")?;
                    if secondary == frequency || secondary >= 0.5 * frequency * samples as f64 {
                        return Err(
                            "Studio secondary frequency violates original sampling constraints"
                                .into(),
                        );
                    }
                }
            }
        }
        if v["execution"] == "remote" {
            let remote = &v["remote"];
            positive(&v, "remote.port", true)?;
            if remote["port"].as_u64().is_none_or(|n| n > 65535)
                || remote["host"].as_str().is_none_or(|s| s.trim().is_empty())
                || remote["workdir"]
                    .as_str()
                    .is_none_or(|s| !s.starts_with('/') || s.contains(['\n', '\0']))
                || remote["python"]
                    .as_str()
                    .is_none_or(|s| s.trim().is_empty() || s.contains(['\n', '\0']))
            {
                return Err("Invalid Studio remote endpoint".into());
            }
        }
        let mut settings = Vec::new();
        flatten(
            &v,
            "",
            v["study"].as_str().ok_or("Missing study")?,
            &mut settings,
        );
        Ok(Self {
            effective: v,
            settings,
        })
    }
}

fn flatten(value: &Value, path: &str, active: &str, rows: &mut Vec<Setting>) {
    if let Some(object) = value.as_object() {
        for (key, value) in object {
            let path = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            flatten(value, &path, active, rows);
        }
    } else {
        let role = if path == "name" {
            "mapped · project label"
        } else if path == "study" {
            "mapped · disabled study identity"
        } else if path.starts_with(active) {
            "retained-only · active study"
        } else if path.starts_with("product_bem.") || path.starts_with("whole_speaker.") {
            "retained-only · inactive study"
        } else {
            "retained-only · execution/workspace"
        };
        let unit = if path.ends_with("_hz") {
            "Hz"
        } else if path.ends_with("_m") {
            "m"
        } else if path.ends_with("_ohm") {
            "Ω"
        } else if path.ends_with("_v") {
            "V RMS"
        } else if path.ends_with("_s") {
            "s"
        } else {
            "as recorded"
        };
        rows.push(Setting {
            path: path.into(),
            value: value.clone(),
            role,
            unit,
        });
    }
}
