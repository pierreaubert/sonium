//! Scientific control edits over frozen whole-speaker assets and original import evidence.

// Rust guideline compliant 2026-10-09

use super::{Request, Settings};
use serde::{Deserialize, Serialize};

/// Editable sweep controls; assets and auxiliary nonlinear inputs remain frozen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    #[serde(default)]
    pub spatial_only: bool,
    #[serde(
        default,
        skip_serializing_if = "crate::spatial_source::Policy::is_legacy"
    )]
    pub spatial_source: crate::spatial_source::Policy,
    #[serde(default)]
    pub resolved_geometry: crate::whole_geometry::Geometry,
    #[serde(default)]
    pub pml_reference_hz: Option<f64>,
    #[serde(default)]
    pub acoustic_cells_per_interval: Option<usize>,
    #[serde(default)]
    pub structural_radial_cells: Option<usize>,
    #[serde(default)]
    pub structural_axial_cells: Option<usize>,
    pub frequencies_hz: Vec<f64>,
    pub voltage_rms_v: f64,
    pub quick: bool,
    pub with_sector_3d: bool,
    pub acoustic_feedback: bool,
    pub spatial_reference: bool,
    pub minimum_impedance_ohm: Option<f64>,
    pub maximum_excursion_m: Option<f64>,
}

impl From<&Settings> for Controls {
    fn from(settings: &Settings) -> Self {
        Self {
            spatial_only: settings.spatial_only,
            spatial_source: settings.spatial_source,
            resolved_geometry: settings.resolved_geometry.clone().unwrap_or_default(),
            pml_reference_hz: settings.pml_reference_hz,
            acoustic_cells_per_interval: settings.acoustic_cells_per_interval,
            structural_radial_cells: settings.structural_radial_cells,
            structural_axial_cells: settings.structural_axial_cells,
            frequencies_hz: settings.frequencies_hz.clone(),
            voltage_rms_v: settings.voltage_rms_v,
            quick: settings.quick,
            with_sector_3d: settings.with_sector_3d,
            acoustic_feedback: settings.acoustic_feedback,
            spatial_reference: settings.spatial_reference,
            minimum_impedance_ohm: settings.minimum_impedance_ohm,
            maximum_excursion_m: settings.maximum_excursion_m,
        }
    }
}

impl Request {
    pub(crate) fn derives_from(&self, original_source: &str) -> bool {
        let Ok(controls) = self.controls() else {
            return false;
        };
        let mut original = self.clone();
        original.source_json = original_source.into();
        original.apply_controls(&controls).is_ok_and(|expected| {
            // serde_json feature unification can change map iteration order
            // between the app and worker. Compare the permitted JSON values;
            // the original import and request strings remain byte-exact data.
            match (
                serde_json::from_str::<serde_json::Value>(&expected.source_json),
                serde_json::from_str::<serde_json::Value>(&self.source_json),
            ) {
                (Ok(expected), Ok(current)) => expected == current,
                _ => false,
            }
        })
    }

    /// Read editable scientific controls from the validated effective Studio configuration.
    ///
    /// # Errors
    /// Rejects the same invalid intent, controls or asset bindings as `settings`.
    pub fn controls(&self) -> Result<Controls, String> {
        Ok(Controls::from(&self.settings()?))
    }

    /// Edit sweep controls while preserving frozen assets and unrelated configuration.
    ///
    /// Controls matching the original preserve exact original source bytes. Otherwise only
    /// changed leaves are written to the original JSON, preserving omitted defaults
    /// and inactive settings. The caller retains original import evidence separately.
    /// No paths are read or resolved and no scientific execution is performed.
    ///
    /// # Errors
    /// Rejects invalid original requests, nonfinite/invalid edited controls, or
    /// combined configurations refused by the existing Studio/native admission rules.
    pub fn with_controls(
        &self,
        controls: &Controls,
        original_source: &str,
    ) -> Result<Self, String> {
        if !self.derives_from(original_source) {
            return Err("Whole-speaker request does not derive from the retained original".into());
        }
        let mut original = self.clone();
        original.source_json = original_source.into();
        original.apply_controls(controls)
    }

    fn apply_controls(&self, controls: &Controls) -> Result<Self, String> {
        controls.resolved_geometry.validate()?;
        if controls
            .acoustic_cells_per_interval
            .is_some_and(|n| !(2..=128).contains(&n))
        {
            return Err("Acoustic interval cells must lie in 2..=128".into());
        }
        if controls
            .structural_radial_cells
            .is_some_and(|n| !(5..=128).contains(&n))
            || controls
                .structural_axial_cells
                .is_some_and(|n| !(1..=32).contains(&n))
        {
            return Err("Structural mesh counts exceed the supported source bounds".into());
        }
        let original = self.controls()?;
        if controls == &original {
            return Ok(self.clone());
        }
        // JSON serialization represents nonfinite floats as null; reject them
        // first so an optional limit cannot silently become disabled.
        if controls
            .pml_reference_hz
            .is_some_and(|v| !v.is_finite() || v <= 0.)
            || !controls.voltage_rms_v.is_finite()
            || controls.frequencies_hz.iter().any(|v| !v.is_finite())
            || controls
                .minimum_impedance_ohm
                .is_some_and(|v| !v.is_finite())
            || controls.maximum_excursion_m.is_some_and(|v| !v.is_finite())
        {
            return Err("Whole-speaker controls must be finite".into());
        }
        let mut old = serde_json::to_value(&original).map_err(|e| e.to_string())?;
        let mut changed = serde_json::to_value(controls).map_err(|e| e.to_string())?;
        // Preserve omission in stored legacy plans while allowing a real edit
        // from a consistent policy back to the original legacy policy.
        old["spatial_source"] = serde_json::json!(original.spatial_source);
        changed["spatial_source"] = serde_json::json!(controls.spatial_source);
        let mut source: serde_json::Value =
            serde_json::from_str(&self.source_json).map_err(|e| e.to_string())?;
        let root = source
            .as_object_mut()
            .ok_or("Studio config must be an object")?;
        let whole = root
            .entry("whole_speaker")
            .or_insert_with(|| serde_json::json!({}))
            .as_object_mut()
            .ok_or("Whole-speaker settings must be an object")?;
        for (key, value) in changed.as_object().ok_or("Invalid controls object")? {
            if old[key] != *value {
                whole.insert(key.clone(), value.clone());
            }
        }
        let mut result = self.clone();
        result.source_json = serde_json::to_string_pretty(&source).map_err(|e| e.to_string())?;
        if result.controls()? != *controls {
            return Err("Whole-speaker edited controls differ after validation".into());
        }
        Ok(result)
    }
}
