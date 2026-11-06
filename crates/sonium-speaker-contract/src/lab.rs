//! Original Lab wire contracts shared by the native clients and workers.
//!
//! These are preserved migration payloads, not alternative physical products.

// Rust guideline compliant 2026-02-21
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Portable project payload from the original Lab protocol.
pub struct Project {
    /// Original schema version value, retained without conversion.
    pub schema_version: u32,
    /// Original simulator value, retained without conversion.
    pub simulator: String,
    /// Original study value, retained without conversion.
    pub study: String,
    /// Original name value, retained without conversion.
    pub name: String,
    /// Original cpu threads value, retained without conversion.
    pub cpu_threads: usize,
    /// Original backend value, retained without conversion.
    pub backend: String,
    /// Original parameters value, retained without conversion.
    pub parameters: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable field payload from the original Lab protocol.
pub struct Field {
    /// Original key value, retained without conversion.
    pub key: String,
    /// Original label value, retained without conversion.
    pub label: String,
    /// Original initial value, retained without conversion.
    pub initial: String,
    /// Original min value, retained without conversion.
    pub min: f64,
    /// Original max value, retained without conversion.
    pub max: f64,
    /// Original integer value, retained without conversion.
    pub integer: bool,
    /// Original choices value, retained without conversion.
    pub choices: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable study payload from the original Lab protocol.
pub struct Study {
    /// Original id value, retained without conversion.
    pub id: String,
    /// Original title value, retained without conversion.
    pub title: String,
    /// Original description value, retained without conversion.
    pub description: String,
    /// Original fields value, retained without conversion.
    pub fields: Vec<Field>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable app payload from the original Lab protocol.
pub struct App {
    /// Original simulator value, retained without conversion.
    pub simulator: String,
    /// Original title value, retained without conversion.
    pub title: String,
    /// Original description value, retained without conversion.
    pub description: String,
    /// Original studies value, retained without conversion.
    pub studies: Vec<Study>,
}

impl App {
    /// Builds the selected study with its original catalog defaults.
    ///
    /// # Panics
    /// Panics if `study_index` is outside this catalog.
    pub fn project(&self, study_index: usize) -> Project {
        let study = &self.studies[study_index];
        Project {
            schema_version: 1,
            simulator: self.simulator.clone(),
            study: study.id.clone(),
            name: study.title.clone(),
            cpu_threads: 4,
            backend: "cpu".into(),
            parameters: study
                .fields
                .iter()
                .map(|f| (f.key.clone(), f.initial.clone()))
                .collect(),
        }
    }

    /// Validates the original protocol and scientific display envelope.
    ///
    /// # Errors
    /// Rejects missing, unsupported, malformed, or out-of-domain input.
    pub fn validate(&self, project: &Project) -> Result<(), String> {
        if project.schema_version != 1 || project.simulator != self.simulator {
            return Err("Project belongs to another simulator or schema".into());
        }
        if project.name.trim().is_empty() || project.name.len() > 120 {
            return Err("Project name must contain 1–120 bytes".into());
        }
        if project.backend != "cpu" {
            return Err("This study admits native CPU solving; WebGPU renders the views".into());
        }
        if !(1..=32).contains(&project.cpu_threads) {
            return Err("CPU thread budget must be between 1 and 32".into());
        }
        let study = self
            .studies
            .iter()
            .find(|s| s.id == project.study)
            .ok_or("Unknown study")?;
        if project.parameters.len() != study.fields.len() {
            return Err("Project parameters do not match this study".into());
        }
        for field in &study.fields {
            let value = project
                .parameters
                .get(&field.key)
                .ok_or_else(|| format!("Missing {}", field.label))?;
            if !field.choices.is_empty() {
                if !field.choices.contains(value) {
                    return Err(format!(
                        "{} must be one of {}",
                        field.label,
                        field.choices.join(", ")
                    ));
                }
            } else {
                let number: f64 = value
                    .parse()
                    .map_err(|_| format!("{} must be numeric", field.label))?;
                if !number.is_finite()
                    || number < field.min
                    || number > field.max
                    || (field.integer && number.fract() != 0.0)
                {
                    return Err(format!(
                        "{} must be {}between {} and {}",
                        field.label,
                        if field.integer { "an integer " } else { "" },
                        field.min,
                        field.max
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Project {
    #[cfg(not(target_family = "wasm"))]
    /// Reads an original numeric parameter without changing its value.
    ///
    /// # Errors
    /// Rejects missing, unsupported, malformed, or out-of-domain input.
    pub fn number(&self, key: &str) -> Result<f64, String> {
        self.parameters
            .get(key)
            .ok_or_else(|| format!("Missing {key}"))?
            .parse()
            .map_err(|_| format!("Invalid {key}"))
    }
    #[cfg(not(target_family = "wasm"))]
    /// Reads an original text parameter without changing its value.
    ///
    /// # Errors
    /// Rejects missing, unsupported, malformed, or out-of-domain input.
    pub fn text(&self, key: &str) -> Result<&str, String> {
        self.parameters
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| format!("Missing {key}"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable mesh payload from the original Lab protocol.
pub struct Mesh {
    /// Original positions value, retained without conversion.
    pub positions: Vec<[f64; 3]>,
    /// Original triangles value, retained without conversion.
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable surface payload from the original Lab protocol.
pub struct Surface {
    /// Original name value, retained without conversion.
    pub name: String,
    /// Original mesh value, retained without conversion.
    pub mesh: Mesh,
    /// Original association value, retained without conversion.
    pub association: String,
    /// Original field name value, retained without conversion.
    pub field_name: String,
    /// Original field unit value, retained without conversion.
    pub field_unit: String,
    /// Original scalar frames value, retained without conversion.
    pub scalar_frames: Vec<Vec<f64>>,
    /// Original displacement value, retained without conversion.
    pub displacement: Vec<[f64; 3]>,
    /// Original view value, retained without conversion.
    pub view: String,
    /// Original description value, retained without conversion.
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable frame payload from the original Lab protocol.
pub struct Frame {
    /// Original label value, retained without conversion.
    pub label: String,
    /// Original value value, retained without conversion.
    pub value: f64,
    /// Original unit value, retained without conversion.
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable series payload from the original Lab protocol.
pub struct Series {
    /// Original name value, retained without conversion.
    pub name: String,
    /// Original values value, retained without conversion.
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable curve payload from the original Lab protocol.
pub struct Curve {
    /// Original title value, retained without conversion.
    pub title: String,
    /// Original x label value, retained without conversion.
    pub x_label: String,
    /// Original y label value, retained without conversion.
    pub y_label: String,
    /// Original log x value, retained without conversion.
    pub log_x: bool,
    /// Original x value, retained without conversion.
    pub x: Vec<f64>,
    /// Original series value, retained without conversion.
    pub series: Vec<Series>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable metric payload from the original Lab protocol.
pub struct Metric {
    /// Original label value, retained without conversion.
    pub label: String,
    /// Original value value, retained without conversion.
    pub value: f64,
    /// Original unit value, retained without conversion.
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Portable resultdata payload from the original Lab protocol.
pub struct ResultData {
    /// Original schema version value, retained without conversion.
    pub schema_version: u32,
    /// Original physics revision value, retained without conversion.
    pub physics_revision: u32,
    /// Original project value, retained without conversion.
    pub project: Project,
    /// Original actual backend value, retained without conversion.
    pub actual_backend: String,
    /// Original precision value, retained without conversion.
    pub precision: String,
    /// Original provenance value, retained without conversion.
    pub provenance: String,
    /// Original elapsed s value, retained without conversion.
    pub elapsed_s: f64,
    /// Original frames value, retained without conversion.
    pub frames: Vec<Frame>,
    /// Original surfaces value, retained without conversion.
    pub surfaces: Vec<Surface>,
    /// Original curves value, retained without conversion.
    pub curves: Vec<Curve>,
    /// Original metrics value, retained without conversion.
    pub metrics: Vec<Metric>,
    /// Original diagnostics value, retained without conversion.
    pub diagnostics: serde_json::Value,
}

impl ResultData {
    /// Validates the original protocol and scientific display envelope.
    ///
    /// # Errors
    /// Rejects missing, unsupported, malformed, or out-of-domain input.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || self.physics_revision == 0
            || self.actual_backend != self.project.backend
            || self.precision != "f64"
            || self.provenance.is_empty()
            || !self.elapsed_s.is_finite()
            || self.elapsed_s < 0.0
        {
            return Err("Invalid scientific result provenance".into());
        }
        if self.frames.is_empty()
            || self.surfaces.is_empty()
            || self.frames.iter().any(|f| !f.value.is_finite())
            || self.metrics.iter().any(|m| !m.value.is_finite())
        {
            return Err("Result is empty or contains non-finite diagnostics".into());
        }
        for surface in &self.surfaces {
            let count = match surface.association.as_str() {
                "node" => surface.mesh.positions.len(),
                "cell" => surface.mesh.triangles.len(),
                _ => return Err("Unknown field association".into()),
            };
            if count == 0
                || surface.mesh.triangles.is_empty()
                || surface.mesh.positions.len() > 200_000
                || surface.mesh.triangles.len() > 400_000
                || surface
                    .mesh
                    .positions
                    .iter()
                    .flatten()
                    .any(|v| !v.is_finite())
                || surface
                    .mesh
                    .triangles
                    .iter()
                    .flatten()
                    .any(|&i| i as usize >= surface.mesh.positions.len())
            {
                return Err("Invalid or oversized scientific mesh".into());
            }
            if surface.mesh.triangles.iter().any(|t| {
                let [a, b, c] = t.map(|i| surface.mesh.positions[i as usize]);
                let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let area = cross.iter().map(|x| x * x).sum::<f64>();
                !area.is_finite() || area <= 1e-30
            }) {
                return Err("Scientific mesh contains a degenerate triangle".into());
            }
            if surface.scalar_frames.len() != 1 && surface.scalar_frames.len() != self.frames.len()
            {
                return Err("Surface frames do not match result frames".into());
            }
            if surface
                .scalar_frames
                .iter()
                .any(|f| f.len() != count || f.iter().any(|x| !x.is_finite()))
            {
                return Err("Invalid scalar field samples".into());
            }
            if !surface.displacement.is_empty()
                && (surface.displacement.len() != surface.mesh.positions.len()
                    || surface
                        .displacement
                        .iter()
                        .flatten()
                        .any(|x| !x.is_finite()))
            {
                return Err("Invalid displacement samples".into());
            }
        }
        for curve in &self.curves {
            if curve.x.is_empty()
                || curve.series.is_empty()
                || curve
                    .x
                    .iter()
                    .any(|x| !x.is_finite() || (curve.log_x && *x <= 0.0))
                || curve.x.windows(2).any(|p| p[0] >= p[1])
                || curve.series.iter().any(|s| {
                    s.values.len() != curve.x.len() || s.values.iter().any(|x| !x.is_finite())
                })
            {
                return Err("Invalid response curve".into());
            }
        }
        Ok(())
    }
}
