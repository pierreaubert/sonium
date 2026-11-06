//! Prepared surface geometry for native inspection, never a solved field.

// Rust guideline compliant 2026-02-21

use crate::radiation_result::RadiationGeometry;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Identified surface selection, independent of its display color.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewPart {
    /// Stable prefixed identity such as `driver/woofer` or `port/left-port`.
    pub id: String,
    /// Human-readable source/cabinet identity.
    pub label: String,
    /// Actual modeled source kind.
    pub kind: String,
}

/// Geometry prepared by a worker without an exterior field solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryPreview {
    /// True for boundaries of resolved interior fluid meshes; false for legacy previews.
    #[serde(default, skip_serializing_if = "is_false")]
    pub interior_fluid: bool,
    /// Preview contract version.
    pub schema_version: u32,
    /// SHA-256 of the exact scientific input bytes used by the worker command.
    pub input_hash: String,
    /// Actual supported model, not a physical-validation claim.
    pub model: String,
    /// Study selected by the viewer.
    pub requested_study_id: String,
    /// Geometry-producing study, possibly a radiation dependency of the selection.
    pub prepared_study_id: String,
    /// Exact solver-centered surface geometry, or the original rigid-piston mesh.
    pub geometry: RadiationGeometry,
    /// One named part index per triangle.
    pub part_index: Vec<usize>,
    /// Named selections, including cabinet walls when present.
    pub parts: Vec<PreviewPart>,
    /// Add this offset to mesh coordinates to recover the canonical product frame.
    /// Absent for standalone driver models with no assembly position.
    pub product_from_mesh_offset_m: Option<[f64; 3]>,
    /// Surface discretization frequency when wavelength-based meshing is used.
    pub mesh_frequency_hz: Option<f64>,
    /// Explicit model/geometry limits retained in the native view.
    pub assumptions: Vec<String>,
}

fn is_false(value: &bool) -> bool {
    !value
}

/// Pure geometric inspection metrics, independent of numerical convergence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInspection {
    /// Number of retained vertices.
    pub nodes: usize,
    /// Number of retained triangles.
    pub triangles: usize,
    /// Minimum and maximum solver-frame coordinates, in meters.
    pub bounds_m: [[f64; 3]; 2],
    /// Smallest positive planar triangle area, in square meters.
    pub minimum_triangle_area_m2: f64,
    /// Largest triangle edge length, in meters.
    pub maximum_edge_m: f64,
    /// Surface area per named selection, in square meters.
    pub part_area_m2: Vec<f64>,
}

impl GeometryPreview {
    /// Validates bounded geometry and measures its actual surface triangles.
    ///
    /// # Errors
    /// Rejects unsupported versions, missing identities/parts, invalid arrays,
    /// out-of-range connectivity and degenerate/nonfinite geometry.
    pub fn inspect(&self) -> Result<MeshInspection, String> {
        let mesh = &self.geometry;
        // These are the current canonical exterior worker's admitted budgets.
        if self.schema_version != 1
            || self.input_hash.len() != 64
            || !self.input_hash.bytes().all(|c| c.is_ascii_hexdigit())
            || self.requested_study_id.is_empty()
            || self.prepared_study_id.is_empty()
            || self.model.is_empty()
            || !(3..=60000).contains(&mesh.nodes_m.len())
            || !(1..=if self.interior_fluid { 100_000 } else { 20_000 })
                .contains(&mesh.triangles.len())
            || self.parts.is_empty()
            || self.parts.len() > 65
            || mesh.source_index.len() != mesh.triangles.len()
            || mesh
                .source_index
                .iter()
                .flatten()
                .any(|i| *i >= self.parts.len())
            || self.part_index.len() != mesh.triangles.len()
            || self
                .parts
                .iter()
                .any(|p| p.id.is_empty() || p.label.is_empty() || p.kind.is_empty())
            || self
                .parts
                .iter()
                .enumerate()
                .any(|(i, p)| self.parts[..i].iter().any(|q| q.id == p.id))
            || self
                .product_from_mesh_offset_m
                .is_some_and(|p| p.iter().any(|v| !v.is_finite()))
            || self
                .mesh_frequency_hz
                .is_some_and(|f| !f.is_finite() || f <= 0.0)
        {
            return Err("Unsupported or malformed geometry preview metadata/arrays".into());
        }
        let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        for p in &mesh.nodes_m {
            for i in 0..3 {
                if !p[i].is_finite() {
                    return Err("Preview has nonfinite vertex coordinates".into());
                }
                bounds[0][i] = bounds[0][i].min(p[i]);
                bounds[1][i] = bounds[1][i].max(p[i]);
            }
        }
        if (0..3).any(|i| !(bounds[1][i] - bounds[0][i]).is_finite()) {
            return Err("Preview coordinate span is not finite".into());
        }
        let mut areas = vec![0.; self.parts.len()];
        let mut minimum = f64::INFINITY;
        let mut maximum: f64 = 0.;
        for (i, t) in mesh.triangles.iter().enumerate() {
            if t.iter().any(|n| *n >= mesh.nodes_m.len()) || self.part_index[i] >= self.parts.len()
            {
                return Err("Preview triangle connectivity or named selection is invalid".into());
            }
            let [a, b, c] = t.map(|n| mesh.nodes_m[n]);
            let u: [f64; 3] = std::array::from_fn(|j| b[j] - a[j]);
            let v: [f64; 3] = std::array::from_fn(|j| c[j] - a[j]);
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !area.is_finite() || area <= 0. {
                return Err("Preview contains degenerate surface triangles".into());
            }
            minimum = minimum.min(area);
            areas[self.part_index[i]] += area;
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let edge = (0..3).map(|j| (b[j] - a[j]).powi(2)).sum::<f64>().sqrt();
                if !edge.is_finite() {
                    return Err("Preview edge length is not finite".into());
                }
                maximum = maximum.max(edge);
            }
        }
        if areas.iter().any(|a| !a.is_finite() || *a <= 0.) {
            return Err("Preview has an empty named selection".into());
        }
        Ok(MeshInspection {
            nodes: mesh.nodes_m.len(),
            triangles: mesh.triangles.len(),
            bounds_m: bounds,
            minimum_triangle_area_m2: minimum,
            maximum_edge_m: maximum,
            part_area_m2: areas,
        })
    }

    /// Returns a stable mesh/selection fingerprint for retained native scenes.
    ///
    /// Drive or field changes need not reset the camera when geometry is identical.
    ///
    /// # Errors
    /// Returns malformed-geometry or serialization failures.
    pub fn geometry_hash(&self) -> Result<String, String> {
        self.inspect()?;
        let bytes = if self.interior_fluid {
            serde_json::to_vec(&(
                "interior-fluid",
                &self.geometry,
                &self.part_index,
                &self.parts,
            ))
        } else {
            // Retain exact legacy fingerprints for existing exterior/driver scenes.
            serde_json::to_vec(&(&self.geometry, &self.part_index, &self.parts))
        }
        .map_err(|e| e.to_string())?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}
