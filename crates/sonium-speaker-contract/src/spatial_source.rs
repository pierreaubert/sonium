//! Explicit structural interpolation and coil-force policies for resolved companions.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Executed source policy; degree changes never silently change the force model.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    /// Historical linear source with its original nodal motor-force approximation.
    #[default]
    LegacyP1,
    /// Linear source with consistently integrated uniform marked-coil volume force.
    ConsistentP1,
    /// Quadratic source with the same consistent force density as ConsistentP1.
    ConsistentP2,
}
impl Policy {
    /// Whether historical default request/output bytes can omit this policy.
    pub fn is_legacy(&self) -> bool {
        *self == Self::LegacyP1
    }
    /// Actual structural Lagrange degree.
    pub fn degree(self) -> usize {
        if self == Self::ConsistentP2 { 2 } else { 1 }
    }
    /// Distributed and comparison motions for this executed interpolation degree.
    pub fn motions(self) -> [crate::spatial_reference::Motion; 2] {
        use crate::spatial_reference::Motion;
        [
            if self.degree() == 2 {
                Motion::DistributedP2
            } else {
                Motion::DistributedP1
            },
            Motion::FaceAverage,
        ]
    }
    /// Stable command-line and serialized policy spelling.
    pub fn argument(self) -> &'static str {
        match self {
            Self::LegacyP1 => "legacy_p1",
            Self::ConsistentP1 => "consistent_p1",
            Self::ConsistentP2 => "consistent_p2",
        }
    }
    /// Human-readable executed degree and force distribution.
    pub fn label(self) -> &'static str {
        match self {
            Self::LegacyP1 => "P1 · legacy nodal coil force",
            Self::ConsistentP1 => "P1 · consistent marked-coil volume force",
            Self::ConsistentP2 => "P2 · consistent marked-coil volume force",
        }
    }
}

/// Actual original source ownership bound to the canonical companion report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub policy: Policy,
    pub degree: usize,
    pub geometry_nodes: usize,
    pub geometry_sha256: String,
    pub interpolation_nodes: usize,
    pub cells: usize,
    pub source_file: String,
    pub source_sha256: String,
}
impl Source {
    /// Validate actual degree/counts and bind the original source-file digest.
    ///
    /// # Errors
    /// Rejects legacy relabeling, unsupported topology, empty counts or absent/changed bytes.
    pub fn validate(&self, files: &[crate::studio_whole::File]) -> Result<(), String> {
        if self.policy.is_legacy()
            || self.degree != self.policy.degree()
            || self.geometry_nodes < 3
            || self.interpolation_nodes < self.geometry_nodes
            || self.interpolation_nodes > 25_000
            || self.cells == 0
            || self.source_file != "spatial-source.json"
            || self.geometry_sha256.len() != 64
            || !self
                .geometry_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || self.source_sha256.len() != 64
            || !self
                .source_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || (self.degree == 1 && self.geometry_nodes != self.interpolation_nodes)
            || !files
                .iter()
                .any(|f| f.name == self.source_file && f.sha256 == self.source_sha256)
        {
            return Err("Executed spatial source degree/force/ownership binding differs".into());
        }
        Ok(())
    }
}

/// Recheck original source/equations, continuous bounds and all exported field components.
///
/// Legacy reports retain their historical validation path. Consistent sources
/// require exact retained source and equation hashes, strict original equation
/// residuals, complete original interpolation ownership, recomputed bounds and
/// field samples matching the original solved state. This does not authenticate
/// a producer or establish PDE/material/hardware accuracy.
///
/// # Errors
/// Rejects changed/mixed originals, substituted topology/fields, forged bounds,
/// invalid source policy and bounded-read failures.
pub fn verify(
    report: &crate::spatial_reference::Report,
    files: &[crate::studio_whole::File],
    mut read: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    use crate::{
        field_peak_archive::{Archive, Case, MAX_BYTES, Origin},
        studio_field::{Frame, FrameRef, Mode},
    };
    use sha2::{Digest, Sha256};
    let Some(source) = &report.source else {
        return Ok(());
    };
    source.validate(files)?;
    let frequencies = report
        .points
        .iter()
        .step_by(2)
        .map(|p| p.frequency_hz)
        .collect::<Vec<_>>();
    report.validate(&frequencies, report.voltage_rms_v, files)?;
    let digest = |raw: &[u8]| format!("{:x}", Sha256::digest(raw));
    let mut checked = |name: &str, limit: usize| -> Result<Vec<u8>, String> {
        let original = read(name, limit)?;
        let member = files
            .iter()
            .find(|f| f.name == name)
            .ok_or("Original field inventory member missing")?;
        if original.len() > limit
            || original.len() as u64 != member.bytes
            || digest(&original) != member.sha256
        {
            return Err("Original field inventory bytes changed".into());
        }
        Ok(original)
    };
    let original = checked(&source.source_file, MAX_BYTES)?;
    if digest(&original) != source.source_sha256 {
        return Err("Original consistent source changed".into());
    }
    let original = String::from_utf8(original).map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&original).map_err(|e| e.to_string())?;
    let coordinates: Vec<[f64; 3]> =
        serde_json::from_value(value["dof_coordinates"].clone()).map_err(|e| e.to_string())?;
    let cells: Vec<Vec<usize>> =
        serde_json::from_value(value["interpolation_cells"].clone()).map_err(|e| e.to_string())?;
    let regions: Vec<i32> = value["mesh"]["elements"]
        .as_array()
        .ok_or("Original source cells missing")?
        .iter()
        .map(|e| serde_json::from_value(e["marker"].clone()).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    if value["policy"] != serde_json::json!(source.policy)
        || value["degree"] != source.degree
        || value["mesh"]["nodes"]
            .as_array()
            .is_none_or(|nodes| nodes.len() != source.geometry_nodes)
        || coordinates.len() != source.interpolation_nodes
        || cells.len() != source.cells
    {
        return Err("Original source degree/force/ownership differs from report".into());
    }
    // Match the existing portable structural-mesh fingerprint, including
    // original geometry order, material markers and original corner IDs.
    let geometry: Vec<[f64; 3]> =
        serde_json::from_value(value["mesh"]["nodes"].clone()).map_err(|e| e.to_string())?;
    let elements: Vec<Vec<usize>> = value["mesh"]["elements"]
        .as_array()
        .ok_or("Original geometry cells missing")?
        .iter()
        .map(|e| serde_json::from_value(e["nodes"].clone()).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut geometry_hash = Sha256::new();
    geometry_hash.update(b"sonium-whole-structural-mesh-v1");
    geometry_hash.update((geometry.len() as u64).to_le_bytes());
    for p in geometry {
        for x in p {
            geometry_hash.update(x.to_le_bytes());
        }
    }
    geometry_hash.update((elements.len() as u64).to_le_bytes());
    for (cell, &marker) in elements.iter().zip(&regions) {
        geometry_hash.update((marker as u64).to_le_bytes());
        geometry_hash.update((cell.len() as u64).to_le_bytes());
        for &id in cell {
            geometry_hash.update((id as u64).to_le_bytes());
        }
    }
    if format!("{:x}", geometry_hash.finalize()) != source.geometry_sha256 {
        return Err("Original structural geometry fingerprint differs".into());
    }
    for (index, point) in report.points.iter().enumerate() {
        let raw = checked(&point.equations_file, MAX_BYTES)?;
        let member = files
            .iter()
            .find(|f| f.name == point.equations_file)
            .ok_or("Original equation inventory missing")?;
        if digest(&raw) != member.sha256 {
            return Err("Original equations changed".into());
        }
        let raw = String::from_utf8(raw).map_err(|e| e.to_string())?;
        let state: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let summary = &state["summary"];
        if summary["frequency_hz"] != point.frequency_hz
            || summary["motion"] != serde_json::json!(point.motion)
            || summary["degree"] != source.degree
            || summary["fluid_dofs"] != point.fluid_dofs
            || summary["solid_dofs"] != point.solid_dofs
            || summary["current_rms_a"] != serde_json::json!(point.current_rms_a)
            || state["acoustic_mesh_sha256"] != report.acoustic_mesh_sha256
            || state["voltage_rms_v"] != serde_json::json!([report.voltage_rms_v, 0.])
        {
            return Err("Original equation identity differs from source report".into());
        }
        let archive = Archive {
            schema_version: 1,
            cases: vec![Case {
                label: point.equations_file.clone(),
                policy: Default::default(),
                limit_m: f64::MAX,
                origin: Origin::Coupled {
                    source_json: original.clone(),
                    source_sha256: source.source_sha256.clone(),
                    equations_json: raw.clone(),
                    equations_sha256: member.sha256.clone(),
                },
            }],
        };
        let expected = archive.report()?;
        if point.continuous_peak.as_ref() != Some(&expected[0].bounds) {
            return Err("Saved continuous bounds differ from original field recomputation".into());
        }
        let x: Vec<[f64; 2]> =
            serde_json::from_value(state["x"].clone()).map_err(|e| e.to_string())?;
        let axial = x[point.fluid_dofs..point.fluid_dofs + point.solid_dofs]
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .collect::<Vec<_>>();
        let operating = crate::spatial_operating::Operating::from_state(
            report.voltage_rms_v,
            point.current_rms_a,
            &axial,
        )?;
        if point.operating.as_ref() != Some(&operating) {
            return Err("Sampled operating state differs from original DOFs".into());
        }
        for domain in ["solid", "acoustic"] {
            let name = format!("{}-{domain}_{:04}.vtu", point.motion.stem(), index / 2);
            let bytes = checked(&name, crate::studio_field::MAX_VTU_BYTES)?;
            let metadata = checked(&format!("{name}.json"), 1024 * 1024)?;
            let frame = Frame::decode(
                FrameRef {
                    name,
                    frequency_hz: Some(point.frequency_hz),
                },
                &bytes,
                &metadata,
            )?;
            if domain == "solid" {
                if frame.positions != coordinates
                    || frame.cells
                        != cells
                            .iter()
                            .map(|c| c.iter().map(|&i| i as u32).collect())
                            .collect::<Vec<Vec<u32>>>()
                    || frame.regions != regions
                {
                    return Err(
                        "Original solid field geometry/ownership differs from source".into(),
                    );
                }
                for (field_name, velocity) in [("displacement", false), ("velocity", true)] {
                    let field = frame
                        .fields
                        .iter()
                        .position(|f| f.name == field_name && f.vector() && f.complex())
                        .ok_or("Original solid vectors missing")?;
                    if frame.storage(field) != "Float64" {
                        return Err("Consistent source field precision differs".into());
                    }
                    for component in 0..3 {
                        for mode in [Mode::Real, Mode::Imaginary] {
                            let values = frame.values(field, mode, Some(component), 0.)?;
                            for (i, &got) in values.iter().enumerate() {
                                let u = if component == 1 {
                                    [0.; 2]
                                } else {
                                    x[point.fluid_dofs + 2 * i + usize::from(component == 2)]
                                };
                                let u = if velocity {
                                    let w = std::f64::consts::TAU * point.frequency_hz;
                                    [-w * u[1], w * u[0]]
                                } else {
                                    u
                                };
                                if got != u[usize::from(mode == Mode::Imaginary)] {
                                    return Err("Original solid vector differs from solved interpolation DOF".into());
                                }
                            }
                        }
                    }
                }
            } else {
                if frame.positions.len() != point.fluid_dofs {
                    return Err("Original pressure field size differs".into());
                }
                let field = frame
                    .fields
                    .iter()
                    .position(|f| f.name == "acoustic_pressure" && !f.vector() && f.complex())
                    .ok_or("Original pressure missing")?;
                if frame.storage(field) != "Float64" {
                    return Err("Consistent pressure precision differs".into());
                }
                for mode in [Mode::Real, Mode::Imaginary] {
                    let values = frame.values(field, mode, None, 0.)?;
                    if values
                        .iter()
                        .zip(&x)
                        .any(|(&got, p)| got != p[usize::from(mode == Mode::Imaginary)])
                    {
                        return Err("Original pressure differs from solved DOF".into());
                    }
                }
            }
        }
    }
    Ok(())
}
