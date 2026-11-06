//! Portable original fields and recomputed continuous-excursion evidence.
//!
//! Analytical fixtures stay distinct from saved coupled-engine records. SHA-256
//! binds retained bytes and detects changes; it does not authenticate a producer
//! or qualify the physical model. Saved bounds are never trusted as inputs.

// Rust guideline compliant 2026-10-09

use crate::field_peak::{Bounds, Policy, Verdict, bound};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum admitted UTF-8 archive size, including embedded original equations.
pub const MAX_BYTES: usize = 96 * 1024 * 1024;
/// Maximum cases in one bounded evidence document.
pub const MAX_CASES: usize = 64;

/// Retained field origin; analytical data never masquerade as a speaker solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Origin {
    /// Explicit test polynomial with original interpolation and no solver claim.
    Analytical {
        /// Declared test assumptions and known analytical behavior.
        description: String,
        /// Original displacement degree.
        degree: usize,
        /// Affine meridional interpolation coordinates.
        coordinates: Vec<[f64; 3]>,
        /// Complete original interpolation-cell ownership.
        cells: Vec<Vec<usize>>,
        /// Every scalar interpolation node's complex RMS axial displacement.
        axial_rms_m: Vec<[f64; 2]>,
    },
    /// Complete original source and equation files from the resolved engine exporter.
    Coupled {
        /// Exact original structural-source JSON bytes, UTF-8 encoded.
        source_json: String,
        /// SHA-256 of the original source bytes.
        source_sha256: String,
        /// Exact original coupled-equation JSON bytes, UTF-8 encoded.
        equations_json: String,
        /// SHA-256 of the original equation bytes.
        equations_sha256: String,
    },
}

/// One frozen field, postprocessing policy and operating-limit comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Human-readable identity, independent of source authentication.
    pub label: String,
    /// Actual original field and explicit origin category.
    pub origin: Origin,
    /// Frozen bound accuracy/work policy.
    pub policy: Policy,
    /// Declared one-way peak-excursion limit in meters.
    pub limit_m: f64,
}
/// Portable evidence, retaining original files and all field interpolation data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    /// Current independent archive schema, equal to one.
    pub schema_version: u32,
    /// Frozen cases in display order.
    pub cases: Vec<Case>,
}
/// Recomputed display result from one unchanged retained field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Analysis {
    /// Original case identity.
    pub label: String,
    /// Origin category and measurement/physical limitations.
    pub origin_label: String,
    /// Original field's scalar interpolation count.
    pub interpolation_dofs: usize,
    /// Maximum sampled nodal amplitude; not a continuous upper bound.
    pub nodal_peak_m: f64,
    /// Whether sampled values alone fall below the declared limit.
    pub nodal_below_limit: bool,
    /// Complete continuous-field interval, original-cell witness and work status.
    pub bounds: Bounds,
    /// Frozen declared limit.
    pub limit_m: f64,
    /// Conservative three-way result, never inferred from sampled maxima.
    pub verdict: Verdict,
}

#[derive(Deserialize)]
struct CapturedMesh {
    nodes: Vec<[f64; 3]>,
    elements: Vec<CapturedCell>,
}
#[derive(Deserialize)]
struct CapturedCell {
    nodes: Vec<usize>,
    marker: i32,
}
#[derive(Deserialize)]
struct CapturedSource {
    schema_version: u32,
    degree: usize,
    quadrature_order: usize,
    mesh: CapturedMesh,
    dof_coordinates: Vec<[f64; 3]>,
    interpolation_cells: Vec<Vec<usize>>,
    constraints: Vec<usize>,
}
#[derive(Deserialize)]
struct CapturedSummary {
    degree: usize,
    frequency_hz: f64,
    motion: String,
    fluid_dofs: usize,
    solid_dofs: usize,
    current_rms_a: [f64; 2],
}
#[derive(Deserialize)]
struct Matrix {
    rows: usize,
    row_ptrs: Vec<usize>,
    col_indices: Vec<usize>,
    values: Vec<[f64; 2]>,
}
#[derive(Deserialize)]
struct CapturedState {
    schema_version: u32,
    summary: CapturedSummary,
    matrix: Matrix,
    rhs: Vec<[f64; 2]>,
    x: Vec<[f64; 2]>,
}
fn hash(raw: &str) -> String {
    format!("{:x}", Sha256::digest(raw.as_bytes()))
}
fn coupled(
    source_json: &str,
    source_sha256: &str,
    equations_json: &str,
    equations_sha256: &str,
) -> Result<(CapturedSource, CapturedState), String> {
    if hash(source_json) != source_sha256 || hash(equations_json) != equations_sha256 {
        return Err("Changed original source/equation bytes".into());
    }
    let source: CapturedSource = serde_json::from_str(source_json).map_err(|e| e.to_string())?;
    let state: CapturedState = serde_json::from_str(equations_json).map_err(|e| e.to_string())?;
    let s = &state.summary;
    let a = &state.matrix;
    let n = state.x.len();
    if source.schema_version != 1
        || state.schema_version != 1
        || ![1, 2].contains(&source.degree)
        || source.quadrature_order != 5
        || source.degree != s.degree
        || !s.frequency_hz.is_finite()
        || s.frequency_hz <= 0.
        || !matches!(
            s.motion.as_str(),
            "distributed_p1" | "distributed_p2" | "face_average"
        )
        || (s.motion == "distributed_p1" && s.degree != 1)
        || (s.motion == "distributed_p2" && s.degree != 2)
        || s.fluid_dofs == 0
        || s.solid_dofs != 2 * source.dof_coordinates.len()
        || s.fluid_dofs
            .checked_add(s.solid_dofs)
            .and_then(|v| v.checked_add(1))
            != Some(n)
        || n > 50_000
        || state.rhs.len() != n
        || a.rows != n
        || a.row_ptrs.len() != n + 1
        || a.values.len() != a.col_indices.len()
        || a.values.len() > 2_000_000
        || a.row_ptrs.first() != Some(&0)
        || a.row_ptrs.last() != Some(&a.values.len())
        || a.row_ptrs.windows(2).any(|r| r[0] > r[1])
        || a.col_indices.iter().any(|&i| i >= n)
        || a.values
            .iter()
            .chain(&state.rhs)
            .chain(&state.x)
            .flatten()
            .any(|v| !v.is_finite())
        || state.x.last() != Some(&s.current_rms_a)
        || source.mesh.nodes.len() > source.dof_coordinates.len()
        || source.mesh.nodes != source.dof_coordinates[..source.mesh.nodes.len()]
        || source.mesh.elements.len() != source.interpolation_cells.len()
    {
        return Err("Invalid original coupled field layout, degree or equation dimensions".into());
    }
    for (cell, dofs) in source.mesh.elements.iter().zip(&source.interpolation_cells) {
        if cell.nodes.len() != 3
            || dofs.len() < 3
            || cell.nodes != dofs[..3]
            || !(20..=24).contains(&cell.marker)
        {
            return Err("Invalid original moving-cell ownership/material".into());
        }
    }
    if source.constraints.windows(2).any(|w| w[0] >= w[1])
        || source
            .constraints
            .iter()
            .any(|&i| i >= s.solid_dofs || state.x[s.fluid_dofs + i] != [0., 0.])
    {
        return Err("Changed original structural constraints".into());
    }
    // Recheck the saved state against every original equation; this is not a solve.
    for row in 0..n {
        let mut value = [0., 0.];
        let mut scale = state.rhs[row][0].hypot(state.rhs[row][1]);
        for k in a.row_ptrs[row]..a.row_ptrs[row + 1] {
            let c = a.values[k];
            let x = state.x[a.col_indices[k]];
            let product = [c[0] * x[0] - c[1] * x[1], c[0] * x[1] + c[1] * x[0]];
            value[0] += product[0];
            value[1] += product[1];
            scale += product[0].hypot(product[1]);
        }
        let residual = (value[0] - state.rhs[row][0]).hypot(value[1] - state.rhs[row][1])
            / scale.max(f64::MIN_POSITIVE);
        if !residual.is_finite() || !scale.is_finite() || residual > 1e-10 {
            return Err("Saved original coupled equation residual exceeds 1e-10".into());
        }
    }
    Ok((source, state))
}
impl Archive {
    fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.cases.is_empty() || self.cases.len() > MAX_CASES {
            return Err("Unsupported or unbounded field-peak archive".into());
        }
        let mut work = 0usize;
        for case in &self.cases {
            if case.label.trim().is_empty()
                || case.label.len() > 512
                || !case.limit_m.is_finite()
                || case.limit_m <= 0.
            {
                return Err("Invalid field-peak identity/limit".into());
            }
            case.policy.validate().map_err(|e| e.to_string())?;
            work = work
                .checked_add(case.policy.max_subdivisions)
                .ok_or("Field-peak work overflow")?;
        }
        if work > 1_048_576 {
            return Err("Field-peak archive exceeds aggregate subdivision budget".into());
        }
        let mut bytes = 0usize;
        for case in &self.cases {
            let size = match &case.origin {
                Origin::Coupled {
                    source_json,
                    equations_json,
                    ..
                } => source_json.len().saturating_add(equations_json.len()),
                Origin::Analytical {
                    coordinates,
                    cells,
                    axial_rms_m,
                    ..
                } => coordinates
                    .len()
                    .saturating_mul(24)
                    .saturating_add(axial_rms_m.len().saturating_mul(16))
                    .saturating_add(
                        cells
                            .iter()
                            .map(|c| c.len().saturating_mul(8))
                            .sum::<usize>(),
                    ),
            };
            bytes = bytes.saturating_add(size);
            if bytes > MAX_BYTES {
                return Err("Field-peak document exceeds its retained-data budget".into());
            }
        }
        Ok(())
    }
    /// Decode bounded original evidence without trusting stored assessments.
    ///
    /// # Errors
    /// Rejects oversized/malformed archives, invalid schema, labels or work policies.
    pub fn decode(raw: &str) -> Result<Self, String> {
        if raw.len() > MAX_BYTES {
            return Err("Field-peak archive exceeds its byte budget".into());
        }
        let archive: Self = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        archive.validate()?;
        Ok(archive)
    }
    /// Recompute original-field bounds and explicit nodal-versus-continuous comparisons.
    ///
    /// # Errors
    /// Rejects changed original files, inconsistent source/state binding, failed
    /// equation checks, invalid interpolation fields or unrepresentable bounds.
    pub fn report(&self) -> Result<Vec<Analysis>, String> {
        self.validate()?;
        let mut results = Vec::with_capacity(self.cases.len());
        for case in &self.cases {
            let (degree, coordinates, cells, values, origin_label) = match &case.origin {
                Origin::Analytical {
                    description,
                    degree,
                    coordinates,
                    cells,
                    axial_rms_m,
                } => {
                    if description.trim().is_empty() || description.len() > 4096 {
                        return Err("Analytical field needs explicit bounded assumptions".into());
                    }
                    (
                        *degree,
                        coordinates.clone(),
                        cells.clone(),
                        axial_rms_m.clone(),
                        format!("Analytical test field; no speaker solve. {description}"),
                    )
                }
                Origin::Coupled {
                    source_json,
                    source_sha256,
                    equations_json,
                    equations_sha256,
                } => {
                    let (source, state) =
                        coupled(source_json, source_sha256, equations_json, equations_sha256)?;
                    let s = state.summary;
                    let values = state.x[s.fluid_dofs..s.fluid_dofs + s.solid_dofs]
                        .iter()
                        .skip(1)
                        .step_by(2)
                        .copied()
                        .collect();
                    (
                        source.degree,
                        source.dof_coordinates,
                        source.interpolation_cells,
                        values,
                        format!(
                            "Saved coupled-engine field · {:.4} Hz · {}. Original equations checked; physical qualification unassessed.",
                            s.frequency_hz, s.motion
                        ),
                    )
                }
            };
            let bounds = bound(degree, &cells, &coordinates, &values, case.policy.clone())
                .map_err(|e| e.to_string())?;
            let nodal_peak_m = 2_f64.sqrt()
                * values
                    .iter()
                    .map(|v| v[0].hypot(v[1]))
                    .fold(0_f64, f64::max);
            let verdict = bounds
                .assess_limit(case.limit_m)
                .map_err(|e| e.to_string())?;
            results.push(Analysis {
                label: case.label.clone(),
                origin_label,
                interpolation_dofs: values.len(),
                nodal_peak_m,
                nodal_below_limit: nodal_peak_m <= case.limit_m,
                bounds,
                limit_m: case.limit_m,
                verdict,
            });
        }
        Ok(results)
    }
}
