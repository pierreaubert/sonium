//! Original Speaker Lab cached fields and measured overlays.
//!
//! Stored pressure is RMS exp(-i omega t); source format and conventions remain unchanged.

// Rust guideline compliant 2026-02-21
use serde::{Deserialize, Serialize};

/// Canonical job binding around an unchanged original Speaker Lab dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerLabRun {
    /// Wrapper version, independent of the original dataset version.
    pub schema_version: u32,
    /// Canonical scientific document SHA-256 produced by the worker.
    pub canonical_document_sha256: String,
    /// Executed canonical study identity.
    pub study_id: String,
    /// Complete executed legacy inputs, including both designs.
    pub project: crate::speaker_lab::Project,
    /// Original scientific outputs without renaming fields or changing units.
    pub dataset: Dataset,
}

impl SpeakerLabRun {
    /// Checks wrapper identity, original input validity and saved result axes.
    ///
    /// # Errors
    /// Rejects invalid identity, inputs, dataset dimensions or frequency mapping.
    /// Validates the original result or measurement dimensions and finite values.
    ///
    /// # Errors
    /// Rejects malformed metadata, axes, meshes or saved arrays.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || self.study_id.is_empty()
            || self.canonical_document_sha256.len() != 64
            || !self
                .canonical_document_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid canonical Speaker Lab result identity".into());
        }
        self.project.validate()?;
        self.dataset.validate()?;
        validate_frequency_grid(&self.project, &self.dataset)
    }
}

fn validate_frequency_grid(
    project: &crate::speaker_lab::Project,
    dataset: &Dataset,
) -> Result<(), String> {
    if dataset.frequencies_hz.len() != project.frequency_points {
        return Err("Speaker Lab result has a different saved frequency count".into());
    }
    let low = project.frequency_start_hz.ln();
    let high = project.frequency_end_hz.ln();
    for (i, f) in dataset.frequencies_hz.iter().enumerate() {
        let t = i as f64 / (project.frequency_points - 1) as f64;
        let expected = (low + t * (high - low)).exp();
        if (*f - expected).abs() > 1e-12 * expected {
            return Err("Speaker Lab result frequency grid disagrees with its inputs".into());
        }
    }
    Ok(())
}

/// Unbound legacy browser result export (`speaker-result.json`).
///
/// The original app exported embedded inputs and outputs without a canonical
/// document hash or study identity. Validation therefore establishes only
/// internal consistency: original input validity, dataset dimensions, the
/// saved frequency grid, and measured-overlay provenance. It never upgrades
/// the export to a bound canonical result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyExport {
    /// Original export envelope version.
    pub schema_version: u32,
    /// Complete executed legacy inputs when the exporting session retained them.
    #[serde(default)]
    pub project: Option<crate::speaker_lab::Project>,
    /// Original browser job label, retained as provenance only.
    #[serde(default)]
    pub job_id: Option<String>,
    /// Original scientific outputs without renaming fields or changing units.
    pub dataset: Dataset,
    /// Measured overlay attached in the exporting session, if any.
    #[serde(default)]
    pub measured_response: Option<MeasuredResponse>,
}

impl LegacyExport {
    /// Checks original inputs, dataset axes and measured-overlay provenance.
    ///
    /// # Errors
    /// Rejects unsupported versions, invalid embedded inputs, dataset/grid
    /// disagreement and malformed measured overlays.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("unsupported legacy Speaker Lab export version".into());
        }
        if let Some(id) = &self.job_id
            && (id.is_empty() || id.len() > 256)
        {
            return Err("legacy Speaker Lab export job id is invalid".into());
        }
        self.dataset.validate()?;
        if let Some(project) = &self.project {
            project.validate()?;
            validate_frequency_grid(project, &self.dataset)?;
        }
        if let Some(measured) = &self.measured_response {
            measured.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Named triangle display mesh retained by the original worker.
pub struct Mesh {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub regions: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// One original baseline or candidate result, retaining its model provenance.
pub struct Design {
    #[serde(default)]
    pub impedance_label: String,
    #[serde(default)]
    pub tweeter_impedance_ohm: Vec<[f64; 2]>,
    #[serde(default)]
    pub driver_velocity_peak_m_s: Vec<Vec<f64>>,
    pub name: String,
    pub description: String,
    pub mesh: Mesh,
    /// Frequency-major RMS pressure, using exp(-i omega t).
    pub pressure_rms: Vec<Vec<[f64; 2]>>,
    pub on_axis_spl_db: Vec<f64>,
    /// Independently evaluated lumped driver impedance, not a BEM extraction.
    pub impedance_ohm: Vec<[f64; 2]>,
    /// Frequency-major vertical directivity at the project's receiver distance.
    #[serde(default)]
    pub directivity_spl_db: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Original two-design scientific result with coherent cached field samples.
pub struct Dataset {
    pub schema_version: u32,
    pub provenance: String,
    pub frequencies_hz: Vec<f64>,
    pub slice: Mesh,
    pub pressure_range_pa: f64,
    pub designs: Vec<Design>,
    #[serde(default)]
    pub directivity_angles_deg: Vec<f64>,
}

impl Dataset {
    /// Validates the original result or measurement dimensions and finite values.
    ///
    /// # Errors
    /// Rejects malformed metadata, axes, meshes or saved arrays.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.provenance.trim().is_empty() {
            return Err("unsupported or missing dataset provenance".into());
        }
        if self.frequencies_hz.len() < 2
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.0)
            || self.frequencies_hz.windows(2).any(|f| f[0] >= f[1])
            || self.designs.len() != 2
            || !self.pressure_range_pa.is_finite()
            || self.pressure_range_pa <= 0.0
        {
            return Err("invalid frequency, design, or pressure range".into());
        }
        if self.directivity_angles_deg.iter().any(|x| !x.is_finite())
            || self.directivity_angles_deg.windows(2).any(|x| x[0] >= x[1])
        {
            return Err("Invalid directivity angles".into());
        }
        validate_mesh(&self.slice)?;
        for design in &self.designs {
            validate_mesh(&design.mesh)?;
            let nf = self.frequencies_hz.len();
            if !self.directivity_angles_deg.is_empty()
                && (design.directivity_spl_db.len() != nf
                    || design.directivity_spl_db.iter().any(|row| {
                        row.len() != self.directivity_angles_deg.len()
                            || row.iter().any(|x| !x.is_finite())
                    }))
            {
                return Err("Invalid directivity fields".into());
            }
            if (!design.tweeter_impedance_ohm.is_empty()
                && (design.tweeter_impedance_ohm.len() != nf
                    || design
                        .tweeter_impedance_ohm
                        .iter()
                        .flatten()
                        .any(|x| !x.is_finite())))
                || (!design.driver_velocity_peak_m_s.is_empty()
                    && (design.driver_velocity_peak_m_s.len() != nf
                        || design
                            .driver_velocity_peak_m_s
                            .iter()
                            .any(|r| r.len() < 2 || r.iter().any(|x| !x.is_finite() || *x < 0.0))))
            {
                return Err("Invalid loaded driver diagnostics".into());
            }
            if design.pressure_rms.len() != nf
                || design.on_axis_spl_db.len() != nf
                || design.impedance_ohm.len() != nf
                || design.on_axis_spl_db.iter().any(|p| !p.is_finite())
                || design
                    .impedance_ohm
                    .iter()
                    .flatten()
                    .any(|p| !p.is_finite())
                || design.pressure_rms.iter().any(|row| {
                    row.len() != self.slice.positions.len()
                        || row.iter().flatten().any(|p| !p.is_finite())
                })
            {
                return Err(format!("invalid fields for {}", design.name));
            }
        }
        Ok(())
    }

    /// Snap to a cached sample; avoid interpolating through phase wraps/nulls.
    pub fn nearest_frequency(&self, frequency: f64) -> usize {
        self.frequencies_hz
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.ln() - frequency.ln())
                    .abs()
                    .total_cmp(&(b.ln() - frequency.ln()).abs())
            })
            .map_or(0, |(i, _)| i)
    }
}

/// Calibrated SPL curves are displayed without fitting or rescaling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredResponse {
    pub schema_version: u32,
    pub name: String,
    pub receiver_distance_m: f64,
    pub drive_description: String,
    pub frequencies_hz: Vec<f64>,
    pub spl_db: Vec<f64>,
}
impl MeasuredResponse {
    /// Validates the original result or measurement dimensions and finite values.
    ///
    /// # Errors
    /// Rejects malformed metadata, axes, meshes or saved arrays.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || self.name.trim().is_empty()
            || self.drive_description.trim().is_empty()
            || !self.receiver_distance_m.is_finite()
            || self.receiver_distance_m <= 0.0
            || !(2..=4096).contains(&self.frequencies_hz.len())
            || self.spl_db.len() != self.frequencies_hz.len()
            || self
                .frequencies_hz
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || self.spl_db.iter().any(|x| !x.is_finite())
            || self.frequencies_hz.windows(2).any(|x| x[0] >= x[1])
        {
            return Err("Measured response needs finite SPL, increasing frequencies, receiver distance, and drive provenance".into());
        }
        Ok(())
    }
}

/// Validates original display connectivity and finite coordinates.
///
/// # Errors
/// Rejects missing, degenerate, nonfinite or out-of-range mesh arrays.
pub fn validate_mesh(mesh: &Mesh) -> Result<(), String> {
    if mesh.positions.is_empty()
        || mesh.triangles.is_empty()
        || mesh.regions.len() != mesh.triangles.len()
        || mesh.positions.iter().flatten().any(|v| !v.is_finite())
        || mesh.regions.iter().any(|v| !v.is_finite())
        || mesh.triangles.iter().any(|t| {
            t.iter().any(|i| *i as usize >= mesh.positions.len())
                || t[0] == t[1]
                || t[1] == t[2]
                || t[0] == t[2]
        })
    {
        return Err("invalid mesh".into());
    }
    Ok(())
}

/// Reconstruct real pressure from an RMS BEM phasor at a slowed phase.
pub fn instantaneous_pressure(p: [f64; 2], phase: f64) -> f64 {
    std::f64::consts::SQRT_2 * (p[0] * phase.cos() + p[1] * phase.sin())
}
