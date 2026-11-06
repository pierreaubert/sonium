//! Portable voltage-driven guide reports without a solver or renderer dependency.
//!
//! These types carry evidence; deserialization alone does not verify the driver
//! network. Product-side reconstruction is required before trusting a report.

// Rust guideline compliant 2026-10-09

use crate::guide::GuidePoint;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod source;
#[doc(inline)]
pub use source::Source;

/// Declared provenance category; neither category establishes measured agreement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriverOrigin {
    /// Explicitly assumed demonstration parameters.
    Assumed,
    /// Imported model without physical qualification supplied by this study.
    ImportedUnqualified,
}
impl DriverOrigin {
    /// Human-readable declaration without implying physical qualification.
    pub fn label(self) -> &'static str {
        match self {
            Self::Assumed => "Assumed parameters",
            Self::ImportedUnqualified => "Imported model; physical qualification not supplied",
        }
    }
}

/// A reproducible driver/guide study with immutable source evidence as input.
///
/// The source's original snapshot and all related fields stay intact. Its display
/// state is normalized so changing a current viewport cannot change scientific
/// inputs. Product execution reconstructs the complete source cohort and driver
/// network; portable validation checks input shape and bindings without recursively
/// executing other studies in historical snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    /// Study input version, currently one.
    pub schema_version: u32,
    /// Stable named driver identity within the saved project.
    pub driver_id: String,
    /// Human-readable driver label.
    pub driver_label: String,
    /// Explicit parameter provenance category.
    pub driver_origin: DriverOrigin,
    /// Exact original model bytes; never a path to a mutable external file.
    pub driver_json: String,
    /// SHA-256 of those original model bytes.
    pub driver_raw_sha256: String,
    /// Nonnegative real multiplier on the complex model drive transfer.
    pub voltage_gain: f64,
    /// Frozen acoustic basis and complete original qualification cohort.
    pub source: Source,
}

impl Study {
    /// Check portable input limits, identities and original source bindings.
    ///
    /// Full source-evidence and driver-network reconstruction belongs to execution,
    /// not document parsing. This avoids recursive execution through historical
    /// snapshots containing other derived studies.
    ///
    /// # Errors
    /// Rejects invalid IDs, JSON, gain, hashes, source fields or byte/count limits.
    pub fn validate_inputs(&self) -> Result<(), String> {
        let valid_id = |s: &str| {
            !s.is_empty()
                && s != "."
                && s != ".."
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        };
        let digest = |s: &str| format!("{:x}", Sha256::digest(s.as_bytes()));
        if self.schema_version != 1
            || !valid_id(&self.driver_id)
            || self.driver_label.trim().is_empty()
            || !self.voltage_gain.is_finite()
            || self.voltage_gain < 0.
            || self.driver_json.len() > 16 * 1024 * 1024
            || self.driver_raw_sha256 != digest(&self.driver_json)
            || !serde_json::from_str::<serde_json::Value>(&self.driver_json)
                .map_err(|e| e.to_string())?
                .is_object()
        {
            return Err("Invalid canonical driver identity, JSON, gain or byte hash".into());
        }

        Ok(())
    }
}

/// Build a standalone canonical project without inventing a product assembly.
///
/// # Errors
/// Rejects invalid inputs, study identity or an encoded snapshot above 64 MiB.
pub fn project(
    name: String,
    study_id: String,
    request: Study,
) -> Result<crate::document::ProjectDocument, String> {
    use crate::{
        FidelityLabel, WorkbenchStudy, WorkbenchStudyKind,
        document::{ProjectDocument, SpeakerProduct, StudyInputs, StudySpec},
    };
    let document = ProjectDocument {
        schema_version: crate::document::PROJECT_SCHEMA_VERSION,
        name,
        product: SpeakerProduct {
            motors: Vec::new(),
            passive_circuit: None,
            cabinet: None,
            drivers: vec![],
            chambers: vec![],
            ports: vec![],
        },
        imports: vec![],
        studies: vec![StudySpec {
            study: WorkbenchStudy {
                id: study_id,
                kind: WorkbenchStudyKind::GuideDriver,
                fidelity: FidelityLabel::Reduced,
                enabled: true,
            },
            inputs: Some(StudyInputs::GuideDriver {
                request: Box::new(request),
            }),
        }],
    };
    document.validate().map_err(|e| e.to_string())?;
    Ok(document)
}

/// Snapshot-bound canonical result, including all original source evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    /// Result format version, currently one.
    pub schema_version: u32,
    /// Exact admitted canonical project snapshot, including the source cohort.
    pub input_snapshot_json: String,
    /// SHA-256 of exact admitted snapshot bytes.
    pub input_snapshot_sha256: String,
    /// SHA-256 of compact canonical project serialization.
    pub canonical_document_sha256: String,
    /// Executed derived study identity, distinct from the source guide identity.
    pub study_id: String,
    /// Reconstructed loaded fields and original model/gain inputs.
    pub archive: Archive,
}

impl Run {
    /// Reconstruct canonical bindings and original source qualification evidence.
    ///
    /// The product layer must additionally verify the loaded driver network.
    ///
    /// # Errors
    /// Rejects altered snapshots, sources, model/gain bindings or derived identity.
    pub fn validate_bindings(&self) -> Result<crate::document::ProjectDocument, String> {
        let digest = |s: &[u8]| format!("{:x}", Sha256::digest(s));
        if self.schema_version != 1
            || self.input_snapshot_json.len() > crate::report_bundle::MAX_REPORT_INPUT_BYTES
            || self.input_snapshot_sha256 != digest(self.input_snapshot_json.as_bytes())
        {
            return Err("Canonical driver/guide snapshot version, size or hash invalid".into());
        }
        let document = crate::document::ProjectDocument::decode(&self.input_snapshot_json)
            .map_err(|e| e.to_string())?;
        if self.canonical_document_sha256
            != digest(&serde_json::to_vec(&document).map_err(|e| e.to_string())?)
        {
            return Err("Canonical driver/guide document hash mismatch".into());
        }
        let Some(crate::document::StudyInputs::GuideDriver { request }) = document
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id && s.study.enabled)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Enabled canonical driver/guide study missing".into());
        };
        request.source.validate()?;
        let driver_matches = if request.voltage_gain == 1. {
            self.archive.drive_override.is_none() && self.archive.driver_json == request.driver_json
        } else {
            self.archive.drive_override.as_ref().is_some_and(|o| {
                o.driver_json == request.driver_json
                    && o.driver_raw_sha256 == request.driver_raw_sha256
                    && o.voltage_gain == request.voltage_gain
            })
        };
        if self.archive.basis_json != request.source.result_json || !driver_matches {
            return Err("Loaded archive differs from the saved source/model/gain request".into());
        }
        Ok(document)
    }
}

/// Exact original inputs, reconstructed response and optional declared driver study.
///
/// Product-side verification must reconstruct both the network and scaled fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    /// Archive version, currently one.
    pub schema_version: u32,
    /// Exact serialized original GuideRun.
    pub basis_json: String,
    /// SHA-256 of the original basis string bytes.
    pub basis_raw_sha256: String,
    /// Exact driver model actually used in the solve.
    pub driver_json: String,
    /// SHA-256 of the actual driver string bytes.
    pub driver_raw_sha256: String,
    /// Optional originating assumed driver study; never measurement evidence.
    pub assumed_driver_study: Option<serde_json::Value>,
    /// Optional original driver and declared gain applied before reconstruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_override: Option<DriveOverride>,
    /// Reconstructed network and dimensional acoustic fields.
    pub response: Response,
    /// Descriptive scope; scientific assumptions are reconstructed in the response.
    pub scope: String,
}

/// Original driver input and explicitly applied voltage gain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriveOverride {
    /// Original imported model string, unchanged.
    pub driver_json: String,
    /// SHA-256 of the original imported model bytes.
    pub driver_raw_sha256: String,
    /// Nonnegative real multiplier on the model's complex voltage transfer.
    pub voltage_gain: f64,
}

/// Voltage-driven states bound to the original guide and driver model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Response {
    /// Report format version, currently one.
    pub schema_version: u32,
    /// SHA-256 of the compact serialized complete GuideRun, not original file bytes.
    pub basis_sha256: String,
    /// SHA-256 of the compact serialized complete DriverModel.
    pub driver_sha256: String,
    /// Original canonical guide study identity.
    pub study_id: String,
    /// Matched rigid-piston/source area in square meters.
    pub source_area_m2: f64,
    /// Original constant complex RMS basis velocity, in meters per second.
    pub basis_velocity_rms_m_per_s: [f64; 2],
    /// Loaded states in the unchanged guide frequency order.
    pub points: Vec<Point>,
    /// Explicit scientific scope, inherited limits, and omissions.
    pub assumptions: Vec<String>,
}

/// A loaded driver state and its complex-scaled acoustic fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    /// Applied coil-network voltage, including the model's drive transfer, in volts RMS.
    pub terminal_voltage_rms_v: [f64; 2],
    /// Coil-network current, in amperes RMS.
    pub current_rms_a: [f64; 2],
    /// Loaded rigid-piston velocity, in meters per second RMS.
    pub velocity_rms_m_per_s: [f64; 2],
    /// Source volume flow into the guide, in cubic meters per second RMS.
    pub source_volume_flow_rms_m3_per_s: [f64; 2],
    /// Complex loaded velocity divided by the original basis velocity.
    pub field_scale: [f64; 2],
    /// Applied intrinsic coil-network impedance, in ohms.
    pub coil_impedance_ohm: [f64; 2],
    /// Applied cold small-signal force factor, in tesla meters.
    pub force_factor_tm: f64,
    /// Applied intrinsic mechanical impedance, excluding the front load, in N s/m.
    pub intrinsic_mechanical_impedance_n_s_per_m: [f64; 2],
    /// Guide front mechanical load Sd² * pressure/volume-flow, in N s/m.
    pub guide_mechanical_impedance_n_s_per_m: [f64; 2],
    /// Loaded input impedance including motional feedback, in ohms.
    pub electrical_impedance_ohm: [f64; 2],
    /// Real electrical power delivered after the model's drive transfer, in watts.
    pub electrical_power_w: f64,
    /// Coil-network resistive/eddy dissipation in watts.
    pub coil_power_w: f64,
    /// Intrinsic mechanical dissipation, including any retained rear load, in watts.
    pub intrinsic_mechanical_power_w: f64,
    /// Relative voltage-equation residual, normalized by the sum of term magnitudes.
    pub voltage_relative_residual: f64,
    /// Relative force-equation residual, normalized by the sum of term magnitudes.
    pub force_relative_residual: f64,
    /// Relative electrical-to-coil/mechanical/guide RMS-work defect.
    pub relative_power_closure: f64,
    /// Actual loaded acoustic state; transfer quantities and basis diagnostics stay unchanged.
    ///
    /// Pressure, aperture velocity/pressure and far-field coefficients use `field_scale`;
    /// all dimensional powers use its squared magnitude. Input impedance and mouth
    /// pressure per source velocity are transfer quantities and do not scale. Residual,
    /// condition, passivity and resource diagnostics describe the original basis solve.
    /// This point must not be inserted into a GuideRun with a constant source velocity.
    pub acoustic: GuidePoint,
}
