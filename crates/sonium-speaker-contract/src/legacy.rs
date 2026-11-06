//! Version-one Workbench execution payloads retained for explicit migration.
//!
//! These single-driver payloads are shared by clients and workers. They do not
//! describe the full product geometry and must not substitute for a migrated
//! multi-driver product document.

// Rust guideline compliant 2026-02-21

use crate::WorkbenchStudy;
use serde::{Deserialize, Serialize};

/// Port settings carried by the workbench UI project document.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkbenchUiPort {
    /// Port radius in metres.
    pub radius_m: f64,
    /// Port length in metres.
    pub length_m: f64,
    /// Total end correction in metres.
    pub end_correction_m: f64,
    /// Enclosure volume in cubic metres.
    pub box_volume_m3: f64,
}

/// Lumped driver parameters for the speaker workflow studies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiDriver {
    /// Voice-coil DC resistance (Ω).
    pub re_ohm: f64,
    /// Voice-coil inductance (H).
    pub le_h: f64,
    /// Force factor Bl (T·m).
    pub bl_t_m: f64,
    /// Moving mass (kg).
    pub mms_kg: f64,
    /// Suspension compliance (m/N).
    pub cms_m_per_n: f64,
    /// Mechanical resistance (N·s/m).
    pub rms_n_s_per_m: f64,
    /// Effective piston area (m²).
    pub sd_m2: f64,
    /// Linear excursion limit, one-way (m).
    pub xmax_m: f64,
}

/// Enclosure family for the speaker workflow studies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiEnclosureKind {
    /// Sealed enclosure.
    Sealed,
    /// Vented enclosure using the project port settings.
    Vented,
}

/// Enclosure settings for the speaker workflow studies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiEnclosure {
    /// Sealed or vented.
    pub kind: UiEnclosureKind,
    /// Net enclosure volume (m³).
    pub volume_m3: f64,
}

/// Drive and sweep settings for the speaker workflow studies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiDrive {
    /// Terminal drive voltage (V RMS).
    pub voltage_vrms: f64,
    /// Sweep start frequency (Hz).
    pub start_hz: f64,
    /// Sweep end frequency (Hz).
    pub end_hz: f64,
    /// Number of logarithmically spaced sweep points.
    pub points: usize,
}

/// Cabinet and radiation settings for product-radiation jobs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiProduct {
    /// Cabinet width (m).
    pub cabinet_width_m: f64,
    /// Cabinet height (m).
    pub cabinet_height_m: f64,
    /// Cabinet depth (m).
    pub cabinet_depth_m: f64,
    /// Driver centre height above the cabinet bottom (m).
    pub driver_y_from_bottom_m: f64,
    /// Highest radiated frequency (Hz), capped by the product worker.
    pub radiation_end_hz: f64,
    /// Number of logarithmically spaced radiated frequencies.
    pub radiation_points: usize,
}

/// Speaker workflow payload: the migrated Driver Lab / Speaker Lab
/// inputs that the lumped and product executors need.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiSpeakerWorkflow {
    /// Lumped driver parameters.
    pub driver: UiDriver,
    /// Enclosure settings.
    pub enclosure: UiEnclosure,
    /// Drive and sweep settings.
    pub drive: UiDrive,
    /// Product-radiation settings, when the study is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<UiProduct>,
}

/// The workbench UI project document accepted by the job service.
///
/// Study entries deserialize directly into the canonical
/// [`WorkbenchStudy`] type, so study kinds, fidelity labels, and ids
/// cannot drift between the front end and the solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchUiProject {
    /// Schema version; must equal [`crate::WORKBENCH_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Human-readable project name.
    pub name: String,
    /// Study tree in execution order.
    pub studies: Vec<WorkbenchStudy>,
    /// Port settings for the port and enclosure studies.
    pub port: WorkbenchUiPort,
    /// Speaker workflow payload for driver/enclosure/product studies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<UiSpeakerWorkflow>,
}
