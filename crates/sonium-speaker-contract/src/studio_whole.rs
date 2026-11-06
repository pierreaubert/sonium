//! Frozen Studio whole-speaker inputs and complete native artifact transport.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
};

/// Existing store object budget; no result-document cap is raised.
pub const MAX_OBJECT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Bound frozen JSON assets independently of the canonical snapshot budget.
pub const MAX_ASSET_BYTES: usize = 16 * 1024 * 1024;
/// Match the native harmonic ledger's existing absolute closure scale.
pub const POWER_ABS_TOL_W: f64 = 1e-8;
/// Match its relative scale; this consistency check is not a mesh-error bound.
pub const POWER_REL_TOL: f64 = 1e-6;
/// Absolute floor for the separate outgoing-radiation consistency diagnostic.
pub const RADIATION_ABS_TOL_W: f64 = 1e-12;
/// Initial 1% outgoing/reaction criterion, not a discretization-error bound.
pub const RADIATION_REL_TOL: f64 = 0.01;

/// Independent outgoing radiation and signed-power diagnostics for one frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadiationDiagnostic {
    pub sphere_radius_m: f64,
    pub polar_samples: usize,
    pub refined_polar_samples: usize,
    pub azimuthal_samples: usize,
    pub sphere_power_w: f64,
    pub refined_sphere_power_w: f64,
    pub reaction_power_w: f64,
    pub normal_work_w: f64,
    pub difference_w: f64,
    pub tolerance_w: f64,
    pub within_tolerance: bool,
    pub angular_quadrature_within_tolerance: bool,
    pub signed_powers_nonnegative: bool,
}

impl RadiationDiagnostic {
    /// Derive consistency flags from independently evaluated outgoing power.
    ///
    /// Negative power stays signed and visible. Numerical-domain ledger closure,
    /// outgoing work, angular quadrature and mesh convergence are separate checks.
    ///
    /// # Errors
    /// `signed_domain_powers_w` is [input, port loss, cavity loss, radiation].
    /// Rejects invalid receiver radius, nonfinite powers or negative squared-
    /// pressure sphere integrals. Signed domain work is retained, never clipped.
    pub fn evaluate(
        sphere_radius_m: f64,
        sphere_power_w: f64,
        refined_sphere_power_w: f64,
        normal_work_w: f64,
        signed_domain_powers_w: [f64; 4],
    ) -> Result<Self, String> {
        if !sphere_radius_m.is_finite()
            || sphere_radius_m <= 0.
            || [sphere_power_w, refined_sphere_power_w, normal_work_w]
                .iter()
                .any(|v| !v.is_finite())
            || signed_domain_powers_w.iter().any(|v| !v.is_finite())
            || sphere_power_w < 0.
            || refined_sphere_power_w < 0.
        {
            return Err("Invalid outgoing-radiation diagnostic inputs".into());
        }
        let reaction_power_w = signed_domain_powers_w[3];
        let difference_w = reaction_power_w - refined_sphere_power_w;
        let tolerance_w = RADIATION_ABS_TOL_W
            + RADIATION_REL_TOL * reaction_power_w.abs().max(refined_sphere_power_w);
        if !difference_w.is_finite() || !tolerance_w.is_finite() {
            return Err("Outgoing-radiation diagnostic overflow".into());
        }
        Ok(Self {
            sphere_radius_m,
            polar_samples: 32,
            refined_polar_samples: 64,
            azimuthal_samples: 48,
            sphere_power_w,
            refined_sphere_power_w,
            reaction_power_w,
            normal_work_w,
            difference_w,
            tolerance_w,
            within_tolerance: difference_w.abs() <= tolerance_w,
            angular_quadrature_within_tolerance: (sphere_power_w - refined_sphere_power_w).abs()
                <= RADIATION_ABS_TOL_W
                    + RADIATION_REL_TOL * sphere_power_w.max(refined_sphere_power_w),
            signed_powers_nonnegative: signed_domain_powers_w.iter().all(|v| *v >= 0.),
        })
    }

    /// Verify saved flags and tolerances against the original signed powers.
    ///
    /// # Errors
    /// Rejects nonfinite values, changed quadrature or inconsistent diagnostics.
    pub fn validate(&self, signed_domain_powers_w: [f64; 4]) -> Result<(), String> {
        let expected = Self::evaluate(
            self.sphere_radius_m,
            self.sphere_power_w,
            self.refined_sphere_power_w,
            self.normal_work_w,
            signed_domain_powers_w,
        )?;
        if self != &expected {
            return Err("Outgoing radiation diagnostics disagree with signed observables".into());
        }
        Ok(())
    }
}
/// Stable whole-speaker result discriminator.
pub const FORMAT: &str = "sonium-studio-whole-artifact-v1";
/// Original optional whole-speaker JSON input roles.
pub const ASSET_ROLES: [&str; 5] = [
    "driver_model_path",
    "calibration_data_path",
    "calibration_tolerances_path",
    "motor_completion_input_path",
    "port_noise_input_path",
];

/// Whole-speaker controls, including the native resolved-enclosure geometry extension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Explicit distributed spatial study; omitted values preserve the whole workflow.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spatial_only: bool,
    /// Omission preserves the historical P1 force/interpolation model.
    #[serde(
        default,
        skip_serializing_if = "crate::spatial_source::Policy::is_legacy"
    )]
    pub spatial_source: crate::spatial_source::Policy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_geometry: Option<crate::whole_geometry::Geometry>,
    /// Explicit PML sizing reference; omission retains automatic lowest-frequency sizing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pml_reference_hz: Option<f64>,
    /// Explicit fluid interval resolution; omission retains the quick/normal policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acoustic_cells_per_interval: Option<usize>,
    /// Optional independent radial structural discretization; omission retains six cells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_radial_cells: Option<usize>,
    /// Optional independent thickness discretization; omission retains one cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_axial_cells: Option<usize>,
    pub frequencies_hz: Vec<f64>,
    pub voltage_rms_v: f64,
    pub quick: bool,
    pub with_sector_3d: bool,
    pub acoustic_feedback: bool,
    #[serde(default)]
    pub spatial_reference: bool,
    pub minimum_impedance_ohm: Option<f64>,
    pub maximum_excursion_m: Option<f64>,
    pub driver_model_path: Option<String>,
    pub calibration_data_path: Option<String>,
    pub calibration_tolerances_path: Option<String>,
    pub executable_path: Option<String>,
    pub large_signal: Option<LargeSignal>,
    pub motor_completion_input_path: Option<String>,
    pub port_noise_input_path: Option<String>,
}

/// Actual original structural geometry, connectivity and material-marker identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralMesh {
    pub radial_cells: usize,
    pub axial_cells: usize,
    pub nodes: usize,
    pub elements: usize,
    pub mesh_sha256: String,
}
impl StructuralMesh {
    /// Validate the bounded existing axisymmetric triangular structural template.
    ///
    /// # Errors
    /// Rejects counts outside source limits, inconsistent node/cell counts or hashes.
    pub fn validate(&self) -> Result<(), String> {
        if !(5..=128).contains(&self.radial_cells)
            || !(1..=32).contains(&self.axial_cells)
            || self.nodes != (self.radial_cells + 1) * (self.axial_cells + 1)
            || self.elements != 2 * self.radial_cells * self.axial_cells
            || !valid_hash(&self.mesh_sha256)
        {
            return Err("Actual structural mesh counts or identity differ".into());
        }
        Ok(())
    }
}

/// Original lumped nonlinear controls, distinct from the distributed linear sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LargeSignal {
    pub schema_version: u32,
    pub frequency_hz: f64,
    pub voltages_rms_v: Vec<f64>,
    pub duration_s: f64,
    pub samples_per_period: usize,
    pub port_loss_coefficient: f64,
    pub secondary_frequency_hz: Option<f64>,
    pub secondary_voltage_ratio: f64,
}

/// Exact original UTF-8 asset and diagnostic path; execution uses embedded bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub source_path: String,
    pub source_json: String,
    pub sha256: String,
}

/// Frozen explicit local whole-speaker intent and every referenced JSON input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub source_json: String,
    pub config_source_path: String,
    pub assets: BTreeMap<String, Asset>,
}
impl Request {
    /// Validate exact source bindings without reading external paths.
    ///
    /// # Errors
    /// Rejects unsupported intent/overrides, invalid controls, missing or changed assets.
    pub fn settings(&self) -> Result<Settings, String> {
        let parsed = crate::studio_config::Config::parse(&self.source_json)?;
        if self.schema_version != 1
            || parsed.effective["study"] != "whole_speaker"
            || parsed.effective["execution"] != "local"
            || !valid_path(&self.config_source_path)
        {
            return Err("Frozen whole-speaker requires explicit local intent and a valid original config path; no remote fallback".into());
        }
        let settings: Settings = serde_json::from_value(parsed.effective["whole_speaker"].clone())
            .map_err(|e| e.to_string())?;
        if !settings.spatial_source.is_legacy() && !settings.spatial_reference {
            return Err(
                "Consistent structural source requires the explicit spatial companion".into(),
            );
        }
        if settings.spatial_only
            && (!settings.spatial_reference
                || settings.spatial_source.is_legacy()
                || settings.acoustic_feedback
                || settings.with_sector_3d
                || settings.large_signal.is_some()
                || !self.assets.is_empty())
        {
            return Err("Spatial-only studies require a consistent source and spatial reference, with scalar feedback, sector and auxiliary stages disabled".into());
        }
        if settings.executable_path.is_some() {
            return Err("Custom whole-speaker executable overrides remain retained-only; bundled native execution cannot silently replace them".into());
        }
        for role in ASSET_ROLES {
            let wanted = parsed.effective["whole_speaker"][role]
                .as_str()
                .filter(|s| !s.is_empty())
                .is_some();
            let asset = self.assets.get(role);
            if wanted != asset.is_some() {
                return Err(format!(
                    "Frozen whole-speaker asset presence differs: {role}"
                ));
            }
            if let Some(a) = asset {
                if !valid_path(&a.source_path)
                    || a.source_json.len() > MAX_ASSET_BYTES
                    || a.sha256 != digest(a.source_json.as_bytes())
                {
                    return Err(format!("Invalid frozen asset: {role}"));
                }
                serde_json::from_str::<serde_json::Value>(&a.source_json)
                    .map_err(|e| format!("{role}: {e}"))?;
            }
        }
        if self
            .assets
            .keys()
            .any(|r| !ASSET_ROLES.contains(&r.as_str()))
        {
            return Err("Unknown whole-speaker asset role".into());
        }
        Ok(settings)
    }
    /// Return the complete typed frozen input identity.
    pub fn sha256(&self) -> Result<String, String> {
        Ok(digest(
            &serde_json::to_vec(self).map_err(|e| e.to_string())?,
        ))
    }
}
fn valid_path(p: &str) -> bool {
    !p.is_empty() && p.len() <= 4096 && !p.contains(['\0', '\n'])
}
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn valid_hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// One complete original file in a concatenated immutable object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: String,
}

/// Complete original report and field-file inventory bound to canonical inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub format: String,
    pub schema_version: u32,
    pub canonical_document_sha256: String,
    pub study_id: String,
    pub request_sha256: String,
    pub report_json: String,
    pub object_sha256: String,
    pub object_bytes: u64,
    pub files: Vec<File>,
    pub scope: String,
}
impl Run {
    /// Check report controls, native observables and bounded artifact references.
    ///
    /// # Errors
    /// Rejects changed input identity, malformed reports or unsafe/incomplete inventory.
    pub fn validate(&self, request: &Request) -> Result<serde_json::Value, String> {
        let s = request.settings()?;
        if self.format
            != if s.spatial_only {
                crate::studio_spatial::FORMAT
            } else {
                FORMAT
            }
            || self.schema_version != 1
            || !valid_hash(&self.canonical_document_sha256)
            || self.study_id.is_empty()
            || self.request_sha256 != request.sha256()?
            || !valid_hash(&self.object_sha256)
            || self.object_bytes == 0
            || self.object_bytes > MAX_OBJECT_BYTES
            || self.files.is_empty()
            || self.files.len() > 4096
            || self.scope.is_empty()
        {
            return Err("Invalid whole-speaker result identity or artifact budget".into());
        }
        if serde_json::to_vec(self).map_err(|e| e.to_string())?.len() > 4 * 1024 * 1024 {
            return Err("Whole-speaker metadata exceeds the existing 4 MiB manifest budget".into());
        }
        let mut offset = 0;
        let mut previous = "";
        for f in &self.files {
            // The original native export is flat. Never interpret report paths as storage paths.
            if f.name.is_empty()
                || f.name.len() > 256
                || f.name.contains(['/', '\\', '\0'])
                || matches!(f.name.as_str(), "." | "..")
                || f.name.as_str() <= previous
                || f.bytes == 0
                || !valid_hash(&f.sha256)
                || f.offset != offset
            {
                return Err("Unsafe, reordered or incomplete whole-speaker file inventory".into());
            }
            offset = offset
                .checked_add(f.bytes)
                .ok_or("Artifact byte-count overflow")?;
            previous = &f.name;
        }
        if offset != self.object_bytes
            || !self.files.iter().any(|f| {
                f.name == "whole-speaker-report.json"
                    && f.sha256 == digest(self.report_json.as_bytes())
                    && f.bytes == self.report_json.len() as u64
            })
        {
            return Err(
                "Original whole-speaker report is absent or changed in its artifact object".into(),
            );
        }
        let report: serde_json::Value =
            serde_json::from_str(&self.report_json).map_err(|e| e.to_string())?;
        if s.spatial_only {
            return crate::studio_spatial::validate(self, &s);
        }
        if report.get("schema_version").is_some()
            && !matches!(report["schema_version"].as_u64(), Some(2..=6))
        {
            return Err("Unsupported native whole-speaker report schema".into());
        }
        let companion = report.get("spatial_reference");
        if s.spatial_reference != companion.is_some()
            || (s.spatial_reference && !matches!(report["schema_version"].as_u64(), Some(5 | 6)))
            || (!s.spatial_reference && report["schema_version"] == 5)
        {
            return Err("Spatial reference intent differs from native report".into());
        }
        if let Some(value) = companion {
            let reference: crate::spatial_reference::Report =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            reference.validate(&s.frequencies_hz, s.voltage_rms_v, &self.files)?;
            if let Some(source) = &reference.source {
                let actual: StructuralMesh =
                    serde_json::from_value(report["source_discretization"].clone())
                        .map_err(|e| e.to_string())?;
                actual.validate()?;
                if source.geometry_nodes != actual.nodes
                    || source.cells != actual.elements
                    || source.geometry_sha256 != actual.mesh_sha256
                {
                    return Err(
                        "Spatial interpolation geometry differs from actual original source".into(),
                    );
                }
            }

            if reference
                .source
                .as_ref()
                .map_or(crate::spatial_source::Policy::LegacyP1, |source| {
                    source.policy
                })
                != s.spatial_source
            {
                return Err("Executed spatial source policy differs from frozen request".into());
            }
        }
        validate_configuration(&s, &report)?;
        for name in [
            "nonlinear_bl_tm",
            "peak_flux_density_t",
            "saturated_quadrature_fraction",
        ] {
            if report["nonlinear_bias"][name]
                .as_f64()
                .is_none_or(|v| !v.is_finite())
            {
                return Err(format!("Missing/nonfinite native motor diagnostic: {name}"));
            }
        }
        let points = report["frequency_points"]
            .as_array()
            .ok_or("Native whole-speaker frequency points missing")?;
        if points.len() != s.frequencies_hz.len() {
            return Err("Whole-speaker result frequency count differs".into());
        }
        for (point, f) in points.iter().zip(&s.frequencies_hz) {
            if point["frequency_hz"].as_f64() != Some(*f) {
                return Err("Whole-speaker frequency order differs".into());
            }
            for part in ["re", "im"] {
                if point["impedance_ohm"][part]
                    .as_f64()
                    .is_none_or(|v| !v.is_finite())
                {
                    return Err("Missing/nonfinite native whole-speaker impedance".into());
                }
            }
            for name in [
                "far_field_spl_db",
                "distributed_observation_spl_db",
                "radiated_power_w",
            ] {
                if point[name].as_f64().is_none_or(|v| !v.is_finite()) {
                    return Err(format!(
                        "Missing/nonfinite whole-speaker observation: {name}"
                    ));
                }
            }
        }
        if matches!(report["schema_version"].as_u64(), Some(2..=6)) {
            let minimum = points
                .iter()
                .filter_map(|p| p["impedance_ohm"]["re"].as_f64())
                .fold(f64::INFINITY, f64::min);
            for value in [
                &report["sweep_qa"]["minimum_impedance_real_ohm"],
                &report["operating_metrics"]["minimum_impedance_real_ohm"],
            ] {
                if value
                    .as_f64()
                    .is_none_or(|v| (v - minimum).abs() > 1e-12 * minimum.abs().max(1.))
                {
                    return Err(
                        "Whole-speaker QA/constraints do not describe final reported impedances"
                            .into(),
                    );
                }
            }
            if report["qa_scope"].as_str().is_none_or(str::is_empty)
                || report["pre_feedback_sweep_qa"].is_null()
            {
                return Err("Final-state whole-speaker provenance missing".into());
            }
            for name in [
                "compact-baseline-fields.pvd",
                "distributed-coupled-fields.pvd",
            ] {
                if !self.files.iter().any(|f| f.name == name) {
                    return Err(
                        "Whole-speaker final or pre-feedback original fields missing".into(),
                    );
                }
            }
            for point in points {
                if matches!(report["schema_version"].as_u64(), Some(3..=6)) {
                    if matches!(report["schema_version"].as_u64(), Some(4..=6))
                        && report["resolved_discretization"]["radial_pml_metric"]
                            != "stretched_radius"
                    {
                        return Err("Corrected cylindrical PML metric identity missing".into());
                    }
                    let diagnostic: RadiationDiagnostic =
                        serde_json::from_value(point["radiation"].clone())
                            .map_err(|e| format!("Missing/invalid radiation diagnostic: {e}"))?;
                    let mut powers = [0.; 4];
                    for (index, name) in [
                        "resolved_driver_input_power_w",
                        "resolved_port_thermal_loss_w",
                        "resolved_cavity_wall_loss_w",
                        "radiated_power_w",
                    ]
                    .iter()
                    .enumerate()
                    {
                        powers[index] =
                            point[*name].as_f64().ok_or("Native signed power missing")?;
                    }
                    diagnostic.validate(powers)?;
                    let speed = report["resolved_discretization"]["sound_speed_m_per_s"]
                        .as_f64()
                        .ok_or("Native medium missing")?;
                    let frequency = point["frequency_hz"]
                        .as_f64()
                        .ok_or("Native frequency missing")?;
                    let expected_radius =
                        10_f64.max(20. * speed / (std::f64::consts::TAU * frequency));
                    if speed <= 0.
                        || (diagnostic.sphere_radius_m - expected_radius).abs()
                            > 1e-12 * expected_radius
                        || report["radiation_scope"].as_str().is_none_or(str::is_empty)
                    {
                        return Err("Native radiation receiver or scope differs".into());
                    }
                }
                if report["schema_version"] == 6 && s.acoustic_feedback {
                    let diagnostic: crate::interface_projection::Diagnostic =
                        serde_json::from_value(point["interface_projection"].clone()).map_err(
                            |e| format!("Original interface projection missing/invalid: {e}"),
                        )?;
                    diagnostic.validate_point(point)?;
                } else if point.get("interface_projection").is_some() {
                    return Err("Interface projection requires schema 6 closed feedback".into());
                }
                let power = point["distributed_acoustic_work_w"]
                    .as_f64()
                    .ok_or("Final distributed acoustic work missing")?;
                let resolved = point["resolved_driver_input_power_w"]
                    .as_f64()
                    .ok_or("Resolved acoustic input power missing")?;
                let difference = power - resolved;
                let tolerance = POWER_ABS_TOL_W + POWER_REL_TOL * power.abs().max(resolved.abs());
                if s.acoustic_feedback {
                    if point["interface_transfer_difference_w"]
                        .as_f64()
                        .is_none_or(|v| (v - difference).abs() > 1e-14)
                        || point["interface_transfer_tolerance_w"].as_f64() != Some(tolerance)
                        || point["interface_transfer_within_tolerance"].as_bool()
                            != Some(difference.abs() <= tolerance)
                    {
                        return Err(
                            "Scalar interface transfer check differs from final native powers"
                                .into(),
                        );
                    }
                } else if !point["interface_transfer_within_tolerance"].is_null() {
                    return Err(
                        "One-way workflow cannot claim a closed feedback power check".into(),
                    );
                }
            }
            let mut expected = Vec::new();
            if let Some(limit) = s.minimum_impedance_ohm {
                expected.push(minimum - limit);
            }
            if let Some(limit) = s.maximum_excursion_m {
                let peak = report["operating_metrics"]["peak_excursion_m"]
                    .as_f64()
                    .ok_or("Final excursion metric missing")?;
                expected.push(limit - peak);
            }
            let margins = report["operating_constraints"]["margins"]
                .as_array()
                .ok_or("Whole-speaker constraint margins missing")?;
            if margins.len() != expected.len()
                || margins.iter().zip(&expected).any(|(a, b)| {
                    a.as_f64()
                        .is_none_or(|v| (v - b).abs() > 1e-12 * b.abs().max(1.))
                })
                || report["operating_constraints"]["feasible"].as_bool()
                    != Some(expected.iter().all(|m| *m >= 0.))
            {
                return Err(
                    "Whole-speaker limits do not match final-state physical bound directions"
                        .into(),
                );
            }
        }
        if let Some(large) = &s.large_signal {
            for (key, expected) in [
                ("frequency_hz", serde_json::json!(large.frequency_hz)),
                (
                    "port_loss_coefficient",
                    serde_json::json!(large.port_loss_coefficient),
                ),
                (
                    "secondary_frequency_hz",
                    serde_json::json!(large.secondary_frequency_hz),
                ),
                (
                    "secondary_voltage_ratio",
                    serde_json::json!(large.secondary_voltage_ratio),
                ),
            ] {
                if report["large_signal"][key] != expected {
                    return Err(format!(
                        "Native large-signal report differs from frozen intent: {key}"
                    ));
                }
            }
            for name in ["distortion.json", "maxspl.json"] {
                if !self.files.iter().any(|f| f.name == name) {
                    return Err("Original nonlinear artifact missing".into());
                }
            }
        }
        if report["large_signal"].is_null() != s.large_signal.is_none()
            || report["sector_3d"].is_null() == s.with_sector_3d
            || report["motor_completion"].is_null()
                == s.motor_completion_input_path
                    .as_ref()
                    .is_some_and(|p| !p.is_empty())
            || report["port_noise"].is_null()
                == s.port_noise_input_path
                    .as_ref()
                    .is_some_and(|p| !p.is_empty())
        {
            return Err("Whole-speaker optional stages differ from original intent".into());
        }
        Ok(report)
    }

    pub(crate) fn validate_object_layout(&self) -> Result<(), String> {
        if self.object_bytes == 0
            || self.object_bytes > MAX_OBJECT_BYTES
            || self.files.is_empty()
            || self.files.len() > 4096
        {
            return Err("Invalid whole-speaker object read budget".into());
        }
        let mut offset = 0_u64;
        let mut previous = "";
        for file in &self.files {
            if file.name.is_empty()
                || file.name.len() > 256
                || file.name.contains(['/', '\\', '\0'])
                || matches!(file.name.as_str(), "." | "..")
                || file.name.as_str() <= previous
                || file.offset != offset
                || file.bytes == 0
                || !valid_hash(&file.sha256)
            {
                return Err("Invalid whole-speaker object member layout".into());
            }
            offset = offset
                .checked_add(file.bytes)
                .ok_or("Object byte count overflow")?;
            previous = &file.name;
        }
        if offset != self.object_bytes {
            return Err("Invalid whole-speaker object byte count".into());
        }
        Ok(())
    }

    /// Verify every original byte while optionally copying one file to private output.
    ///
    /// # Errors
    /// Rejects short/extra/changed bytes and output failures. Failed output must not be published.
    pub fn copy_file(
        &self,
        reader: impl Read,
        name: Option<&str>,
        mut output: impl Write,
    ) -> Result<(), String> {
        self.validate_object_layout()?;
        if name.is_some_and(|name| !self.files.iter().any(|f| f.name == name)) {
            return Err("Original whole-speaker file missing".into());
        }
        let mut reader = reader;
        let mut total = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];
        for file in &self.files {
            let mut remaining = file.bytes;
            let mut file_hash = Sha256::new();
            while remaining > 0 {
                let count = reader
                    .read(&mut buffer[..remaining.min(64 * 1024) as usize])
                    .map_err(|e| e.to_string())?;
                if count == 0 {
                    return Err("Truncated whole-speaker object".into());
                }
                let bytes = &buffer[..count];
                remaining -= count as u64;
                total.update(bytes);
                file_hash.update(bytes);
                if name == Some(file.name.as_str()) {
                    output.write_all(bytes).map_err(|e| e.to_string())?;
                }
            }
            if format!("{:x}", file_hash.finalize()) != file.sha256 {
                return Err(format!(
                    "Changed whole-speaker original file: {}",
                    file.name
                ));
            }
        }
        if reader.read(&mut buffer[..1]).map_err(|e| e.to_string())? != 0
            || format!("{:x}", total.finalize()) != self.object_sha256
        {
            return Err("Changed whole-speaker artifact object".into());
        }
        Ok(())
    }
}

/// Create an enabled standalone study with exact original import evidence.
///
/// # Errors
/// Rejects invalid bindings, unsupported execution intent and inconsistent documents.
pub fn document(request: Request) -> Result<crate::document::ProjectDocument, String> {
    request.settings()?;
    let mut document = crate::document::ProjectDocument::from_studio_json(&request.source_json)
        .map_err(|e| e.to_string())?;
    document.studies[0].study.id = "studio-whole-speaker".into();
    document.studies[0].study.enabled = true;
    document.studies[0].inputs = Some(crate::document::StudyInputs::StudioWholeSpeaker {
        request: Box::new(request),
    });
    document.imports[0].gaps=vec!["Original native axisymmetric template and explicit lumped nonlinear stages; not a measured L150 assembly. Remote/custom-executable execution remains unsupported.".into()];
    document.validate().map_err(|e| e.to_string())?;
    Ok(document)
}

/// Bind complete native whole-speaker metadata to the selected canonical source.
///
/// # Errors
/// Rejects disabled studies, changed snapshots and mixed result/request identities.
pub fn bind(
    document: &crate::document::ProjectDocument,
    study_id: &str,
    value: serde_json::Value,
) -> Result<Run, String> {
    document.validate().map_err(|e| e.to_string())?;
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("Enabled whole-speaker study missing")?;
    let Some(crate::document::StudyInputs::StudioWholeSpeaker { request }) = &study.inputs else {
        return Err("Selected study is not frozen whole-speaker".into());
    };
    let run: Run = serde_json::from_value(value).map_err(|e| e.to_string())?;
    run.validate(request)?;
    if run.study_id != study_id
        || run.canonical_document_sha256
            != digest(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
    {
        return Err("Whole-speaker result belongs to different scientific inputs".into());
    }
    Ok(run)
}

/// Verified file-generation and bounded member access for native archive readers.
pub mod object;

pub mod controls;

/// Check executed numerical and physical controls against the frozen request.
pub(crate) fn validate_configuration(
    s: &Settings,
    report: &serde_json::Value,
) -> Result<(), String> {
    let c = &report["configuration"];
    if c.get("spatial_only").map_or(s.spatial_only, |value| {
        value.as_bool() != Some(s.spatial_only)
    }) {
        return Err("Executed study mode differs from frozen intent".into());
    }

    let actual_policy = if c["spatial_source"].is_null() {
        crate::spatial_source::Policy::LegacyP1
    } else {
        serde_json::from_value(c["spatial_source"].clone()).map_err(|e| e.to_string())?
    };
    if actual_policy != s.spatial_source {
        return Err("Spatial source control differs from frozen intent".into());
    }
    for (key, expected) in [
        ("frequencies_hz", serde_json::json!(s.frequencies_hz)),
        ("voltage_rms_v", s.voltage_rms_v.into()),
        ("quick_mode", s.quick.into()),
        ("sector_3d_enabled", s.with_sector_3d.into()),
        ("acoustic_feedback_enabled", s.acoustic_feedback.into()),
        (
            "minimum_impedance_real_ohm",
            serde_json::json!(s.minimum_impedance_ohm),
        ),
        (
            "maximum_excursion_m",
            serde_json::json!(s.maximum_excursion_m),
        ),
    ] {
        if c[key] != expected {
            return Err(format!(
                "Whole-speaker report control differs from frozen intent: {key}"
            ));
        }
    }
    if c["acoustic_cells_per_interval"] != serde_json::json!(s.acoustic_cells_per_interval)
        || s.acoustic_cells_per_interval.is_some_and(|cells| {
            report["resolved_discretization"]["physical_cells_per_interval"]
                != serde_json::json!(cells)
        })
    {
        return Err("Actual acoustic interval resolution differs from frozen intent".into());
    }
    for (key, expected) in [
        ("structural_radial_cells", s.structural_radial_cells),
        ("structural_axial_cells", s.structural_axial_cells),
    ] {
        if c[key] != serde_json::json!(expected) {
            return Err(format!("Structural mesh intent differs: {key}"));
        }
    }
    if s.structural_radial_cells.is_some() || s.structural_axial_cells.is_some() {
        let actual: StructuralMesh =
            serde_json::from_value(report["source_discretization"].clone())
                .map_err(|e| e.to_string())?;
        actual.validate()?;
        if actual.radial_cells != s.structural_radial_cells.unwrap_or(6)
            || actual.axial_cells != s.structural_axial_cells.unwrap_or(1)
        {
            return Err("Actual structural mesh differs from frozen request".into());
        }
        if s.spatial_source.is_legacy()
            && let Some(points) = report["spatial_reference"]["points"].as_array()
            && points
                .iter()
                .any(|p| p["solid_dofs"] != serde_json::json!(2 * actual.nodes))
        {
            return Err("Actual spatial structural DOFs differ from source mesh".into());
        }
    }
    if c["pml_reference_hz"] != serde_json::json!(s.pml_reference_hz) {
        return Err("Whole-speaker PML sizing intent differs from frozen request".into());
    }
    if let Some(reference) = s.pml_reference_hz {
        let d = &report["resolved_discretization"];
        let speed = d["sound_speed_m_per_s"]
            .as_f64()
            .ok_or("Actual sound speed missing")?;
        let thickness = d["pml_thickness_m"]
            .as_f64()
            .ok_or("Actual PML thickness missing")?;
        let sigma = d["pml_sigma_max"]
            .as_f64()
            .ok_or("Actual PML stretch missing")?;
        // Quadratic stretch: factor 3, round trip: factor 2, original 1% reflection target.
        let expected = -3. * 0.01_f64.ln()
            / (2. * (2. * std::f64::consts::PI * reference / speed) * thickness);
        if d["pml_reference_hz"] != serde_json::json!(reference)
            || !expected.is_finite()
            || !sigma.is_finite()
            || sigma <= 0.
            || (sigma - expected).abs() > 1e-12 * expected.abs().max(1.)
        {
            return Err("Actual PML stretch differs from frozen sizing reference".into());
        }
    }
    if c["resolved_geometry"]
        != serde_json::to_value(&s.resolved_geometry).map_err(|e| e.to_string())?
    {
        return Err("Whole-speaker resolved geometry differs from frozen intent".into());
    }
    let actual_geometry = report["resolved_discretization"].get("geometry");
    if (s.resolved_geometry.is_some() || actual_geometry.is_some())
        && report["resolved_discretization"]["geometry"]
            != serde_json::to_value(s.resolved_geometry.clone().unwrap_or_default())
                .map_err(|e| e.to_string())?
    {
        return Err("Actual resolved geometry differs from frozen intent".into());
    }
    Ok(())
}
