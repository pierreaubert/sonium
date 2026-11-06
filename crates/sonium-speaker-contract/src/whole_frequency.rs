//! Controlled nested whole-speaker sweeps; sampled agreement never qualifies the physics.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::{self, Run},
    whole_design::ResponseModel,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Required discriminator for durable untagged campaign journals.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    WholeSpeakerFrequency,
}

/// Portable link to the exact original design trial and its objective model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignOrigin {
    pub design_plan_sha256: String,
    pub case_index: usize,
    pub source_document_sha256: String,
    pub response_model: ResponseModel,
}

/// Three independently executed grids with frozen physics, drive and operating limits.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema_version: u32,
    pub kind: Kind,
    pub baseline: ProjectDocument,
    pub study_id: String,
    /// Empirical relative-change criterion, not a physical error bound.
    pub relative_criterion: f64,
    #[serde(default, skip_serializing_if = "ResponseModel::is_scalar")]
    pub response_model: ResponseModel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_origin: Option<DesignOrigin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_origin: Option<crate::whole_frequency_local::Origin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_mesh_origin: Option<crate::whole_frequency_mesh::Origin>,
}
impl Plan {
    /// Freeze a bounded nested frequency study without changing the original document.
    ///
    /// # Errors
    /// Rejects disabled/non-whole sources, invalid original requests, grids or budgets.
    pub fn prepare(baseline: ProjectDocument, study_id: String) -> Result<Self, String> {
        Self::prepare_for_model(baseline, study_id, ResponseModel::ScalarCondensed)
    }
    /// Freeze the explicitly selected model without changing its original source.
    ///
    /// # Errors
    /// Rejects unavailable spatial intent or the same invalid sources and grids as `prepare`.
    pub fn prepare_for_model(
        baseline: ProjectDocument,
        study_id: String,
        response_model: ResponseModel,
    ) -> Result<Self, String> {
        // Initial 1% sampled-change policy; it is recorded before any solve.
        let plan = Self {
            schema_version: 1,
            kind: Kind::WholeSpeakerFrequency,
            baseline,
            study_id,
            relative_criterion: 0.01,
            response_model,
            design_origin: None,
            local_origin: None,
            joint_mesh_origin: None,
        };
        plan.grids()?;
        Ok(plan)
    }
    /// Freeze a frequency follow-up from an actual original design-trial document.
    ///
    /// Keeps the model, geometry, drive, limits and imports without adopting the
    /// trial or replacing a workspace. Only derived frequency lists may change.
    ///
    /// # Errors
    /// Rejects changed original cases, invalid designs, indices or frequency budgets.
    pub fn from_design(
        design: &crate::whole_design::Plan,
        original: &ProjectDocument,
        case_index: usize,
    ) -> Result<Self, String> {
        design.validate_case(original, case_index)?;
        let mut plan = Self::prepare_for_model(
            original.clone(),
            design.study_id.clone(),
            design.response_model,
        )?;
        plan.design_origin = Some(DesignOrigin {
            design_plan_sha256: design.fingerprint()?,
            case_index,
            source_document_sha256: format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(original).map_err(|e| e.to_string())?)
            ),
            response_model: design.response_model,
        });
        plan.grids()?;
        Ok(plan)
    }
    /// Borrow the original common mesh link through direct or local sampling studies.
    pub fn common_mesh_origin(&self) -> Option<&crate::whole_frequency_mesh::Origin> {
        self.joint_mesh_origin.as_ref().or_else(|| {
            self.local_origin
                .as_ref()
                .and_then(|o| o.joint_mesh_origin.as_ref())
        })
    }
    fn request(&self) -> Result<&studio_whole::Request, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        if self.schema_version != 1
            || !self.relative_criterion.is_finite()
            || !(0.0..=1.0).contains(&self.relative_criterion)
            || self.relative_criterion == 0.
        {
            return Err("Invalid whole-speaker frequency plan version or criterion".into());
        }
        let study = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id && s.study.enabled)
            .ok_or("Enabled whole-speaker source missing")?;
        let Some(StudyInputs::StudioWholeSpeaker { request }) = &study.inputs else {
            return Err(
                "Frequency campaign requires an explicit frozen whole-speaker source".into(),
            );
        };
        self.response_model.validate_source(&request.settings()?)?;
        if let Some(origin) = &self.design_origin {
            let hash = |s: &str| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            };
            if !hash(&origin.design_plan_sha256)
                || !hash(&origin.source_document_sha256)
                || origin.case_index >= crate::whole_design::MAX_CASES
                || origin.response_model != self.response_model
                || origin.source_document_sha256
                    != format!(
                        "{:x}",
                        Sha256::digest(
                            serde_json::to_vec(&self.baseline).map_err(|e| e.to_string())?
                        )
                    )
            {
                return Err(
                    "Frequency follow-up differs from its original design source or model".into(),
                );
            }
        }
        if let Some(origin) = &self.joint_mesh_origin {
            if self.design_origin.is_some()
                || self.local_origin.is_some()
                || !self.response_model.is_spatial()
                || origin.source_document_sha256
                    != crate::whole_frequency_mesh::document_hash(&self.baseline)?
            {
                return Err(
                    "Frequency study differs from its direct common fine mesh source".into(),
                );
            }
            origin.validate_frequency_source(&request.settings()?, self.relative_criterion)?;
        }
        if let Some(origin) = &self.local_origin {
            origin.validate(self)?;
        }
        Ok(request)
    }
    /// Return baseline, midpoint and quarter-point grids with original sample bits retained.
    ///
    /// # Errors
    /// Rejects invalid sources or more than 32 base / 128 finest samples.
    pub fn grids(&self) -> Result<[Vec<f64>; 3], String> {
        crate::guide_frequency::nested_grids(&self.request()?.settings()?.frequencies_hz)
    }
    /// Build one exact controlled case; only its selected frequency list may change.
    ///
    /// # Errors
    /// Rejects invalid plans/indices, origin bindings or derived canonical documents.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        let grids = self.grids()?;
        let grid = grids
            .get(index)
            .ok_or("Whole-speaker frequency case index out of bounds")?;
        if index == 0 {
            return Ok(self.baseline.clone());
        }
        with_frequencies(&self.baseline, &self.study_id, grid)
    }
    /// Validate case values while retaining original serialized source evidence.
    ///
    /// The baseline remains byte-exact. Derived configuration JSON may differ in
    /// key ordering or whitespace across dependency features; every parsed value,
    /// asset, import and other document field must match the planned case.
    /// Original input hashes and artifact binding remain separate obligations.
    ///
    /// # Errors
    /// Rejects changed case values, original evidence, invalid JSON or indices.
    pub fn validate_case(&self, document: &ProjectDocument, index: usize) -> Result<(), String> {
        let mut expected = self.case_document(index)?;
        if index != 0 {
            let current = document
                .studies
                .iter()
                .find(|s| s.study.id == self.study_id)
                .and_then(|s| s.inputs.as_ref());
            let expected = expected
                .studies
                .iter_mut()
                .find(|s| s.study.id == self.study_id)
                .and_then(|s| s.inputs.as_mut());
            if let (
                Some(StudyInputs::StudioWholeSpeaker { request: current }),
                Some(StudyInputs::StudioWholeSpeaker { request: expected }),
            ) = (current, expected)
            {
                let a: serde_json::Value =
                    serde_json::from_str(&current.source_json).map_err(|e| e.to_string())?;
                let b: serde_json::Value =
                    serde_json::from_str(&expected.source_json).map_err(|e| e.to_string())?;
                if a == b {
                    expected.source_json.clone_from(&current.source_json);
                }
            }
        }
        if document != &expected {
            return Err("Whole-speaker frequency case differs from frozen plan".into());
        }
        Ok(())
    }
    /// Hash the validated frozen plan, including its declared comparison criterion.
    ///
    /// # Errors
    /// Rejects invalid cases or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        for index in 0..3 {
            self.case_document(index)?;
        }
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}

/// Original operating-limit and model-consistency observations for one grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Primary metrics come from the distributed source when scalar stages were not run.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spatial_only: bool,
    pub frequencies_hz: Vec<f64>,
    pub peak_excursion_m: f64,
    pub minimum_real_impedance_ohm: f64,
    pub operating_feasible: bool,
    pub scalar_interface_met: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial: Option<[crate::whole_spatial_frequency::Grid; 2]>,
}
/// Worst sampled changes; complex pressure and impedance are compared before magnitudes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pair {
    /// Separate complex pressure comparisons for P1 and two-face reference motions.
    pub spatial_pressure: Option<[ReferencePair; 2]>,
    pub common_impedance_relative: f64,
    pub common_pressure_relative: f64,
    pub inserted_impedance_prediction_relative: f64,
    pub inserted_pressure_prediction_relative: f64,
    pub peak_excursion_relative: f64,
    pub repeated_samples_met: bool,
    pub inserted_predictions_met: bool,
    pub peak_change_met: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial: Option<[crate::whole_spatial_frequency::Comparison; 2]>,
}
/// Original spatial companion pressure, assessed independently for each motion model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferencePair {
    pub motion: crate::spatial_reference::Motion,
    pub common_relative: f64,
    pub prediction_relative: f64,
    pub repeated_samples_met: bool,
    pub inserted_predictions_met: bool,
}
/// Reconstructed evidence, never a physical convergence or design-acceptance certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub relative_criterion: f64,
    pub cases: [Case; 3],
    pub pairs: [Pair; 2],
    pub qualification: String,
    #[serde(default, skip_serializing_if = "ResponseModel::is_scalar")]
    pub response_model: ResponseModel,
}
fn number(v: &serde_json::Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("Finite whole-speaker observation missing".into())
}
fn complex(v: &serde_json::Value) -> Result<[f64; 2], String> {
    Ok([number(&v["re"])?, number(&v["im"])?])
}
pub(crate) fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    // 1e-12 in each quantity's native unit (Pa / ohm) is an explicit absolute
    // comparison floor, not an audibility or physical-accuracy threshold.
    let scale = a.iter().chain(&b).fold(1e-12_f64, |s, v| s.max(v.abs()));
    let a = a.map(|v| v / scale);
    let b = b.map(|v| v / scale);
    (a[0] - b[0]).hypot(a[1] - b[1]) / a[0].hypot(a[1]).max(b[0].hypot(b[1])).max(1e-12 / scale)
}
pub(crate) fn interpolate(
    left: [f64; 2],
    right: [f64; 2],
    weight: f64,
) -> Result<[f64; 2], String> {
    let expected = std::array::from_fn(|j| left[j] * (1. - weight) + right[j] * weight);
    if expected.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite frequency interpolation".into());
    }
    Ok(expected)
}
fn reference_pressure(
    report: &serde_json::Value,
    index: usize,
    motion: usize,
) -> Result<[f64; 2], String> {
    let value =
        &report["spatial_reference"]["points"][2 * index + motion]["far_field_pressure_rms_pa"];
    if value.as_array().is_none_or(|a| a.len() != 2) {
        return Err("Spatial pressure observation missing".into());
    }
    Ok([number(&value[0])?, number(&value[1])?])
}
fn compare(
    coarse: &serde_json::Value,
    fine: &serde_json::Value,
    a: &Case,
    b: &Case,
    limit: f64,
) -> Result<Pair, String> {
    let ca = coarse["frequency_points"]
        .as_array()
        .ok_or("Coarse observations missing")?;
    let cb = fine["frequency_points"]
        .as_array()
        .ok_or("Fine observations missing")?;
    let mut common = [0_f64; 2];
    let mut prediction = [0_f64; 2];
    for (i, point) in cb.iter().enumerate() {
        for (q, key) in ["impedance_ohm", "far_field_pressure_rms_pa"]
            .iter()
            .enumerate()
        {
            let actual = complex(&point[key])?;
            if i % 2 == 0 {
                common[q] = common[q].max(distance(actual, complex(&ca[i / 2][key])?));
            } else {
                let left = complex(&ca[i / 2][key])?;
                let right = complex(&ca[i / 2 + 1][key])?;
                // Use the actual representable frequency, not an assumed exact
                // half-step when endpoint spacing is only a few float ULPs.
                let weight = (b.frequencies_hz[i] - a.frequencies_hz[i / 2])
                    / (a.frequencies_hz[i / 2 + 1] - a.frequencies_hz[i / 2]);
                let expected = interpolate(left, right, weight)?;
                prediction[q] = prediction[q].max(distance(actual, expected));
            }
        }
    }
    let peak = (a.peak_excursion_m - b.peak_excursion_m).abs()
        / a.peak_excursion_m.max(b.peak_excursion_m).max(1e-12);
    let spatial_pressure =
        if coarse.get("spatial_reference").is_some() && fine.get("spatial_reference").is_some() {
            let mut pairs = Vec::new();
            let reference: crate::spatial_reference::Report =
                serde_json::from_value(coarse["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            let policy = reference
                .source
                .as_ref()
                .map_or(crate::spatial_source::Policy::LegacyP1, |s| s.policy);
            for (motion, kind) in policy.motions().into_iter().enumerate() {
                let mut common = 0_f64;
                let mut prediction = 0_f64;
                for i in 0..cb.len() {
                    let actual = reference_pressure(fine, i, motion)?;
                    if i % 2 == 0 {
                        common = common
                            .max(distance(actual, reference_pressure(coarse, i / 2, motion)?));
                    } else {
                        let weight = (b.frequencies_hz[i] - a.frequencies_hz[i / 2])
                            / (a.frequencies_hz[i / 2 + 1] - a.frequencies_hz[i / 2]);
                        prediction = prediction.max(distance(
                            actual,
                            interpolate(
                                reference_pressure(coarse, i / 2, motion)?,
                                reference_pressure(coarse, i / 2 + 1, motion)?,
                                weight,
                            )?,
                        ));
                    }
                }
                pairs.push(ReferencePair {
                    motion: kind,
                    common_relative: common,
                    prediction_relative: prediction,
                    repeated_samples_met: common <= limit,
                    inserted_predictions_met: prediction <= limit,
                });
            }
            Some(
                pairs
                    .try_into()
                    .map_err(|_| "Two spatial motions required")?,
            )
        } else {
            None
        };
    Ok(Pair {
        spatial_pressure,
        common_impedance_relative: common[0],
        common_pressure_relative: common[1],
        inserted_impedance_prediction_relative: prediction[0],
        inserted_pressure_prediction_relative: prediction[1],
        peak_excursion_relative: peak,
        repeated_samples_met: common.iter().all(|v| *v <= limit),
        inserted_predictions_met: prediction.iter().all(|v| *v <= limit),
        peak_change_met: peak <= limit,
        spatial: None,
    })
}

/// Bind every original result and reconstruct separate sampled frequency criteria.
///
/// Documents must match the plan's cases, allowing derived JSON key ordering. Full object/member verification is
/// the caller's separate storage obligation; no worker or file I/O occurs here.
///
/// # Errors
/// Rejects changed cases, mixed inputs, invalid native reports or missing finite observations.
pub fn assess(
    plan: &Plan,
    documents: &[ProjectDocument; 3],
    runs: &[Run; 3],
) -> Result<Assessment, String> {
    let grids = plan.grids()?;
    let mut reports = Vec::new();
    let mut cases = Vec::new();
    for i in 0..3 {
        plan.validate_case(&documents[i], i)?;
        let bound = studio_whole::bind(
            &documents[i],
            &plan.study_id,
            serde_json::to_value(&runs[i]).map_err(|e| e.to_string())?,
        )?;
        let report: serde_json::Value =
            serde_json::from_str(&bound.report_json).map_err(|e| e.to_string())?;
        let settings = document_request(&documents[i], &plan.study_id)?.settings()?;
        if settings.spatial_only {
            if !plan.response_model.is_spatial() {
                return Err(
                    "Spatial-only frequency studies require their own response model".into(),
                );
            }
            let original: crate::spatial_reference::Report =
                serde_json::from_value(report["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            let spatial = crate::whole_spatial_frequency::grids(&original, &settings)?;
            let primary = &spatial[0].operating;
            cases.push(Case {
                spatial_only: true,
                frequencies_hz: grids[i].clone(),
                peak_excursion_m: primary.peak_axial_excursion_m,
                minimum_real_impedance_ohm: primary
                    .minimum_impedance_real_ohm
                    .ok_or("Original spatial impedance unavailable")?,
                operating_feasible: primary.feasible,
                scalar_interface_met: None,
                spatial: Some(spatial),
            });
            reports.push(report);
            continue;
        }
        let points = report["frequency_points"]
            .as_array()
            .ok_or("Whole-speaker points missing")?;
        if points.len() != grids[i].len() {
            return Err("Whole-speaker frequency count differs".into());
        }
        let statuses = points
            .iter()
            .map(|p| p["interface_transfer_within_tolerance"].as_bool())
            .collect::<Vec<_>>();
        if number(&report["operating_metrics"]["peak_excursion_m"])? < 0. {
            return Err("Negative peak excursion observation".into());
        }
        let spatial = if plan.response_model.is_spatial() {
            let original: crate::spatial_reference::Report =
                serde_json::from_value(report["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            let request = document_request(&documents[i], &plan.study_id)?;
            Some(crate::whole_spatial_frequency::grids(
                &original,
                &request.settings()?,
            )?)
        } else {
            None
        };
        cases.push(Case {
            spatial_only: false,
            frequencies_hz: grids[i].clone(),
            peak_excursion_m: number(&report["operating_metrics"]["peak_excursion_m"])?,
            minimum_real_impedance_ohm: number(
                &report["operating_metrics"]["minimum_impedance_real_ohm"],
            )?,
            operating_feasible: report["operating_constraints"]["feasible"]
                .as_bool()
                .ok_or("Operating feasibility missing")?,
            scalar_interface_met: if statuses.iter().any(Option::is_none) {
                None
            } else {
                Some(statuses.iter().all(|s| *s == Some(true)))
            },
            spatial,
        });
        reports.push(report);
    }
    let spatial_only = document_request(&plan.baseline, &plan.study_id)?
        .settings()?
        .spatial_only;
    let mut pairs = if spatial_only {
        let mut pairs = Vec::new();
        for i in 0..2 {
            let a = serde_json::from_value(reports[i]["spatial_reference"].clone())
                .map_err(|e| e.to_string())?;
            let b = serde_json::from_value(reports[i + 1]["spatial_reference"].clone())
                .map_err(|e| e.to_string())?;
            let comparisons = crate::whole_spatial_frequency::pairs(
                &a,
                &b,
                &document_request(&documents[i], &plan.study_id)?.settings()?,
                &document_request(&documents[i + 1], &plan.study_id)?.settings()?,
                plan.relative_criterion,
            )?;
            let primary = &comparisons[0];
            pairs.push(Pair {
                spatial_pressure: Some(comparisons.clone().map(|c| ReferencePair {
                    motion: c.motion,
                    common_relative: c.common_pressure_relative,
                    prediction_relative: c.inserted_pressure_prediction_relative,
                    repeated_samples_met: c.common_pressure_relative <= plan.relative_criterion,
                    inserted_predictions_met: c.inserted_pressure_prediction_relative
                        <= plan.relative_criterion,
                })),
                common_impedance_relative: primary
                    .common_impedance_relative
                    .ok_or("Spatial impedance comparison unavailable")?,
                common_pressure_relative: primary.common_pressure_relative,
                inserted_impedance_prediction_relative: primary
                    .inserted_impedance_prediction_relative
                    .ok_or("Spatial impedance prediction unavailable")?,
                inserted_pressure_prediction_relative: primary
                    .inserted_pressure_prediction_relative,
                peak_excursion_relative: primary.peak_excursion_relative,
                repeated_samples_met: primary.repeated_samples_met,
                inserted_predictions_met: primary.inserted_predictions_met,
                peak_change_met: primary.peak_change_met,
                spatial: Some(comparisons),
            });
        }
        pairs.try_into().map_err(|_| "Two spatial pairs required")?
    } else {
        [
            compare(
                &reports[0],
                &reports[1],
                &cases[0],
                &cases[1],
                plan.relative_criterion,
            )?,
            compare(
                &reports[1],
                &reports[2],
                &cases[1],
                &cases[2],
                plan.relative_criterion,
            )?,
        ]
    };
    if plan.response_model.is_spatial() && !spatial_only {
        for (i, pair) in pairs.iter_mut().enumerate() {
            let a: crate::spatial_reference::Report =
                serde_json::from_value(reports[i]["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            let b: crate::spatial_reference::Report =
                serde_json::from_value(reports[i + 1]["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            pair.spatial = Some(crate::whole_spatial_frequency::pairs(
                &a,
                &b,
                &document_request(&documents[i], &plan.study_id)?.settings()?,
                &document_request(&documents[i + 1], &plan.study_id)?.settings()?,
                plan.relative_criterion,
            )?);
        }
    }
    Ok(Assessment {
        schema_version: if plan.response_model.is_spatial() {
            2
        } else {
            1
        },
        plan_sha256: plan.fingerprint()?,
        relative_criterion: plan.relative_criterion,
        cases: cases.try_into().map_err(|_| "Three cases required")?,
        pairs,
        qualification: "unqualified".into(),
        response_model: plan.response_model,
    })
}
pub(crate) fn document_request<'a>(
    document: &'a ProjectDocument,
    study_id: &str,
) -> Result<&'a studio_whole::Request, String> {
    document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .and_then(|s| s.inputs.as_ref())
        .and_then(|i| match i {
            StudyInputs::StudioWholeSpeaker { request } => Some(request.as_ref()),
            _ => None,
        })
        .ok_or("Whole-speaker frequency source missing".into())
}

pub(crate) fn with_frequencies(
    source: &ProjectDocument,
    study_id: &str,
    grid: &[f64],
) -> Result<ProjectDocument, String> {
    let request = document_request(source, study_id)?;
    let mut controls = request.controls()?;
    controls.frequencies_hz = grid.to_vec();
    let edited = source
        .imports
        .iter()
        .filter(|r| r.format == "speaker-studio-config-v1")
        .find_map(|r| request.with_controls(&controls, &r.original_json).ok())
        .ok_or("Whole-speaker frequency origin binding missing")?;
    let mut document = source.clone();
    let study = document
        .studies
        .iter_mut()
        .find(|s| s.study.id == study_id)
        .ok_or("Whole-speaker source missing")?;
    study.inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited),
    });
    document.validate().map_err(|e| e.to_string())?;
    Ok(document)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn case(frequencies: Vec<f64>, peak: f64) -> Case {
        Case {
            spatial_only: false,
            frequencies_hz: frequencies,
            peak_excursion_m: peak,
            minimum_real_impedance_ohm: 6.,
            operating_feasible: false,
            scalar_interface_met: Some(false),
            spatial: None,
        }
    }
    fn report(values: &[[f64; 2]]) -> serde_json::Value {
        serde_json::json!({"frequency_points":values.iter().map(|v|serde_json::json!({"impedance_ohm":{"re":v[0],"im":v[1]},"far_field_pressure_rms_pa":{"re":v[0],"im":v[1]}})).collect::<Vec<_>>()})
    }
    #[test]
    fn complex_interpolation_keeps_phase_and_separate_peak_failure() {
        let a = case(vec![100., 200.], 1.);
        let b = case(vec![100., 150., 200.], 2.);
        let p = compare(
            &report(&[[1., 0.], [-1., 0.]]),
            &report(&[[1., 0.], [0., 0.], [-1., 0.]]),
            &a,
            &b,
            0.01,
        )
        .unwrap();
        assert!(p.repeated_samples_met && p.inserted_predictions_met);
        assert!(!p.peak_change_met);
        assert_eq!(p.peak_excursion_relative, 0.5);
    }
    #[test]
    fn common_changes_cannot_hide_behind_inserted_predictions() {
        let a = case(vec![100., 200.], 1.);
        let b = case(vec![100., 150., 200.], 1.);
        let p = compare(
            &report(&[[1., 0.], [1., 0.]]),
            &report(&[[2., 0.], [1., 0.], [1., 0.]]),
            &a,
            &b,
            0.01,
        )
        .unwrap();
        assert!(!p.repeated_samples_met);
        assert!(p.inserted_predictions_met && p.peak_change_met);
    }
    #[test]
    fn comparison_uses_actual_inserted_frequency_and_safe_extreme_norms() {
        let a = case(vec![1., 2.], 1.);
        let b = case(vec![1., 1.4, 2.], 1.);
        let p = compare(
            &report(&[[0., 0.], [10., 0.]]),
            &report(&[[0., 0.], [4., 0.], [10., 0.]]),
            &a,
            &b,
            0.01,
        )
        .unwrap();
        assert!(p.inserted_predictions_met);
        assert_eq!(distance([f64::MAX, 0.], [-f64::MAX, 0.]), 2.);
        assert_eq!(distance([0., 0.], [0., 0.]), 0.);
    }
}
