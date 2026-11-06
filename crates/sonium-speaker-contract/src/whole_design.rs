//! Frozen Cartesian whole-speaker geometry trials with guarded sampled response scores.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    studio_whole::{self, Run},
    whole_geometry::Geometry,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Existing exploratory campaign scale; never admit an unbounded design grid.
pub const MAX_CASES: usize = 9;
/// Bound total frequency work independently of a single ordinary sweep.
pub const MAX_FREQUENCIES: usize = 128;
/// Required durable discriminator, separate from frequency and guide campaigns.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    WholeSpeakerDesign,
}
/// Physical parameters of the existing resolved axisymmetric template, in metres.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Parameter {
    CavityDepth,
    EnclosureRadius,
    BaffleRadius,
    BaffleHalfThickness,
    BottomThickness,
    PortInnerRadius,
    PortOuterRadius,
    PortEndCorrection,
}
impl Parameter {
    /// All supported physical design coordinates.
    pub const ALL: [Self; 8] = [
        Self::CavityDepth,
        Self::EnclosureRadius,
        Self::BaffleRadius,
        Self::BaffleHalfThickness,
        Self::BottomThickness,
        Self::PortInnerRadius,
        Self::PortOuterRadius,
        Self::PortEndCorrection,
    ];
    /// Return a stable user-facing physical name.
    pub fn label(self) -> &'static str {
        match self {
            Self::CavityDepth => "Cavity depth",
            Self::EnclosureRadius => "Enclosure radius",
            Self::BaffleRadius => "Baffle radius",
            Self::BaffleHalfThickness => "Baffle half thickness",
            Self::BottomThickness => "Bottom thickness",
            Self::PortInnerRadius => "Port inner radius",
            Self::PortOuterRadius => "Port outer radius",
            Self::PortEndCorrection => "Port end correction",
        }
    }
    fn set(self, g: &mut Geometry, value: f64) {
        match self {
            Self::CavityDepth => g.cavity_depth_m = value,
            Self::EnclosureRadius => g.enclosure_radius_m = value,
            Self::BaffleRadius => g.baffle_radius_m = value,
            Self::BaffleHalfThickness => g.baffle_half_thickness_m = value,
            Self::BottomThickness => g.enclosure_bottom_thickness_m = value,
            Self::PortInnerRadius => g.port_inner_radius_m = value,
            Self::PortOuterRadius => g.port_outer_radius_m = value,
            Self::PortEndCorrection => g.port_end_correction_m = value,
        }
    }
}
/// One explicit two/three-level physical axis; combinations must all be valid.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    pub parameter: Parameter,
    pub lower_m: f64,
    pub upper_m: f64,
    pub samples: usize,
}
impl Axis {
    /// Generate strictly increasing representable SI values.
    ///
    /// # Errors
    /// Rejects nonfinite/reversed bounds, unsupported counts and collapsed midpoints.
    pub fn values(&self) -> Result<Vec<f64>, String> {
        if !self.lower_m.is_finite()
            || !self.upper_m.is_finite()
            || self.lower_m >= self.upper_m
            || !(2..=3).contains(&self.samples)
        {
            return Err(
                "Design axis needs finite increasing bounds and two or three levels".into(),
            );
        }
        let values = if self.samples == 2 {
            vec![self.lower_m, self.upper_m]
        } else {
            vec![
                self.lower_m,
                self.lower_m * 0.5 + self.upper_m * 0.5,
                self.upper_m,
            ]
        };
        if values.iter().any(|v| !v.is_finite()) || values.windows(2).any(|p| p[0] >= p[1]) {
            return Err("Design axis levels are not distinct representable values".into());
        }
        Ok(values)
    }
}
/// Explicit objective source; both original workflows remain available for inspection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseModel {
    #[default]
    ScalarCondensed,
    SpatialP1,
    /// Distributed source using the frozen consistent P1/P2 degree and force policy.
    SpatialSource,
}
impl ResponseModel {
    pub(crate) fn is_scalar(&self) -> bool {
        *self == Self::ScalarCondensed
    }
    /// Whether the objective uses the distributed spatial companion.
    pub fn is_spatial(self) -> bool {
        self != Self::ScalarCondensed
    }
    pub(crate) fn validate_source(self, settings: &studio_whole::Settings) -> Result<(), String> {
        if self.is_spatial() && !settings.spatial_reference {
            return Err("Spatial assessment requires an explicitly enabled companion".into());
        }
        if (self == Self::SpatialP1 && !settings.spatial_source.is_legacy())
            || (self == Self::SpatialSource && settings.spatial_source.is_legacy())
        {
            return Err("Campaign objective differs from its frozen degree/force policy".into());
        }
        Ok(())
    }
    /// Name the actual fields used for scores and operating checks.
    pub fn label(self) -> &'static str {
        match self {
            Self::ScalarCondensed => "Scalar condensed",
            Self::SpatialP1 => "Distributed two-face P1",
            Self::SpatialSource => "Distributed consistent source (frozen degree)",
        }
    }
}
/// Exact baseline, explicit target at each original frequency and up to two physical axes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema_version: u32,
    pub kind: Kind,
    pub baseline: ProjectDocument,
    pub study_id: String,
    pub axes: Vec<Axis>,
    pub target_db: Vec<f64>,
    #[serde(default, skip_serializing_if = "ResponseModel::is_scalar")]
    pub response_model: ResponseModel,
}
impl Plan {
    /// Freeze all inputs and targets before any trial is admitted.
    ///
    /// # Errors
    /// Rejects invalid sources, unsupported model scope, axes, targets or work budgets.
    pub fn prepare(
        baseline: ProjectDocument,
        study_id: String,
        axes: Vec<Axis>,
        target_db: Vec<f64>,
    ) -> Result<Self, String> {
        Self::prepare_for_model(
            baseline,
            study_id,
            axes,
            target_db,
            ResponseModel::ScalarCondensed,
        )
    }
    /// Freeze the selected response model, targets and physical trials together.
    ///
    /// # Errors
    /// Rejects unavailable spatial source intent or the same invalid scientific inputs as `prepare`.
    pub fn prepare_for_model(
        baseline: ProjectDocument,
        study_id: String,
        axes: Vec<Axis>,
        target_db: Vec<f64>,
        response_model: ResponseModel,
    ) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            kind: Kind::WholeSpeakerDesign,
            baseline,
            study_id,
            axes,
            target_db,
            response_model,
        };
        plan.geometries()?;
        Ok(plan)
    }
    fn request(&self) -> Result<&studio_whole::Request, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        if self.schema_version != 1
            || !(1..=2).contains(&self.axes.len())
            || (self.axes.len() == 2 && self.axes[0].parameter == self.axes[1].parameter)
        {
            return Err(
                "Design plan requires version 1 and one or two distinct physical axes".into(),
            );
        }
        let study = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id && s.study.enabled)
            .ok_or("Enabled whole-speaker source missing")?;
        let Some(StudyInputs::StudioWholeSpeaker { request }) = &study.inputs else {
            return Err("Whole-speaker design requires a frozen native source".into());
        };
        let settings = request.settings()?;
        self.response_model.validate_source(&settings)?;
        if self.response_model == ResponseModel::ScalarCondensed && !settings.acoustic_feedback {
            return Err(
                "Whole-speaker design scores require the resolved feedback workflow".into(),
            );
        }
        if settings.frequencies_hz.len() > MAX_FREQUENCIES
            || self.target_db.len() != settings.frequencies_hz.len()
            || self.target_db.iter().any(|v| !v.is_finite())
        {
            return Err("Design requires one finite target per original frequency and at most 128 frequencies".into());
        }
        Ok(request)
    }
    /// Generate the exact baseline first, then every declared Cartesian combination.
    ///
    /// Identical baseline corners are reused; invalid combinations are refused,
    /// never dropped. The original document remains exact even with implicit geometry.
    ///
    /// # Errors
    /// Rejects invalid axes, geometry, duplicate dimensions or more than nine cases.
    pub fn geometries(&self) -> Result<Vec<Geometry>, String> {
        let original = self.request()?.controls()?.resolved_geometry;
        let mut combinations = vec![original.clone()];
        for axis in &self.axes {
            let mut next = Vec::new();
            for g in &combinations {
                for value in axis.values()? {
                    let mut g = g.clone();
                    axis.parameter.set(&mut g, value);
                    next.push(g);
                }
            }
            combinations = next;
        }
        let mut cases = vec![original];
        for g in combinations {
            g.validate()?;
            if !cases.contains(&g) {
                cases.push(g);
            }
        }
        if cases.len() > MAX_CASES {
            return Err("Design exceeds nine unique cases including its original baseline".into());
        }
        Ok(cases)
    }
    /// Generate one controlled trial, preserving all non-geometry settings and evidence.
    ///
    /// # Errors
    /// Rejects invalid plans, case indices or original import bindings.
    pub fn case_document(&self, index: usize) -> Result<ProjectDocument, String> {
        let cases = self.geometries()?;
        let geometry = cases.get(index).ok_or("Design case index out of bounds")?;
        if index == 0 {
            return Ok(self.baseline.clone());
        }
        let request = self.request()?;
        let mut controls = request.controls()?;
        controls.resolved_geometry = geometry.clone();
        let edited = self
            .baseline
            .imports
            .iter()
            .filter(|r| r.format == "speaker-studio-config-v1")
            .find_map(|r| request.with_controls(&controls, &r.original_json).ok())
            .ok_or("Whole-speaker design origin binding missing")?;
        let mut document = self.baseline.clone();
        document
            .studies
            .iter_mut()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Design source missing")?
            .inputs = Some(StudyInputs::StudioWholeSpeaker {
            request: Box::new(edited),
        });
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }
    /// Check every planned value while allowing derived JSON serialization differences.
    ///
    /// # Errors
    /// Rejects changed scientific inputs, assets, imports, indices or baseline bytes.
    pub fn validate_case(&self, document: &ProjectDocument, index: usize) -> Result<(), String> {
        let mut expected = self.case_document(index)?;
        if index != 0 {
            let a = document
                .studies
                .iter()
                .find(|s| s.study.id == self.study_id)
                .and_then(|s| s.inputs.as_ref());
            let b = expected
                .studies
                .iter_mut()
                .find(|s| s.study.id == self.study_id)
                .and_then(|s| s.inputs.as_mut());
            if let (
                Some(StudyInputs::StudioWholeSpeaker { request: a }),
                Some(StudyInputs::StudioWholeSpeaker { request: b }),
            ) = (a, b)
            {
                let av: serde_json::Value =
                    serde_json::from_str(&a.source_json).map_err(|e| e.to_string())?;
                let bv: serde_json::Value =
                    serde_json::from_str(&b.source_json).map_err(|e| e.to_string())?;
                if av == bv {
                    b.source_json.clone_from(&a.source_json);
                }
            }
        }
        if &expected != document {
            return Err("Whole-speaker design case differs from frozen plan".into());
        }
        Ok(())
    }
    /// Hash all validated scientific inputs, targets, axes and budgets.
    ///
    /// # Errors
    /// Rejects invalid plans, derived cases or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        for i in 0..self.geometries()?.len() {
            self.case_document(i)?;
        }
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(|e| e.to_string())?)
        ))
    }
}
/// Original sampled quantities and separate eligibility gates for one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Scalar diagnostic fields are unavailable when only the spatial model was executed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spatial_only: bool,
    pub geometry: Geometry,
    pub response_db: Vec<f64>,
    pub rms_error_db: Option<f64>,
    pub maximum_error_db: Option<f64>,
    pub scoring_error: Option<String>,
    pub operating_feasible: bool,
    pub scalar_interface_met: bool,
    pub radiation_met: bool,
    /// Scalar eligibility only; use `objective` for the explicitly selected model.
    pub eligible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial: Option<crate::whole_spatial::Evaluation>,
}
/// Model-specific objective view; scalar diagnostics never substitute for spatial quantities.
#[derive(Debug, Clone)]
pub struct Objective {
    pub response_db: Vec<Option<f64>>,
    pub rms_error_db: Option<f64>,
    pub maximum_error_db: Option<f64>,
    pub scoring_error: Option<String>,
    pub operating_feasible: bool,
    pub interface_met: bool,
    pub radiation_met: bool,
    pub eligible: bool,
}
impl Case {
    /// Select the frozen model's own objective and gates without falling back.
    pub fn objective(&self, model: ResponseModel) -> Option<Objective> {
        if self.spatial_only && model == ResponseModel::ScalarCondensed {
            return None;
        }
        Some(match model {
            ResponseModel::ScalarCondensed => Objective {
                response_db: self.response_db.iter().copied().map(Some).collect(),
                rms_error_db: self.rms_error_db,
                maximum_error_db: self.maximum_error_db,
                scoring_error: self.scoring_error.clone(),
                operating_feasible: self.operating_feasible,
                interface_met: self.scalar_interface_met,
                radiation_met: self.radiation_met,
                eligible: self.eligible,
            },
            ResponseModel::SpatialP1 | ResponseModel::SpatialSource => {
                let s = self.spatial.as_ref()?;
                Objective {
                    response_db: s.response_db.clone(),
                    rms_error_db: s.rms_error_db,
                    maximum_error_db: s.maximum_error_db,
                    scoring_error: s.scoring_error.clone(),
                    operating_feasible: s.operating.feasible,
                    interface_met: s.work_met,
                    radiation_met: s.radiation_met,
                    eligible: s.eligible,
                }
            }
        })
    }
}
/// Reconstructed exploratory ordering; never an accepted or physically qualified design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub frequencies_hz: Vec<f64>,
    pub target_db: Vec<f64>,
    pub cases: Vec<Case>,
    pub sampled_shortlist: Vec<usize>,
    pub qualification: String,
    #[serde(default, skip_serializing_if = "ResponseModel::is_scalar")]
    pub response_model: ResponseModel,
}
pub(crate) fn errors(values: &[f64], target: &[f64]) -> (f64, f64) {
    let errors = values
        .iter()
        .zip(target)
        .map(|(a, b)| (a - b).abs())
        .collect::<Vec<_>>();
    let maximum = errors.iter().copied().fold(0_f64, f64::max);
    let rms = if maximum == 0. {
        0.
    } else {
        maximum
            * (errors.iter().map(|v| (v / maximum).powi(2)).sum::<f64>() / errors.len() as f64)
                .sqrt()
    };
    (rms, maximum)
}
fn evaluate(
    geometry: Geometry,
    report: &serde_json::Value,
    target: &[f64],
) -> Result<Case, String> {
    let points = report["frequency_points"]
        .as_array()
        .ok_or("Design response points missing")?;
    if points.len() != target.len() || points.is_empty() {
        return Err("Design response/target count differs".into());
    }
    let response = points
        .iter()
        .map(|p| {
            p["far_field_spl_db"]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or("Finite scalar far-field response missing".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Derive the objective from original complex RMS pressure, independently
    // checking its reported dB value. The pressure reference is 20 microPa.
    let mut derived = Vec::new();
    let mut unavailable = false;
    for (p, reported) in points.iter().zip(&response) {
        let part = |name: &str| {
            p["far_field_pressure_rms_pa"][name]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or("Finite complex far-field pressure missing".to_owned())
        };
        let pressure = part("re")?.hypot(part("im")?);
        if pressure == 0. || !pressure.is_finite() {
            unavailable = true;
            derived.push(*reported);
            continue;
        }
        let db = 20. * (pressure.log10() - 0.00002_f64.log10());
        // Numeric serialization/elementary-function closure, not an accuracy gate.
        if (db - reported).abs() > 1e-9 {
            return Err("Reported far-field SPL differs from its original complex pressure".into());
        }
        derived.push(db);
    }
    let (rms, maximum) = errors(&derived, target);
    let available = !unavailable && maximum.is_finite() && rms.is_finite();
    let operating = report["operating_constraints"]["feasible"]
        .as_bool()
        .ok_or("Operating limit status missing")?;
    let interface = points
        .iter()
        .all(|p| p["interface_transfer_within_tolerance"].as_bool() == Some(true));
    let radiation = points.iter().all(|p| {
        [
            "within_tolerance",
            "angular_quadrature_within_tolerance",
            "signed_powers_nonnegative",
        ]
        .iter()
        .all(|key| p["radiation"][key].as_bool() == Some(true))
    });
    Ok(Case {
        spatial_only: false,
        geometry,
        response_db: response,
        rms_error_db: available.then_some(rms),
        maximum_error_db: available.then_some(maximum),
        scoring_error: (!available).then(||"Logarithmic score unavailable: zero/unrepresentable pressure or error overflow; original samples retained".into()),
        operating_feasible: operating,
        scalar_interface_met: interface,
        radiation_met: radiation,
        eligible: available && operating && interface && radiation,
        spatial: None,
    })
}
/// Bind complete original trials and reconstruct guarded sampled response ordering.
///
/// The selected model supplies its own response, operating metrics and gates.
/// Scalar diagnostics remain separate. Targets are explicit assumptions; no physical
/// qualification follows from sampled eligibility.
/// Full object/member verification is the caller's separate storage obligation.
///
/// # Errors
/// Rejects incomplete/mixed cases, invalid original reports or nonfinite scores.
pub fn assess(
    plan: &Plan,
    documents: &[ProjectDocument],
    runs: &[Run],
) -> Result<Assessment, String> {
    let geometries = plan.geometries()?;
    if documents.len() != geometries.len() || runs.len() != geometries.len() {
        return Err("Complete original design cases required".into());
    }
    let mut cases = Vec::new();
    for (i, g) in geometries.into_iter().enumerate() {
        plan.validate_case(&documents[i], i)?;
        let run = studio_whole::bind(
            &documents[i],
            &plan.study_id,
            serde_json::to_value(&runs[i]).map_err(|e| e.to_string())?,
        )?;
        let report: serde_json::Value =
            serde_json::from_str(&run.report_json).map_err(|e| e.to_string())?;
        let mut case = if plan.request()?.settings()?.spatial_only {
            if !plan.response_model.is_spatial() {
                return Err(
                    "Spatial-only design requires its original distributed response".into(),
                );
            }
            Case {
                spatial_only: true,
                geometry: g,
                response_db: Vec::new(),
                rms_error_db: None,
                maximum_error_db: None,
                scoring_error: Some("Scalar workflow not executed in spatial-only study".into()),
                operating_feasible: false,
                scalar_interface_met: false,
                radiation_met: false,
                eligible: false,
                spatial: None,
            }
        } else {
            evaluate(g, &report, &plan.target_db)?
        };
        if plan.response_model.is_spatial() {
            let reference: crate::spatial_reference::Report =
                serde_json::from_value(report["spatial_reference"].clone())
                    .map_err(|e| e.to_string())?;
            case.spatial = Some(crate::whole_spatial::evaluate(
                &reference,
                &plan.request()?.settings()?,
                &plan.target_db,
            )?);
        }
        cases.push(case);
    }
    let shortlist = shortlist_for(&cases, plan.response_model);
    Ok(Assessment {
        schema_version: if plan.response_model.is_spatial() {
            2
        } else {
            1
        },
        plan_sha256: plan.fingerprint()?,
        frequencies_hz: plan.request()?.settings()?.frequencies_hz,
        target_db: plan.target_db.clone(),
        cases,
        sampled_shortlist: shortlist,
        qualification: "unqualified".into(),
        response_model: plan.response_model,
    })
}

#[cfg(test)]
fn shortlist(cases: &[Case]) -> Vec<usize> {
    shortlist_for(cases, ResponseModel::ScalarCondensed)
}
fn shortlist_for(cases: &[Case], model: ResponseModel) -> Vec<usize> {
    let mut shortlist = (0..cases.len())
        .filter(|&i| cases[i].objective(model).is_some_and(|v| v.eligible))
        .collect::<Vec<_>>();
    shortlist.sort_by(|&a, &b| {
        cases[a]
            .objective(model)
            .and_then(|v| v.rms_error_db)
            .unwrap_or(f64::INFINITY)
            .total_cmp(
                &cases[b]
                    .objective(model)
                    .and_then(|v| v.rms_error_db)
                    .unwrap_or(f64::INFINITY),
            )
            .then_with(|| a.cmp(&b))
    });
    shortlist
}

#[cfg(test)]
mod tests {
    use super::*;
    fn report(response: [f64; 2]) -> serde_json::Value {
        serde_json::json!({"operating_constraints":{"feasible":true},"frequency_points":response.map(|v|serde_json::json!({"far_field_spl_db":v,"far_field_pressure_rms_pa":{"re":0.00002*10_f64.powf(v/20.),"im":0.},"interface_transfer_within_tolerance":true,"radiation":{"within_tolerance":true,"angular_quadrature_within_tolerance":true,"signed_powers_nonnegative":true}}))})
    }
    #[test]
    fn raw_errors_remain_visible_when_each_independent_gate_fails() {
        let r = report([63., 64.]);
        let c = evaluate(Geometry::default(), &r, &[60., 60.]).unwrap();
        assert!((c.rms_error_db.unwrap() - 12.5_f64.sqrt()).abs() < 1e-12);
        assert!((c.maximum_error_db.unwrap() - 4.).abs() < 1e-12);
        assert!(c.eligible);
        for path in [
            "/operating_constraints/feasible",
            "/frequency_points/0/interface_transfer_within_tolerance",
            "/frequency_points/1/radiation/within_tolerance",
            "/frequency_points/0/radiation/angular_quadrature_within_tolerance",
            "/frequency_points/0/radiation/signed_powers_nonnegative",
        ] {
            let mut r = r.clone();
            *r.pointer_mut(path).unwrap() = false.into();
            let rejected = evaluate(Geometry::default(), &r, &[60., 60.]).unwrap();
            assert!(!rejected.eligible);
            assert_eq!(rejected.rms_error_db, c.rms_error_db);
        }
    }
    #[test]
    fn zero_pressure_is_retained_unscored_and_false_spl_relabelling_is_refused() {
        let mut r = report([63., 64.]);
        r["frequency_points"][0]["far_field_pressure_rms_pa"] =
            serde_json::json!({"re":0.,"im":0.});
        let case = evaluate(Geometry::default(), &r, &[60., 60.]).unwrap();
        assert!(case.rms_error_db.is_none());
        assert!(case.scoring_error.is_some());
        assert!(!case.eligible);
        assert_eq!(case.response_db, vec![63., 64.]);
        let mut r = report([63., 64.]);
        r["frequency_points"][0]["far_field_spl_db"] = 99.into();
        assert!(evaluate(Geometry::default(), &r, &[60., 60.]).is_err());
    }

    #[test]
    fn shortlist_uses_only_eligible_cases_and_exact_ties_keep_the_baseline_first() {
        let same = evaluate(Geometry::default(), &report([63., 64.]), &[60., 60.]).unwrap();
        let mut misleading =
            evaluate(Geometry::default(), &report([60., 60.]), &[60., 60.]).unwrap();
        misleading.eligible = false;
        assert_eq!(shortlist(&[same.clone(), same, misleading]), vec![0, 1]);
    }
}
