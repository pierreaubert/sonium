//! Bounded local frequency work selection from original distributed-model discrepancies.
//!
//! Selects one worst bracket on the latest refinement pair, preserving its three
//! original frequencies and every nonfrequency source input. This heuristic is
//! not an error estimator or a full-band convergence/feasibility certificate.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    spatial_reference::Report,
    studio_whole::Run,
    whole_frequency::{self, DesignOrigin, Plan, document_request, with_frequencies},
    whole_spatial_frequency::{Sample, samples},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Metric determining the bracket, with pressure first when distances tie exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Pressure,
    Impedance,
    NodalPeakAmplitude,
}
impl std::fmt::Display for Metric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pressure => "complex pressure",
            Self::Impedance => "complex impedance",
            Self::NodalPeakAmplitude => "nodal peak amplitude",
        })
    }
}
/// Original inserted-frequency observations for the selected latest-pair bracket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub bracket_index: usize,
    pub frequencies_hz: [f64; 3],
    pub pressure_relative: f64,
    pub impedance_relative: f64,
    pub excursion_relative: f64,
    pub metric: Metric,
}
impl Selection {
    fn distances(&self) -> [f64; 3] {
        [
            self.pressure_relative,
            self.impedance_relative,
            self.excursion_relative,
        ]
    }
    fn worst(&self) -> (Metric, f64) {
        let values = self.distances();
        let mut index = 0;
        for i in 1..3 {
            if values[i] > values[index] {
                index = i;
            }
        }
        (
            [
                Metric::Pressure,
                Metric::Impedance,
                Metric::NodalPeakAmplitude,
            ][index],
            values[index],
        )
    }
}
/// Content link to the original finest source and parent campaign's selection evidence.
///
/// Original parent reports stay in their complete cohort. These links are not
/// producer authentication; new local result flags are rebuilt from new originals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    /// Omission retains the legacy band-derived-PML attempt for honest replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pml_reference_hz: Option<f64>,
    pub parent_plan_sha256: String,
    pub source_document_sha256: String,
    pub source_document: Box<ProjectDocument>,
    pub relative_criterion: f64,
    pub selection: Selection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_origin: Option<DesignOrigin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_mesh_origin: Option<crate::whole_frequency_mesh::Origin>,
}
fn hash(document: &ProjectDocument) -> Result<String, String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(document).map_err(|e| e.to_string())?)
    ))
}
impl Origin {
    pub(crate) fn validate(&self, plan: &Plan) -> Result<(), String> {
        let valid_hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        if !plan.response_model.is_spatial()
            || plan.design_origin.is_some()
            || plan.joint_mesh_origin.is_some()
            || !valid_hash(&self.parent_plan_sha256)
            || self.source_document_sha256 != hash(&self.source_document)?
            || self.relative_criterion != plan.relative_criterion
            || self
                .selection
                .distances()
                .iter()
                .any(|v| !v.is_finite() || !(0. ..=2.).contains(v))
            || self.selection.worst().0 != self.selection.metric
            || self.selection.worst().1 <= plan.relative_criterion
        {
            return Err("Local frequency origin, model, criterion or discrepancy differs".into());
        }
        self.source_document.validate().map_err(|e| e.to_string())?;
        let settings = document_request(&self.source_document, &plan.study_id)?.settings()?;
        plan.response_model.validate_source(&settings)?;
        if let Some(origin) = &self.joint_mesh_origin {
            origin.validate_frequency_source(&settings, plan.relative_criterion)?;
            if origin.design_origin != self.design_origin {
                return Err("Local common mesh design ancestry differs".into());
            }
        }

        if self.design_origin.as_ref().is_some_and(|d| {
            d.response_model != plan.response_model
                || d.case_index >= crate::whole_design::MAX_CASES
                || !valid_hash(&d.design_plan_sha256)
                || !valid_hash(&d.source_document_sha256)
        }) {
            return Err("Local follow-up changes its original design model or identity".into());
        }

        if self.pml_reference_hz.is_some_and(|f| {
            f != settings
                .pml_reference_hz
                .unwrap_or(settings.frequencies_hz[0])
        }) {
            return Err("Local PML sizing differs from the original source reference".into());
        }
        let frequencies = &settings.frequencies_hz;
        let start = self
            .selection
            .bracket_index
            .checked_mul(2)
            .ok_or("Invalid bracket index")?;
        let end = start.checked_add(3).ok_or("Invalid bracket index")?;
        if frequencies.len() < 5
            || frequencies.len() % 2 != 1
            || frequencies.get(start..end) != Some(self.selection.frequencies_hz.as_slice())
        {
            return Err("Local bracket differs from original finest-grid frequencies".into());
        }
        // Normalize only equivalent source JSON ordering, matching derived-case
        // validation across serde dependency feature combinations.
        let mut expected = with_frequencies(
            &self.source_document,
            &plan.study_id,
            &self.selection.frequencies_hz,
        )?;
        if let Some(reference) = self.pml_reference_hz {
            expected = freeze_pml(&expected, &plan.study_id, reference)?;
        }
        let current = document_request(&plan.baseline, &plan.study_id)?;
        let expected_request = expected
            .studies
            .iter_mut()
            .find(|s| s.study.id == plan.study_id)
            .and_then(|s| s.inputs.as_mut())
            .ok_or("Local source missing")?;
        if let StudyInputs::StudioWholeSpeaker { request } = expected_request {
            let a: serde_json::Value =
                serde_json::from_str(&request.source_json).map_err(|e| e.to_string())?;
            let b: serde_json::Value =
                serde_json::from_str(&current.source_json).map_err(|e| e.to_string())?;
            if a == b {
                request.source_json.clone_from(&current.source_json);
            }
        }
        if expected != plan.baseline {
            return Err(
                "Local frequency source changes nonfrequency inputs or selected band".into(),
            );
        }
        Ok(())
    }
}

fn freeze_pml(
    source: &ProjectDocument,
    study_id: &str,
    reference: f64,
) -> Result<ProjectDocument, String> {
    let request = document_request(source, study_id)?;
    let mut controls = request.controls()?;
    controls.pml_reference_hz = Some(reference);
    let edited = source
        .imports
        .iter()
        .filter(|i| i.format == "speaker-studio-config-v1")
        .find_map(|i| request.with_controls(&controls, &i.original_json).ok())
        .ok_or("Original PML controls cannot be frozen")?;
    let mut document = source.clone();
    document
        .studies
        .iter_mut()
        .find(|s| s.study.id == study_id)
        .ok_or("Local study missing")?
        .inputs = Some(StudyInputs::StudioWholeSpeaker {
        request: Box::new(edited),
    });
    document.validate().map_err(|e| e.to_string())?;
    Ok(document)
}

fn select(coarse: &[Sample], fine: &[Sample], criterion: f64) -> Result<Selection, String> {
    if coarse.len() < 3 || fine.len() != 2 * coarse.len() - 1 {
        return Err("Local selection requires the latest nested spatial grids".into());
    }
    let mut selected: Option<Selection> = None;
    for (index, endpoints) in coarse.windows(2).enumerate() {
        let left = &endpoints[0];
        let right = &endpoints[1];
        let actual = &fine[2 * index + 1];
        let weight = (actual.frequency - left.frequency) / (right.frequency - left.frequency);
        if !weight.is_finite() || weight <= 0. || weight >= 1. {
            return Err("Inserted frequency is not inside its original bracket".into());
        }
        let predict = |a, b, c| -> Result<f64, String> {
            Ok(whole_frequency::distance(
                c,
                whole_frequency::interpolate(a, b, weight)?,
            ))
        };
        let choice = Selection {
            bracket_index: index,
            frequencies_hz: [left.frequency, actual.frequency, right.frequency],
            pressure_relative: predict(left.pressure, right.pressure, actual.pressure)?,
            impedance_relative: predict(
                left.impedance
                    .ok_or("Unassessed original spatial impedance prevents local selection")?,
                right
                    .impedance
                    .ok_or("Unassessed original spatial impedance prevents local selection")?,
                actual
                    .impedance
                    .ok_or("Unassessed original spatial impedance prevents local selection")?,
            )?,
            excursion_relative: predict(
                [left.excursion, 0.],
                [right.excursion, 0.],
                [actual.excursion, 0.],
            )?,
            metric: Metric::Pressure,
        };
        let mut choice = choice;
        choice.metric = choice.worst().0;
        // Strict comparison retains the lowest-frequency bracket on exact ties.
        if selected
            .as_ref()
            .is_none_or(|s| choice.worst().1 > s.worst().1)
        {
            selected = Some(choice);
        }
    }
    selected
        .filter(|s| s.worst().1 > criterion)
        .ok_or("No latest-pair spatial discrepancy exceeds the frozen criterion".into())
}

/// Prepare three denser grids inside the latest pair's worst original P1 bracket.
///
/// Rebinds all original reports and requires repeat consistency before selection.
/// Only frequency lists change; the parent's model and criterion remain frozen.
/// Full artifact/member verification remains the storage caller's obligation.
///
/// # Errors
/// Rejects changed sources/reports, scalar intent, unavailable impedance, inconsistent
/// repeated samples, no failed bracket, or unrepresentable derived frequency grids.
pub fn prepare(
    parent: &Plan,
    documents: &[ProjectDocument; 3],
    runs: &[Run; 3],
) -> Result<Plan, String> {
    if !parent.response_model.is_spatial() {
        return Err(
            "Local spatial selection requires the explicitly selected distributed model".into(),
        );
    }
    let assessment = whole_frequency::assess(parent, documents, runs)?;
    let pair = assessment.pairs[1]
        .spatial
        .as_ref()
        .ok_or("Spatial originals missing")?;
    if !pair[0].repeated_samples_met {
        return Err(
            "Repeated distributed observations differ; local frequency selection refused".into(),
        );
    }
    let read = |i: usize| -> Result<Vec<Sample>, String> {
        let report: serde_json::Value =
            serde_json::from_str(&runs[i].report_json).map_err(|e| e.to_string())?;
        let report: Report = serde_json::from_value(report["spatial_reference"].clone())
            .map_err(|e| e.to_string())?;
        let settings = document_request(&documents[i], &parent.study_id)?.settings()?;
        samples(&report, &settings, settings.spatial_source.motions()[0])
    };
    let selection = select(&read(1)?, &read(2)?, parent.relative_criterion)?;
    let settings = document_request(&documents[2], &parent.study_id)?.settings()?;
    let reference = settings
        .pml_reference_hz
        .unwrap_or(settings.frequencies_hz[0]);
    // The original automatic rule sized damping from the band's minimum.
    // Freeze its actual numerical boundary before narrowing that band.
    let report: serde_json::Value =
        serde_json::from_str(&runs[2].report_json).map_err(|e| e.to_string())?;
    let d = &report["resolved_discretization"];
    let number = |key: &str| {
        d[key]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or("Original PML configuration missing")
    };
    // Quadratic stretch: factor 3, round trip: factor 2, original 1% reflection target.
    let sigma = -3. * 0.01_f64.ln()
        / (2.
            * (2. * std::f64::consts::PI * reference / number("sound_speed_m_per_s")?)
            * number("pml_thickness_m")?);
    if !sigma.is_finite() || (sigma - number("pml_sigma_max")?).abs() > 1e-12 * sigma.abs().max(1.)
    {
        return Err("Original PML sizing cannot be preserved from its source controls".into());
    }
    let baseline = freeze_pml(
        &with_frequencies(&documents[2], &parent.study_id, &selection.frequencies_hz)?,
        &parent.study_id,
        reference,
    )?;
    let mut plan =
        Plan::prepare_for_model(baseline, parent.study_id.clone(), parent.response_model)?;
    plan.relative_criterion = parent.relative_criterion;
    plan.local_origin = Some(Origin {
        pml_reference_hz: Some(reference),
        parent_plan_sha256: parent.fingerprint()?,
        source_document_sha256: hash(&documents[2])?,
        source_document: Box::new(documents[2].clone()),
        relative_criterion: parent.relative_criterion,
        selection,
        joint_mesh_origin: parent.common_mesh_origin().cloned(),
        design_origin: parent
            .design_origin
            .clone()
            .or_else(|| {
                parent
                    .local_origin
                    .as_ref()
                    .and_then(|o| o.design_origin.clone())
            })
            .or_else(|| {
                parent
                    .common_mesh_origin()
                    .and_then(|o| o.design_origin.clone())
            }),
    });
    plan.grids()?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(frequency: f64) -> Sample {
        Sample {
            frequency,
            pressure: [1., 0.],
            impedance: Some([6., 0.]),
            excursion: 0.001,
        }
    }
    #[test]
    fn impedance_and_peak_can_drive_selection_and_exact_ties_keep_the_first_bracket() {
        let coarse = [state(100.), state(200.), state(300.)];
        let mut fine = [
            state(100.),
            state(150.),
            state(200.),
            state(250.),
            state(300.),
        ];
        fine[1].impedance = Some([12., 0.]);
        fine[3].excursion = 0.002;
        let s = select(&coarse, &fine, 0.01).unwrap();
        assert_eq!(s.bracket_index, 0);
        assert_eq!(s.metric, Metric::Impedance);
        assert_eq!(s.impedance_relative, 0.5);
        fine[3].excursion = 0.004;
        let s = select(&coarse, &fine, 0.01).unwrap();
        assert_eq!(s.bracket_index, 1);
        assert_eq!(s.metric, Metric::NodalPeakAmplitude);
        assert_eq!(s.excursion_relative, 0.75);
    }
    #[test]
    fn missing_impedance_or_no_failed_bracket_never_becomes_a_pressure_only_fallback() {
        let coarse = [state(100.), state(200.), state(300.)];
        let mut fine = [
            state(100.),
            state(150.),
            state(200.),
            state(250.),
            state(300.),
        ];
        assert!(
            select(&coarse, &fine, 0.01)
                .unwrap_err()
                .contains("No latest-pair")
        );
        fine[1].pressure = [-1., 0.];
        fine[3].impedance = None;
        assert!(
            select(&coarse, &fine, 0.01)
                .unwrap_err()
                .contains("Unassessed")
        );
    }
    #[test]
    fn selection_uses_original_frequency_weights_and_complex_phase() {
        let mut coarse = [state(100.), state(200.), state(300.)];
        coarse[0].pressure = [1., 1.];
        coarse[1].pressure = [-1., -1.];
        let mut fine = [
            state(100.),
            state(140.),
            state(200.),
            state(250.),
            state(300.),
        ];
        fine[1].pressure = [0.2, 0.2];
        fine[3].pressure = [0., 0.];
        // First prediction is exact at the non-midpoint representable sample;
        // second retains the imaginary phase and has a nonzero discrepancy.
        let s = select(&coarse, &fine, 0.01).unwrap();
        assert_eq!(s.bracket_index, 1);
        assert_eq!(s.pressure_relative, 1.);
    }
}
