//! Frozen component design trials and separately reported sampled tradeoffs.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideRun, GuideStudy, MouthTermination},
    guide_directivity::{GuideBeamwidth, GuideDirectivity},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Generates a bounded uniform radius grid with the exact baseline first.
///
/// Native full-field search permits three or five evaluations. This finite
/// enumeration budget leaves existing solver and archive capacities unchanged;
/// it is not a continuous optimum or a proof that every payload fits an archive.
/// The baseline retains its original bits. Other radii increase from the lower
/// endpoint to the upper endpoint, omitting the already included center.
///
/// # Errors
/// Rejects unsupported counts, invalid bounds, overflow or aliased float values.
pub fn radius_grid(center: f64, half_range: f64, count: usize) -> Result<Vec<f64>, String> {
    if !matches!(count, 3 | 5)
        || !center.is_finite()
        || !half_range.is_finite()
        || center <= 0.
        || half_range <= 0.
    {
        return Err("Radius search needs a positive finite center/range and 3 or 5 samples".into());
    }
    let low = center - half_range;
    let high = center + half_range;
    if !low.is_finite() || !high.is_finite() || low <= 0. || low >= center || high <= center {
        return Err(
            "Radius range endpoints must be finite, positive and distinct from the baseline".into(),
        );
    }
    let mut values = vec![center];
    for i in 0..count {
        if i == count / 2 {
            continue;
        }
        // Fractions are quarters or halves. Avoid subtracting opposite large
        // endpoints and preserve endpoint arithmetic from the original trials.
        let factor = 2. * i as f64 / (count - 1) as f64 - 1.;
        let radius = center + factor * half_range;
        if !radius.is_finite() || radius <= 0. || values.contains(&radius) {
            return Err("Radius grid points must be distinctly representable".into());
        }
        values.push(radius);
    }
    Ok(values)
}

/// Sampled design goals frozen before execution, not numerical accuracy limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignTarget {
    /// Exact solved endpoints; intermediate solved samples receive log-Hz weights.
    pub frequency_band_hz: [f64; 2],
    /// Desired first-crossing full width in degrees.
    pub full_width_degrees: f64,
    /// Maximum on-axis peak-to-peak response variation in the band, in dB.
    pub maximum_ripple_db: f64,
    /// Maximum sampled off-axis peak above on-axis, in dB.
    pub maximum_off_axis_db: f64,
    /// Maximum loss versus baseline at any matched frequency, in dB.
    pub maximum_sensitivity_loss_db: f64,
    /// Maximum sampled extra above-threshold regions at any frequency.
    pub maximum_extra_regions: usize,
}

impl DesignTarget {
    fn validate(&self, frequencies: &[f64]) -> Result<(), String> {
        let [lo, hi] = self.frequency_band_hz;
        if !lo.is_finite()
            || !hi.is_finite()
            || lo <= 0.
            || lo >= hi
            || !frequencies.contains(&lo)
            || !frequencies.contains(&hi)
            || !self.full_width_degrees.is_finite()
            || !(0. < self.full_width_degrees && self.full_width_degrees <= 180.)
            || [
                self.maximum_ripple_db,
                self.maximum_off_axis_db,
                self.maximum_sensitivity_loss_db,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("Design target needs exact solved band endpoints, a width in (0,180], and finite nonnegative dB limits".into());
        }
        Ok(())
    }
}

/// Bounded enumeration of central-body mouth radii, including an unchanged baseline.
///
/// All cases share one derived document. Only the central-body mouth radius
/// changes; the source, ring, guide wall, medium, mesh counts, frequencies,
/// quadrature and resource limits remain fixed. Conforming meshes can differ.
/// Geometry feasibility and actual resource admission remain worker checks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignPlan {
    pub schema_version: u32,
    pub baseline: ProjectDocument,
    pub study_id: String,
    /// Two to nine distinct radii in meters; the first is the exact baseline.
    pub mouth_radii_m: Vec<f64>,
    pub target: DesignTarget,
    /// Optional fixed-terminal-voltage objective, frozen before campaign admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<crate::guide_voltage::Drive>,
    /// Optional frozen endpoint scenarios; absent legacy plans remain byte-compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_tolerance: Option<crate::guide_design_tolerance::RadiusTolerance>,
}

impl DesignPlan {
    fn source(&self) -> Result<&GuideStudy, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        let Some(StudyInputs::ResolvedGuide { study }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.enabled && s.study.id == self.study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Design trials require an enabled resolved guide".into());
        };
        let plug = study
            .guide
            .phase_plug
            .as_ref()
            .ok_or("Design trials need a central body")?;
        // Nine is the bounded enumeration budget, not an optimization quality claim.
        if self.schema_version != 1
            || !(2..=9).contains(&self.mouth_radii_m.len())
            || !matches!(
                study.mouth_termination,
                MouthTermination::InfiniteRigidBaffle { .. }
            )
            || self.mouth_radii_m[0].to_bits() != plug.mouth_radius_m.to_bits()
            || self
                .mouth_radii_m
                .iter()
                .enumerate()
                .any(|(i, v)| !v.is_finite() || *v <= 0. || self.mouth_radii_m[..i].contains(v))
        {
            return Err("Use 2..9 distinct positive radii, exact baseline first, and infinite-baffle radiation".into());
        }
        if let Some(recipe) = &self.radius_tolerance {
            let radii = recipe.radii()?;
            if radii.len() != self.mouth_radii_m.len()
                || radii
                    .iter()
                    .zip(&self.mouth_radii_m)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err("Design radii differ from frozen tolerance scenarios".into());
            }
        }
        self.target.validate(&study.frequencies_hz)?;
        if let Some(drive) = &self.drive {
            drive.validate()?;
        }
        Ok(study)
    }

    /// Returns a deterministic unused identity for a declared trial.
    ///
    /// # Errors
    /// Rejects invalid case counts or indices and unavailable namespaces.
    pub fn case_study_id(&self, index: usize) -> Result<String, String> {
        if !(2..=9).contains(&self.mouth_radii_m.len()) || index >= self.mouth_radii_m.len() {
            return Err("Design trial index is outside the bounded enumeration".into());
        }
        let nonce = (0..=self.baseline.studies.len())
            .find(|n| {
                (0..self.mouth_radii_m.len()).all(|i| {
                    !self
                        .baseline
                        .studies
                        .iter()
                        .any(|s| s.study.id == format!("guide-design-{n}-c{i}"))
                })
            })
            .ok_or("No free design namespace")?;
        Ok(format!("guide-design-{nonce}-c{index}"))
    }

    /// Creates one validated snapshot containing the baseline and every trial.
    ///
    /// # Errors
    /// Rejects invalid source/target/radii or unsupported generated inputs.
    pub fn document(&self) -> Result<ProjectDocument, String> {
        self.source()?;
        let source = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Missing design source")?;
        let mut document = self.baseline.clone();
        if let Some(drive) = &self.drive {
            document.imports.push(crate::document::ImportRecord {format:"guide-design-fixed-terminal-voltage-v1".into(),original_json:serde_json::to_string_pretty(drive).map_err(|e|e.to_string())?,gaps:vec!["Cold planar-piston loading is evaluated separately; source-shape, numerical and physical qualification are not supplied".into()]});
        }
        for (i, radius) in self.mouth_radii_m.iter().enumerate() {
            let mut spec = source.clone();
            spec.study.id = self.case_study_id(i)?;
            let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
                return Err("Missing design inputs".into());
            };
            study
                .guide
                .phase_plug
                .as_mut()
                .ok_or("Missing central body")?
                .mouth_radius_m = *radius;
            document.studies.push(spec);
        }
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }

    /// Hashes the full validated plan, including targets and unchanged budgets.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.document()?;
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?)
        ))
    }
}

/// Per-frequency quantities preserve missing widths rather than inventing coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignSample {
    pub frequency_hz: f64,
    pub beamwidth: GuideBeamwidth,
    /// dB re 1 Pa m/(m/s RMS), not SPL or finite-distance pressure.
    pub on_axis_transfer_level_db: Option<f64>,
    pub peak_relative_db: Option<f64>,
    pub extra_regions: Option<usize>,
}

/// Separate sampled design metrics; none is a numerical qualification gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignCase {
    pub study_id: String,
    pub mouth_radius_m: f64,
    pub samples: Vec<DesignSample>,
    /// Trapezoidal integral in log Hz, divided by total log bandwidth.
    pub rms_width_error_degrees: Option<f64>,
    pub on_axis_ripple_db: Option<f64>,
    /// Maximum baseline minus candidate level; may be negative for an improvement.
    pub worst_sensitivity_loss_db: Option<f64>,
    pub sampled_constraints_met: bool,
    pub constraint_failures: Vec<String>,
}

/// Controlled trial report with no qualified winner or physical accuracy claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignReport {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub input_snapshot_sha256: String,
    pub canonical_document_sha256: String,
    pub target: DesignTarget,
    pub cases: Vec<DesignCase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_tolerance: Option<crate::guide_design_tolerance::Report>,
    /// Design scores cannot establish mesh, sampling, or hardware qualification.
    pub qualification_unavailable_reason: String,
}

/// Exploratory sampled shortlist, separate from numerical or physical acceptance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampledChoice {
    pub eligible_study_ids: Vec<String>,
    /// Lowest sampled width error among cases meeting every sampled constraint.
    /// Exact ties retain frozen plan order, with the baseline first.
    pub lowest_width_error_study_id: Option<String>,
    pub scope: String,
}

impl DesignReport {
    /// Shortlists assessed cases without selecting an accepted design.
    ///
    /// Use the reconstructed report from `assess` or a validated `DesignArchive`.
    /// Failed constraints, missing/nonfinite objectives and absent samples are
    /// excluded. This finite sampled comparison does not establish numerical
    /// accuracy, ranking preservation under refinement or a continuous optimum.
    pub fn sampled_choice(&self) -> SampledChoice {
        if let Some(tolerance) = &self.radius_tolerance {
            return tolerance.sampled_choice();
        }
        let mut eligible = vec![];
        let mut lowest: Option<(&str, f64)> = None;
        for case in &self.cases {
            let Some(score) = case
                .rms_width_error_degrees
                .filter(|v| v.is_finite() && *v >= 0.)
            else {
                continue;
            };
            if !case.sampled_constraints_met
                || !case.constraint_failures.is_empty()
                || case.samples.is_empty()
            {
                continue;
            }
            eligible.push(case.study_id.clone());
            if lowest.is_none_or(|(_, old)| score < old) {
                lowest = Some((&case.study_id, score));
            }
        }
        SampledChoice {eligible_study_ids:eligible,lowest_width_error_study_id:lowest.map(|(id,_)|id.to_owned()),
            scope:"Exploratory sampled choice only; no accepted design. Numerical mesh/frequency/angle/quadrature qualification, independently recomputed finalist and physical validation remain required.".into()}
    }
}

/// One sampled objective input; all levels share one explicitly declared reference.
#[derive(Debug, Clone)]
pub struct ScoreSample {
    pub frequency_hz: f64,
    pub width_degrees: Option<f64>,
    pub level_db: Option<f64>,
    pub peak_relative_db: Option<f64>,
    pub extra_regions: Option<usize>,
}

/// Separate sampled objective scores, without numerical or physical acceptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scores {
    pub rms_width_error_degrees: Option<f64>,
    pub on_axis_ripple_db: Option<f64>,
    pub worst_sensitivity_loss_db: Option<f64>,
    pub sampled_constraints_met: bool,
    pub constraint_failures: Vec<String>,
}

impl From<&DesignCase> for Scores {
    fn from(case: &DesignCase) -> Self {
        Self {
            rms_width_error_degrees: case.rms_width_error_degrees,
            on_axis_ripple_db: case.on_axis_ripple_db,
            worst_sensitivity_loss_db: case.worst_sensitivity_loss_db,
            sampled_constraints_met: case.sampled_constraints_met,
            constraint_failures: case.constraint_failures.clone(),
        }
    }
}

/// Score a complete ordered band with matched baseline levels in the same units.
///
/// # Errors
/// Rejects nonfinite/misordered samples, missing endpoints and unmatched baselines.
pub fn score(
    target: &DesignTarget,
    samples: &[ScoreSample],
    baseline: &[Option<f64>],
) -> Result<Scores, String> {
    let frequencies = samples.iter().map(|p| p.frequency_hz).collect::<Vec<_>>();
    target.validate(&frequencies)?;
    let [lo, hi] = target.frequency_band_hz;
    if samples.len() < 2
        || baseline.len() != samples.len()
        || frequencies.first() != Some(&lo)
        || frequencies.last() != Some(&hi)
        || frequencies.windows(2).any(|w| w[0] >= w[1])
        || samples.iter().any(|p| {
            !p.frequency_hz.is_finite()
                || [p.width_degrees, p.level_db, p.peak_relative_db]
                    .into_iter()
                    .flatten()
                    .any(|v| !v.is_finite())
        })
        || baseline.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(
            "Objective samples need a complete ordered band and matched finite baseline levels"
                .into(),
        );
    }
    let widths = samples
        .iter()
        .map(|p| p.width_degrees)
        .collect::<Option<Vec<_>>>();
    let rms_width_error_degrees = widths.as_ref().map(|widths| {
        let integral = samples
            .windows(2)
            .enumerate()
            .map(|(j, w)| {
                let weight = ((w[1].frequency_hz - w[0].frequency_hz) / w[0].frequency_hz).ln_1p();
                weight
                    * ((widths[j] - target.full_width_degrees).powi(2)
                        + (widths[j + 1] - target.full_width_degrees).powi(2))
                    / 2.
            })
            .sum::<f64>();
        (integral / ((hi - lo) / lo).ln_1p()).sqrt()
    });
    let levels = samples
        .iter()
        .map(|p| p.level_db)
        .collect::<Option<Vec<_>>>();
    let on_axis_ripple_db = levels.as_ref().map(|v| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    });
    let worst_sensitivity_loss_db = levels
        .as_ref()
        .and_then(|values| {
            baseline
                .iter()
                .zip(values)
                .map(|(a, b)| a.map(|a| a - b))
                .collect::<Option<Vec<_>>>()
        })
        .map(|v| v.into_iter().fold(f64::NEG_INFINITY, f64::max));
    let mut failures = vec![];
    if rms_width_error_degrees.is_none() {
        failures.push("Missing first-crossing width in the required band".into());
    }
    if on_axis_ripple_db.is_none_or(|v| v > target.maximum_ripple_db) {
        failures.push("On-axis ripple unavailable or exceeds limit".into());
    }
    if worst_sensitivity_loss_db.is_none_or(|v| v > target.maximum_sensitivity_loss_db) {
        failures.push("Sensitivity loss unavailable or exceeds limit".into());
    }
    if samples.iter().any(|p| {
        p.peak_relative_db
            .is_none_or(|v| v > target.maximum_off_axis_db)
    }) {
        failures.push("Off-axis peak unavailable or exceeds limit".into());
    }
    if samples.iter().any(|p| {
        p.extra_regions
            .is_none_or(|v| v > target.maximum_extra_regions)
    }) {
        failures.push("Sampled extra-region count unavailable or exceeds limit".into());
    }
    Ok(Scores {
        rms_width_error_degrees,
        on_axis_ripple_db,
        worst_sensitivity_loss_db,
        sampled_constraints_met: failures.is_empty(),
        constraint_failures: failures,
    })
}

fn log_amplitude(v: [f64; 2]) -> Option<f64> {
    let scale = v[0].abs().max(v[1].abs());
    (scale > 0.).then(|| scale.log10() + (v[0] / scale).hypot(v[1] / scale).log10())
}

/// Evaluates complete trial results against their exact frozen request.
///
/// Input order is immaterial. Failed/missing jobs must stay in the orchestration
/// history and cannot be substituted or included as successful trials here.
/// No qualified ranking is produced before numerical qualification exists.
///
/// # Errors
/// Rejects missing/duplicate/unexpected cases, input identity mismatch, changed
/// controls or malformed solver results. Targets require exact solved endpoints.
pub fn assess(plan: &DesignPlan, runs: &[GuideRun]) -> Result<DesignReport, String> {
    let document = plan.document()?;
    if runs.len() != plan.mouth_radii_m.len() {
        return Err("Need every frozen design case exactly once".into());
    }
    let pretty = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
    let compact = serde_json::to_vec(&document).map_err(|e| e.to_string())?;
    let input_hash = format!("{:x}", Sha256::digest(&pretty));
    let canonical_hash = format!("{:x}", Sha256::digest(&compact));
    let [lo, hi] = plan.target.frequency_band_hz;
    let mut cases: Vec<DesignCase> = vec![];
    for (i, radius) in plan.mouth_radii_m.iter().enumerate() {
        let id = plan.case_study_id(i)?;
        let matching = runs.iter().filter(|r| r.study_id == id).collect::<Vec<_>>();
        if matching.len() != 1 {
            return Err(format!("Missing or duplicate design result {id}"));
        }
        let run = matching[0];
        run.validate()?;
        let expected = document
            .studies
            .iter()
            .find(|s| s.study.id == id)
            .and_then(|s| s.inputs.as_ref())
            .ok_or("Missing frozen trial")?;
        if expected
            != &(StudyInputs::ResolvedGuide {
                study: run.result.study.clone(),
            })
            || run.input_snapshot_sha256 != input_hash
            || run.canonical_document_sha256 != canonical_hash
        {
            return Err(format!("Design result {id} differs from the frozen input"));
        }
        let polars = GuideDirectivity::from_run(run)?;
        let source_log = log_amplitude(run.result.study.source_velocity_rms_m_per_s)
            .ok_or("Zero prescribed source")?;
        let mut samples = vec![];
        for (point, polar) in run.result.points.iter().zip(polars.points) {
            if point.frequency_hz < lo || point.frequency_hz > hi {
                continue;
            }
            let radiation = point
                .baffled_radiation
                .as_ref()
                .ok_or("Missing radiation")?;
            let axis = *radiation
                .far_field_pressure_radius_product_pa_m
                .first()
                .ok_or("Missing axis")?;
            samples.push(DesignSample {
                frequency_hz: point.frequency_hz,
                beamwidth: polar.beamwidth,
                on_axis_transfer_level_db: log_amplitude(axis).map(|v| 20. * (v - source_log)),
                peak_relative_db: polar.peak_relative_db,
                extra_regions: polar.additional_above_threshold_regions,
            });
        }
        let scoring = samples
            .iter()
            .map(|p| ScoreSample {
                frequency_hz: p.frequency_hz,
                width_degrees: match p.beamwidth {
                    GuideBeamwidth::Crossing { full_degrees, .. } => Some(full_degrees),
                    _ => None,
                },
                level_db: p.on_axis_transfer_level_db,
                peak_relative_db: p.peak_relative_db,
                extra_regions: p.extra_regions,
            })
            .collect::<Vec<_>>();
        let baseline: Vec<Option<f64>> = if i == 0 {
            samples
                .iter()
                .map(|p| p.on_axis_transfer_level_db)
                .collect()
        } else {
            cases[0]
                .samples
                .iter()
                .map(|p| p.on_axis_transfer_level_db)
                .collect()
        };
        let score = score(&plan.target, &scoring, &baseline)?;
        let Scores {
            rms_width_error_degrees,
            on_axis_ripple_db,
            worst_sensitivity_loss_db,
            constraint_failures: failures,
            ..
        } = score;
        cases.push(DesignCase {
            study_id: id,
            mouth_radius_m: *radius,
            samples,
            rms_width_error_degrees,
            on_axis_ripple_db,
            worst_sensitivity_loss_db,
            sampled_constraints_met: failures.is_empty(),
            constraint_failures: failures,
        });
    }
    let radius_tolerance = crate::guide_design_tolerance::assess(
        plan,
        &cases.iter().map(Scores::from).collect::<Vec<_>>(),
    )?;
    Ok(DesignReport {radius_tolerance,schema_version:1,plan_sha256:plan.fingerprint()?,input_snapshot_sha256:input_hash,
        canonical_document_sha256:canonical_hash,target:plan.target.clone(),cases,
        qualification_unavailable_reason:"Sampled design tradeoffs only. No qualified ranking: independent pressure/velocity, frequency, angle and quadrature accuracy, full-3D finalist and hardware evidence remain unavailable. A new geometry does not inherit historical convergence evidence.".into()})
}
