//! Frozen nested frequency sweeps and independently solved midpoint comparisons.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideRun, GuideStudy, MouthTermination},
    guide_directivity::{GuideBeamwidth, GuideDirectivity, GuideDirectivityPoint},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Required discriminator keeps existing untagged guide-plan journals unambiguous.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuideFrequencyKind {
    GuideFrequencyRefinement,
}

/// Three nested solved frequency grids sharing one derived immutable document.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideFrequencyPlan {
    pub schema_version: u32,
    pub kind: GuideFrequencyKind,
    pub baseline: ProjectDocument,
    pub study_id: String,
    /// Optional local band with endpoints taken exactly from the source grid.
    ///
    /// Omitted by legacy full-band plans, preserving their serialized identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_hz: Option<[f64; 2]>,
}

/// Generates original/midpoint/quarter-point grids while retaining original float bits.
///
/// # Errors
/// Rejects invalid/unordered base grids, indistinguishable midpoints or more
/// than 128 frequencies at the finest level (at most 32 base samples).
pub fn nested_grids(base: &[f64]) -> Result<[Vec<f64>; 3], String> {
    if !(2..=32).contains(&base.len())
        || base.iter().any(|f| !f.is_finite() || *f <= 0.)
        || base.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("Frequency refinement needs 2..32 strictly increasing positive base frequencies; finest grid must fit 128 samples".into());
    }
    let refine = |grid: &[f64]| -> Result<Vec<f64>, String> {
        let mut out = Vec::with_capacity(grid.len() * 2 - 1);
        for pair in grid.windows(2) {
            let middle = pair[0] + (pair[1] - pair[0]) / 2.;
            if !middle.is_finite() || middle <= pair[0] || middle >= pair[1] {
                return Err("Frequency midpoint is not distinctly representable".into());
            }
            out.extend([pair[0], middle]);
        }
        out.push(*grid.last().ok_or("Empty frequency grid")?);
        Ok(out)
    };
    let middle = refine(base)?;
    let fine = refine(&middle)?;
    Ok([base.to_vec(), middle, fine])
}

impl GuideFrequencyPlan {
    /// Freezes a same-physics frequency campaign without changing the baseline.
    ///
    /// # Errors
    /// Rejects disabled/non-guide sources, unsupported mouths, invalid grids or budgets.
    pub fn prepare(baseline: ProjectDocument, study_id: String) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            kind: GuideFrequencyKind::GuideFrequencyRefinement,
            baseline,
            study_id,
            band_hz: None,
        };
        plan.document()?;
        Ok(plan)
    }
    /// Freezes a local frequency refinement without modifying the wider baseline.
    ///
    /// All source samples inside the inclusive band are retained. Only the three
    /// appended sweeps use that band; previous wider studies remain unchanged.
    /// Local completion cannot qualify untested frequencies outside the band.
    ///
    /// # Errors
    /// Rejects invalid source studies, non-grid endpoints, reversed bands and budgets.
    pub fn prepare_band(
        baseline: ProjectDocument,
        study_id: String,
        band_hz: [f64; 2],
    ) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            kind: GuideFrequencyKind::GuideFrequencyRefinement,
            baseline,
            study_id,
            band_hz: Some(band_hz),
        };
        plan.document()?;
        Ok(plan)
    }
    fn source(&self) -> Result<&GuideStudy, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        if self.schema_version != 1 {
            return Err("Unsupported guide frequency plan".into());
        }
        let Some(StudyInputs::ResolvedGuide { study }) = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.enabled && s.study.id == self.study_id)
            .and_then(|s| s.inputs.as_ref())
        else {
            return Err("Select an enabled resolved-guide study".into());
        };
        if !matches!(
            study.mouth_termination,
            MouthTermination::InfiniteRigidBaffle { .. }
        ) {
            return Err("Frequency diagnostics require retained infinite-baffle far fields".into());
        }
        Ok(study)
    }
    /// Returns the three exact nested frequency grids.
    ///
    /// # Errors
    /// Rejects unsupported source studies and invalid/unrepresentable grid refinements.
    pub fn grids(&self) -> Result<[Vec<f64>; 3], String> {
        let source = &self.source()?.frequencies_hz;
        if let Some([lower, upper]) = self.band_hz {
            if !lower.is_finite()
                || !upper.is_finite()
                || lower >= upper
                || !source.contains(&lower)
                || !source.contains(&upper)
            {
                return Err(
                    "Local frequency band needs ordered exact source-grid endpoints".into(),
                );
            }
            let local = source
                .iter()
                .copied()
                .filter(|f| *f >= lower && *f <= upper)
                .collect::<Vec<_>>();
            nested_grids(&local)
        } else {
            nested_grids(source)
        }
    }
    /// Returns a deterministic unused case identity.
    ///
    /// # Errors
    /// Rejects indices outside the three declared cases or unavailable namespaces.
    pub fn case_study_id(&self, index: usize) -> Result<String, String> {
        if index >= 3 {
            return Err("Guide frequency case index must be in 0..3".into());
        }
        let nonce = (0..=self.baseline.studies.len())
            .find(|n| {
                (0..3).all(|i| {
                    !self
                        .baseline
                        .studies
                        .iter()
                        .any(|s| s.study.id == format!("guide-frequency-{n}-f{i}"))
                })
            })
            .ok_or("No free guide frequency namespace")?;
        Ok(format!("guide-frequency-{nonce}-f{index}"))
    }
    /// Appends all three enabled sweeps to one common exact input snapshot.
    ///
    /// Only study IDs and frequency vectors differ among generated cases.
    /// Geometry, medium/source, pressure/velocity/angular grids, quadrature,
    /// pressure degree and all solver/resource limits remain unchanged.
    ///
    /// # Errors
    /// Rejects invalid source/derived studies and exceeded unchanged limits.
    pub fn document(&self) -> Result<ProjectDocument, String> {
        let grids = self.grids()?;
        let source = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Missing frequency source")?;
        let mut document = self.baseline.clone();
        for (i, frequencies) in grids.into_iter().enumerate() {
            let mut spec = source.clone();
            spec.study.id = self.case_study_id(i)?;
            let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
                return Err("Missing guide frequency inputs".into());
            };
            study.frequencies_hz = frequencies;
            study.validate()?;
            document.studies.push(spec);
        }
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }
    /// Hashes the complete validated frozen plan.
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

/// Numerical repeat agreement at an identical solved frequency and pressure mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyRepeat {
    pub frequency_hz: f64,
    /// Relative complex L2 changes [fluid pressure, aperture velocity, impedance, mouth transfer, far coefficient].
    pub relative_changes: [f64; 5],
    pub numerical_repeat_criterion_met: bool,
}

/// An independently solved inserted frequency versus a frozen coarse-grid interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyProbe {
    pub frequency_hz: f64,
    pub coarse_bracket_hz: [f64; 2],
    pub interpolation_fraction: f64,
    /// Symmetric relative differences [impedance, mouth transfer, complex far field].
    pub relative_prediction_differences: [f64; 3],
    pub predicted_impedance_pa_s_per_m3: [f64; 2],
    pub actual_impedance_pa_s_per_m3: [f64; 2],
    pub predicted_mouth_transfer_pa_s_per_m: [f64; 2],
    pub actual_mouth_transfer_pa_s_per_m: [f64; 2],
    pub predicted_far_coefficients_pa_m_rms: Vec<[f64; 2]>,
    pub actual_far_coefficients_pa_m_rms: Vec<[f64; 2]>,
    pub predicted_directivity: GuideDirectivityPoint,
    pub actual_directivity: GuideDirectivityPoint,
    pub absolute_full_width_prediction_difference_degrees: Option<f64>,
}

/// Frequency sampling diagnostics for one pair of nested independently solved grids.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyStep {
    pub coarse_study_id: String,
    pub fine_study_id: String,
    pub repeated_points: Vec<FrequencyRepeat>,
    pub inserted_points: Vec<FrequencyProbe>,
}

/// Three same-physics sweeps with repeated-sample and inserted-frequency diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideFrequencyComparison {
    pub study_ids: Vec<String>,
    pub frequency_grids_hz: Vec<Vec<f64>>,
    pub numerical_repeat_relative_tolerance: f64,
    pub steps: Vec<FrequencyStep>,
    pub scope: String,
}

fn difference(a: &[[f64; 2]], b: &[[f64; 2]]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err("Frequency comparison vector shapes differ".into());
    }
    // Scale before subtraction so finite opposite-sign components cannot
    // overflow a representable dimensionless relative difference.
    let scale = a
        .iter()
        .chain(b)
        .flatten()
        .map(|v| v.abs())
        .fold(0_f64, f64::max);
    if scale == 0. {
        return Ok(0.);
    }
    let mut na = 0_f64;
    let mut nb = 0_f64;
    let mut nd = 0_f64;
    for (a, b) in a.iter().zip(b) {
        for c in 0..2 {
            na = na.hypot(a[c] / scale);
            nb = nb.hypot(b[c] / scale);
            nd = nd.hypot(a[c] / scale - b[c] / scale);
        }
    }
    let denominator = na.max(nb);
    let value = if denominator == 0. {
        0.
    } else {
        nd / denominator
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err("Frequency diagnostic is not representable".into())
    }
}
fn interpolate(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    std::array::from_fn(|i| (1. - t) * a[i] + t * b[i])
}
fn same_physics(a: &GuideStudy, b: &GuideStudy) -> bool {
    let mut a = a.clone();
    a.frequencies_hz = b.frequencies_hz.clone();
    a == *b
}

impl GuideFrequencyComparison {
    /// Selects the worst observed final-step bracket for a local follow-up.
    ///
    /// Use a comparison reconstructed by [`Self::assess`]. Priority is the maximum
    /// symmetric complex discrepancy among impedance, mouth transfer and far field.
    /// Ties retain the first frequency bracket. This is a work-selection heuristic,
    /// not an error estimator, stopping criterion or continuous-band certificate.
    ///
    /// # Errors
    /// Rejects failed repeat consistency, absent probes and invalid diagnostics.
    pub fn worst_bracket(&self) -> Result<[f64; 2], String> {
        if self.steps.is_empty()
            || self.steps.iter().any(|step| {
                step.repeated_points.is_empty()
                    || step.repeated_points.iter().any(|p| {
                        !p.numerical_repeat_criterion_met
                            || p.relative_changes.iter().any(|v| !v.is_finite() || *v < 0.)
                    })
            })
        {
            return Err(
                "Repeated-frequency consistency must pass before targeting sampling".into(),
            );
        }
        let step = self.steps.last().ok_or("Missing final frequency step")?;
        if step.inserted_points.iter().any(|p| {
            p.relative_prediction_differences
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
                || p.coarse_bracket_hz.iter().any(|v| !v.is_finite())
                || p.coarse_bracket_hz[0] <= 0.
                || p.coarse_bracket_hz[0] >= p.coarse_bracket_hz[1]
        }) {
            return Err("Invalid frequency selection diagnostics".into());
        }
        let score = |p: &FrequencyProbe| {
            p.relative_prediction_differences
                .into_iter()
                .fold(0_f64, f64::max)
        };
        let worst = step
            .inserted_points
            .iter()
            .reduce(|a, b| if score(b) > score(a) { b } else { a })
            .ok_or("No independently solved inserted frequencies")?;
        Ok(worst.coarse_bracket_hz)
    }

    /// Assesses three same-snapshot sweeps without assigning frequency accuracy.
    ///
    /// Coarse predictions interpolate complex quantities linearly in Hz between
    /// their original adjacent samples, before deriving polar metrics. Actual
    /// inserted points must be independently solved. Repeated samples use a
    /// separate fixed 1e−8 numerical consistency criterion; neither it nor a
    /// small interpolation discrepancy establishes physical or mesh accuracy.
    ///
    /// # Errors
    /// Rejects missing/ambiguous/non-nested families, changed physics/mesh/angle
    /// grids, invalid original results and unrepresentable diagnostics.
    pub fn assess(current: &GuideRun, others: &[GuideRun]) -> Result<Self, String> {
        current.validate()?;
        let mut levels = vec![current];
        for other in others {
            if other.input_snapshot_sha256 == current.input_snapshot_sha256
                && other.canonical_document_sha256 == current.canonical_document_sha256
                && same_physics(&other.result.study, &current.result.study)
                && other.result.mesh == current.result.mesh
            {
                other.validate()?;
                levels.push(other);
            }
        }
        levels.sort_by_key(|r| r.result.points.len());
        if levels.len() != 3
            || levels
                .iter()
                .map(|r| &r.study_id)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != 3
        {
            return Err("Run exactly three distinct nested frequency sweeps with identical physics and pressure mesh".into());
        }
        let expected = nested_grids(&levels[0].result.study.frequencies_hz)?;
        for (run, grid) in levels.iter().zip(&expected) {
            if run.result.study.frequencies_hz != *grid {
                return Err(
                    "Frequency grids must insert exact arithmetic midpoints at both levels".into(),
                );
            }
        }
        let maps = levels
            .iter()
            .map(|r| GuideDirectivity::from_run(r))
            .collect::<Result<Vec<_>, _>>()?;
        if maps
            .iter()
            .any(|m| m.polar_angles_degrees != maps[0].polar_angles_degrees)
        {
            return Err("Frequency comparison requires identical saved angle grids".into());
        }
        let mut steps = vec![];
        for step in 0..2 {
            let (a, b) = (&levels[step].result.points, &levels[step + 1].result.points);
            let mut repeated_points = vec![];
            let mut inserted_points = vec![];
            for (i, point) in a.iter().enumerate() {
                let other = &b[2 * i];
                let da = point
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing original aperture")?;
                let db = other
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing repeated aperture")?;
                if da.annuli_m != db.annuli_m {
                    return Err("Repeated-frequency aperture partitions changed".into());
                }
                let changes = [
                    difference(&point.pressure_rms_pa, &other.pressure_rms_pa)?,
                    difference(&da.velocity_rms_m_per_s, &db.velocity_rms_m_per_s)?,
                    difference(
                        &[point.input_impedance_pa_s_per_m3],
                        &[other.input_impedance_pa_s_per_m3],
                    )?,
                    difference(
                        &[point.mouth_pressure_per_source_velocity_pa_s_per_m],
                        &[other.mouth_pressure_per_source_velocity_pa_s_per_m],
                    )?,
                    difference(
                        &da.far_field_pressure_radius_product_pa_m,
                        &db.far_field_pressure_radius_product_pa_m,
                    )?,
                ];
                repeated_points.push(FrequencyRepeat {
                    frequency_hz: point.frequency_hz,
                    relative_changes: changes,
                    numerical_repeat_criterion_met: changes.iter().all(|c| *c <= 1e-8),
                });
            }
            for (i, pair) in a.windows(2).enumerate() {
                let actual = &b[2 * i + 1];
                let t = (actual.frequency_hz - pair[0].frequency_hz)
                    / (pair[1].frequency_hz - pair[0].frequency_hz);
                let za = interpolate(
                    pair[0].input_impedance_pa_s_per_m3,
                    pair[1].input_impedance_pa_s_per_m3,
                    t,
                );
                let ha = interpolate(
                    pair[0].mouth_pressure_per_source_velocity_pa_s_per_m,
                    pair[1].mouth_pressure_per_source_velocity_pa_s_per_m,
                    t,
                );
                let da = pair[0]
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing lower far field")?;
                let db = pair[1]
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing upper far field")?;
                let far = da
                    .far_field_pressure_radius_product_pa_m
                    .iter()
                    .zip(&db.far_field_pressure_radius_product_pa_m)
                    .map(|(&a, &b)| interpolate(a, b, t))
                    .collect::<Vec<_>>();
                let actual_far = actual
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing independently solved far field")?
                    .far_field_pressure_radius_product_pa_m
                    .clone();
                let predicted = GuideDirectivity::from_samples(
                    &[actual.frequency_hz],
                    &maps[step].polar_angles_degrees,
                    std::slice::from_ref(&far),
                )?
                .points
                .remove(0);
                let actual_directivity = maps[step + 1].points[2 * i + 1].clone();
                let width = match (&predicted.beamwidth, &actual_directivity.beamwidth) {
                    (
                        GuideBeamwidth::Crossing {
                            full_degrees: a, ..
                        },
                        GuideBeamwidth::Crossing {
                            full_degrees: b, ..
                        },
                    ) => Some((a - b).abs()),
                    _ => None,
                };
                inserted_points.push(FrequencyProbe {
                    frequency_hz: actual.frequency_hz,
                    coarse_bracket_hz: [pair[0].frequency_hz, pair[1].frequency_hz],
                    interpolation_fraction: t,
                    relative_prediction_differences: [
                        difference(&[za], &[actual.input_impedance_pa_s_per_m3])?,
                        difference(
                            &[ha],
                            &[actual.mouth_pressure_per_source_velocity_pa_s_per_m],
                        )?,
                        difference(&far, &actual_far)?,
                    ],
                    predicted_impedance_pa_s_per_m3: za,
                    actual_impedance_pa_s_per_m3: actual.input_impedance_pa_s_per_m3,
                    predicted_mouth_transfer_pa_s_per_m: ha,
                    actual_mouth_transfer_pa_s_per_m: actual
                        .mouth_pressure_per_source_velocity_pa_s_per_m,
                    predicted_far_coefficients_pa_m_rms: far,
                    actual_far_coefficients_pa_m_rms: actual_far,
                    predicted_directivity: predicted,
                    actual_directivity,
                    absolute_full_width_prediction_difference_degrees: width,
                });
            }
            steps.push(FrequencyStep {
                coarse_study_id: levels[step].study_id.clone(),
                fine_study_id: levels[step + 1].study_id.clone(),
                repeated_points,
                inserted_points,
            });
        }
        Ok(Self{study_ids:levels.iter().map(|r|r.study_id.clone()).collect(),frequency_grids_hz:expected.to_vec(),numerical_repeat_relative_tolerance:1e-8,steps,
            scope:"Independent nested frequency solves on unchanged geometry, source, medium, pressure mesh, aperture partition and quadrature. Linear-in-Hz complex coarse predictions are tested only at newly solved midpoints before deriving polar metrics; no interpolated field is presented as a solve. Repeated frequencies use a separate numerical agreement check. Frequency sampling discrepancies are not absolute physical or mesh error, and no frequency accuracy threshold is assigned. Original angular/pressure/velocity/physical qualification remains separate.".into()})
    }
}
