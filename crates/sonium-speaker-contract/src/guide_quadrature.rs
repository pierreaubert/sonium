//! Frozen independent quadrature ladders for the coupled infinite-baffle component.
//!
//! Seven actual solves share one immutable document and a common anchor.
//! Only one integration order changes on each ladder. Reports describe empirical
//! refinement changes, not rigorous errors, mesh accuracy or an accepted design.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideRun, MouthTermination},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Relative roundoff floor for the empirical non-growth check, not the final limit.
///
/// Changes below this floor do not establish significant monotonicity. The final
/// step must still meet the separately frozen relative tolerance.
pub const MONOTONICITY_NOISE_FLOOR: f64 = 1e-12;

/// Explicit discriminator for portable quadrature plans.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuadratureKind {
    GuideQuadratureRefinement,
}

/// Seven isolated-order cases with a predeclared empirical relative criterion.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadraturePlan {
    pub schema_version: u32,
    pub kind: QuadratureKind,
    pub baseline: ProjectDocument,
    pub study_id: String,
    /// Positive finite final-step limit, at most one; not a rigorous error bound.
    pub relative_tolerance: f64,
    /// Three increasing integration orders, with the source order as the middle.
    /// Explicit levels allow valid spectral admission without assuming dyadic spacing.
    pub hemisphere_orders: [usize; 3],
}

impl QuadraturePlan {
    /// Returns radial, azimuthal and hemisphere orders for seven cases.
    ///
    /// Anchor index three shares dyadic radial/azimuth ladders and explicit
    /// hemisphere levels. The saved angle grid and velocity partition stay fixed.
    ///
    /// # Errors
    /// Rejects invalid plans, disabled/non-baffle sources and unsupported doubling.
    pub fn controls(&self) -> Result<[[usize; 3]; 7], String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        if self.schema_version != 2
            || !self.relative_tolerance.is_finite()
            || self.relative_tolerance <= 0.
            || self.relative_tolerance > 1.
        {
            return Err(
                "Quadrature plan requires version two and a relative tolerance in (0,1]".into(),
            );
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
        let MouthTermination::InfiniteRigidBaffle { quadrature: q } = &study.mouth_termination
        else {
            return Err("Quadrature ladders require coupled infinite-baffle radiation".into());
        };
        let [r, a, h] = [q.radial_order, q.azimuth_order, q.hemisphere_order];
        // Every generated integration order must remain inside existing worker bounds.
        if !(8..=32).contains(&r)
            || !(64..=512).contains(&a)
            || [r, a].iter().any(|n| !n.is_multiple_of(2))
            || self.hemisphere_orders[1] != h
            || self
                .hemisphere_orders
                .iter()
                .any(|n| !(16..=128).contains(n))
            || self.hemisphere_orders.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(
                "Use even baseline radial 8..32 / azimuth 64..512 and three increasing hemisphere orders in 16..128 with the source order in the middle".into(),
            );
        }
        Ok([
            [r / 2, a, h],
            [r, a / 2, h],
            [r, a, self.hemisphere_orders[0]],
            [r, a, h],
            [r, a, self.hemisphere_orders[2]],
            [r, 2 * a, h],
            [2 * r, a, h],
        ])
    }

    /// Returns a collision-free identity in the frozen seven-case family.
    ///
    /// # Errors
    /// Rejects indices outside 0..7.
    pub fn case_study_id(&self, index: usize) -> Result<String, String> {
        if index >= 7 {
            return Err("Quadrature case index must be in 0..7".into());
        }
        let nonce = (0..=self.baseline.studies.len())
            .find(|n| {
                (0..7).all(|i| {
                    !self
                        .baseline
                        .studies
                        .iter()
                        .any(|s| s.study.id == format!("guide-quadrature-{n}-q{i}"))
                })
            })
            .ok_or("No free quadrature study namespace")?;
        Ok(format!("guide-quadrature-{nonce}-q{index}"))
    }

    /// Appends seven cases while preserving every nonquadrature control and budget.
    ///
    /// # Errors
    /// Rejects invalid controls/documents. Actual kernel/factor capacity admission
    /// remains a worker check; this planner never raises an existing budget.
    pub fn document(&self) -> Result<ProjectDocument, String> {
        let controls = self.controls()?;
        let source = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Missing quadrature source")?;
        let mut doc = self.baseline.clone();
        for (i, [r, a, h]) in controls.into_iter().enumerate() {
            let mut spec = source.clone();
            spec.study.id = self.case_study_id(i)?;
            let Some(StudyInputs::ResolvedGuide { study }) = &mut spec.inputs else {
                return Err("Missing guide inputs".into());
            };
            let MouthTermination::InfiniteRigidBaffle { quadrature: q } =
                &mut study.mouth_termination
            else {
                return Err("Missing baffle policy".into());
            };
            q.radial_order = r;
            q.azimuth_order = a;
            q.hemisphere_order = h;
            study.validate()?;
            doc.studies.push(spec);
        }
        doc.validate().map_err(|e| e.to_string())?;
        Ok(doc)
    }

    /// Hashes the complete validated plan including its frozen criterion.
    ///
    /// # Errors
    /// Rejects invalid plans or serialization failure.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.document()?;
        Ok(digest(
            &serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?,
        ))
    }
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Relative changes for one frequency and one adjacent order pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuadratureSample {
    pub frequency_hz: f64,
    /// Symmetric relative L2 changes: nodal pressure, area-weighted velocity,
    /// normalized impedance matrix (Frobenius), input impedance, mouth transfer,
    /// saved polar coefficients (unweighted samples), hemispherical power.
    pub relative_changes: [f64; 7],
}
/// One isolated integration-axis refinement, retaining both adjacent steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuadratureAxis {
    pub axis: String,
    pub study_ids: Vec<String>,
    pub orders: [usize; 3],
    pub steps: Vec<Vec<QuadratureSample>>,
    /// Final changes must meet the limit; growth above the roundoff floor fails.
    pub sampled_criterion_met: bool,
}
/// Exact frozen-family quadrature assessment, independent of mesh qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuadratureReport {
    pub schema_version: u32,
    pub plan_sha256: String,
    pub input_snapshot_sha256: String,
    pub canonical_document_sha256: String,
    pub relative_tolerance: f64,
    pub monotonicity_noise_floor: f64,
    pub axes: Vec<QuadratureAxis>,
    pub scope: String,
}

// Scale first to avoid overflow for finite opposite-sign values or large fields.
fn difference(a: &[[f64; 2]], b: &[[f64; 2]]) -> Result<f64, String> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).flatten().any(|v| !v.is_finite()) {
        return Err("Quadrature observable shapes/values are invalid".into());
    }
    let scale = a
        .iter()
        .chain(b)
        .flatten()
        .map(|v| v.abs())
        .fold(0_f64, f64::max);
    if scale == 0. {
        return Ok(0.);
    }
    let (mut na, mut nb, mut nd) = (0_f64, 0_f64, 0_f64);
    for (a, b) in a.iter().zip(b) {
        for c in 0..2 {
            na = na.hypot(a[c] / scale);
            nb = nb.hypot(b[c] / scale);
            nd = nd.hypot(a[c] / scale - b[c] / scale);
        }
    }
    Ok(nd / na.max(nb))
}

/// Assesses all seven actual cases against exact planned snapshots and controls.
///
/// A small change is an empirical sampled check only. Each axis holds the other
/// two orders fixed. Cancellation/missing cases cannot be replaced by an older
/// run. The pressure mesh, aperture partition and saved angular grid must match.
///
/// # Errors
/// Rejects incomplete/duplicate families, altered source/snapshots, invalid
/// retained scientific gates, changed meshes/partitions/grids or nonfinite data.
pub fn assess(plan: &QuadraturePlan, runs: &[GuideRun]) -> Result<QuadratureReport, String> {
    let doc = plan.document()?;
    let controls = plan.controls()?;
    if runs.len() != 7 {
        return Err("Need every quadrature case exactly once".into());
    }
    let input = digest(&serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?);
    let canonical = digest(&serde_json::to_vec(&doc).map_err(|e| e.to_string())?);
    let mut ordered = Vec::with_capacity(7);
    for i in 0..7 {
        let id = plan.case_study_id(i)?;
        let matches: Vec<_> = runs.iter().filter(|r| r.study_id == id).collect();
        if matches.len() != 1 {
            return Err(format!("Missing or duplicate quadrature result {id}"));
        }
        let run = matches[0];
        run.validate()?;
        let expected = doc
            .studies
            .iter()
            .find(|s| s.study.id == id)
            .and_then(|s| s.inputs.as_ref())
            .ok_or("Missing planned case")?;
        if expected
            != &(StudyInputs::ResolvedGuide {
                study: run.result.study.clone(),
            })
            || run.input_snapshot_sha256 != input
            || run.canonical_document_sha256 != canonical
        {
            return Err(format!("Quadrature result {id} differs from frozen input"));
        }
        ordered.push(run);
    }
    if ordered
        .iter()
        .any(|r| r.result.mesh != ordered[3].result.mesh)
    {
        return Err("Quadrature family pressure mesh changed".into());
    }
    let mut axes = Vec::new();
    for (dimension, (name, ids)) in [
        ("radial", [0, 3, 6]),
        ("azimuth", [1, 3, 5]),
        ("hemisphere", [2, 3, 4]),
    ]
    .into_iter()
    .enumerate()
    {
        let mut steps = Vec::new();
        for pair in ids.windows(2) {
            let mut samples = Vec::new();
            for (a, b) in ordered[pair[0]]
                .result
                .points
                .iter()
                .zip(&ordered[pair[1]].result.points)
            {
                let da = a
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing aperture data")?;
                let db = b
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing aperture data")?;
                if a.frequency_hz != b.frequency_hz
                    || da.annuli_m != db.annuli_m
                    || da.panel_weights_m2 != db.panel_weights_m2
                    || da.far_field_angles_degrees != db.far_field_angles_degrees
                {
                    return Err("Quadrature family frequency/annuli/angle grids changed".into());
                }
                let weighted = |v: &[[f64; 2]]| {
                    v.iter()
                        .zip(&da.panel_weights_m2)
                        .map(|(v, w)| v.map(|x| x * w.sqrt()))
                        .collect::<Vec<_>>()
                };
                let ma: Vec<_> = da
                    .normalized_impedance_pa_s_per_m
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                let mb: Vec<_> = db
                    .normalized_impedance_pa_s_per_m
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                samples.push(QuadratureSample {
                    frequency_hz: a.frequency_hz,
                    relative_changes: [
                        difference(&a.pressure_rms_pa, &b.pressure_rms_pa)?,
                        difference(
                            &weighted(&da.velocity_rms_m_per_s),
                            &weighted(&db.velocity_rms_m_per_s),
                        )?,
                        difference(&ma, &mb)?,
                        difference(
                            &[a.input_impedance_pa_s_per_m3],
                            &[b.input_impedance_pa_s_per_m3],
                        )?,
                        difference(
                            &[a.mouth_pressure_per_source_velocity_pa_s_per_m],
                            &[b.mouth_pressure_per_source_velocity_pa_s_per_m],
                        )?,
                        difference(
                            &da.far_field_pressure_radius_product_pa_m,
                            &db.far_field_pressure_radius_product_pa_m,
                        )?,
                        difference(&[[da.far_field_power_w, 0.]], &[[db.far_field_power_w, 0.]])?,
                    ],
                });
            }
            steps.push(samples);
        }
        let met = steps[0].iter().zip(&steps[1]).all(|(a, b)| {
            a.relative_changes
                .iter()
                .zip(b.relative_changes)
                .all(|(previous, final_change)| {
                    final_change <= plan.relative_tolerance
                        && (final_change <= MONOTONICITY_NOISE_FLOOR || final_change <= *previous)
                })
        });
        axes.push(QuadratureAxis {
            axis: name.into(),
            study_ids: ids.iter().map(|i| ordered[*i].study_id.clone()).collect(),
            orders: ids.map(|i| controls[i][dimension]),
            steps,
            sampled_criterion_met: met,
        });
    }
    Ok(QuadratureReport {schema_version:1,plan_sha256:plan.fingerprint()?,input_snapshot_sha256:input,canonical_document_sha256:canonical,relative_tolerance:plan.relative_tolerance,monotonicity_noise_floor:MONOTONICITY_NOISE_FLOOR,axes,
        scope:"Empirical isolated quadrature changes only; the final adjacent change must meet the predeclared limit and not increase above the declared roundoff floor. No rigorous error bound, joint-order convergence, pressure/velocity/frequency/angle qualification, independent PDE finalist, finite cabinet or hardware validation. No accepted design; historical failures remain unchanged.".into()})
}
