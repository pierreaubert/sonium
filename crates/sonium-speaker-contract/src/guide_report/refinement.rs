//! Separate sampled pressure and velocity checks over immutable original results.

// Rust guideline compliant 2026-10-09

use super::{GuideRun, sampled_changes};
use crate::guide::{BaffledRadiationPolicy, MouthTermination};
use serde::{Deserialize, Serialize};

/// One independent three-level sampled discretization criterion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideAxisRefinement {
    pub study_ids: Vec<String>,
    pub pressure_nodes: Vec<usize>,
    pub annular_panels: Vec<usize>,
    pub velocity_subdivisions: Vec<usize>,
    /// Max complex changes [input impedance, mouth transfer, far coefficient] per step.
    pub successive_relative_changes: [[f64; 3]; 2],
    pub criterion_met: bool,
    /// Matching tolerance for the fixed velocity partition; absent for velocity refinement.
    pub fixed_partition_endpoint_tolerance_m: Option<f64>,
    /// Maximum endpoint mismatch; absent when the pressure mesh is held fixed.
    pub maximum_fixed_partition_endpoint_mismatch_m: Option<f64>,
}

/// Assessed criterion or explicit reason why the saved family cannot assess it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideAxisEvidence {
    pub assessment: Option<GuideAxisRefinement>,
    pub unassessed_reason: Option<String>,
}
impl GuideAxisEvidence {
    /// Returns a sampled status without implying overall accuracy.
    pub fn status(&self) -> &'static str {
        self.assessment.as_ref().map_or("unassessed", |a| {
            if a.criterion_met { "met" } else { "failed" }
        })
    }
}

/// Independent criteria, neither implying joint convergence or physical accuracy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideDiscretization {
    /// Pressure mesh changes with the physical velocity partition held fixed.
    pub pressure: GuideAxisEvidence,
    /// Velocity panels change on an identical original pressure mesh.
    pub velocity: GuideAxisEvidence,
}

fn policy(run: &GuideRun) -> Result<&BaffledRadiationPolicy, String> {
    match &run.result.study.mouth_termination {
        MouthTermination::InfiniteRigidBaffle { quadrature } => Ok(quadrature),
        _ => Err("Separate discretization checks require coupled infinite-baffle radiation".into()),
    }
}
fn intervals(run: &GuideRun) -> Result<&[[f64; 2]], String> {
    Ok(&run
        .result
        .points
        .first()
        .and_then(|p| p.baffled_radiation.as_ref())
        .ok_or("Missing saved aperture partition")?
        .annuli_m)
}
fn normalized(run: &GuideRun, anchor: &GuideRun, pressure: bool) -> Result<bool, String> {
    let anchor_policy = policy(anchor)?;
    let mut study = run.result.study.clone();
    let MouthTermination::InfiniteRigidBaffle { quadrature } = &mut study.mouth_termination else {
        return Ok(false);
    };
    quadrature.velocity_subdivisions = anchor_policy.velocity_subdivisions;
    if pressure {
        study.axial_cells = anchor.result.study.axial_cells;
        study.radial_cells_per_band = anchor.result.study.radial_cells_per_band;
    }
    Ok(study == anchor.result.study)
}
fn mismatch(a: &[[f64; 2]], b: &[[f64; 2]]) -> Option<f64> {
    (a.len() == b.len()).then(|| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0_f64, f64::max)
    })
}

fn assess(
    current: &GuideRun,
    others: &[GuideRun],
    pressure: bool,
) -> Result<GuideAxisRefinement, String> {
    current.validate()?;
    policy(current)?;
    let partition = intervals(current)?;
    // Allows only construction roundoff, scaled to the actual aperture extent.
    let tolerance = 64. * f64::EPSILON * partition.iter().flatten().copied().fold(0_f64, f64::max);
    let mut levels = vec![current];
    for other in others {
        if other.canonical_document_sha256 != current.canonical_document_sha256
            || other.input_snapshot_sha256 != current.input_snapshot_sha256
            || !normalized(other, current, pressure)?
        {
            continue;
        }
        other.validate()?;
        if pressure {
            if mismatch(partition, intervals(other)?).is_some_and(|v| v <= tolerance) {
                levels.push(other);
            }
        } else if other.result.mesh == current.result.mesh {
            levels.push(other);
        }
    }
    levels.sort_by_key(|r| {
        if pressure {
            (
                r.result.study.axial_cells,
                r.result.study.radial_cells_per_band,
            )
        } else {
            (
                policy(r).expect("validated baffle").velocity_subdivisions,
                0,
            )
        }
    });
    // Do not choose an arbitrary subset or hide duplicate enabled resolutions.
    if levels.len() != 3 {
        return Err(if pressure {
            "Run exactly three increasing pressure meshes with the same physical velocity annuli"
        } else {
            "Run exactly three increasing velocity partitions on an identical pressure mesh"
        }
        .into());
    }
    for pair in levels.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if (pressure
            && (a.result.study.axial_cells >= b.result.study.axial_cells
                || a.result.study.radial_cells_per_band >= b.result.study.radial_cells_per_band
                || a.result.mesh.nodes.len() >= b.result.mesh.nodes.len()))
            || (!pressure
                && (policy(a)?.velocity_subdivisions >= policy(b)?.velocity_subdivisions
                    || intervals(a)?.len() >= intervals(b)?.len()))
        {
            return Err("Ambiguous or nonincreasing separate discretization ladder".into());
        }
    }
    let changes = sampled_changes(&levels)?;
    let endpoint_mismatch = if pressure {
        Some(
            levels
                .iter()
                .map(|r| {
                    mismatch(partition, intervals(r).expect("validated aperture"))
                        .expect("matching partition")
                })
                .fold(0_f64, f64::max),
        )
    } else {
        None
    };
    Ok(GuideAxisRefinement {
        study_ids: levels.iter().map(|r| r.study_id.clone()).collect(),
        pressure_nodes: levels.iter().map(|r| r.result.mesh.nodes.len()).collect(),
        annular_panels: levels
            .iter()
            .map(|r| intervals(r).expect("validated aperture").len())
            .collect(),
        velocity_subdivisions: levels
            .iter()
            .map(|r| policy(r).expect("validated baffle").velocity_subdivisions)
            .collect(),
        successive_relative_changes: changes,
        criterion_met: (0..3).all(|i| changes[1][i] <= 0.01 && changes[1][i] <= changes[0][i]),
        fixed_partition_endpoint_tolerance_m: pressure.then_some(tolerance),
        maximum_fixed_partition_endpoint_mismatch_m: endpoint_mismatch,
    })
}

/// Assesses both axes independently without promoting partial passes to overall accuracy.
pub fn assess_discretization(current: &GuideRun, others: &[GuideRun]) -> GuideDiscretization {
    let evidence = |pressure| match assess(current, others, pressure) {
        Ok(value) => GuideAxisEvidence {
            assessment: Some(value),
            unassessed_reason: None,
        },
        Err(reason) => GuideAxisEvidence {
            assessment: None,
            unassessed_reason: Some(reason),
        },
    };
    GuideDiscretization {
        pressure: evidence(true),
        velocity: evidence(false),
    }
}
