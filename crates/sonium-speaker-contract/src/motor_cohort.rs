//! Source-bound empirical comparisons for static motor scalar parameters.
//!
//! Original full results remain separate retained artifacts. This assessor checks
//! their producer bindings, not independent field recovery. Plan hashes identify
//! criteria and inputs; they do not prove when the criteria were declared.
//! No field-gradient, continuous-peak, material or hardware qualification follows.

// Rust guideline compliant 2026-10-09

use crate::motor_field::{Definition, Parameters, ResultData, Study};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Numerical control varied independently around one adopted study.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    /// Interior mesh size and physical-strip subdivisions.
    Spatial,
    /// Exterior radius and axial truncation boundaries.
    Domain,
    /// Triangle integration order.
    Quadrature,
    /// Exterior-air grading length.
    Grading,
}

impl Axis {
    fn index(self) -> usize {
        match self {
            Self::Spatial => 0,
            Self::Domain => 1,
            Self::Quadrature => 2,
            Self::Grading => 3,
        }
    }
}

/// One independently varied companion, retaining its complete numerical inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variation {
    /// Sole changed numerical-control family.
    pub axis: Axis,
    /// Full companion settings; source and all other controls remain fixed.
    pub study: Study,
}

/// Per-entry absolute and relative empirical-change limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Criteria {
    /// Fractional limit applied to each adopted scalar's absolute magnitude.
    pub relative: f64,
    /// Absolute limits ordered BL1, BL2, L11, L12, L21, L22, in T·m or H.
    /// Zero adopted entries use these limits directly; no hidden denominator floor.
    pub absolute: [f64; 6],
}

/// Complete source, adopted setting and four isolated comparison requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Unchanged physical source, including all material annotations.
    pub motor: Definition,
    /// One adopted setting shared by every comparison.
    pub adopted: Study,
    /// Exactly one distinct companion for each axis, in any order.
    pub variations: [Variation; 4],
    /// Explicit scalar limits, separate from producer equation tolerances.
    pub criteria: Criteria,
}

impl Plan {
    /// Check admission, isolated controls, unique axes and finite criteria.
    ///
    /// # Errors
    /// Rejects invalid sources/settings, changed operating points/materials,
    /// confounded or identical companions, unchanged spatial node counts,
    /// duplicate axes and invalid limits.
    pub fn validate(&self) -> Result<(), String> {
        self.motor.validate().map_err(|e| e.to_string())?;
        let adopted_grid = self
            .adopted
            .estimate(&self.motor)
            .map_err(|e| e.to_string())?;
        if !self.criteria.relative.is_finite()
            || !(0.0..=1.0).contains(&self.criteria.relative)
            || self
                .criteria
                .absolute
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("Invalid motor cohort scalar criteria".into());
        }
        let mut seen = [false; 4];
        for variation in &self.variations {
            let companion_grid = variation
                .study
                .estimate(&self.motor)
                .map_err(|e| e.to_string())?;
            // A control edit that leaves the admitted spatial size unchanged
            // cannot establish this plan's mesh-refinement comparison.
            if variation.axis == Axis::Spatial && companion_grid.nodes == adopted_grid.nodes {
                return Err(
                    "Motor cohort spatial companion must change the admitted node count".into(),
                );
            }
            let index = variation.axis.index();
            if seen[index] {
                return Err("Duplicate motor cohort comparison axis".into());
            }
            seen[index] = true;
            let mut expected = self.adopted.clone();
            match variation.axis {
                Axis::Spatial => {
                    expected.resolution.maximum_cell_size_m =
                        variation.study.resolution.maximum_cell_size_m;
                    expected.resolution.subdivisions_per_strip =
                        variation.study.resolution.subdivisions_per_strip;
                }
                Axis::Domain => expected.domain = variation.study.domain,
                Axis::Quadrature => {
                    expected.resolution.quadrature_order =
                        variation.study.resolution.quadrature_order
                }
                Axis::Grading => {
                    expected.config.exterior_grading_length_m =
                        variation.study.config.exterior_grading_length_m
                }
            }
            if expected != variation.study || expected == self.adopted {
                return Err(
                    "Motor cohort companion is identical or changes unrelated controls".into(),
                );
            }
        }
        Ok(())
    }

    /// Hash the exact typed source, settings and criteria after validation.
    ///
    /// # Errors
    /// Rejects an invalid plan or serialization failure.
    pub fn sha256(&self) -> Result<String, String> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

/// Empirical scalar criterion state, without physical-validation implications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// All requested scalar changes meet their limits.
    Met,
    /// At least one observed scalar change exceeds its limit.
    Failed,
    /// Evidence is missing; no failure has yet been observed.
    Unassessed,
}

/// Original field/source identities required to retrieve retained full evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Binding {
    /// Full original extraction digest; display samples are not a substitute.
    pub field_sha256: String,
    /// Physical and numerical source digest of this exact result.
    pub source_sha256: String,
}

/// One scalar's signed inputs and explicit independent acceptance calculation.
#[derive(Debug, Clone, Serialize)]
pub struct Change {
    /// Stable name, one of BL1, BL2, L11, L12, L21, L22.
    pub observable: String,
    /// Signed adopted value in T·m or H.
    pub adopted: f64,
    /// Signed companion value in the same units.
    pub companion: f64,
    /// Absolute difference; no matrix norm hides small mutual entries.
    pub absolute_change: f64,
    /// Absolute criterion plus relative criterion times absolute adopted value.
    pub allowed_change: f64,
    /// Whether this scalar alone meets its empirical criterion.
    pub met: bool,
}

/// Isolated-axis results, preserving missing evidence explicitly.
#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    /// Changed control family.
    pub axis: Axis,
    /// Exact original companion binding, absent when no result was supplied.
    pub binding: Option<Binding>,
    /// Six separate comparisons, absent for missing evidence.
    pub changes: Option<[Change; 6]>,
    /// Status of these scalar criteria only.
    pub status: Status,
}

/// Recomputed scalar assessment requiring separately retained original artifacts.
#[derive(Debug, Clone, Serialize)]
pub struct Assessment {
    /// Identity of complete source/settings/criteria, not proof of predeclaration.
    pub plan_sha256: String,
    /// Original adopted result identity.
    pub adopted: Binding,
    /// Comparisons in the plan's order.
    pub comparisons: [Comparison; 4],
    /// Combined scalar state; missing axes cannot produce Met.
    pub status: Status,
}

fn binding(result: &ResultData) -> Binding {
    Binding {
        field_sha256: result.field_sha256.clone(),
        source_sha256: result.source_sha256.clone(),
    }
}

/// Private capability created only after full original-result binding checks.
pub(crate) struct VerifiedMember {
    study: Study,
    parameters: Parameters,
    binding: Binding,
}

impl VerifiedMember {
    pub(crate) fn from_result(plan: &Plan, result: &ResultData) -> Result<Self, String> {
        if result.motor != plan.motor {
            return Err("Motor cohort physical source differs".into());
        }
        result.validate_binding().map_err(|e| e.to_string())?;
        Ok(Self {
            study: result.study.clone(),
            parameters: result.parameters.clone(),
            binding: binding(result),
        })
    }
    pub(crate) fn from_artifact<R: std::io::Read>(
        plan: &Plan,
        artifact: &crate::motor_field_artifact::Artifact,
        provider: impl FnOnce(&str) -> Result<R, String>,
    ) -> Result<Self, String> {
        if artifact.metadata.motor != plan.motor {
            return Err("Motor cohort physical source differs".into());
        }
        artifact.validate_with(provider)?;
        let result = &artifact.metadata;
        Ok(Self {
            study: result.study.clone(),
            parameters: result.parameters.clone(),
            binding: Binding {
                field_sha256: result.field_sha256.clone(),
                source_sha256: result.source_sha256.clone(),
            },
        })
    }
}

fn values(parameters: &Parameters) -> [f64; 6] {
    let bl = parameters.lorentz_force_factor_tm;
    let l = parameters.differential_inductance_h;
    [bl[0], bl[1], l[0][0], l[0][1], l[1][0], l[1][1]]
}

/// Recompute comparisons from source-bound original results without solving.
///
/// Call outside the UI event loop: result validation hashes and decodes original
/// field headers. Input results remain borrowed and must be retained/exported
/// separately, including full fields. Missing companions remain Unassessed.
///
/// # Errors
/// Rejects invalid plans/results, changed adopted inputs or sources, extra,
/// ambiguous or duplicate companions, and overflow in scalar comparisons.
pub fn assess(
    plan: &Plan,
    adopted: &ResultData,
    companions: &[&ResultData],
) -> Result<Assessment, String> {
    plan.validate()?;
    if companions.len() > 4 {
        return Err("Too many motor cohort companions".into());
    }
    let adopted = VerifiedMember::from_result(plan, adopted)?;
    let companions: Vec<_> = companions
        .iter()
        .map(|r| VerifiedMember::from_result(plan, r))
        .collect::<Result<_, _>>()?;
    assess_verified(plan, &adopted, &companions)
}

// Archive readers validate and release each original before loading the next.
// This capability is neither deserializable nor publicly constructible.
pub(crate) fn assess_verified(
    plan: &Plan,
    adopted: &VerifiedMember,
    companions: &[VerifiedMember],
) -> Result<Assessment, String> {
    let plan_sha256 = plan.sha256()?;
    if companions.len() > 4 || adopted.study != plan.adopted {
        return Err("Motor cohort adopted settings or companion count disagree".into());
    }
    let mut matched = [None; 4];
    for result in companions {
        let index = plan
            .variations
            .iter()
            .position(|v| v.study == result.study)
            .ok_or("Motor cohort result has unplanned or confounded settings")?;
        if matched[index].replace(result).is_some() {
            return Err("Duplicate motor cohort companion result".into());
        }
    }
    let a = values(&adopted.parameters);
    let mut overflow = false;
    let comparisons = std::array::from_fn(|index| {
        let axis = plan.variations[index].axis;
        let Some(result) = matched[index] else {
            return Comparison {
                axis,
                binding: None,
                changes: None,
                status: Status::Unassessed,
            };
        };
        let b = values(&result.parameters);
        let changes = std::array::from_fn(|i| {
            let absolute_change = (b[i] - a[i]).abs();
            let allowed_change = plan.criteria.absolute[i] + plan.criteria.relative * a[i].abs();
            overflow |= !absolute_change.is_finite() || !allowed_change.is_finite();
            Change {
                observable: ["BL1", "BL2", "L11", "L12", "L21", "L22"][i].into(),
                adopted: a[i],
                companion: b[i],
                absolute_change,
                allowed_change,
                met: absolute_change <= allowed_change,
            }
        });
        let status = if changes.iter().all(|c| c.met) {
            Status::Met
        } else {
            Status::Failed
        };
        Comparison {
            axis,
            binding: Some(result.binding.clone()),
            changes: Some(changes),
            status,
        }
    });
    if overflow {
        return Err("Motor cohort scalar comparison overflow".into());
    }
    let status = if comparisons.iter().any(|c| c.status == Status::Failed) {
        Status::Failed
    } else if comparisons.iter().any(|c| c.status == Status::Unassessed) {
        Status::Unassessed
    } else {
        Status::Met
    };
    Ok(Assessment {
        plan_sha256,
        adopted: adopted.binding.clone(),
        comparisons,
        status,
    })
}
