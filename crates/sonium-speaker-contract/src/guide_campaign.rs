//! Frozen pressure and aperture-velocity ladders in one shared input snapshot.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide::{GuideStudy, MouthTermination},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Five predeclared cases sharing the middle pressure/velocity anchor.
///
/// The baseline remains unchanged. Generated studies are appended to a derived
/// document, identical for every admission. No result or convergence is assumed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuideCampaignPlan {
    /// Plan format, currently one.
    pub schema_version: u32,
    /// Exact project before adding the study family.
    pub baseline: ProjectDocument,
    /// Enabled baffle study providing geometry, physics and resource limits.
    pub study_id: String,
}

// Pressure levels half/base/double use 4/2/1 subpanels to fix physical annuli;
// velocity levels 1/2/4 share the middle pressure mesh and the v2 anchor.
const SUFFIXES: [&str; 5] = ["p0-v4", "p1-v1", "p1-v2", "p1-v4", "p2-v1"];

impl GuideCampaignPlan {
    /// Prepares independent ladders without changing the baseline project.
    ///
    /// # Errors
    /// Rejects unsupported boundaries, odd or too-small meshes and exceeded limits.
    pub fn prepare(baseline: ProjectDocument, study_id: String) -> Result<Self, String> {
        let plan = Self {
            schema_version: 1,
            baseline,
            study_id,
        };
        plan.document()?;
        Ok(plan)
    }

    fn source(&self) -> Result<&GuideStudy, String> {
        self.baseline.validate().map_err(|e| e.to_string())?;
        if self.schema_version != 1 {
            return Err("Unsupported guide campaign version".into());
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
            return Err(
                "Separate pressure/velocity refinement requires infinite-baffle radiation".into(),
            );
        }
        if study.axial_cells < 4
            || !study.axial_cells.is_multiple_of(2)
            || study.radial_cells_per_band < 2
            || !study.radial_cells_per_band.is_multiple_of(2)
        {
            return Err("Use even axial/radial counts (at least 4/2) for exact half/base/double pressure meshes".into());
        }
        Ok(study)
    }

    /// Returns [axial cells, radial cells per band, velocity subdivisions] per case.
    ///
    /// # Errors
    /// Rejects invalid baseline studies and count overflow.
    pub fn controls(&self) -> Result<[[usize; 3]; 5], String> {
        let s = self.source()?;
        let a = s.axial_cells;
        let r = s.radial_cells_per_band;
        Ok([
            [a / 2, r / 2, 4],
            [a, r, 1],
            [a, r, 2],
            [a, r, 4],
            [
                a.checked_mul(2).ok_or("Axial count overflow")?,
                r.checked_mul(2).ok_or("Radial count overflow")?,
                1,
            ],
        ])
    }

    /// Returns deterministic case identities without colliding with existing studies.
    ///
    /// # Errors
    /// Rejects an index outside the five declared cases.
    pub fn case_study_id(&self, index: usize) -> Result<String, String> {
        let suffix = SUFFIXES
            .get(index)
            .ok_or("Guide campaign case index must be in 0..5")?;
        // At most one namespace is occupied per existing study; this bound
        // always contains a free namespace, without renaming user studies.
        let nonce = (0..=self.baseline.studies.len())
            .find(|n| {
                SUFFIXES.iter().all(|s| {
                    !self
                        .baseline
                        .studies
                        .iter()
                        .any(|old| old.study.id == format!("guide-refine-{n}-{s}"))
                })
            })
            .ok_or("No free guide campaign study namespace")?;
        Ok(format!("guide-refine-{nonce}-{suffix}"))
    }

    /// Generates the common document containing all five enabled cases.
    ///
    /// Only mesh counts and velocity subdivisions differ between generated
    /// cases. Source, geometry, frequency/angle grids, quadrature, pressure
    /// degree and explicit solver/capacity budgets remain unchanged.
    ///
    /// # Errors
    /// Rejects invalid studies, unsupported generated resolutions and aperture capacities.
    /// Actual conforming mesh and factor-memory admission remain worker checks.
    pub fn document(&self) -> Result<ProjectDocument, String> {
        let controls = self.controls()?;
        let source = self
            .baseline
            .studies
            .iter()
            .find(|s| s.study.id == self.study_id)
            .ok_or("Missing guide source")?;
        let mut document = self.baseline.clone();
        for (index, [a, r, v]) in controls.into_iter().enumerate() {
            let mut spec = source.clone();
            spec.study.id = self.case_study_id(index)?;
            let Some(StudyInputs::ResolvedGuide { study }) = spec.inputs.as_mut() else {
                return Err("Missing guide study inputs".into());
            };
            study.axial_cells = a;
            study.radial_cells_per_band = r;
            let MouthTermination::InfiniteRigidBaffle { quadrature } = &mut study.mouth_termination
            else {
                return Err("Missing infinite-baffle policy".into());
            };
            quadrature.velocity_subdivisions = v;
            // A ring can split the fluid into up to three radial bands. This
            // conservative bound does not claim a prepared mesh or memory cap.
            let bands = if study
                .guide
                .phase_plug
                .as_ref()
                .is_some_and(|p| p.annular_ring.is_some())
            {
                3
            } else {
                1
            };
            let panels = r
                .checked_mul(v)
                .and_then(|n| n.checked_mul(bands))
                .ok_or("Aperture count overflow")?;
            if panels > quadrature.max_annular_panels {
                return Err(format!(
                    "Case {} may require {panels} annuli, exceeding the unchanged capacity {}",
                    SUFFIXES[index], quadrature.max_annular_panels
                ));
            }
            study.validate()?;
            document.studies.push(spec);
        }
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }

    /// Hashes the validated, complete frozen plan.
    ///
    /// # Errors
    /// Rejects invalid generated documents and serialization failures.
    pub fn fingerprint(&self) -> Result<String, String> {
        self.document()?;
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?)
        ))
    }
}
