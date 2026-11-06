//! Reproducible radiation exports bound to original input and result bytes.

// Rust guideline compliant 2026-02-21

use crate::{
    angular_response::{AngularPlane, NormalizedDirectivity, RelativePressure},
    coherent_pressure::sum_coherent_pressures,
    document::{ProjectDocument, StudyInputs},
    radiation_result::PassiveRadiationResult,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Match the immutable job-store snapshot read bound.
pub const MAX_REPORT_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Match the native result reader's existing byte envelope.
pub const MAX_REPORT_RESULT_BYTES: usize = 128 * 1024 * 1024;
const SCOPE: &str = "Saved one-way radiation result; export adds no numerical, mesh, angle, full-band or measured qualification.";

/// Original scientific artifacts and derived maps in one portable JSON archive.
///
/// Hashes identify bytes, not numerical accuracy. Deserialized archives must
/// pass [`Self::validate`] before their derived values or identities are used.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadiationReportBundle {
    /// Archive schema, currently one; embedded documents retain their versions.
    pub schema_version: u32,
    /// Exact completed source job identity.
    pub job_id: String,
    /// Study executed within the immutable snapshot.
    pub study_id: String,
    /// Project name from that snapshot, independent of a later UI draft.
    pub project_name: String,
    /// SHA-256 of original snapshot bytes.
    pub input_sha256: String,
    /// SHA-256 of original result bytes.
    pub result_sha256: String,
    /// Canonical scientific document identity retained by the worker.
    pub canonical_document_sha256: String,
    /// Original UTF-8 snapshot, including its exact whitespace.
    pub input_snapshot_json: String,
    /// Original UTF-8 worker result, including unknown retained fields.
    pub result_json: String,
    /// Unclipped horizontal and vertical derived maps, in that order.
    pub normalized_directivity: [NormalizedDirectivity; 2],
    /// Limits of what exporting the existing result establishes.
    pub qualification_scope: String,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn inspect(
    input: &str,
    raw: &str,
    study_id: &str,
) -> Result<
    (
        ProjectDocument,
        PassiveRadiationResult,
        [NormalizedDirectivity; 2],
    ),
    String,
> {
    if input.len() > MAX_REPORT_INPUT_BYTES || raw.len() > MAX_REPORT_RESULT_BYTES {
        return Err("report artifacts exceed existing snapshot/result byte bounds".into());
    }
    let document = ProjectDocument::decode(input).map_err(|e| e.to_string())?;
    let result: PassiveRadiationResult =
        serde_json::from_str(raw).map_err(|e| format!("unsupported radiation result: {e}"))?;
    let canonical = digest(&serde_json::to_vec(&document).map_err(|e| e.to_string())?);
    if result.canonical_document_sha256.as_deref() != Some(canonical.as_str()) {
        return Err("result is not bound to this canonical input document".into());
    }
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .ok_or("report study is absent from the snapshot")?;
    let Some(StudyInputs::PassiveRadiation {
        observation_distance_m,
        reported_distance_m,
        axis_height_m,
        ..
    }) = &study.inputs
    else {
        return Err("report currently requires a canonical passive-radiation study".into());
    };
    if result.model != "one-way loaded passive network to finite-cabinet multi-aperture BEM"
        || result.observation_distance_m != *observation_distance_m
        || result.reported_distance_m != *reported_distance_m
        || result.axis_height_m != *axis_height_m
    {
        return Err("saved model or receiver/reporting geometry disagrees with its study".into());
    }
    let maps = [
        NormalizedDirectivity::from_result(&result, AngularPlane::Horizontal)?,
        NormalizedDirectivity::from_result(&result, AngularPlane::Vertical)?,
    ];
    let n = result.frequencies_hz.len();
    let curves = [
        &result.spinorama.on_axis_db,
        &result.spinorama.listening_window_db,
        &result.spinorama.early_reflections_db,
        &result.spinorama.sound_power_db,
        &result.spinorama.estimated_in_room_db,
        &result.spinorama.sound_power_di_db,
        &result.spinorama.early_reflections_di_db,
    ];
    if curves
        .iter()
        .any(|c| c.len() != n || c.iter().any(|v| !v.is_finite()))
        || result.horizontal_beamwidth_degrees.len() != n
        || result.network.points.len() != n
        || result
            .horizontal_beamwidth_degrees
            .iter()
            .enumerate()
            .any(|(i, w)| {
                w.is_some_and(|v| {
                    !v.is_finite()
                        || !(0. ..=360.).contains(&v)
                        || !matches!(maps[0].levels[18][i], RelativePressure::Level(_))
                })
            })
        || result
            .network
            .points
            .iter()
            .zip(&result.frequencies_hz)
            .any(|(p, f)| p.frequency_hz != *f || p.impedance_ohm.iter().any(|v| !v.is_finite()))
    {
        return Err("saved response, network or beamwidth axes/values are inconsistent".into());
    }
    let ids: BTreeSet<_> = result
        .sources
        .iter()
        .map(|s| s.source_id.as_str())
        .collect();
    let expected: BTreeSet<_> = document
        .product
        .drivers
        .iter()
        .map(|d| d.id.as_str())
        .chain(document.product.ports.iter().map(|p| p.id.as_str()))
        .collect();
    if result.sources.is_empty()
        || result.sources.len() > 64
        || ids.len() != result.sources.len()
        || ids != expected
    {
        return Err("saved radiation source identities disagree with the product".into());
    }
    if let Some(sources) = &result.source_pressure_rms_pa {
        if sources.len() != result.sources.len()
            || sources
                .iter()
                .any(|s| s.len() != n || s.iter().any(|row| row.len() != 72))
        {
            return Err("saved source-pressure axes are inconsistent".into());
        }
        for (f, row) in result.pressure_rms_pa.iter().enumerate() {
            for (r, saved) in row.iter().enumerate() {
                let terms: Vec<_> = sources.iter().map(|s| s[f][r]).collect();
                let sum = sum_coherent_pressures(&terms)?;
                let error =
                    (saved[0] - sum.pressure_rms_pa[0]).hypot(saved[1] - sum.pressure_rms_pa[1]);
                if error > 1e-8 * sum.source_magnitude_sum_pa.max(saved[0].hypot(saved[1])) {
                    return Err("saved source pressures do not close the total field".into());
                }
            }
        }
    }
    Ok((document, result, maps))
}

impl RadiationReportBundle {
    /// Builds an archive from the exact completed job artifacts.
    ///
    /// # Errors
    /// Rejects changed snapshot hashes, unsupported/unbound results, invalid
    /// study/axes/source identity, inconsistent sums or oversized artifacts.
    pub fn from_artifacts(
        job_id: String,
        study_id: String,
        expected_input_sha256: &str,
        input_snapshot_json: String,
        result_json: String,
    ) -> Result<Self, String> {
        if input_snapshot_json.len() > MAX_REPORT_INPUT_BYTES
            || result_json.len() > MAX_REPORT_RESULT_BYTES
        {
            return Err("report artifacts exceed existing snapshot/result byte bounds".into());
        }
        if job_id.is_empty()
            || study_id.is_empty()
            || digest(input_snapshot_json.as_bytes()) != expected_input_sha256
        {
            return Err("report job/study identity or input snapshot hash is invalid".into());
        }
        let (document, result, maps) = inspect(&input_snapshot_json, &result_json, &study_id)?;
        Ok(Self {
            schema_version: 1,
            job_id,
            study_id,
            project_name: document.name,
            input_sha256: expected_input_sha256.into(),
            result_sha256: digest(result_json.as_bytes()),
            canonical_document_sha256: result
                .canonical_document_sha256
                .ok_or("missing canonical identity")?,
            input_snapshot_json,
            result_json,
            normalized_directivity: maps,
            qualification_scope: SCOPE.into(),
        })
    }

    /// Replays byte identity, input/result binding and derived map consistency.
    ///
    /// # Errors
    /// Rejects unsupported versions and any changed artifact, identity or map.
    pub fn validate(&self) -> Result<(), String> {
        if self.input_snapshot_json.len() > MAX_REPORT_INPUT_BYTES
            || self.result_json.len() > MAX_REPORT_RESULT_BYTES
            || self.schema_version != 1
            || self.job_id.is_empty()
            || self.qualification_scope != SCOPE
            || digest(self.input_snapshot_json.as_bytes()) != self.input_sha256
            || digest(self.result_json.as_bytes()) != self.result_sha256
        {
            return Err(
                "report archive version, identity or original artifact hash changed".into(),
            );
        }
        let (document, result, maps) =
            inspect(&self.input_snapshot_json, &self.result_json, &self.study_id)?;
        if self.project_name != document.name
            || result.canonical_document_sha256.as_ref() != Some(&self.canonical_document_sha256)
            || maps != self.normalized_directivity
        {
            return Err("report derived values or scientific identity changed".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> RadiationReportBundle {
        let input = include_str!(
            "../../../../reference/speaker/validation/native-angular-linked-source-v2.snapshot.json"
        );
        let raw = include_str!(
            "../../../../reference/speaker/validation/native-angular-linked-source-v2.result.json"
        );
        RadiationReportBundle::from_artifacts(
            "fixture-job".into(),
            "radiation-neutral".into(),
            &digest(input.as_bytes()),
            input.into(),
            raw.into(),
        )
        .unwrap()
    }
    #[test]
    fn bundle_round_trip_preserves_exact_input_result_and_rejects_changed_maps() {
        let original = fixture();
        original.validate().unwrap();
        let mut decoded: RadiationReportBundle =
            serde_json::from_str(&serde_json::to_string(&original).unwrap()).unwrap();
        decoded.validate().unwrap();
        assert_eq!(decoded.input_snapshot_json, original.input_snapshot_json);
        assert_eq!(decoded.result_json, original.result_json);
        decoded.normalized_directivity[0].levels[0][0] = RelativePressure::Level(123.);
        assert!(decoded.validate().is_err());
    }
    #[test]
    fn bundle_rejects_mixed_inputs_changed_radii_and_corrupt_source_sums() {
        let b = fixture();
        assert!(
            RadiationReportBundle::from_artifacts(
                "job".into(),
                b.study_id.clone(),
                "wrong",
                b.input_snapshot_json.clone(),
                b.result_json.clone()
            )
            .is_err()
        );
        let mut raw: serde_json::Value = serde_json::from_str(&b.result_json).unwrap();
        raw["reported_distance_m"] = serde_json::json!(2.);
        assert!(
            RadiationReportBundle::from_artifacts(
                "job".into(),
                b.study_id.clone(),
                &b.input_sha256,
                b.input_snapshot_json.clone(),
                raw.to_string()
            )
            .is_err()
        );
        raw = serde_json::from_str(&b.result_json).unwrap();
        raw["source_pressure_rms_pa"][0][0][0] = serde_json::json!([12., 34.]);
        assert!(
            RadiationReportBundle::from_artifacts(
                "job".into(),
                b.study_id,
                &b.input_sha256,
                b.input_snapshot_json,
                raw.to_string()
            )
            .is_err()
        );
    }
}
