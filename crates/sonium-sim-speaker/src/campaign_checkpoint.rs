//! Durable search prefixes bound to immutable inputs and the executing program.
//!
//! Checkpoints contain no acoustic operator or accepted finalist. Each attempt
//! rebuilds the operator, and every publication requires fresh independent replay.
//! Entire in-flight candidate/finalist batches are charged before execution so
//! interruption cannot reset work limits. Files detect accidental corruption;
//! checksums are not authentication against an adversarially rewritten store.

// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::crossover_campaign::CrossoverCampaignResult;
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use std::io::Write;
use std::path::PathBuf;

/// Persisted campaign file name shared by workers and queue admission.
pub const CHECKPOINT_FILE: &str = "campaign.checkpoint.json";
// Bound file reads independently of the scientific document/field limits.
const MAX_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    payload_sha256: String,
    payload_json: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema_version: u32,
    document_sha256: String,
    study_id: String,
    executable_sha256: String,
    attempts: usize,
    charged_network_frequency_evaluations: usize,
    search: Option<CrossoverCampaignResult>,
}

/// File-backed history for one exclusively owned worker execution.
///
/// Callers must provide unique job directories and hold execution ownership.
/// A copied checkpoint may start another attempt only after the source stops.
#[derive(Debug)]
pub struct CampaignCheckpointFile {
    path: PathBuf,
    executable_sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl CampaignCheckpointFile {
    /// Binds persistence to the current executable, including its build configuration.
    ///
    /// # Errors
    /// Returns executable identity or file-read errors.
    pub fn new(path: PathBuf) -> Result<Self, String> {
        // Linux retains the running inode when a build replaces its path.
        #[cfg(target_os = "linux")]
        let executable = PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
        let executable = std::env::current_exe().map_err(|e| e.to_string())?;
        use std::io::Read;
        let mut file = std::fs::File::open(executable).map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        // Stream debug/release binaries without allocating their complete contents.
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        Ok(Self {
            path,
            executable_sha256: format!("{:x}", hasher.finalize()),
        })
    }

    fn load(
        &self,
        document: &ProjectDocument,
        study_id: &str,
    ) -> Result<Option<Checkpoint>, String> {
        let file = match std::fs::File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("campaign checkpoint: {e}")),
        };
        use std::io::Read;
        let mut bytes = Vec::new();
        file.take(MAX_CHECKPOINT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
            return Err("campaign checkpoint exceeds file-size limit".into());
        }
        let envelope: Envelope = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if digest(envelope.payload_json.as_bytes()) != envelope.payload_sha256 {
            return Err("campaign checkpoint checksum mismatch".into());
        }
        let checkpoint: Checkpoint =
            serde_json::from_str(&envelope.payload_json).map_err(|e| e.to_string())?;
        if checkpoint.schema_version != 1
            || checkpoint.document_sha256
                != digest(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
            || checkpoint.study_id != study_id
            || checkpoint.executable_sha256 != self.executable_sha256
            || checkpoint.attempts == 0
        {
            return Err("campaign checkpoint input/study/executable identity mismatch".into());
        }
        let plan = plan(document, study_id)?;
        if checkpoint.charged_network_frequency_evaluations
            > plan.maximum_network_frequency_evaluations
        {
            return Err("campaign checkpoint exceeds cumulative evaluation budget".into());
        }
        if let Some(search) = &checkpoint.search {
            search.validate_search_checkpoint(plan, document, study_id)?;
            if search.charged_network_frequency_evaluations
                != checkpoint.charged_network_frequency_evaluations
            {
                return Err("campaign checkpoint work accounting mismatch".into());
            }
        }
        Ok(Some(checkpoint))
    }

    fn write(&self, checkpoint: &Checkpoint) -> Result<(), String> {
        let payload_json = serde_json::to_string(checkpoint).map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec(&Envelope {
            payload_sha256: digest(payload_json.as_bytes()),
            payload_json,
        })
        .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
            return Err("campaign checkpoint exceeds file-size limit".into());
        }
        let parent = self
            .path
            .parent()
            .ok_or("checkpoint requires a parent directory")?;
        let mut temporary = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        temporary.write_all(&bytes).map_err(|e| e.to_string())?;
        temporary.as_file().sync_all().map_err(|e| e.to_string())?;
        temporary.persist(&self.path).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        std::fs::File::open(parent)
            .and_then(|d| d.sync_all())
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(crate) fn begin(&self, document: &ProjectDocument, study_id: &str) -> Result<(), String> {
        document.validate().map_err(|e| e.to_string())?;
        let plan = plan(document, study_id)?;
        let mut checkpoint = match self.load(document, study_id)? {
            Some(mut checkpoint) => {
                checkpoint.attempts = checkpoint
                    .attempts
                    .checked_add(1)
                    .ok_or("attempt count overflow")?;
                checkpoint
            }
            None => Checkpoint {
                schema_version: 1,
                document_sha256: digest(&serde_json::to_vec(document).map_err(|e| e.to_string())?),
                study_id: study_id.into(),
                executable_sha256: self.executable_sha256.clone(),
                attempts: 1,
                charged_network_frequency_evaluations: 0,
                search: None,
            },
        };
        let preparation = (plan.targets.len() + 1) * plan.frequencies_hz.len();
        checkpoint.charged_network_frequency_evaluations = checkpoint
            .charged_network_frequency_evaluations
            .checked_add(preparation)
            .filter(|n| *n <= plan.maximum_network_frequency_evaluations)
            .ok_or("cumulative campaign budget cannot fund fresh operator preparation")?;
        if let Some(search) = &mut checkpoint.search {
            search.charged_network_frequency_evaluations =
                checkpoint.charged_network_frequency_evaluations;
        }
        self.write(&checkpoint)
    }

    pub(crate) fn restore(
        &self,
        document: &ProjectDocument,
        study_id: &str,
        fresh: &mut CrossoverCampaignResult,
    ) -> Result<(), String> {
        let checkpoint = self
            .load(document, study_id)?
            .ok_or("checkpoint attempt was not initialized")?;
        let charged = checkpoint.charged_network_frequency_evaluations;
        if let Some(search) = checkpoint.search {
            if search.operator_identity != fresh.operator_identity {
                return Err("rebuilt operator differs from checkpoint identity".into());
            }
            *fresh = search;
        }
        fresh.charged_network_frequency_evaluations = charged;
        Ok(())
    }

    pub(crate) fn save(
        &self,
        document: &ProjectDocument,
        study_id: &str,
        search: &CrossoverCampaignResult,
    ) -> Result<(), String> {
        search.validate_search_checkpoint(plan(document, study_id)?, document, study_id)?;
        let mut checkpoint = self
            .load(document, study_id)?
            .ok_or("checkpoint attempt was not initialized")?;
        if search.charged_network_frequency_evaluations
            < checkpoint.charged_network_frequency_evaluations
        {
            return Err("campaign checkpoint cannot refund reserved work".into());
        }
        checkpoint.charged_network_frequency_evaluations =
            search.charged_network_frequency_evaluations;
        checkpoint.search = Some(search.clone());
        self.write(&checkpoint)
    }
}

fn plan<'a>(
    document: &'a ProjectDocument,
    study_id: &str,
) -> Result<&'a sonium_speaker_contract::crossover_campaign::CrossoverCampaignPlan, String> {
    match document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .and_then(|s| s.inputs.as_ref())
    {
        Some(StudyInputs::PassiveRadiation {
            crossover_campaign: Some(plan),
            ..
        }) => Ok(plan),
        _ => Err("checkpoint requires an enabled crossover campaign".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (ProjectDocument, CrossoverCampaignResult) {
        let document = ProjectDocument::decode(include_str!(
            "../../../../reference/speaker/l150/crossover-campaign-demo.json"
        ))
        .expect("canonical fixture");
        let result: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../reference/speaker/validation/crossover-campaign.result.json"
        ))
        .expect("saved result");
        let mut search: CrossoverCampaignResult =
            serde_json::from_value(result["crossover_campaign"].clone()).expect("campaign");
        search.history.truncate(1);
        search.best_index = Some(0);
        search.exhausted_catalogue = false;
        search.charged_network_frequency_evaluations = 183;
        search.finalist_bem_frequency_evaluations = 0;
        search.finalist_maximum_complex_relative_error = None;
        search.finalist_scenarios.clear();
        search.candidate_document = None;
        (document, search)
    }

    #[test]
    fn checkpoint_preserves_prefix_and_charges_each_operator_rebuild() {
        let (document, search) = fixture();
        let dir = tempfile::tempdir().expect("directory");
        let file = CampaignCheckpointFile::new(dir.path().join(CHECKPOINT_FILE)).expect("file");
        file.begin(&document, "radiation-neutral")
            .expect("first attempt");
        file.save(&document, "radiation-neutral", &search)
            .expect("save");
        file.begin(&document, "radiation-neutral")
            .expect("new attempt");
        let mut restored = search.clone();
        restored.history.clear();
        file.restore(&document, "radiation-neutral", &mut restored)
            .expect("restore");
        assert_eq!(restored.history.len(), 1);
        assert_eq!(restored.charged_network_frequency_evaluations, 231);
        assert!(
            file.save(&document, "radiation-neutral", &search).is_err(),
            "no refunds"
        );
        restored.operator_identity = "f".repeat(64);
        assert!(
            file.restore(&document, "radiation-neutral", &mut restored)
                .is_err()
        );
    }

    #[test]
    fn corrupt_changed_input_or_changed_executable_checkpoints_are_rejected() {
        let (document, _) = fixture();
        let dir = tempfile::tempdir().expect("directory");
        let mut file = CampaignCheckpointFile::new(dir.path().join(CHECKPOINT_FILE)).expect("file");
        file.begin(&document, "radiation-neutral")
            .expect("initial attempt");
        let mut changed = document.clone();
        changed.name.push_str(" changed");
        assert!(file.begin(&changed, "radiation-neutral").is_err());
        file.executable_sha256 = "f".repeat(64);
        assert!(file.begin(&document, "radiation-neutral").is_err());
        let mut envelope: Envelope =
            serde_json::from_slice(&std::fs::read(&file.path).expect("bytes")).expect("envelope");
        envelope.payload_json.push(' ');
        std::fs::write(&file.path, serde_json::to_vec(&envelope).expect("encode"))
            .expect("corrupt");
        assert!(
            file.begin(&document, "radiation-neutral")
                .unwrap_err()
                .contains("checksum")
        );
    }

    #[test]
    fn repeated_attempts_cannot_reset_cumulative_preparation_budget() {
        let (mut document, _) = fixture();
        if let Some(StudyInputs::PassiveRadiation {
            crossover_campaign: Some(plan),
            ..
        }) = &mut document.studies[1].inputs
        {
            plan.maximum_network_frequency_evaluations = 453;
        }
        let dir = tempfile::tempdir().expect("directory");
        let file = CampaignCheckpointFile::new(dir.path().join(CHECKPOINT_FILE)).expect("file");
        for _ in 0..9 {
            file.begin(&document, "radiation-neutral")
                .expect("funded preparation");
        }
        let before = std::fs::read(&file.path).expect("last funded checkpoint");
        assert!(
            file.begin(&document, "radiation-neutral")
                .unwrap_err()
                .contains("budget")
        );
        assert_eq!(std::fs::read(&file.path).expect("unchanged"), before);
    }
}
