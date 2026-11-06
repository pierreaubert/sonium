//! Portable source deduplication for project files, editors and recovery.
//!
//! References occur only at typed driver/guide source locations. They are lowercase
//! SHA-256 content addresses, never filesystem paths. One self-contained package
//! stores each original evidence cohort once; unpacking restores validated canonical
//! inputs with shared immutable source storage. Scientific wire identity is unchanged.

// Rust guideline compliant 2026-10-09

use crate::{
    document::{ProjectDocument, StudyInputs},
    guide_driver::{DriverOrigin, Source, Study},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Explicit transport discriminator, separate from scientific schema versions.
pub const FORMAT: &str = "sonium-speaker-project-assets";
/// Bound source families retained by one portable package or checkpoint.
const MAX_ASSETS: usize = 64;

/// Bounded immutable source table, shared cheaply when editor state is cloned.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Assets(BTreeMap<String, Source>);

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema_version: u32,
    driver_id: String,
    driver_label: String,
    driver_origin: DriverOrigin,
    driver_json: String,
    driver_raw_sha256: String,
    voltage_gain: f64,
    source: Reference,
}

impl Assets {
    /// Check addresses and total source storage before resolving any references.
    ///
    /// # Errors
    /// Rejects changed/malformed addresses and count or encoded-byte overflow.
    pub fn validate(&self) -> Result<(), String> {
        let mut bytes = 0usize;
        if self.0.len() > MAX_ASSETS {
            return Err("Too many immutable source assets".into());
        }
        for (key, source) in &self.0 {
            if key.len() != 64
                || !key
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                || key != source.sha256()
            {
                return Err("Immutable source content address changed or is malformed".into());
            }
            bytes = bytes
                .checked_add(source.encoded_len())
                .ok_or("Source asset byte count overflow")?;
            if bytes > crate::report_bundle::MAX_REPORT_RESULT_BYTES {
                return Err("Source assets exceed their 128 MiB budget".into());
            }
        }
        Ok(())
    }

    /// Number of distinct complete source cohorts in this table.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether this table contains any source cohort.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Encode inputs with references while retaining immutable sources once.
    ///
    /// This transformation does not qualify source physics or commit edits.
    ///
    /// # Errors
    /// Rejects serialization failures or collection budgets without changing the table.
    pub fn pack(&mut self, document: &ProjectDocument) -> Result<Value, String> {
        let mut assets = self.clone();
        let mut studies = Vec::with_capacity(document.studies.len());
        for spec in &document.studies {
            let value = if let Some(StudyInputs::GuideDriver { request }) = &spec.inputs {
                let Study {
                    schema_version,
                    driver_id,
                    driver_label,
                    driver_origin,
                    driver_json,
                    driver_raw_sha256,
                    voltage_gain,
                    source,
                } = request.as_ref();
                assets
                    .0
                    .entry(source.sha256().into())
                    .or_insert_with(|| source.clone());
                let request = Request {
                    schema_version: *schema_version,
                    driver_id: driver_id.clone(),
                    driver_label: driver_label.clone(),
                    driver_origin: *driver_origin,
                    driver_json: driver_json.clone(),
                    driver_raw_sha256: driver_raw_sha256.clone(),
                    voltage_gain: *voltage_gain,
                    source: Reference {
                        sha256: source.sha256().into(),
                    },
                };
                serde_json::json!({"study":spec.study,"inputs":{"type":"guide_driver","request":request}})
            } else {
                serde_json::to_value(spec).map_err(|e| e.to_string())?
            };
            studies.push(value);
        }
        // Destructure explicitly so future canonical fields cannot be silently lost.
        let ProjectDocument {
            schema_version,
            name,
            product,
            studies: _,
            imports,
        } = document;
        let value = serde_json::json!({"schema_version":schema_version,"name":name,"product":product,"studies":studies,"imports":imports});
        assets.validate()?;
        *self = assets;
        Ok(value)
    }

    /// Resolve typed references into shared sources and validate canonical input.
    ///
    /// # Errors
    /// Rejects missing/changed assets, malformed references and invalid scientific input.
    pub fn restore(&self, mut value: Value) -> Result<ProjectDocument, String> {
        self.validate()?;
        let studies = value
            .get_mut("studies")
            .and_then(Value::as_array_mut)
            .ok_or("Packed project studies missing")?;
        let mut requests = Vec::new();
        for (index, spec) in studies.iter_mut().enumerate() {
            if spec.pointer("/inputs/type").and_then(Value::as_str) == Some("guide_driver") {
                let input = spec
                    .get_mut("inputs")
                    .ok_or("Packed study inputs missing")?
                    .take();
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Input {
                    r#type: String,
                    request: Request,
                }
                let input: Input = serde_json::from_value(input).map_err(|e| e.to_string())?;
                if input.r#type != "guide_driver" {
                    return Err("Wrong packed input kind".into());
                }
                let request = input.request;
                let source = self
                    .0
                    .get(&request.source.sha256)
                    .ok_or("Referenced immutable source asset missing")?
                    .clone();
                requests.push((
                    index,
                    Study {
                        schema_version: request.schema_version,
                        driver_id: request.driver_id,
                        driver_label: request.driver_label,
                        driver_origin: request.driver_origin,
                        driver_json: request.driver_json,
                        driver_raw_sha256: request.driver_raw_sha256,
                        voltage_gain: request.voltage_gain,
                        source,
                    },
                ));
            }
        }
        let mut document: ProjectDocument =
            serde_json::from_value(value).map_err(|e| e.to_string())?;
        for (index, request) in requests {
            document.studies[index].inputs = Some(StudyInputs::GuideDriver {
                request: Box::new(request),
            });
        }
        document.validate().map_err(|e| e.to_string())?;
        Ok(document)
    }
}

/// Self-contained portable project with original sources stored once.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    format: String,
    schema_version: u32,
    assets: Assets,
    document: Value,
}

impl Package {
    /// Package validated inputs without changing their canonical scientific identity.
    ///
    /// # Errors
    /// Rejects invalid inputs, unsupported source budgets or serialization failures.
    pub fn new(document: &ProjectDocument) -> Result<Self, String> {
        document.validate().map_err(|e| e.to_string())?;
        let mut assets = Assets::default();
        let document = assets.pack(document)?;
        Ok(Self {
            format: FORMAT.into(),
            schema_version: 1,
            assets,
            document,
        })
    }

    /// Restore validated canonical input with no filesystem or upstream-store dependency.
    ///
    /// # Errors
    /// Rejects unsupported transport versions, malformed/missing assets or invalid input.
    pub fn document(self) -> Result<ProjectDocument, String> {
        if self.format != FORMAT || self.schema_version != 1 {
            return Err("Unsupported project asset package".into());
        }
        self.assets.restore(self.document)
    }
}
