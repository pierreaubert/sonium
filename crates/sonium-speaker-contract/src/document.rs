//! Canonical physical product documents and typed executable study inputs.
//!
//! Geometry and study settings belong to scientific input; camera, selection,
//! and job-dashboard state stay in the application. Unknown geometry remains
//! absent rather than acquiring a default cabinet during migration.

// Rust guideline compliant 2026-02-21

use crate::legacy::{
    UiDrive, UiDriver, UiEnclosureKind, UiProduct, WorkbenchUiPort, WorkbenchUiProject,
};
use crate::{FidelityLabel, WorkbenchStudy, WorkbenchStudyKind};
use serde::{Deserialize, Serialize};

/// Version of the physical product document, independent of legacy wire version.
pub const PROJECT_SCHEMA_VERSION: u32 = 2;

/// A geometry/material/study validation failure with an actionable field path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentError {
    /// Field or selection requiring correction.
    pub path: String,
    /// Reason the input cannot be used.
    pub message: String,
}

impl std::fmt::Display for DocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}
impl std::error::Error for DocumentError {}

fn is_false(value: &bool) -> bool {
    !value
}

fn invalid(path: impl Into<String>, message: impl Into<String>) -> DocumentError {
    DocumentError {
        path: path.into(),
        message: message.into(),
    }
}

/// Cabinet geometry in meters, with the front baffle at z=0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CabinetGeometry {
    /// External width, height, and depth; y=0 is the cabinet bottom.
    pub outer_size_m: [f64; 3],
    /// Actual wall thickness; absent when the source does not specify it.
    pub wall_thickness_m: Option<f64>,
}

/// Driver placement, lumped parameters, and an identified rear chamber.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Driver {
    /// Stable driver identity.
    pub id: String,
    /// Center in the product frame; absent when not specified by the source.
    pub position_m: Option<[f64; 3]>,
    /// Explicit rear fluid-interface center; never inferred from the front source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rear_interface_position_m: Option<[f64; 3]>,
    /// Outward unit normal.
    pub normal: [f64; 3],
    /// Existing SI-unit lumped driver model, retained without fitting.
    pub lumped: UiDriver,
    /// Chamber loading the rear surface.
    pub rear_chamber_id: String,
}

/// An identified acoustic volume independent of exterior cabinet dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chamber {
    /// Stable chamber identity.
    pub id: String,
    /// Specified net air volume, in cubic meters.
    pub volume_m3: f64,
    /// Explicit spatial geometry; absent for volume-only legacy models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<crate::chamber_geometry::ChamberGeometry>,
}

/// An identified circular port connecting a chamber to the exterior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Port {
    /// Stable port identity.
    pub id: String,
    /// Interior chamber identity.
    pub chamber_id: String,
    /// Physical mouth center; absent for volume-only legacy models.
    pub position_m: Option<[f64; 3]>,
    /// Internal radius in meters.
    pub radius_m: f64,
    /// Physical length in meters.
    pub length_m: f64,
    /// Explicit total end correction, in meters.
    pub end_correction_m: f64,
    /// Physical tube-wall thickness, required for explicit chamber geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_thickness_m: Option<f64>,
}

/// Physical product shared by every study and delivery target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakerProduct {
    /// Physical motor definitions shared by component and full-speaker studies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub motors: Vec<crate::motor_field::Definition>,
    /// Loaded passive circuit, when specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passive_circuit: Option<crate::circuit::PassiveCircuit>,
    /// Exterior geometry, when known.
    pub cabinet: Option<CabinetGeometry>,
    /// Active drivers in stable source order.
    pub drivers: Vec<Driver>,
    /// Distinct rear volumes.
    pub chambers: Vec<Chamber>,
    /// Distinct physical ports; never collapsed silently during lowering.
    pub ports: Vec<Port>,
}

/// Typed inputs for the currently connected executable study families.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StudyInputs {
    /// Retained Studio configuration awaiting a semantics-preserving executor.
    /// This standalone import review must remain disabled and cannot be lowered.
    StudioImport { source_json: String },
    /// Frozen original local Studio Product BEM model and controls.
    StudioProductBem {
        request: Box<crate::studio_bem::Request>,
    },
    /// Frozen original local Studio distributed whole-speaker workflow.
    StudioWholeSpeaker {
        request: Box<crate::studio_whole::Request>,
    },
    /// Static FEM field study referring to one physical product motor.
    MotorField { study: crate::motor_field::Study },
    /// Cold driver reconstruction from immutable guide fields and qualification evidence.
    GuideDriver {
        request: Box<crate::guide_driver::Study>,
    },
    /// Standalone resolved guide component, with explicit prescribed source and mouth model.
    ResolvedGuide { study: crate::guide::GuideStudy },
    /// Original two-design Speaker Lab geometry, drive and preview settings.
    /// This standalone adapter retains its original model rather than inventing
    /// a measured product assembly from its display geometry.
    SpeakerLab {
        project: crate::speaker_lab::Project,
    },
    /// Original Driver Lab model, with its complete bounded native settings.
    /// Standalone driver studies do not assert a measured physical product.
    DriverLab { project: crate::lab::Project },
    /// Finite-cabinet BEM driven by an identified loaded passive-system study.
    PassiveRadiation {
        /// Optional all-state bounded component-catalogue campaign.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        crossover_campaign: Option<crate::crossover_campaign::CrossoverCampaignPlan>,
        /// Enumerate all circuit settings using a shared unit-flow exterior basis.
        #[serde(default, skip_serializing_if = "is_false")]
        all_switch_states: bool,
        /// Optional finite-band impulse/cumulative-tail processing of on-axis pressure.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decay: Option<crate::decay_result::DecayConfig>,
        system_study_id: String,
        observation_distance_m: f64,
        reported_distance_m: f64,
        axis_height_m: f64,
        cabinet_specific_impedance_pa_s_per_m: f64,
        /// Optional wavelength-based mesh frequency, independent of the solved band.
        /// Must be at least the loaded-system end frequency; absent uses that end.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mesh_frequency_hz: Option<f64>,
        /// Uniform planar subdivision without changing the base aperture polygons.
        #[serde(default)]
        mesh_subdivision_levels: u8,
        max_triangles: usize,
        source_contributions: bool,
    },
    /// Complete lossless rear-fluid FEM coupled to a selected passive circuit.
    ResolvedInterior {
        /// Enabled passive-system study supplying drive/grid/switches.
        system_study_id: String,
        /// Explicit mesh/resource policy for the actual canonical chamber geometry.
        mesh: crate::interior_result::CanonicalInteriorMeshConfig,
    },
    /// Multi-driver loaded passive system with an explicit set of switch states.
    PassiveSystem {
        drive: UiDrive,
        /// Actual solver acquisition grid; absent preserves the original log sweep.
        #[serde(
            default,
            skip_serializing_if = "crate::frequency_grid::FrequencySpacing::is_logarithmic"
        )]
        frequency_spacing: crate::frequency_grid::FrequencySpacing,
        switch_states: Vec<crate::circuit::SwitchSetting>,
    },
    /// Linear electromechanical sweep.
    DriverLinear { driver_id: String, drive: UiDrive },
    /// Passive chamber impedance study.
    EnclosureSystem {
        chamber_id: String,
        driver_id: String,
        drive: UiDrive,
    },
    /// Port tuning/cutoff analysis, distinct from a design optimization.
    PortAnalysis {
        port_ids: Vec<String>,
        driver_id: String,
        drive: UiDrive,
    },
    /// Independent v1 port-design calculation, retaining its separate box volume.
    StandalonePortAnalysis {
        design: WorkbenchUiPort,
        driver_id: String,
        drive: UiDrive,
    },
    /// Finite-cabinet radiation of explicitly identified sources.
    ProductRadiation {
        driver_ids: Vec<String>,
        drive: UiDrive,
        frequency_end_hz: f64,
        frequency_points: usize,
    },
    /// Legacy linear excursion extrapolation; does not claim nonlinear physics.
    LinearExcursion { driver_id: String, drive: UiDrive },
    /// Tiered flared-port profile and tuning optimization (`PortOptimFunnel`).
    PortFlareOptimisation {
        plan: crate::diy_campaigns::PortFlareOptimisationPlan,
    },
    /// Multi-level nonlinear + thermal compression + propagated acoustic H2-H5/THD.
    LargeSignalSystem {
        plan: crate::diy_campaigns::LargeSignalSystemPlan,
    },
    /// Viscoelastic cone/dome breakup modal + damped harmonic margin study.
    Breakup {
        plan: crate::diy_campaigns::BreakupStudyPlan,
    },
    /// Coupled multiport BEM + enclosure passive/active crossover Spinorama optimization.
    CoupledCrossoverOptimisation {
        plan: crate::diy_campaigns::CoupledCrossoverOptimisationPlan,
    },
    /// Two-stage 2D fixed-voltage guide/phase-plug -> 3D cabinet BEM optimization.
    WaveguideBaffleOptimisation {
        plan: crate::diy_campaigns::WaveguideBaffleOptimisationPlan,
    },
    /// Coupled cabinet panel/window-brace vibroacoustic + porous standing-wave + CSD optimization.
    CabinetVibroacoustic {
        plan: crate::diy_campaigns::CabinetBracingOptimisationPlan,
    },
}

/// Study identity, requested fidelity, and scientific execution settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StudySpec {
    /// Stable identity and requested fidelity.
    pub study: WorkbenchStudy,
    /// Missing inputs block execution, preserving unsupported imported studies.
    pub inputs: Option<StudyInputs>,
}

/// Source preservation and field coverage for an explicit import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportRecord {
    /// Format and version that supplied the original bytes.
    pub format: String,
    /// Exact UTF-8 source payload, including fields not yet interpreted.
    pub original_json: String,
    /// Known omissions that must be supplied for higher-fidelity studies.
    pub gaps: Vec<String>,
}

/// Canonical project independent of renderer, solver backend, or job history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectDocument {
    /// Must equal [`PROJECT_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// User-visible project name.
    pub name: String,
    /// One physical product across studies.
    pub product: SpeakerProduct,
    /// Typed studies in execution order.
    pub studies: Vec<StudySpec>,
    /// Original import payloads; never substituted with fabricated geometry.
    pub imports: Vec<ImportRecord>,
}

impl ProjectDocument {
    /// Selects an executable role without silently lowering scientific fidelity.
    ///
    /// Routing never changes a study's selected backend. Speaker Lab CUDA
    /// studies route to the product worker; whether that worker build can
    /// execute them is admission-checked by
    /// [`Self::check_capabilities`], never by substituting the CPU backend.
    ///
    /// # Errors
    /// Rejects invalid documents, disabled/unknown studies, missing inputs, and
    /// legacy compositions or fidelities that cannot be represented faithfully.
    pub fn execution_worker(
        &self,
        study_id: &str,
    ) -> Result<crate::job::WorkerKind, DocumentError> {
        self.validate()?;
        let study = self
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .ok_or_else(|| invalid("study", "unknown study"))?;
        if !study.study.enabled {
            return Err(invalid("study.enabled", "study is disabled"));
        }
        match &study.inputs {
            Some(StudyInputs::SpeakerLab { .. }) => Ok(crate::job::WorkerKind::Product),
            Some(
                StudyInputs::StudioProductBem { .. }
                | StudyInputs::ResolvedGuide { .. }
                | StudyInputs::GuideDriver { .. },
            ) => Ok(crate::job::WorkerKind::Product),
            Some(
                StudyInputs::StudioWholeSpeaker { .. }
                | StudyInputs::DriverLab { .. }
                | StudyInputs::MotorField { .. }
                | StudyInputs::PortFlareOptimisation { .. }
                | StudyInputs::LargeSignalSystem { .. }
                | StudyInputs::Breakup { .. },
            ) => Ok(crate::job::WorkerKind::Modeling),
            Some(StudyInputs::PassiveSystem { .. }) => {
                if study.study.fidelity != FidelityLabel::Lumped {
                    return Err(invalid(
                        "study.fidelity",
                        "passive network currently requires lumped fidelity",
                    ));
                }
                Ok(crate::job::WorkerKind::Modeling)
            }
            Some(
                StudyInputs::PassiveRadiation { .. }
                | StudyInputs::ResolvedInterior { .. }
                | StudyInputs::CoupledCrossoverOptimisation { .. }
                | StudyInputs::WaveguideBaffleOptimisation { .. }
                | StudyInputs::CabinetVibroacoustic { .. },
            ) => {
                Ok(crate::job::WorkerKind::Product)
            }
            Some(_) => {
                self.legacy_study(study_id)?;
                Ok(
                    if study.study.kind == WorkbenchStudyKind::ProductRadiation {
                        crate::job::WorkerKind::Product
                    } else {
                        crate::job::WorkerKind::Modeling
                    },
                )
            }
            None => Err(invalid(
                "study.inputs",
                "study has no supported executable inputs",
            )),
        }
    }

    /// Reports whether the named enabled study selected the CUDA backend.
    ///
    /// # Errors
    /// Rejects invalid documents and disabled or unknown studies.
    pub fn requires_cuda(&self, study_id: &str) -> Result<bool, DocumentError> {
        self.validate()?;
        let study = self
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .ok_or_else(|| invalid("study", "unknown study"))?;
        if !study.study.enabled {
            return Err(invalid("study.enabled", "study is disabled"));
        }
        Ok(matches!(
            &study.inputs,
            Some(StudyInputs::SpeakerLab { project })
                if project.backend == crate::speaker_lab::Backend::Cuda
        ))
    }

    /// Admits a study against one probed worker handshake.
    ///
    /// Returns the routed worker kind on success. A Speaker Lab CUDA
    /// selection is admitted only by a product worker advertising CUDA
    /// support; it is never rewritten to the CPU backend.
    ///
    /// # Errors
    /// Rejects invalid documents, disabled/unknown studies, worker-role
    /// mismatches, and CUDA studies presented to a worker without CUDA.
    pub fn check_capabilities(
        &self,
        study_id: &str,
        capabilities: &crate::job::WorkerCapabilities,
    ) -> Result<crate::job::WorkerKind, DocumentError> {
        let kind = self.execution_worker(study_id)?;
        if capabilities.worker != kind {
            return Err(invalid(
                "study.worker",
                "worker capability role does not match the study routing",
            ));
        }
        if self.requires_cuda(study_id)? && !capabilities.supports_cuda {
            return Err(invalid(
                "study.speaker_lab.backend",
                "Speaker Lab CUDA execution requires a CUDA-capable product worker; CUDA selection is retained without fallback",
            ));
        }
        Ok(kind)
    }

    /// Imports original Speaker Lab settings with exact source preservation.
    ///
    /// The original two-design model owns its geometry and assumptions. Missing
    /// legacy `linear` settings use that format's original prescribed defaults.
    /// No physical chambers, material assignments or excursion limits are invented.
    ///
    /// # Errors
    /// Rejects unsupported versions, unknown fields and original model validation failures.
    pub fn from_speaker_lab_json(source: &str) -> Result<Self, DocumentError> {
        let project: crate::speaker_lab::Project =
            serde_json::from_str(source).map_err(|e| invalid("speaker_lab", e.to_string()))?;
        project.validate().map_err(|e| invalid("speaker_lab", e))?;
        let document = Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: project.name.clone(),
            product: SpeakerProduct { motors: Vec::new(), passive_circuit: None, cabinet: None, drivers: Vec::new(), chambers: Vec::new(), ports: Vec::new() },
            studies: vec![StudySpec { study: WorkbenchStudy { id: "speaker-lab-ab".into(), kind: WorkbenchStudyKind::ProductRadiation,
                fidelity: FidelityLabel::Distributed, enabled: true }, inputs: Some(StudyInputs::SpeakerLab { project }) }],
            imports: vec![ImportRecord { format: "speaker-lab-project-v1".into(), original_json: source.into(), gaps: vec![
                "All legacy project fields map to the original two-design native adapter; missing linear settings preserve the original prescribed defaults.".into(),
                "Original geometry/template and drive assumptions are retained; no measured materials, passive crossover, assembled cabinet structure or full-band qualification is inferred.".into(),
                "CUDA selection is retained without CPU fallback; unified execution requires a CUDA-capable product worker (capability-gated). Result/history and measured-overlay import require separate artifacts.".into(),
            ] }],
        };
        document.validate()?;
        Ok(document)
    }

    /// Imports original Driver Lab settings without fabricating product geometry.
    ///
    /// All original parameter strings, CPU budget and model choices remain typed
    /// execution inputs. Source bytes remain immutable evidence. The original
    /// worker's model presets are preserved by the native executor, never
    /// promoted to measured geometry or a distributed model.
    ///
    /// # Errors
    /// Rejects unsupported schemas, studies/backends, unknown fields, incomplete
    /// parameter sets, invalid domains and inconsistent sweep endpoints.
    pub fn from_driver_lab_json(source: &str) -> Result<Self, DocumentError> {
        let project = crate::driver_lab::read(source).map_err(|e| invalid("driver_lab", e))?;
        let kind = match project.study.as_str() {
            "linear" | "dual_coil" => WorkbenchStudyKind::DriverLinear,
            "thermal" => WorkbenchStudyKind::DriverThermal,
            _ => WorkbenchStudyKind::LargeSignal,
        };
        let dual_coil = project.study == "dual_coil";
        let document = Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: if project.name.trim().is_empty() {
                format!("Driver Lab {}", project.study)
            } else {
                project.name.clone()
            },
            product: SpeakerProduct {
                motors: Vec::new(),
                passive_circuit: None,
                cabinet: None,
                drivers: Vec::new(),
                chambers: Vec::new(),
                ports: Vec::new(),
            },
            studies: vec![StudySpec {
                study: WorkbenchStudy {
                    id: format!("driver-lab-{}", project.study),
                    kind,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::DriverLab { project }),
            }],
            imports: vec![ImportRecord {
                format: if dual_coil {
                    "dual-coil-assembly-v1"
                } else {
                    "driver-lab-project-v1"
                }
                .into(),
                original_json: source.into(),
                gaps: if dual_coil {
                    vec![
                    "Assumed reduced two-coil assembly; temperatures are prescribed, not predicted cooling.".into(),
                    "Dual-gap FEM, dual-spider geometry, breakup and measured L150 agreement are not established.".into()
                ]
                } else {
                    vec![
                    "Original standalone Driver Lab model; assembly geometry, material data and excursion limit are unspecified.".into(),
                    "Original native presets remain explicit in result provenance; they are not measured product inputs.".into()]
                },
            }],
        };
        document.validate()?;
        Ok(document)
    }

    /// Upgrades a version-one execution payload while preserving its source bytes.
    ///
    /// # Errors
    /// Returns a field-specific error for unsupported versions, missing driver
    /// parameters, invalid JSON, or inconsistent source data.
    pub fn from_legacy_json(source: &str) -> Result<Self, DocumentError> {
        let value: serde_json::Value =
            serde_json::from_str(source).map_err(|e| invalid("legacy", e.to_string()))?;
        if let Some(object) = value.as_object() {
            for key in object.keys() {
                if ![
                    "schema_version",
                    "name",
                    "studies",
                    "port",
                    "speaker",
                    "jobs",
                ]
                .contains(&key.as_str())
                {
                    return Err(invalid(
                        format!("legacy.{key}"),
                        "unmapped scientific field blocks migration",
                    ));
                }
            }
        }
        let old: WorkbenchUiProject =
            serde_json::from_str(source).map_err(|e| invalid("legacy", e.to_string()))?;
        if old.schema_version != crate::WORKBENCH_SCHEMA_VERSION {
            return Err(invalid("legacy.schema_version", "unsupported version"));
        }
        let speaker = old.speaker.ok_or_else(|| {
            invalid(
                "legacy.speaker",
                "missing driver parameters; no default driver is inserted",
            )
        })?;
        let cabinet = speaker.product.map(|p| CabinetGeometry {
            outer_size_m: [p.cabinet_width_m, p.cabinet_height_m, p.cabinet_depth_m],
            wall_thickness_m: None,
        });
        let ports = if speaker.enclosure.kind == UiEnclosureKind::Vented {
            vec![Port {
                wall_thickness_m: None,
                id: "port-0".into(),
                chamber_id: "chamber-0".into(),
                position_m: None,
                radius_m: old.port.radius_m,
                length_m: old.port.length_m,
                end_correction_m: old.port.end_correction_m,
            }]
        } else {
            Vec::new()
        };
        let studies = old
            .studies
            .into_iter()
            .map(|study| {
                let inputs = match study.kind {
                    WorkbenchStudyKind::DriverLinear => Some(StudyInputs::DriverLinear {
                        driver_id: "driver-0".into(),
                        drive: speaker.drive,
                    }),
                    WorkbenchStudyKind::EnclosureSystem => Some(StudyInputs::EnclosureSystem {
                        chamber_id: "chamber-0".into(),
                        driver_id: "driver-0".into(),
                        drive: speaker.drive,
                    }),
                    WorkbenchStudyKind::PortOptimisation => {
                        Some(StudyInputs::StandalonePortAnalysis {
                            design: old.port,
                            driver_id: "driver-0".into(),
                            drive: speaker.drive,
                        })
                    }
                    WorkbenchStudyKind::ProductRadiation => {
                        speaker.product.map(|p| StudyInputs::ProductRadiation {
                            driver_ids: vec!["driver-0".into()],
                            drive: speaker.drive,
                            frequency_end_hz: p.radiation_end_hz,
                            frequency_points: p.radiation_points,
                        })
                    }
                    WorkbenchStudyKind::LargeSignal => Some(StudyInputs::LinearExcursion {
                        driver_id: "driver-0".into(),
                        drive: speaker.drive,
                    }),
                    _ => None,
                };
                StudySpec { study, inputs }
            })
            .collect();
        let document = Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: old.name,
            product: SpeakerProduct {
                motors: Vec::new(),
                passive_circuit: None,
                cabinet,
                drivers: vec![Driver {
                    rear_interface_position_m: None,
                    id: "driver-0".into(),
                    position_m: speaker
                        .product
                        .map(|p| [0.0, p.driver_y_from_bottom_m, 0.0]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: speaker.driver,
                    rear_chamber_id: "chamber-0".into(),
                }],
                chambers: vec![Chamber {
                    geometry: None,
                    id: "chamber-0".into(),
                    volume_m3: speaker.enclosure.volume_m3,
                }],
                ports,
            },
            studies,
            imports: vec![ImportRecord {
                format: "workbench-ui-v1".into(),
                original_json: source.into(),
                gaps: vec![
                    "wall thickness and material assignments were not specified".into(),
                    "port mouth locations were not specified".into(),
                ],
            }],
        };
        document.validate()?;
        Ok(document)
    }

    /// Retain Studio configuration without inventing a runnable physical model.
    ///
    /// # Errors
    /// Rejects invalid/unknown controls and unsupported Studio versions.
    pub fn from_studio_json(source: &str) -> Result<Self, DocumentError> {
        let parsed =
            crate::studio_config::Config::parse(source).map_err(|e| invalid("studio", e))?;
        let name = parsed.effective["name"]
            .as_str()
            .ok_or_else(|| invalid("studio.name", "missing name"))?;
        let kind = parsed.effective["study"]
            .as_str()
            .ok_or_else(|| invalid("studio.study", "missing kind"))?;
        let document=Self {
            schema_version: PROJECT_SCHEMA_VERSION, name:name.into(),
            product:SpeakerProduct {motors:Vec::new(),passive_circuit:None,cabinet:None,drivers:Vec::new(),chambers:Vec::new(),ports:Vec::new()},
            studies:vec![StudySpec {study:WorkbenchStudy {id:format!("studio-{kind}"),kind:WorkbenchStudyKind::ProductRadiation,fidelity:FidelityLabel::Distributed,enabled:false},inputs:Some(StudyInputs::StudioImport {source_json:source.into()})}],
            imports:vec![ImportRecord {format:"speaker-studio-config-v1".into(),original_json:source.into(),gaps:vec![
                "All Studio controls and original bytes are retained for review; scientific/execution settings are retained-only, not mapped to a runnable Workbench model.".into(),
                "Product BEM and whole-speaker executors, external assets, local/SSH execution and result/history migration remain unsupported for this import. Run stays disabled; no default speaker or local fallback is inserted.".into(),
            ]}],
        };
        document.validate()?;
        Ok(document)
    }

    /// Decodes canonical input or explicitly upgrades a legacy execution document.
    ///
    /// # Errors
    /// Returns a field-specific error for malformed or invalid documents.
    pub fn decode(source: &str) -> Result<Self, DocumentError> {
        let header: serde_json::Value =
            serde_json::from_str(source).map_err(|e| invalid("project", e.to_string()))?;
        if (header.get("execution").is_some() && header.get("study").is_some())
            || matches!(
                header.get("study").and_then(|v| v.as_str()),
                Some("product_bem" | "whole_speaker")
            )
        {
            return Self::from_studio_json(source);
        }
        if header.get("format").and_then(|v| v.as_str()) == Some(crate::project_assets::FORMAT) {
            let package: crate::project_assets::Package =
                serde_json::from_value(header).map_err(|e| invalid("assets", e.to_string()))?;
            return package.document().map_err(|e| invalid("assets", e));
        }
        if header.get("simulator").and_then(|v| v.as_str()) == Some("driver") {
            return Self::from_driver_lab_json(source);
        }
        if header.get("cabinet_m").is_some() || header.get("driver_y_m").is_some() {
            return Self::from_speaker_lab_json(source);
        }
        match header
            .get("schema_version")
            .and_then(serde_json::Value::as_u64)
        {
            Some(1) => Self::from_legacy_json(source),
            Some(2) => {
                let document: Self =
                    serde_json::from_str(source).map_err(|e| invalid("project", e.to_string()))?;
                document.validate()?;
                Ok(document)
            }
            _ => Err(invalid("schema_version", "unsupported or missing version")),
        }
    }

    /// Validates identities, references, dimensions, and study setting compatibility.
    ///
    /// # Errors
    /// Returns the first invalid field without filling missing scientific data.
    pub fn validate(&self) -> Result<(), DocumentError> {
        if self.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(invalid("schema_version", "unsupported version"));
        }
        if self.name.trim().is_empty() {
            return Err(invalid("name", "must not be blank"));
        }
        if self
            .studies
            .iter()
            .any(|s| matches!(s.inputs, Some(StudyInputs::GuideDriver { .. })))
        {
            let bytes =
                serde_json::to_vec_pretty(self).map_err(|e| invalid("project", e.to_string()))?;
            if bytes.len().saturating_add(1) > crate::report_bundle::MAX_REPORT_INPUT_BYTES {
                return Err(invalid(
                    "project",
                    "Embedded driver/guide project exceeds the 64 MiB snapshot limit; source evidence must not be silently omitted",
                ));
            }
            let mut drivers = std::collections::BTreeMap::new();
            for s in &self.studies {
                if let Some(StudyInputs::GuideDriver { request }) = &s.inputs {
                    let identity = (&request.driver_raw_sha256, request.driver_origin);
                    if drivers
                        .insert(&request.driver_id, identity)
                        .is_some_and(|old| old != identity)
                    {
                        return Err(invalid(
                            "study.guide_driver.driver_id",
                            "One driver identity cannot denote different original model bytes or provenance",
                        ));
                    }
                }
            }
        }
        if self.studies.iter().any(|s| {
            matches!(
                s.inputs,
                Some(
                    StudyInputs::DriverLab { .. }
                        | StudyInputs::StudioImport { .. }
                        | StudyInputs::StudioProductBem { .. }
                        | StudyInputs::StudioWholeSpeaker { .. }
                        | StudyInputs::SpeakerLab { .. }
                        | StudyInputs::ResolvedGuide { .. }
                        | StudyInputs::GuideDriver { .. }
                )
            )
        }) && (!self.product.motors.is_empty()
            || self.product.cabinet.is_some()
            || self.product.passive_circuit.is_some()
            || !self.product.drivers.is_empty()
            || !self.product.chambers.is_empty()
            || !self.product.ports.is_empty())
        {
            return Err(invalid(
                "study.legacy_lab",
                "Standalone Lab/guide/Studio imports: physical assembly fields cannot be silently ignored",
            ));
        }
        let standalone_driver_lab = !self.studies.is_empty()
            && self.studies.iter().all(|s| {
                matches!(
                    s.inputs,
                    Some(
                        StudyInputs::DriverLab { .. }
                            | StudyInputs::StudioImport { .. }
                            | StudyInputs::StudioProductBem { .. }
                            | StudyInputs::StudioWholeSpeaker { .. }
                            | StudyInputs::SpeakerLab { .. }
                            | StudyInputs::ResolvedGuide { .. }
                            | StudyInputs::GuideDriver { .. }
                    )
                )
            });
        let component_motors_only = !self.studies.is_empty()
            && self
                .studies
                .iter()
                .all(|s| matches!(s.inputs, Some(StudyInputs::MotorField { .. })));
        if self.studies.is_empty()
            || (!standalone_driver_lab
                && !component_motors_only
                && (self.product.drivers.is_empty() || self.product.chambers.is_empty()))
        {
            return Err(invalid(
                "project",
                "drivers, chambers, and studies must not be empty",
            ));
        }
        unique(
            "drivers",
            self.product.drivers.iter().map(|d| d.id.as_str()),
        )?;
        unique(
            "chambers",
            self.product.chambers.iter().map(|c| c.id.as_str()),
        )?;
        unique("ports", self.product.ports.iter().map(|p| p.id.as_str()))?;
        unique("studies", self.studies.iter().map(|s| s.study.id.as_str()))?;
        unique("motors", self.product.motors.iter().map(|m| m.id.as_str()))?;
        let mut motor_drivers = std::collections::BTreeSet::new();
        for motor in &self.product.motors {
            motor.validate()?;
            if let Some(id) = &motor.driver_id
                && (!self.product.drivers.iter().any(|d| d.id == *id) || !motor_drivers.insert(id))
            {
                return Err(invalid(
                    "motor.driver_id",
                    "unknown driver or ambiguous physical motor definitions",
                ));
            }
        }

        for chamber in &self.product.chambers {
            positive("chamber.volume_m3", chamber.volume_m3)?;
        }
        if let Some(cabinet) = &self.product.cabinet {
            for size in cabinet.outer_size_m {
                positive("cabinet.outer_size_m", size)?;
            }
            if let Some(t) = cabinet.wall_thickness_m {
                positive("cabinet.wall_thickness_m", t)?;
                if cabinet.outer_size_m.iter().any(|s| 2.0 * t >= *s) {
                    return Err(invalid(
                        "cabinet.wall_thickness_m",
                        "leaves no interior volume",
                    ));
                }
            }
        }
        for driver in &self.product.drivers {
            self.chamber(&driver.rear_chamber_id)?;
            for (field, value) in [
                ("re_ohm", driver.lumped.re_ohm),
                ("bl_t_m", driver.lumped.bl_t_m),
                ("mms_kg", driver.lumped.mms_kg),
                ("cms_m_per_n", driver.lumped.cms_m_per_n),
                ("rms_n_s_per_m", driver.lumped.rms_n_s_per_m),
                ("sd_m2", driver.lumped.sd_m2),
                ("xmax_m", driver.lumped.xmax_m),
            ] {
                positive(&format!("driver.{field}"), value)?;
            }
            nonnegative("driver.le_h", driver.lumped.le_h)?;
            finite_position("driver.position_m", driver.position_m)?;
            finite_position(
                "driver.rear_interface_position_m",
                driver.rear_interface_position_m,
            )?;
            if driver.normal.iter().any(|x| !x.is_finite())
                || (driver.normal.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() > 1e-8
            {
                return Err(invalid("driver.normal", "must be a finite unit vector"));
            }
        }
        for port in &self.product.ports {
            self.chamber(&port.chamber_id)?;
            positive("port.radius_m", port.radius_m)?;
            positive("port.length_m", port.length_m)?;
            nonnegative("port.end_correction_m", port.end_correction_m)?;
            finite_position("port.position_m", port.position_m)?;
            if let Some(t) = port.wall_thickness_m {
                positive("port.wall_thickness_m", t)?;
            }
        }
        crate::chamber_geometry::audit_chamber_geometry(&self.product)?;
        if let Some(circuit) = &self.product.passive_circuit {
            let ids: Vec<_> = self.product.drivers.iter().map(|d| d.id.as_str()).collect();
            circuit.validate(&ids)?;
        }
        for spec in &self.studies {
            if let Some(inputs) = &spec.inputs {
                let valid_kind = match inputs {
                    StudyInputs::ResolvedGuide { study } => {
                        study
                            .validate()
                            .map_err(|e| invalid("study.resolved_guide", e))?;
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "Resolved guide requires distributed FEM fidelity",
                            ));
                        }
                        WorkbenchStudyKind::ResolvedGuide
                    }
                    StudyInputs::GuideDriver { request } => {
                        request
                            .validate_inputs()
                            .map_err(|e| invalid("study.guide_driver", e))?;
                        if spec.study.fidelity != FidelityLabel::Reduced {
                            return Err(invalid(
                                "study.fidelity",
                                "Driver/guide reconstruction requires reduced fidelity; no new PDE solve is performed",
                            ));
                        }
                        WorkbenchStudyKind::GuideDriver
                    }
                    StudyInputs::StudioWholeSpeaker { request } => {
                        request
                            .settings()
                            .map_err(|e| invalid("study.studio_whole", e))?;
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "Whole-speaker requires original distributed fidelity",
                            ));
                        }
                        if !self.imports.iter().any(|r| {
                            r.format == "speaker-studio-config-v1"
                                && request.derives_from(&r.original_json)
                        }) {
                            return Err(invalid(
                                "study.studio_whole",
                                "Whole-speaker changes exceed editable sweep controls or differ from original Studio import evidence",
                            ));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }
                    StudyInputs::StudioProductBem { request } => {
                        request
                            .settings()
                            .map_err(|e| invalid("study.studio_product_bem", e))?;
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "Studio Product BEM requires distributed fidelity",
                            ));
                        }
                        if !self.imports.iter().any(|record| {
                            record.format == "speaker-studio-config-v1"
                                && record.original_json == request.source_json
                        }) {
                            return Err(invalid(
                                "study.studio_product_bem",
                                "Frozen settings differ from original Studio import evidence",
                            ));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }
                    StudyInputs::StudioImport { source_json } => {
                        crate::studio_config::Config::parse(source_json)
                            .map_err(|e| invalid("study.studio", e))?;
                        if !self.imports.iter().any(|record| {
                            record.format == "speaker-studio-config-v1"
                                && record.original_json == *source_json
                        }) {
                            return Err(invalid(
                                "study.studio",
                                "retained Studio settings differ from their original import evidence",
                            ));
                        }
                        if spec.study.enabled {
                            return Err(invalid(
                                "study.studio",
                                "Studio import is retained-only; execution adapters are not implemented",
                            ));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }
                    StudyInputs::SpeakerLab { project } => {
                        project
                            .validate()
                            .map_err(|e| invalid("study.speaker_lab", e))?;
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "original Speaker Lab uses distributed exterior BEM; its drive mode and feedback limitations remain explicit",
                            ));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }
                    StudyInputs::MotorField { study } => {
                        let source = self
                            .product
                            .motors
                            .iter()
                            .find(|m| m.id == study.motor_id)
                            .ok_or_else(|| invalid("study.motor_id", "unknown physical motor"))?;
                        study.validate(source)?;
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "motor fields require distributed FEM fidelity",
                            ));
                        }
                        WorkbenchStudyKind::Motor
                    }
                    StudyInputs::DriverLab { project } => {
                        crate::driver_lab::validate(project)
                            .map_err(|e| invalid("study.driver_lab", e))?;
                        if spec.study.fidelity != FidelityLabel::Lumped {
                            return Err(invalid(
                                "study.fidelity",
                                "original Driver Lab models require lumped fidelity",
                            ));
                        }
                        match project.study.as_str() {
                            "linear" | "dual_coil" => WorkbenchStudyKind::DriverLinear,
                            "thermal" => WorkbenchStudyKind::DriverThermal,
                            _ => WorkbenchStudyKind::LargeSignal,
                        }
                    }
                    StudyInputs::ResolvedInterior {
                        system_study_id,
                        mesh,
                    } => {
                        let dependency = self
                            .studies
                            .iter()
                            .find(|s| s.study.id == *system_study_id)
                            .ok_or_else(|| {
                                invalid("study.system_study_id", "unknown passive system")
                            })?;
                        let Some(StudyInputs::PassiveSystem { drive, .. }) = &dependency.inputs
                        else {
                            return Err(invalid(
                                "study.system_study_id",
                                "requires a passive-system dependency",
                            ));
                        };
                        if !dependency.study.enabled
                            || dependency.study.fidelity != FidelityLabel::Lumped
                            || spec.study.fidelity != FidelityLabel::Distributed
                        {
                            return Err(invalid(
                                "study.fidelity",
                                "resolved interior requires distributed fidelity and an enabled lumped circuit dependency",
                            ));
                        }
                        if !(2..=64).contains(&drive.points)
                            || self.product.chambers.iter().any(|c| c.geometry.is_none())
                            || self
                                .product
                                .drivers
                                .iter()
                                .any(|d| d.rear_interface_position_m.is_none())
                            || self
                                .product
                                .ports
                                .iter()
                                .any(|p| p.wall_thickness_m.is_none())
                        {
                            return Err(invalid(
                                "study.resolved_interior",
                                "requires 2..=64 frequencies and all explicit chamber/rear-interface/tube geometry",
                            ));
                        }
                        if mesh.uniform_refinement_levels > 2
                            || ![1, 2].contains(&mesh.pressure_degree)
                            || mesh.local_refinement.is_some_and(|p| !p.is_valid())
                            || !(24..=192).contains(&mesh.circle_segments)
                            || [mesh.max_axial_step_m, mesh.rectangle_edge_step_m]
                                .into_iter()
                                .any(|v| !v.is_finite() || v <= 0.0)
                            || !(4..=100_000).contains(&mesh.max_nodes_per_chamber)
                            || !(1..=1_000_000).contains(&mesh.max_tetrahedra_per_chamber)
                        {
                            return Err(invalid(
                                "study.mesh",
                                "invalid interior mesh/resource policy",
                            ));
                        }
                        WorkbenchStudyKind::EnclosureSystem
                    }
                    StudyInputs::PassiveRadiation {
                        crossover_campaign,
                        all_switch_states,
                        decay,
                        system_study_id,
                        observation_distance_m,
                        reported_distance_m,
                        axis_height_m,
                        cabinet_specific_impedance_pa_s_per_m,
                        mesh_frequency_hz,
                        mesh_subdivision_levels,
                        max_triangles,
                        ..
                    } => {
                        if let Some(plan) = crossover_campaign {
                            plan.validate(self, &spec.study.id)
                                .map_err(|e| invalid("study.crossover_campaign", e))?;
                        }
                        let dependency = self
                            .studies
                            .iter()
                            .find(|s| s.study.id == *system_study_id)
                            .ok_or_else(|| {
                                invalid("study.system_study_id", "unknown loaded system")
                            })?;
                        if !matches!(dependency.inputs, Some(StudyInputs::PassiveSystem { .. }))
                            || !dependency.study.enabled
                            || dependency.study.fidelity != FidelityLabel::Lumped
                        {
                            return Err(invalid(
                                "study.system_study_id",
                                "requires an enabled loaded passive system",
                            ));
                        }
                        if *all_switch_states {
                            let circuit =
                                self.product.passive_circuit.as_ref().ok_or_else(|| {
                                    invalid(
                                        "study.all_switch_states",
                                        "requires a loaded passive circuit",
                                    )
                                })?;
                            let states = circuit.switch_combinations()?;
                            if let Some(StudyInputs::PassiveSystem { drive, .. }) =
                                &dependency.inputs
                            {
                                // 72 fixed receivers per frequency; bound retained sweep fields.
                                if states.len().saturating_mul(drive.points).saturating_mul(72)
                                    > 4_000_000
                                {
                                    return Err(invalid(
                                        "study.all_switch_states",
                                        "switch response arrays exceed four million complex samples",
                                    ));
                                }
                            }
                        }
                        if spec.study.fidelity != FidelityLabel::Distributed {
                            return Err(invalid(
                                "study.fidelity",
                                "passive radiation requires distributed fidelity",
                            ));
                        }
                        if let Some(config) = decay
                            && let Some(StudyInputs::PassiveSystem {
                                drive,
                                frequency_spacing,
                                ..
                            }) = &dependency.inputs
                        {
                            let frequencies = frequency_spacing
                                .frequencies(drive)
                                .map_err(|e| invalid("study.decay", e))?;
                            config
                                .spectral_bins(&frequencies)
                                .map_err(|e| invalid("study.decay", e))?;
                        }
                        if let Some(mesh_frequency) = mesh_frequency_hz {
                            positive("study.mesh_frequency_hz", *mesh_frequency)?;
                            if let Some(StudyInputs::PassiveSystem { drive, .. }) =
                                &dependency.inputs
                                && *mesh_frequency < drive.end_hz
                            {
                                return Err(invalid(
                                    "study.mesh_frequency_hz",
                                    "must be at least the loaded-system end frequency",
                                ));
                            }
                        }
                        positive("study.observation_distance_m", *observation_distance_m)?;
                        positive("study.reported_distance_m", *reported_distance_m)?;
                        positive(
                            "study.cabinet_specific_impedance_pa_s_per_m",
                            *cabinet_specific_impedance_pa_s_per_m,
                        )?;
                        let cabinet = self.product.cabinet.as_ref().ok_or_else(|| {
                            invalid("product.cabinet", "radiation requires physical geometry")
                        })?;
                        if !axis_height_m.is_finite()
                            || *axis_height_m < 0.0
                            || *axis_height_m > cabinet.outer_size_m[1]
                        {
                            return Err(invalid(
                                "study.axis_height_m",
                                "must lie within cabinet height",
                            ));
                        }
                        if !(1..=20000).contains(max_triangles) {
                            return Err(invalid(
                                "study.max_triangles",
                                "admitted budget is 1..=20000 triangles",
                            ));
                        }
                        if *mesh_subdivision_levels > 4 {
                            return Err(invalid(
                                "study.mesh_subdivision_levels",
                                "admitted planar refinement is 0..=4 levels, within triangle budget",
                            ));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }

                    StudyInputs::PassiveSystem {
                        drive,
                        switch_states,
                        frequency_spacing,
                    } => {
                        validate_drive(*drive)?;
                        frequency_spacing
                            .frequencies(drive)
                            .map_err(|e| invalid("study.frequency_spacing", e))?;
                        let circuit = self.product.passive_circuit.as_ref().ok_or_else(|| {
                            invalid("product.passive_circuit", "missing loaded circuit")
                        })?;
                        circuit.selected_elements(switch_states)?;
                        WorkbenchStudyKind::EnclosureSystem
                    }

                    StudyInputs::DriverLinear { driver_id, drive } => {
                        self.driver(driver_id)?;
                        validate_drive(*drive)?;
                        WorkbenchStudyKind::DriverLinear
                    }
                    StudyInputs::LinearExcursion { driver_id, drive } => {
                        self.driver(driver_id)?;
                        validate_drive(*drive)?;
                        WorkbenchStudyKind::LargeSignal
                    }
                    StudyInputs::EnclosureSystem {
                        chamber_id,
                        driver_id,
                        drive,
                    } => {
                        self.chamber(chamber_id)?;
                        self.driver(driver_id)?;
                        validate_drive(*drive)?;
                        WorkbenchStudyKind::EnclosureSystem
                    }
                    StudyInputs::StandalonePortAnalysis {
                        design,
                        driver_id,
                        drive,
                    } => {
                        self.driver(driver_id)?;
                        validate_drive(*drive)?;
                        positive("study.port.radius_m", design.radius_m)?;
                        positive("study.port.length_m", design.length_m)?;
                        positive("study.port.box_volume_m3", design.box_volume_m3)?;
                        nonnegative("study.port.end_correction_m", design.end_correction_m)?;
                        WorkbenchStudyKind::PortOptimisation
                    }
                    StudyInputs::PortAnalysis {
                        port_ids,
                        driver_id,
                        drive,
                    } => {
                        self.driver(driver_id)?;
                        validate_drive(*drive)?;
                        if port_ids.is_empty()
                            || port_ids
                                .iter()
                                .any(|id| !self.product.ports.iter().any(|p| &p.id == id))
                        {
                            return Err(invalid("study.port_ids", "unknown or missing port"));
                        }
                        WorkbenchStudyKind::PortOptimisation
                    }
                    StudyInputs::ProductRadiation {
                        driver_ids,
                        drive,
                        frequency_end_hz,
                        frequency_points,
                    } => {
                        unique("study.driver_ids", driver_ids.iter().map(String::as_str))?;
                        for id in driver_ids {
                            self.driver(id)?;
                        }
                        validate_drive(*drive)?;
                        if self.product.cabinet.is_none() || driver_ids.is_empty() {
                            return Err(invalid(
                                "study.product_radiation",
                                "cabinet and active drivers are required",
                            ));
                        }
                        positive("study.frequency_end_hz", *frequency_end_hz)?;
                        if *frequency_end_hz <= drive.start_hz || *frequency_points < 2 {
                            return Err(invalid("study.frequency_grid", "invalid radiation grid"));
                        }
                        WorkbenchStudyKind::ProductRadiation
                    }
                    StudyInputs::PortFlareOptimisation { plan } => {
                        plan.validate(&self.product)?;
                        WorkbenchStudyKind::PortOptimisation
                    }
                    StudyInputs::LargeSignalSystem { plan } => {
                        plan.validate(&self.product)?;
                        if let Some(sys_id) = &plan.system_study_id
                            && !self.studies.iter().any(|s| {
                                s.study.id == *sys_id
                                    && matches!(s.inputs, Some(StudyInputs::PassiveSystem { .. }))
                            })
                        {
                            return Err(invalid(
                                "study.large_signal.system_study_id",
                                "unknown or non-passive-system study",
                            ));
                        }
                        WorkbenchStudyKind::LargeSignal
                    }
                    StudyInputs::Breakup { plan } => {
                        plan.validate(&self.product)?;
                        WorkbenchStudyKind::Breakup
                    }
                    StudyInputs::CoupledCrossoverOptimisation { plan } => {
                        plan.validate(&self.product)?;
                        if !self.studies.iter().any(|s| {
                            s.study.id == plan.radiation_study_id
                                && matches!(s.inputs, Some(StudyInputs::PassiveRadiation { .. }))
                        }) {
                            return Err(invalid(
                                "study.coupled_crossover.radiation_study_id",
                                "requires a canonical passive_radiation study in the project",
                            ));
                        }
                        WorkbenchStudyKind::Optimise
                    }
                    StudyInputs::WaveguideBaffleOptimisation { plan } => {
                        plan.validate(&self.product)?;
                        WorkbenchStudyKind::Optimise
                    }
                    StudyInputs::CabinetVibroacoustic { plan } => {
                        plan.validate(&self.product)?;
                        WorkbenchStudyKind::Optimise
                    }
                };
                if spec.study.kind != valid_kind {
                    return Err(invalid("study.inputs", "inputs do not match study kind"));
                }
            }
        }
        Ok(())
    }

    /// Lowers a representable study to the existing single-driver worker contract.
    ///
    /// Every unsupported physical composition is rejected before a solve.
    /// This adapter is temporary while executors gain multi-driver support.
    ///
    /// # Errors
    /// Returns a field-specific error for missing inputs, unsupported fidelity,
    /// multiple ports, or radiation geometry the existing worker cannot model.
    pub fn legacy_study(&self, study_id: &str) -> Result<WorkbenchUiProject, DocumentError> {
        self.validate()?;
        let spec = self
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .ok_or_else(|| invalid("study_id", "unknown study"))?;
        if !spec.study.enabled {
            return Err(invalid("study.enabled", "study is disabled"));
        }
        let inputs = spec.inputs.as_ref().ok_or_else(|| {
            invalid(
                "study.inputs",
                "scientific inputs are missing for this imported study",
            )
        })?;
        let (driver_id, drive) = match inputs {
            StudyInputs::MotorField { .. } => {
                return Err(invalid(
                    "study.inputs",
                    "motor fields require their canonical modeling executor",
                ));
            }
            StudyInputs::DriverLab { .. }
            | StudyInputs::StudioImport { .. }
            | StudyInputs::StudioProductBem { .. }
            | StudyInputs::StudioWholeSpeaker { .. }
            | StudyInputs::SpeakerLab { .. }
            | StudyInputs::ResolvedGuide { .. }
            | StudyInputs::GuideDriver { .. } => {
                return Err(invalid(
                    "study.inputs",
                    "original Lab studies require their native executors, not legacy single-driver lowering",
                ));
            }
            StudyInputs::PassiveRadiation { .. } | StudyInputs::ResolvedInterior { .. } => {
                return Err(invalid(
                    "study.inputs",
                    "finite-cabinet passive radiation requires the canonical product executor",
                ));
            }

            StudyInputs::PassiveSystem { .. }
            | StudyInputs::PortFlareOptimisation { .. }
            | StudyInputs::LargeSignalSystem { .. }
            | StudyInputs::Breakup { .. }
            | StudyInputs::CoupledCrossoverOptimisation { .. }
            | StudyInputs::WaveguideBaffleOptimisation { .. }
            | StudyInputs::CabinetVibroacoustic { .. } => {
                return Err(invalid(
                    "study.inputs",
                    "canonical v2 optimization and system studies require their native executor, not legacy lowering",
                ));
            }

            StudyInputs::DriverLinear { driver_id, drive }
            | StudyInputs::LinearExcursion { driver_id, drive }
            | StudyInputs::EnclosureSystem {
                driver_id, drive, ..
            }
            | StudyInputs::PortAnalysis {
                driver_id, drive, ..
            } => (driver_id.as_str(), *drive),
            StudyInputs::StandalonePortAnalysis {
                driver_id, drive, ..
            } => (driver_id.as_str(), *drive),
            StudyInputs::ProductRadiation {
                driver_ids, drive, ..
            } => {
                if driver_ids.len() != 1
                    || self.product.drivers.len() != 1
                    || !self.product.ports.is_empty()
                {
                    return Err(invalid(
                        "study.product_radiation",
                        "legacy radiation worker cannot represent multiple drivers or physical port apertures",
                    ));
                }
                (driver_ids[0].as_str(), *drive)
            }
        };
        let expected = if matches!(inputs, StudyInputs::ProductRadiation { .. }) {
            crate::FidelityLabel::Distributed
        } else {
            crate::FidelityLabel::Lumped
        };
        if spec.study.fidelity != expected {
            return Err(invalid(
                "study.fidelity",
                "legacy executor cannot supply requested fidelity",
            ));
        }
        let driver = self.driver(driver_id)?;
        let chamber = self.chamber(&driver.rear_chamber_id)?;
        if let StudyInputs::EnclosureSystem { chamber_id, .. } = inputs
            && chamber_id != &chamber.id
        {
            return Err(invalid(
                "study.chamber_id",
                "does not match selected driver rear chamber",
            ));
        }
        let ports: Vec<_> = self
            .product
            .ports
            .iter()
            .filter(|p| p.chamber_id == chamber.id)
            .collect();
        if ports.len() > 1 {
            return Err(invalid(
                "product.ports",
                "legacy enclosure executor cannot represent paired ports",
            ));
        }
        if let StudyInputs::PortAnalysis { port_ids, .. } = inputs
            && (port_ids.len() != 1 || ports.first().is_none_or(|p| p.id != port_ids[0]))
        {
            return Err(invalid(
                "study.port_ids",
                "legacy port analysis requires the selected driver's single port",
            ));
        }
        let port = ports
            .first()
            .map(|p| WorkbenchUiPort {
                radius_m: p.radius_m,
                length_m: p.length_m,
                end_correction_m: p.end_correction_m,
                box_volume_m3: chamber.volume_m3,
            })
            // This unused legacy slot must not create a physical port in sealed studies.
            .unwrap_or(WorkbenchUiPort {
                radius_m: 0.0,
                length_m: 0.0,
                end_correction_m: 0.0,
                box_volume_m3: chamber.volume_m3,
            });
        let port = if let StudyInputs::StandalonePortAnalysis { design, .. } = inputs {
            *design
        } else {
            port
        };
        let product = if let StudyInputs::ProductRadiation {
            frequency_end_hz,
            frequency_points,
            ..
        } = inputs
        {
            let cabinet = self
                .product
                .cabinet
                .as_ref()
                .ok_or_else(|| invalid("product.cabinet", "missing geometry"))?;
            let position = driver
                .position_m
                .ok_or_else(|| invalid("driver.position_m", "missing position"))?;
            if position[0] != 0.0 || position[2] != 0.0 || driver.normal != [0.0, 0.0, 1.0] {
                return Err(invalid(
                    "driver.position_m",
                    "legacy radiation requires a centered front-facing driver",
                ));
            }
            Some(UiProduct {
                cabinet_width_m: cabinet.outer_size_m[0],
                cabinet_height_m: cabinet.outer_size_m[1],
                cabinet_depth_m: cabinet.outer_size_m[2],
                driver_y_from_bottom_m: position[1],
                radiation_end_hz: *frequency_end_hz,
                radiation_points: *frequency_points,
            })
        } else {
            None
        };
        Ok(WorkbenchUiProject {
            schema_version: crate::WORKBENCH_SCHEMA_VERSION,
            name: self.name.clone(),
            studies: vec![spec.study.clone()],
            port,
            speaker: Some(crate::legacy::UiSpeakerWorkflow {
                driver: driver.lumped,
                enclosure: crate::legacy::UiEnclosure {
                    kind: if ports.is_empty() {
                        UiEnclosureKind::Sealed
                    } else {
                        UiEnclosureKind::Vented
                    },
                    volume_m3: chamber.volume_m3,
                },
                drive,
                product,
            }),
        })
    }

    fn driver(&self, id: &str) -> Result<&Driver, DocumentError> {
        self.product
            .drivers
            .iter()
            .find(|d| d.id == id)
            .ok_or_else(|| invalid("driver_id", format!("unknown driver {id}")))
    }
    fn chamber(&self, id: &str) -> Result<&Chamber, DocumentError> {
        self.product
            .chambers
            .iter()
            .find(|c| c.id == id)
            .ok_or_else(|| invalid("chamber_id", format!("unknown chamber {id}")))
    }
}

fn unique<'a>(path: &str, ids: impl Iterator<Item = &'a str>) -> Result<(), DocumentError> {
    let mut seen = std::collections::HashSet::new();
    for id in ids {
        if id.trim().is_empty() || !seen.insert(id) {
            return Err(invalid(path, "IDs must be nonblank and unique"));
        }
    }
    Ok(())
}
fn positive(path: &str, value: f64) -> Result<(), DocumentError> {
    if !value.is_finite() || value <= 0.0 {
        Err(invalid(path, "must be finite and positive"))
    } else {
        Ok(())
    }
}
fn nonnegative(path: &str, value: f64) -> Result<(), DocumentError> {
    if !value.is_finite() || value < 0.0 {
        Err(invalid(path, "must be finite and nonnegative"))
    } else {
        Ok(())
    }
}
fn finite_position(path: &str, position: Option<[f64; 3]>) -> Result<(), DocumentError> {
    if position.is_some_and(|p| p.iter().any(|x| !x.is_finite())) {
        Err(invalid(path, "must be finite"))
    } else {
        Ok(())
    }
}
fn validate_drive(drive: UiDrive) -> Result<(), DocumentError> {
    positive("drive.voltage_vrms", drive.voltage_vrms)?;
    positive("drive.start_hz", drive.start_hz)?;
    if !drive.end_hz.is_finite() || drive.end_hz <= drive.start_hz || drive.points < 2 {
        return Err(invalid(
            "drive.frequency_grid",
            "must be increasing with at least two points",
        ));
    }
    Ok(())
}
