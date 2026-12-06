//! `speaker-product-worker`: product-radiation jobs for the
//! Workbench job service.
//!
//! The lumped studies live in `workbench-worker`
//! (`sonium-sim-speaker-modeling`); this binary owns the BEM product
//! path so the unified front end can route Product Radiation studies
//! to the crate that owns the solver:
//!
//! ```text
//! speaker-product-worker --jobs-root DIR run --project project.json --study product-radiation
//! ```
//!
//! The job executes through the same `JobStore` contract (hashed
//! immutable snapshot, persisted lifecycle, result document). The
//! canonical path drives every physical driver and port from a loaded passive
//! system. The older adapter remains explicitly single-active-driver. Progress,
//! exact-job cancellation and atomic terminal publication share the modeling
//! worker service; client history reads never acquire execution ownership.

// Rust guideline compliant 2026-02-21

use clap::{Parser, Subcommand};
use std::path::PathBuf;

use sha2::{Digest, Sha256};
use sonium_sim_speaker::cea2034_output::{compute_spinorama_metrics, generate_eval_points};
use sonium_sim_speaker::model::{
    CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
    SpeakerMaterialAssignment, TransferPoint,
};
use sonium_sim_speaker::passive_radiation::evaluate_passive_radiation_with_control;
use sonium_sim_speaker::simulation::{
    SimulationControl, SolverConfig, run_simulation_with_control,
};
use sonium_sim_speaker_modeling::job_monitor::WorkerMonitor;
use sonium_sim_speaker_modeling::job_runner::{WorkbenchUiProject, evaluate_lumped_driver};
use sonium_sim_speaker_modeling::job_service::{JobProgress, JobState, JobStore};
use sonium_sim_speaker_modeling::workbench::{ProjectDocument, WorkbenchStudyKind};
use sonium_speaker_contract::document::StudyInputs;
use sonium_speaker_contract::job::{WorkerCapabilities, WorkerKind};

/// Highest radiated frequency this worker will mesh (λ/8 BEM mesh).
const MAX_RADIATION_HZ: f64 = 4_000.0;

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("speaker-product-worker failed: {error}");
        std::process::exit(1);
    }
}

#[derive(Parser)]
#[command(
    name = "speaker-product-worker",
    about = "Execute native speaker product jobs"
)]
struct Cli {
    #[arg(long)]
    jobs_root: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Freeze and validate original local Studio Product BEM assets without solving.
    ImportStudioBem {
        #[arg(long)]
        config: PathBuf,
    },
    /// Check frozen fixed-voltage plans or reconstruct objective archives without a job store.
    GuideDesignVoltage {
        #[arg(long, conflicts_with_all=["archive","complete"])]
        plan: Option<PathBuf>,
        #[arg(long, conflicts_with = "complete")]
        archive: Option<PathBuf>,
        #[arg(long)]
        complete: Option<PathBuf>,
        /// Compare two verified source or fixed-voltage frequency archives.
        #[arg(long, requires = "archive", conflicts_with_all=["plan","complete"])]
        compare_to: Option<PathBuf>,
    },
    /// Algebraic loaded-guide response or verified archive replay, without a job store.
    GuideDriver {
        /// Fully verify a canonical saved-study result without starting a job.
        #[arg(long, conflicts_with_all = ["archive", "basis", "driver"])]
        study_result: Option<PathBuf>,
        #[arg(long, conflicts_with_all = ["basis", "driver"])]
        archive: Option<PathBuf>,
        #[arg(long, requires = "driver")]
        basis: Option<PathBuf>,
        #[arg(long, requires = "basis")]
        driver: Option<PathBuf>,
        #[arg(long, default_value_t = 1.0)]
        voltage_gain: f64,
    },
    /// Convert an original Speaker Lab project without opening a job store.
    ImportSpeakerLab {
        #[arg(long)]
        project: PathBuf,
    },
    /// Prepare geometry for the native viewer without running exterior BEM.
    Preview {
        /// Prepare all canonical interior fluid boundaries instead of exterior geometry.
        #[arg(long)]
        interior: bool,
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        study: String,
        /// Original Speaker Lab A/B design to preview: baseline or candidate.
        #[arg(long, default_value = "baseline")]
        speaker_lab_design: String,
    },
    Capabilities,
    Run {
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        study: String,
        #[arg(long)]
        job_id: Option<String>,
        /// Wait for the execution lease for an already-admitted supervised job.
        #[arg(long, requires = "job_id")]
        wait_for_execution: bool,
    },
    List,
    Cancel {
        #[arg(long)]
        job_id: String,
    },
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    if let Command::GuideDesignVoltage {
        plan,
        archive,
        complete,
        compare_to,
    } = &cli.command
    {
        use sonium_sim_speaker::guide_voltage_design;
        let read = |path: &PathBuf, limit: u64| -> Result<String, Box<dyn std::error::Error>> {
            use std::io::Read;
            let mut file = std::fs::File::open(path)?;
            if !file.metadata()?.is_file() || file.metadata()?.len() > limit {
                return Err("Design input must be a bounded regular file".into());
            }
            let mut raw = String::new();
            std::io::Read::by_ref(&mut file)
                .take(limit + 1)
                .read_to_string(&mut raw)?;
            if raw.len() as u64 > limit {
                return Err("Design input exceeds byte limit".into());
            }
            Ok(raw)
        };
        if let Some(path) = plan {
            let p: sonium_speaker_contract::guide_design::DesignPlan =
                serde_json::from_str(&read(path, 64 * 1024 * 1024)?)?;
            guide_voltage_design::effective_driver(&p)?;
            println!("{}", serde_json::to_string(&p)?);
        } else if let Some(path) = complete {
            let source: sonium_speaker_contract::guide_design_archive::DesignArchive =
                serde_json::from_str(&read(path, 256 * 1024 * 1024)?)?;
            println!(
                "{}",
                serde_json::to_string(&guide_voltage_design::complete(source)?)?
            );
        } else if let Some(path) = archive {
            let source: sonium_speaker_contract::guide_design_archive::DesignArchive =
                serde_json::from_str(&read(path, 256 * 1024 * 1024)?)?;
            if let Some(other) = compare_to {
                let finer: sonium_speaker_contract::guide_design_archive::DesignArchive =
                    serde_json::from_str(&read(other, 256 * 1024 * 1024)?)?;
                println!(
                    "{}",
                    serde_json::to_string(&guide_voltage_design::compare_frequencies(
                        &source, &finer
                    )?)?
                );
            } else {
                guide_voltage_design::verify(&source)?;
                println!("{}", serde_json::to_string(&source)?);
            }
        } else {
            return Err("Pass --plan, --complete or --archive".into());
        }
        return Ok(());
    }
    if let Command::GuideDriver {
        study_result,
        archive,
        basis,
        driver,
        voltage_gain,
    } = &cli.command
    {
        use std::io::Read;
        let read = |path: &PathBuf, limit: u64| -> Result<String, Box<dyn std::error::Error>> {
            let metadata = std::fs::metadata(path)?;
            if !metadata.is_file() || metadata.len() > limit {
                return Err("Guide driver input must be a bounded regular file".into());
            }
            let mut raw = String::new();
            std::fs::File::open(path)?
                .take(limit + 1)
                .read_to_string(&mut raw)?;
            if raw.len() as u64 > limit {
                return Err("Guide driver input exceeds byte limit".into());
            }
            Ok(raw)
        };
        if let Some(path) = study_result {
            if *voltage_gain != 1. {
                return Err("Canonical result verification cannot change voltage gain".into());
            }
            let run: sonium_speaker_contract::guide_driver::Run =
                serde_json::from_str(&read(path, 128 * 1024 * 1024)?)?;
            sonium_sim_speaker::guide_driver::verify_run(&run)?;
            println!("{}", serde_json::to_string_pretty(&run)?);
            return Ok(());
        }
        let archive = if let Some(path) = archive {
            if *voltage_gain != 1. {
                return Err("Archive replay cannot change voltage gain".into());
            }
            serde_json::from_str::<sonium_speaker_contract::guide_driver::Archive>(&read(
                path,
                256 * 1024 * 1024,
            )?)?
        } else {
            sonium_sim_speaker::guide_driver::archive(
                read(
                    basis.as_ref().ok_or("Missing guide basis")?,
                    64 * 1024 * 1024,
                )?,
                read(
                    driver.as_ref().ok_or("Missing driver model")?,
                    16 * 1024 * 1024,
                )?,
                *voltage_gain,
            )?
        };
        sonium_sim_speaker::guide_driver::verify_archive(&archive)?;
        println!("{}", serde_json::to_string_pretty(&archive)?);
        return Ok(());
    }
    if let Command::ImportStudioBem { config } = &cli.command {
        let request = sonium_sim_speaker::studio_bem::freeze(config)?;
        let document = sonium_speaker_contract::studio_bem::document(request)?;
        println!("{}", serde_json::to_string_pretty(&document)?);
        return Ok(());
    }
    if let Command::ImportSpeakerLab { project } = &cli.command {
        let source = std::fs::read_to_string(project)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&ProjectDocument::from_speaker_lab_json(&source)?)?
        );
        return Ok(());
    }
    if let Command::Preview {
        project,
        study,
        interior,
        speaker_lab_design,
    } = &cli.command
    {
        let bytes = std::fs::read(project)?;
        let document = ProjectDocument::decode(std::str::from_utf8(&bytes)?)?;
        let selected = document
            .studies
            .iter()
            .find(|s| s.study.id == *study)
            .ok_or("Unknown preview study")?;
        if !selected.study.enabled {
            return Err("Disabled studies cannot prepare geometry".into());
        }
        use sonium_speaker_contract::geometry_preview::{GeometryPreview, PreviewPart};
        use sonium_speaker_contract::radiation_result::RadiationGeometry;
        let mut preview = if *interior {
            sonium_sim_speaker::canonical_interior_mesh::preview_canonical_interiors(
                &document,
                study,
                if let Some(StudyInputs::ResolvedInterior { mesh, .. }) = &selected.inputs {
                    *mesh
                } else {
                    Default::default()
                },
            )?
        } else if let Some(StudyInputs::StudioProductBem { request }) = &selected.inputs {
            sonium_sim_speaker::studio_bem::preview(request, study)?
        } else if let Some(StudyInputs::SpeakerLab { project }) = &selected.inputs {
            let (design, design_name, design_label) = match speaker_lab_design.as_str() {
                "baseline" => (0usize, "baseline", "Baseline"),
                "candidate" => (1usize, "candidate", "Candidate"),
                other => {
                    return Err(format!(
                        "Unknown Speaker Lab design '{other}' (expected baseline or candidate)"
                    )
                    .into());
                }
            };
            let mesh = sonium_sim_speaker::speaker_lab::preview(project)?
                .into_iter()
                .nth(design)
                .ok_or("Speaker Lab design index out of range")?;
            let regions: Vec<usize> = mesh.regions.iter().map(|v| *v as usize).collect();
            let active: Vec<usize> = (0..4).filter(|i| regions.contains(i)).collect();
            let part_index: Vec<usize> = regions
                .iter()
                .map(|r| {
                    active
                        .iter()
                        .position(|i| i == r)
                        .expect("generated legacy region")
                })
                .collect();
            let labels = [
                ("cabinet", "Cabinet walls", "cabinet"),
                ("woofer", "Woofer", "driver"),
                ("tweeter", "Tweeter", "driver"),
                ("port", "Port / other legacy region", "port"),
            ];
            let n = mesh.triangles.len();
            GeometryPreview { interior_fluid:false, schema_version:1, input_hash:"0".repeat(64), model:format!("Original Speaker Lab {design_name} geometry"),
                requested_study_id:study.clone(), prepared_study_id:study.clone(),
                geometry:RadiationGeometry { nodes_m:mesh.positions, triangles:mesh.triangles.into_iter().map(|t|t.map(|i|i as usize)).collect(),
                    source_index:regions.iter().map(|i|if *i==0 {None} else {Some(i-1)}).collect() },
                part_index, parts:active.iter().map(|i|labels[*i])
                    .map(|(id,label,kind)|PreviewPart{id:format!("speaker-lab/{design_name}/{id}"),label:label.into(),kind:kind.into()}).collect(),
                product_from_mesh_offset_m:None,mesh_frequency_hz:Some(if project.linear.mode=="prescribed" {project.frequency_end_hz} else {project.frequency_end_hz.max(600.)}),
                assumptions:vec![format!("{design_label} design only, {n} original solver triangles; switch designs to preview the other A/B geometry."),
                    "Original template/cone or rigid-piston assumptions are preserved; no measured materials or structural geometry is inferred.".into()] }
        } else if let Some(StudyInputs::DriverLab { project }) = &selected.inputs {
            let mesh = sonium_sim_speaker_modeling::driver_lab::rigid_piston_mesh(project)?;
            let n = mesh.triangles.len();
            GeometryPreview {interior_fluid:false,schema_version:1,input_hash:"0".repeat(64),model:"original Driver Lab rigid-piston display mesh".into(),
                requested_study_id:study.clone(),prepared_study_id:study.clone(),
                geometry:RadiationGeometry {nodes_m:mesh.positions,triangles:mesh.triangles.into_iter().map(|t|t.map(|i|i as usize)).collect(),source_index:vec![Some(0);n]},
                part_index:vec![0;n],parts:vec![PreviewPart {id:"driver-lab/diaphragm".into(),label:"Rigid diaphragm".into(),kind:"driver".into()}],
                product_from_mesh_offset_m:None,mesh_frequency_hz:None,
                assumptions:vec!["Original rigid-piston display tessellation; no distributed structural/FEM geometry or deformation is inferred".into(),
                    "No assembly position, cabinet or material geometry is supplied by the original standalone model".into()]}
        } else {
            let is_diy_product_context = matches!(
                selected.inputs,
                Some(
                    StudyInputs::PortFlareOptimisation { .. }
                        | StudyInputs::LargeSignalSystem { .. }
                        | StudyInputs::Breakup { .. }
                        | StudyInputs::CoupledCrossoverOptimisation { .. }
                        | StudyInputs::WaveguideBaffleOptimisation { .. }
                        | StudyInputs::CabinetVibroacoustic { .. }
                )
            );
            let prepared = if matches!(selected.inputs, Some(StudyInputs::PassiveRadiation { .. }))
            {
                selected.study.id.clone()
            } else if let Some(StudyInputs::CoupledCrossoverOptimisation { plan }) = &selected.inputs {
                plan.radiation_study_id.clone()
            } else if is_diy_product_context {
                document
                    .studies
                    .iter()
                    .find(|s| matches!(s.inputs, Some(StudyInputs::PassiveRadiation { .. })))
                    .map(|s| s.study.id.clone())
                    .ok_or("Geometry preview requires a passive-radiation study in the project")?
            } else {
                document.studies.iter().find(|s|matches!(&s.inputs,Some(StudyInputs::PassiveRadiation {system_study_id,..}) if system_study_id==study))
                    .map(|s|s.study.id.clone()).ok_or("Geometry preview requires a passive-radiation study (or its loaded dependency) or original Driver Lab model")?
            };
            let mut preview = sonium_sim_speaker::passive_radiation::preview_passive_radiation(
                &document, &prepared,
            )?;
            preview.requested_study_id = study.clone();
            preview
        };
        preview.input_hash = format!("{:x}", Sha256::digest(bytes));
        preview.inspect()?;
        println!("{}", serde_json::to_string(&preview)?);
        return Ok(());
    }
    let store = JobStore::open(cli.jobs_root)?;
    match cli.command {
        Command::GuideDesignVoltage { .. } => unreachable!("handled without opening a job store"),
        Command::GuideDriver { .. } => unreachable!("handled without opening a job store"),
        Command::ImportStudioBem { .. } => unreachable!("handled without opening a job store"),
        Command::ImportSpeakerLab { .. } => unreachable!("handled before opening a store"),
        Command::Preview { .. } => unreachable!("handled without opening the job store"),
        Command::Capabilities => {
            let mut capabilities = WorkerCapabilities::native(WorkerKind::Product);
            capabilities.supports_cuda = cfg!(feature = "cuda");
            capabilities.executable = Some(std::env::current_exe()?);
            println!("{}", serde_json::to_string_pretty(&capabilities)?);
            Ok(())
        }
        Command::List => {
            println!("{}", serde_json::to_string_pretty(&store.list()?)?);
            Ok(())
        }
        Command::Cancel { job_id: id } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&store.request_cancel(&id)?)?
            );
            Ok(())
        }
        Command::Run {
            project,
            study: study_id,
            job_id,
            wait_for_execution,
        } => {
            let _execution_lease = if wait_for_execution {
                let id = job_id.as_deref().ok_or("waiting requires --job-id")?;
                match store.wait_for_execution(id)? {
                    Some(owner) => owner,
                    None => {
                        println!("{}", serde_json::to_string_pretty(&store.load(id)?)?);
                        return Ok(());
                    }
                }
            } else {
                store.execution_lease()?
            };
            let snapshot = std::fs::read(project)?;
            if snapshot.len() > sonium_speaker_contract::report_bundle::MAX_REPORT_INPUT_BYTES {
                return Err(
                    "Canonical input exceeds the 64 MiB immutable snapshot reader limit".into(),
                );
            }
            let canonical = ProjectDocument::decode(std::str::from_utf8(&snapshot)?)?;
            let study = canonical
                .studies
                .iter()
                .find(|s| s.study.id == study_id)
                .ok_or("unknown product radiation study")?;
            let interior = matches!(study.inputs, Some(StudyInputs::ResolvedInterior { .. }));
            let guide = matches!(study.inputs, Some(StudyInputs::ResolvedGuide { .. }));
            let guide_driver = matches!(study.inputs, Some(StudyInputs::GuideDriver { .. }));
            let diy_xover = if let Some(StudyInputs::CoupledCrossoverOptimisation { plan }) = &study.inputs {
                Some(plan)
            } else {
                None
            };
            let diy_waveguide = if let Some(StudyInputs::WaveguideBaffleOptimisation { plan }) = &study.inputs {
                Some(plan)
            } else {
                None
            };
            let diy_bracing = if let Some(StudyInputs::CabinetVibroacoustic { plan }) = &study.inputs {
                Some(plan)
            } else {
                None
            };
            let is_diy_optim = diy_xover.is_some() || diy_waveguide.is_some() || diy_bracing.is_some();
            let speaker_lab = if let Some(StudyInputs::SpeakerLab { project }) = &study.inputs {
                Some(project)
            } else {
                None
            };
            if study.study.kind != WorkbenchStudyKind::ProductRadiation
                && !interior
                && !guide
                && !guide_driver
                && !is_diy_optim
            {
                return Err("speaker-product-worker requires a product radiation or physical product optimization study".into());
            }
            let studio_bem = if let Some(StudyInputs::StudioProductBem { request }) = &study.inputs
            {
                canonical.execution_worker(&study_id)?;
                sonium_sim_speaker::studio_bem::prepare(request)?;
                Some(request)
            } else {
                None
            };
            let passive = matches!(study.inputs, Some(StudyInputs::PassiveRadiation { .. }));
            if let Some(project) = speaker_lab {
                let mut own = WorkerCapabilities::native(WorkerKind::Product);
                own.supports_cuda = cfg!(feature = "cuda");
                canonical.check_capabilities(&study_id, &own)?;
                sonium_sim_speaker::speaker_lab::validate_project(project)?;
            }
            let document = if passive
                || interior
                || guide
                || guide_driver
                || is_diy_optim
                || speaker_lab.is_some()
                || studio_bem.is_some()
            {
                None
            } else {
                Some(canonical.legacy_study(&study_id)?)
            };
            let mut hasher = Sha256::new();
            hasher.update(&snapshot);
            let input_hash = format!("{:x}", hasher.finalize());
            let job_id = job_id.unwrap_or_else(|| format!("{study_id}-{}", &input_hash[..12]));
            let record = store.submit(&job_id, &canonical.name, &study_id, &snapshot)?;
            if record.state != JobState::Queued {
                println!("{}", serde_json::to_string_pretty(&record)?);
                return Ok(());
            }
            if !store.start_queued(&record.id)? {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&store.load(&record.id)?)?
                );
                return Ok(());
            }
            let total = if let Some(request) = studio_bem {
                request.settings()?.frequency_points
            } else if let Some(plan) = diy_xover {
                plan.max_evaluations
            } else if let Some(plan) = diy_waveguide {
                plan.max_stage1_evaluations * plan.stage1_frequencies_hz.len()
                    + 2 * plan.stage2_cabinet_frequencies_hz.len()
            } else if let Some(plan) = diy_bracing {
                plan.candidate_wall_thicknesses_m.len() * plan.candidate_brace_counts.len() * 3
            } else if let Some(StudyInputs::ResolvedGuide { study }) = &study.inputs {
                study.frequencies_hz.len()
            } else if let Some(StudyInputs::GuideDriver { request }) = &study.inputs {
                serde_json::from_str::<sonium_speaker_contract::guide::GuideRun>(
                    &request.source.result_json,
                )?
                .result
                .points
                .len()
            } else if let Some(project) = speaker_lab {
                2 * project.frequency_points
            } else if let Some(StudyInputs::ResolvedInterior {
                system_study_id, ..
            }) = &study.inputs
            {
                canonical
                    .studies
                    .iter()
                    .find(|s| s.study.id == *system_study_id)
                    .and_then(|s| s.inputs.as_ref())
                    .and_then(|i| {
                        if let StudyInputs::PassiveSystem { drive, .. } = i {
                            Some(drive.points * (canonical.product.chambers.len() + 1))
                        } else {
                            None
                        }
                    })
                    .ok_or("invalid interior dependency")?
            } else if let Some(StudyInputs::PassiveRadiation {
                system_study_id,
                all_switch_states,
                source_contributions,
                ..
            }) = &study.inputs
            {
                let system = canonical
                    .studies
                    .iter()
                    .find(|s| s.study.id == *system_study_id)
                    .ok_or("missing loaded dependency")?;
                let Some(StudyInputs::PassiveSystem { drive, .. }) = &system.inputs else {
                    return Err("invalid loaded dependency".into());
                };
                drive.points
                    * (1 + if *source_contributions || *all_switch_states {
                        canonical.product.drivers.len() + canonical.product.ports.len()
                    } else {
                        0
                    })
            } else {
                document
                    .as_ref()
                    .and_then(|d| d.speaker)
                    .and_then(|s| s.product)
                    .map_or(0, |p| p.radiation_points)
            };
            let control = SimulationControl::new(total);
            let progress_control = control.clone();
            let cancel_control = control.clone();
            let progress_phase = if guide_driver {
                "driver/guide algebra; zero new PDE states"
            } else if diy_xover.is_some() {
                "multiport BEM + coupled crossover Spinorama search"
            } else if diy_waveguide.is_some() {
                "2D axisymmetric guide FEM -> 3D cabinet BEM verification"
            } else if diy_bracing.is_some() {
                "braced panel vibroacoustics + porous standing waves + CSD"
            } else if guide {
                "resolved guide FEM"
            } else if interior {
                "interior FEM and circuit"
            } else {
                "radiation"
            };
            let monitor = WorkerMonitor::start(
                store.clone(),
                record.id.clone(),
                move || {
                    let p = progress_control.progress();
                    Some(JobProgress {
                        phase: progress_phase.into(),
                        completed: p.completed,
                        total: p.total,
                        frequency_hz: p.frequency_hz,
                    })
                },
                move || cancel_control.cancel(),
            )?;
            let outcome = if let Some(request) = studio_bem {
                let document_hash =
                    format!("{:x}", Sha256::digest(serde_json::to_vec(&canonical)?));
                sonium_sim_speaker::studio_bem::execute(
                    request,
                    &document_hash,
                    &study_id,
                    Some(&control),
                )
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if let Some(plan) = diy_xover {
                sonium_sim_speaker::diy_product_optimizers::execute_coupled_crossover_optimisation(
                    &canonical,
                    &study_id,
                    plan,
                    Some(&control),
                )
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if let Some(plan) = diy_waveguide {
                sonium_sim_speaker::diy_product_optimizers::execute_waveguide_baffle_optimisation(
                    &canonical,
                    &study_id,
                    plan,
                    Some(&control),
                )
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if let Some(plan) = diy_bracing {
                sonium_sim_speaker::diy_product_optimizers::execute_cabinet_vibroacoustic_optimisation(
                    &canonical,
                    &study_id,
                    plan,
                    Some(&control),
                )
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if guide_driver {
                sonium_sim_speaker::guide_driver::execute_study(
                    &canonical,
                    &study_id,
                    std::str::from_utf8(&snapshot)?,
                    Some(&control),
                )
                .map_err(|e| e.to_string())
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if guide {
                sonium_sim_speaker::guide_workbench::execute(
                    &canonical,
                    &study_id,
                    &input_hash,
                    Some(&control),
                )
                .and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else if let Some(project) = speaker_lab {
                sonium_sim_speaker::speaker_lab::execute(project, Some(&control)).and_then(
                    |dataset| {
                        let result = sonium_speaker_contract::speaker_lab_result::SpeakerLabRun {
                            schema_version: 1,
                            canonical_document_sha256: format!(
                                "{:x}",
                                Sha256::digest(
                                    serde_json::to_vec(&canonical).map_err(|e| e.to_string())?
                                )
                            ),
                            study_id: study_id.clone(),
                            project: project.clone(),
                            dataset,
                        };
                        result.validate()?;
                        serde_json::to_value(result).map_err(|e| e.to_string())
                    },
                )
            } else if interior {
                sonium_sim_speaker::interior_system::evaluate_canonical_interior_study(
                    &canonical,
                    &study_id,
                    Some(&control),
                )
                .and_then(|mut result| {
                    result.geometry.input_hash = input_hash.clone();
                    result.validate()?;
                    serde_json::to_value(result).map_err(|e| e.to_string())
                })
            } else if passive {
                let campaign = matches!(
                    &study.inputs,
                    Some(StudyInputs::PassiveRadiation {
                        crossover_campaign: Some(_),
                        ..
                    })
                );
                let result = if campaign {
                    sonium_sim_speaker::campaign_checkpoint::CampaignCheckpointFile::new(
                        store.root().join(&record.id).join(sonium_sim_speaker::campaign_checkpoint::CHECKPOINT_FILE)
                    ).and_then(|checkpoint| sonium_sim_speaker::passive_radiation::evaluate_passive_radiation_with_checkpoint(&canonical, &study_id, Some(&control), &checkpoint))
                } else {
                    evaluate_passive_radiation_with_control(&canonical, &study_id, Some(&control))
                };
                result.and_then(|result| serde_json::to_value(result).map_err(|e| e.to_string()))
            } else {
                execute(
                    document.as_ref().expect("legacy product was validated"),
                    Some(&control),
                )
            };
            monitor.stop()?;
            let progress = control.progress();
            store.update_worker(
                &record.id,
                Some(JobProgress {
                    phase: progress_phase.into(),
                    completed: progress.completed,
                    total: progress.total,
                    frequency_hz: progress.frequency_hz,
                }),
            )?;
            store.finish(&record.id, outcome)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&store.load(&record.id)?)?
            );
            Ok(())
        }
    }
}

fn execute(
    document: &WorkbenchUiProject,
    control: Option<&SimulationControl>,
) -> Result<serde_json::Value, String> {
    let speaker = document.speaker.as_ref().ok_or_else(|| {
        "speaker workflow section is missing; product radiation needs it".to_owned()
    })?;
    let product = speaker.product.as_ref().ok_or_else(|| {
        "speaker.product section is missing; product radiation needs cabinet and radiation settings".to_owned()
    })?;
    if !(product.radiation_end_hz.is_finite()
        && product.radiation_end_hz > speaker.drive.start_hz
        && product.radiation_end_hz <= MAX_RADIATION_HZ)
    {
        return Err(format!(
            "radiation_end_hz must be in (drive start, {MAX_RADIATION_HZ:.0}] Hz, got {}",
            product.radiation_end_hz
        ));
    }
    if !(2..=25).contains(&product.radiation_points) {
        return Err(format!(
            "radiation_points must be in 2..=25, got {}",
            product.radiation_points
        ));
    }
    let ratio = (product.radiation_end_hz / speaker.drive.start_hz)
        .powf(1.0 / (product.radiation_points - 1) as f64);
    let frequencies: Vec<f64> = (0..product.radiation_points)
        .map(|i| speaker.drive.start_hz * ratio.powi(i as i32))
        .collect();
    let lumped = evaluate_lumped_driver(document, &frequencies)?;
    let transfer: Vec<TransferPoint> = lumped
        .iter()
        .map(|point| TransferPoint {
            // The lumped chain uses the e^{+i\u{03c9}t} convention; the
            // BEM pressure phasor uses e^{-i\u{03c9}t}, hence the
            // conjugated (negated) phase.
            freq: point.frequency_hz,
            magnitude: point.velocity_rms_m_per_s.norm() * std::f64::consts::SQRT_2,
            phase_deg: -point.velocity_rms_m_per_s.arg().to_degrees(),
        })
        .collect();
    let inactive: Vec<TransferPoint> = frequencies
        .iter()
        .map(|&freq| TransferPoint {
            freq,
            magnitude: 0.0,
            phase_deg: 0.0,
        })
        .collect();
    let radius = (speaker.driver.sd_m2 / std::f64::consts::PI).sqrt();
    let woofer_y = product.driver_y_from_bottom_m - product.cabinet_height_m / 2.0;
    let tweeter_y = product.cabinet_height_m / 2.0 - 0.035;
    let model = LoudspeakerModel {
        cabinet: CabinetDimensions {
            height: product.cabinet_height_m,
            width: product.cabinet_width_m,
            depth: product.cabinet_depth_m,
        },
        woofer: DriverConfig {
            radius,
            x_offset: 0.0,
            y_offset: woofer_y,
            piston_velocity: 0.0,
            transfer_function: Some(transfer),
            driver_model: None,
            cone: None,
        },
        tweeter: DriverConfig {
            radius: 0.013,
            x_offset: 0.0,
            y_offset: tweeter_y,
            piston_velocity: 0.0,
            transfer_function: Some(inactive),
            driver_model: None,
            cone: None,
        },
        additional_drivers: Vec::new(),
        product_design: None,
        separator: SeparatorConfig {
            // Internal plate midway between the two apertures.
            y_position: (woofer_y + tweeter_y) / 2.0,
            thickness: 0.018,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment::default(),
        simulation: SimulationConfig {
            freq_start: frequencies[0],
            freq_end: product.radiation_end_hz,
            freq_points: frequencies.len(),
            speed_of_sound: 343.0,
            air_density: 1.204,
            max_mesh_frequency: Some(product.radiation_end_hz),
        },
    };
    let eval_points = generate_eval_points([0.0, 0.0, product.cabinet_depth_m]);
    let solver_config = SolverConfig {
        restart: 200,
        recycle_subspace_size: 50,
        ..SolverConfig::default()
    };
    let result = run_simulation_with_control(&model, &eval_points, &solver_config, control)
        .map_err(|error| error.to_string())?;
    let metrics = compute_spinorama_metrics(&result).map_err(|error| {
        format!(
            "spinorama aggregation failed: {error}; the CEA-2034 preference score needs a wider radiation grid (widen radiation_end_hz / radiation_points)"
        )
    })?;
    Ok(serde_json::json!({
        "study_kind": "product_radiation",
        "model": "rigid-piston cabinet BEM with lumped driver velocity; single active driver (tweeter aperture inactive)",
        "frequencies_hz": result.frequencies,
        "on_axis_db": metrics.on_axis,
        "listening_window_db": metrics.listening_window,
        "early_reflections_db": metrics.early_reflections,
        "sound_power_db": metrics.sound_power,
        "estimated_in_room_db": metrics.pir,
        "preference_score": metrics.preference_score,
    }))
}
