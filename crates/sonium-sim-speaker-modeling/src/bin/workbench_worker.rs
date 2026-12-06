//! Native speaker job-service proxy, queue supervisor, and modeling executor.
//!
//! Clients use `capabilities`, `submit`, `list`, `cancel`, and `service-status`.
//! `serve` owns a persistent local queue and launches matching native workers
//! with immutable inputs and file-backed logs. `service-stop` preserves queued
//! work and finishes current execution. `run` is the internal executor command
//! and remains available for direct command-line studies.
//!
//! Canonical execution runs in this isolated process. Cancellation or monitor
//! failure exits it without destructors, including during numerical calls that
//! cannot stop cooperatively. A supervisor recovers terminal status and private
//! staging only after execution ownership is free. Direct CLI users must request
//! recovery before treating an abandoned cancelling record as terminal.

// Rust guideline compliant 2026-10-09

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::job_monitor::WorkerMonitor;
use sonium_sim_speaker_modeling::job_runner::run_job;
use sonium_sim_speaker_modeling::job_service::{JobState, JobStore};
use sonium_sim_speaker_modeling::job_supervisor::{
    LocalSupervisor, SupervisorConfig, request_service_stop, service_status,
};
use sonium_sim_speaker_modeling::passive_system::evaluate_passive_system;
use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::document::StudyInputs;
use sonium_speaker_contract::job::{PRODUCT_WORKER_BINARY_NAME, WorkerCapabilities, WorkerKind};

#[derive(Parser)]
#[command(
    name = "workbench-worker",
    about = "Execute Workbench job-service requests from front-end project documents"
)]
struct Cli {
    /// Root directory of the job store.
    #[arg(long, default_value = "workbench-jobs")]
    jobs_root: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Freeze original local Studio whole-speaker JSON assets without solving.
    ImportStudioWhole {
        #[arg(long)]
        config: PathBuf,
    },
    /// Convert an original Driver Lab project to canonical JSON on stdout.
    ImportDriver {
        /// Original project file, read without modification.
        #[arg(long)]
        project: PathBuf,
    },
    /// Report the supported native job protocol and executable role.
    Capabilities,
    /// Report immutable-limit defaults used by future job admissions.
    ExecutionLimits,
    /// Configure defaults for new jobs, retaining every queued/running policy.
    SetExecutionLimits {
        #[arg(long, required_unless_present = "clear", conflicts_with = "clear")]
        max_address_space_bytes: Option<u64>,
        #[arg(long)]
        clear: bool,
    },
    /// Admit immutable queued input without running a solver in this client.
    Submit {
        #[arg(long)]
        project: PathBuf,
        #[arg(long)]
        study: String,
        #[arg(long)]
        job_id: Option<String>,
        /// Explicit frozen request; absence of both flags uses current defaults.
        #[arg(long, conflicts_with = "unlimited_address_space")]
        max_address_space_bytes: Option<u64>,
        /// Freeze no requested limit, regardless of current defaults.
        #[arg(long)]
        unlimited_address_space: bool,
    },
    /// Admit another attempt from a stopped campaign, preserving original artifacts.
    Resume {
        #[arg(long)]
        job_id: String,
        #[arg(long)]
        new_job_id: String,
    },
    /// Own the persistent local queue independently of any viewer.
    Serve {
        #[arg(long)]
        product_worker: Option<PathBuf>,
        /// Zero keeps the service alive; finite timeouts are useful for batch hosts.
        #[arg(long, default_value_t = 0)]
        idle_timeout_seconds: u64,
    },
    /// Report lease-verified supervisor status without changing jobs.
    ServiceStatus,
    /// Stop queue dispatch after current execution, retaining queued inputs.
    ServiceStop,
    /// Submit a UI project document and run one study job.
    Run {
        /// Path to the workbench UI project JSON document.
        #[arg(long)]
        project: PathBuf,
        /// Study identifier within the project tree.
        #[arg(long)]
        study: String,
        /// Job identifier; defaults to `<study>-<input-hash-prefix>`.
        #[arg(long)]
        job_id: Option<String>,
        /// Wait for the execution lease for an already-admitted supervised job.
        #[arg(long, requires = "job_id")]
        wait_for_execution: bool,
        /// Stream full original motor fields into sealed external job objects.
        /// Otherwise select inline/external storage by actual encoded result size.
        #[arg(long)]
        external_field: bool,
    },
    /// Request cancellation of exactly one job (without taking execution ownership).
    Cancel {
        /// Existing job identity.
        #[arg(long)]
        job_id: String,
    },
    /// List every job record in the store as JSON.
    List,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("workbench-worker failed: {error}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    if let Command::ImportStudioWhole { config } = &cli.command {
        println!(
            "{}",
            serde_json::to_string_pretty(&sonium_sim_speaker_modeling::studio_whole::freeze(
                config
            )?)?
        );
        return Ok(());
    }
    if let Command::ImportDriver { project } = &cli.command {
        let source = std::fs::read_to_string(project)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&ProjectDocument::from_driver_lab_json(&source)?)?
        );
        return Ok(());
    }
    let store = JobStore::open(&cli.jobs_root)?;
    match cli.command {
        Command::ImportStudioWhole { .. } => unreachable!("handled without a job store"),
        Command::ImportDriver { .. } => unreachable!("handled before opening a store"),
        Command::Capabilities => {
            let mut capabilities = WorkerCapabilities::native(WorkerKind::Modeling);
            capabilities.executable = Some(std::env::current_exe()?);
            println!("{}", serde_json::to_string_pretty(&capabilities)?);
            Ok(())
        }
        Command::ExecutionLimits => {
            println!(
                "{}",
                serde_json::to_string_pretty(&sonium_speaker_contract::job::ExecutionDefaults {
                    protocol_version: sonium_speaker_contract::job::JOB_PROTOCOL_VERSION,
                    supported: sonium_speaker_contract::job::supports_execution_limits(),
                    limits: store.execution_defaults()?,
                })?
            );
            Ok(())
        }
        Command::SetExecutionLimits {
            max_address_space_bytes,
            clear,
        } => {
            let limits = match (max_address_space_bytes, clear) {
                (Some(bytes), false) => Some(sonium_speaker_contract::job::ExecutionLimits {
                    max_address_space_bytes: bytes,
                }),
                (None, true) => None,
                _ => {
                    return Err(
                        "Set a positive address-space byte limit or explicitly clear it".into(),
                    );
                }
            };
            store.set_execution_defaults(limits)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&sonium_speaker_contract::job::ExecutionDefaults {
                    protocol_version: sonium_speaker_contract::job::JOB_PROTOCOL_VERSION,
                    supported: sonium_speaker_contract::job::supports_execution_limits(),
                    limits,
                })?
            );
            Ok(())
        }
        Command::ServiceStatus => {
            println!(
                "{}",
                serde_json::to_string_pretty(&service_status(&store)?)?
            );
            Ok(())
        }
        Command::ServiceStop => {
            println!(
                "{}",
                serde_json::json!({"protocol_version":sonium_speaker_contract::job::JOB_PROTOCOL_VERSION,"stop_requested":request_service_stop(&store)?})
            );
            Ok(())
        }
        Command::Serve {
            product_worker,
            idle_timeout_seconds,
        } => {
            let modeling_worker = std::env::current_exe()?;
            let product_worker = product_worker
                .unwrap_or_else(|| modeling_worker.with_file_name(PRODUCT_WORKER_BINARY_NAME));
            LocalSupervisor::start(
                store,
                SupervisorConfig {
                    modeling_worker,
                    product_worker,
                    idle_timeout: (idle_timeout_seconds > 0)
                        .then(|| std::time::Duration::from_secs(idle_timeout_seconds)),
                },
            )?
            .serve()?;
            Ok(())
        }
        Command::Resume { job_id, new_job_id } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&store.submit_resume(&job_id, &new_job_id)?)?
            );
            Ok(())
        }
        Command::Submit {
            project,
            study,
            job_id,
            max_address_space_bytes,
            unlimited_address_space,
        } => {
            let snapshot = std::fs::read(project)?;
            let document = ProjectDocument::decode(std::str::from_utf8(&snapshot)?)?;
            document.execution_worker(&study)?;
            let hash = format!("{:x}", Sha256::digest(&snapshot));
            let id = job_id.unwrap_or_else(|| format!("{study}-{}", &hash[..12]));
            let record = if max_address_space_bytes.is_some() || unlimited_address_space {
                store.submit_with_limits(
                    &id,
                    &document.name,
                    &study,
                    &snapshot,
                    max_address_space_bytes.map(|bytes| {
                        sonium_speaker_contract::job::ExecutionLimits {
                            max_address_space_bytes: bytes,
                        }
                    }),
                )?
            } else {
                store.submit_configured(&id, &document.name, &study, &snapshot)?
            };
            println!("{}", serde_json::to_string_pretty(&record)?);
            Ok(())
        }
        Command::List => {
            println!("{}", serde_json::to_string_pretty(&store.list()?)?);
            Ok(())
        }
        Command::Cancel { job_id } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&store.request_cancel(&job_id)?)?
            );
            Ok(())
        }
        Command::Run {
            project,
            study,
            job_id,
            wait_for_execution,
            external_field,
        } => {
            let execution_lease = if wait_for_execution {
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
            let snapshot = std::fs::read(&project)?;
            let canonical = ProjectDocument::decode(std::str::from_utf8(&snapshot)?)?;
            let passive = canonical.studies.iter().any(|s| {
                s.study.id == study && matches!(s.inputs, Some(StudyInputs::PassiveSystem { .. }))
            });
            let driver_lab = canonical.studies.iter().find_map(|s| {
                if s.study.id == study
                    && s.study.enabled
                    && let Some(StudyInputs::DriverLab { project }) = &s.inputs
                {
                    return Some(project);
                }
                None
            });
            let motor_field = canonical.studies.iter().any(|s| {
                s.study.id == study
                    && s.study.enabled
                    && matches!(s.inputs, Some(StudyInputs::MotorField { .. }))
            });
            if external_field && !motor_field {
                return Err(
                    "--external-field requires an enabled canonical motor field study".into(),
                );
            }
            canonical.execution_worker(&study)?;
            let studio_whole = canonical.studies.iter().any(|s| {
                s.study.id == study
                    && matches!(s.inputs, Some(StudyInputs::StudioWholeSpeaker { .. }))
            });
            let diy_modeling = canonical.studies.iter().find_map(|s| {
                if s.study.id == study && s.study.enabled {
                    match &s.inputs {
                        Some(
                            inputs @ (StudyInputs::PortFlareOptimisation { .. }
                            | StudyInputs::LargeSignalSystem { .. }
                            | StudyInputs::Breakup { .. }),
                        ) => return Some(inputs.clone()),
                        _ => {}
                    }
                }
                None
            });
            let canonical_execution = passive
                || driver_lab.is_some()
                || motor_field
                || studio_whole
                || diy_modeling.is_some();
            let document = if canonical_execution {
                None
            } else {
                Some(canonical.legacy_study(&study)?)
            };
            if !canonical
                .studies
                .iter()
                .any(|entry| entry.study.id == study)
            {
                return Err(format!(
                    "project {:?} has no study with id {study:?}",
                    canonical.name
                )
                .into());
            }
            let mut hasher = Sha256::new();
            hasher.update(&snapshot);
            let input_hash = format!("{:x}", hasher.finalize());
            let job_id = job_id.unwrap_or_else(|| format!("{study}-{}", &input_hash[..12]));
            let record = store.submit(&job_id, &canonical.name, &study, &snapshot)?;
            let final_record = if record.state == JobState::Queued {
                if canonical_execution {
                    if store.start_queued(&record.id)? {
                        let progress = std::sync::Arc::new(std::sync::Mutex::new(
                            None::<sonium_sim_speaker_modeling::job_service::JobProgress>,
                        ));
                        let observed = progress.clone();
                        let stop_id = record.id.clone();
                        let monitor = WorkerMonitor::start(
                            store.clone(),
                            record.id.clone(),
                            move || observed.lock().ok().and_then(|p| p.clone()),
                            move || {
                                // This is the isolated CLI executor, never an
                                // embedded library caller. Stop only ourselves;
                                // replacement supervisors need no inherited PID
                                // or child handle. OS exit releases execution
                                // ownership; recovery removes unpublished staging.
                                eprintln!(
                                    "canonical worker stopping: job={stop_id}; cancellation or monitor failure"
                                );
                                // Nonzero distinguishes interrupted execution
                                // from a normally published scientific result.
                                std::process::exit(1);
                            },
                        )?;
                        let started = std::time::Instant::now();
                        if studio_whole {
                            let outcome = sonium_sim_speaker_modeling::studio_whole::execute_staged(
                                &store,
                                &execution_lease,
                                &record.id,
                                &canonical,
                                &study,
                                progress.clone(),
                            );
                            monitor.stop()?;
                            store.update_worker(
                                &record.id,
                                progress.lock().ok().and_then(|p| p.clone()),
                            )?;
                            match outcome {
                                Ok((
                                    ready,
                                    sonium_sim_speaker_modeling::studio_whole::Outcome::Complete(
                                        run,
                                    ),
                                )) => store.finish_artifact(
                                    &record.id,
                                    ready,
                                    &serde_json::to_value(run)?,
                                )?,
                                Ok((
                                    ready,
                                    sonium_sim_speaker_modeling::studio_whole::Outcome::Failed(
                                        partial,
                                    ),
                                )) => store.finish_failed_artifact(
                                    &record.id,
                                    ready,
                                    &serde_json::to_value(partial)?,
                                )?,
                                Err(error) => store.finish(&record.id, Err(error))?,
                            }
                        } else if motor_field {
                            let outcome = sonium_sim_speaker_modeling::motor_field::execute_staged(
                                &store,
                                &execution_lease,
                                &record.id,
                                &canonical,
                                &study,
                            )
                            .and_then(|(ready, artifact)| {
                                sonium_sim_speaker_modeling::motor_field::prepare_output(
                                    ready,
                                    artifact,
                                    external_field,
                                )
                            });
                            monitor.stop()?;
                            match outcome {
                                Ok(prepared) => prepared.finish(&store, &record.id)?,
                                Err(error) => store.finish(&record.id, Err(error))?,
                            }
                        } else {
                            let outcome = if let Some(project) = driver_lab {
                                sonium_sim_speaker_modeling::driver_lab::execute(project)
                                    .map_err(|e| e.to_string())
                                    .and_then(|mut r| {
                                        r.elapsed_s = started.elapsed().as_secs_f64();
                                        serde_json::to_value(r).map_err(|e| e.to_string())
                                    })
                            } else if let Some(inputs) = &diy_modeling {
                                match inputs {
                                    StudyInputs::PortFlareOptimisation { plan } => {
                                        sonium_sim_speaker_modeling::diy_executors::execute_port_flare_optimisation(
                                            &canonical,
                                            &study,
                                            plan,
                                            Some(&progress),
                                        )
                                        .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
                                    }
                                    StudyInputs::LargeSignalSystem { plan } => {
                                        sonium_sim_speaker_modeling::diy_executors::execute_large_signal_system(
                                            &canonical,
                                            &study,
                                            plan,
                                            Some(&progress),
                                        )
                                        .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
                                    }
                                    StudyInputs::Breakup { plan } => {
                                        sonium_sim_speaker_modeling::diy_executors::execute_breakup_study(
                                            &canonical,
                                            &study,
                                            plan,
                                            Some(&progress),
                                        )
                                        .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
                                    }
                                    _ => unreachable!("checked above"),
                                }
                            } else {
                                evaluate_passive_system(&canonical, &study).and_then(|r| {
                                    serde_json::to_value(r).map_err(|e| e.to_string())
                                })
                            };
                            monitor.stop()?;
                            store.update_worker(
                                &record.id,
                                progress.lock().ok().and_then(|p| p.clone()),
                            )?;
                            store.finish(&record.id, outcome)?
                        }
                    } else {
                        store.load(&record.id)?
                    }
                } else {
                    run_job(
                        &store,
                        &record.id,
                        document.as_ref().expect("legacy study was validated"),
                    )?
                }
            } else {
                // Terminal or already-running jobs are returned as-is:
                // a reconnect never duplicates or re-runs a job.
                record
            };
            println!("{}", serde_json::to_string_pretty(&final_record)?);
            Ok(())
        }
    }
}
