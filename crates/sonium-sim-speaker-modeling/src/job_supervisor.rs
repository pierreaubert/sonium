//! Persistent local queue ownership, detached execution, and file-backed worker logs.
//!
//! A supervisor owns `service.lock`; solver workers own `execution.lock`.
//! Losing a viewer or supervisor never signals a running solver. A replacement
//! owner waits for that solver's lease before recovering abandoned execution.
//! Explicit cancellation gives cooperative work a short grace period before
//! terminating the retained child; recovery requires observed exit and a lease.

// Rust guideline compliant 2026-10-09

use crate::job_service::{JobRecord, JobState, JobStore, JobStoreError, write_atomically};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::job::{
    JOB_PROTOCOL_VERSION, ServicePhase, ServiceStatus, WorkerCapabilities, WorkerKind,
};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// Give cooperative workers four monitor polls before terminating only the
// owned child. This is a grace period, not a platform execution-stop guarantee.
const CANCEL_GRACE: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct ActiveWorker {
    id: String,
    child: Child,
    cancelling_since: Option<Instant>,
    stop_sent: bool,
}

impl ActiveWorker {
    fn poll(
        &mut self,
        store: &JobStore,
    ) -> Result<Option<std::process::ExitStatus>, SupervisorError> {
        if let Some(status) = self.child.try_wait()? {
            return Ok(Some(status));
        }
        if store.load(&self.id)?.state == JobState::Cancelling && !self.stop_sent {
            let since = self.cancelling_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= CANCEL_GRACE {
                // Use the retained OS child handle, never a persisted PID or
                // process-name search. Terminal publication still waits for
                // observed exit and exclusive execution ownership in recovery.
                if let Err(error) = self.child.kill() {
                    // A cooperative exit can race this request. Preserve real
                    // termination errors unless that same child has exited.
                    if let Some(status) = self.child.try_wait()? {
                        return Ok(Some(status));
                    }
                    return Err(error.into());
                }
                self.stop_sent = true;
            }
        }
        Ok(None)
    }
}

/// Executable locations and optional idle exit policy for a local service.
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    /// Native modeling worker, normally the supervisor's own executable.
    pub modeling_worker: PathBuf,
    /// Native product worker from the matching installation.
    pub product_worker: PathBuf,
    /// None keeps the service alive independently of connected viewers.
    pub idle_timeout: Option<Duration>,
}

/// Failure of local queue ownership, dispatch, or protocol validation.
#[derive(Debug, thiserror::Error)]
pub enum SupervisorError {
    /// Job-store persistence or execution ownership failed.
    #[error(transparent)]
    Store(#[from] JobStoreError),
    /// An OS process or file operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A worker or request violates the supported protocol.
    #[error("speaker service protocol error: {0}")]
    Protocol(String),
}

/// Checks a worker role/version before dispatching scientific work.
///
/// # Errors
/// Rejects process failures, malformed responses, unsupported versions, or roles.
pub fn check_worker(
    worker: &Path,
    root: &Path,
    expected: WorkerKind,
) -> Result<WorkerCapabilities, SupervisorError> {
    let output = Command::new(worker)
        .arg("--jobs-root")
        .arg(root)
        .arg("capabilities")
        .output()?;
    if !output.status.success() {
        return Err(SupervisorError::Protocol(format!(
            "{} capabilities failed: {}",
            worker.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let capabilities: WorkerCapabilities = serde_json::from_slice(&output.stdout)
        .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
    if capabilities.protocol_version != JOB_PROTOCOL_VERSION || capabilities.worker != expected {
        return Err(SupervisorError::Protocol(
            "incompatible worker version or solver role".into(),
        ));
    }
    Ok(capabilities)
}

fn lease(root: &Path) -> Result<File, JobStoreError> {
    let path = root.join("service.lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|source| JobStoreError::Io {
            path: path.clone(),
            source,
        })?;
    file.try_lock().map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => JobStoreError::Busy,
        std::fs::TryLockError::Error(source) => JobStoreError::Io { path, source },
    })?;
    Ok(file)
}

/// Reads service status using OS ownership rather than trusting a persisted PID.
///
/// # Errors
/// Returns ownership/status I/O or protocol decoding errors.
pub fn service_status(store: &JobStore) -> Result<ServiceStatus, SupervisorError> {
    let live = match lease(store.root()) {
        Ok(file) => {
            drop(file);
            false
        }
        Err(JobStoreError::Busy) => true,
        Err(e) => return Err(e.into()),
    };
    let mut status = ServiceStatus {
        restart_needed: false,
        modeling_worker: None,
        product_worker: None,
        protocol_version: JOB_PROTOCOL_VERSION,
        running: live,
        pid: None,
        phase: if live {
            ServicePhase::WaitingForExecution
        } else {
            ServicePhase::Stopped
        },
        active_job_id: None,
    };
    if live {
        match std::fs::read(store.root().join("service-status.json")) {
            Ok(bytes) => {
                status = serde_json::from_slice(&bytes)
                    .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
                status.running = true;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    } else {
        status.restart_needed = std::fs::read(store.root().join("service-status.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<ServiceStatus>(&bytes).ok())
            .is_some_and(|prior| prior.running);
    }
    Ok(status)
}

/// Requests graceful queue-owner shutdown without cancelling solver execution.
///
/// # Errors
/// Returns service-status or request-file I/O errors.
pub fn request_service_stop(store: &JobStore) -> Result<bool, SupervisorError> {
    if !service_status(store)?.running {
        return Ok(false);
    }
    std::fs::write(store.root().join("service-stop.request"), b"stop")?;
    Ok(true)
}

/// Detaches a service process from viewer-owned pipes and terminal process groups.
///
/// The caller provides file-backed standard output/error and null standard input.
/// This function does not signal, terminate, or daemonize unrelated processes.
pub fn detach_command(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Win32 DETACHED_PROCESS and CREATE_NEW_PROCESS_GROUP prevent console
        // inheritance and viewer console-control events from owning the solve.
        const DETACHED_PROCESS: u32 = 0x00000008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
        command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
}

/// Persistent queue owner; dropping it leaves an active solver detached.
#[derive(Debug)]
#[must_use = "retain queue ownership or call serve; dropping the supervisor releases ownership"]
pub struct LocalSupervisor {
    store: JobStore,
    config: SupervisorConfig,
    _lease: File,
    active: Option<ActiveWorker>,
    last_exit: Option<(String, String)>,
    recovering: bool,
    last_activity: Instant,
    published: Option<ServiceStatus>,
}

impl LocalSupervisor {
    /// Acquires queue ownership; restart recovery waits for any live solver.
    ///
    /// # Errors
    /// Returns Busy for another owner, or persistence/OS errors.
    pub fn start(store: JobStore, config: SupervisorConfig) -> Result<Self, SupervisorError> {
        let owner = lease(store.root())?;
        let mut service = Self {
            store,
            config,
            _lease: owner,
            active: None,
            last_exit: None,
            recovering: true,
            last_activity: Instant::now(),
            published: None,
        };
        service.publish(ServicePhase::WaitingForExecution, None, true)?;
        Ok(service)
    }

    fn publish(
        &mut self,
        phase: ServicePhase,
        active_job_id: Option<String>,
        running: bool,
    ) -> Result<ServiceStatus, SupervisorError> {
        let status = ServiceStatus {
            restart_needed: false,
            modeling_worker: Some(self.config.modeling_worker.clone()),
            product_worker: Some(self.config.product_worker.clone()),
            protocol_version: JOB_PROTOCOL_VERSION,
            running,
            pid: Some(std::process::id()),
            phase,
            active_job_id,
        };
        if self.published.as_ref() != Some(&status) {
            let bytes = serde_json::to_vec_pretty(&status)
                .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
            write_atomically(&self.store.root().join("service-status.json"), &bytes)?;
            self.published = Some(status.clone());
        }
        Ok(status)
    }

    fn fail_queued(&self, id: &str, error: String) -> Result<(), SupervisorError> {
        let _execution = self.store.execution_lease()?;
        self.store.fail_queued(id, error)?;
        Ok(())
    }

    fn dispatch(&self, record: &JobRecord) -> Result<Child, SupervisorError> {
        let directory = self.store.root().join(&record.id);
        let snapshot = directory.join("input.snapshot");
        let bytes = std::fs::read(&snapshot)?;
        if format!("{:x}", Sha256::digest(&bytes)) != record.input_hash {
            return Err(SupervisorError::Protocol(
                "immutable snapshot hash mismatch".into(),
            ));
        }
        let source =
            std::str::from_utf8(&bytes).map_err(|e| SupervisorError::Protocol(e.to_string()))?;
        let document = ProjectDocument::decode(source)
            .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
        let kind = document
            .execution_worker(&record.study_id)
            .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
        let worker = match kind {
            WorkerKind::Modeling => &self.config.modeling_worker,
            WorkerKind::Product => &self.config.product_worker,
        };
        let capabilities = check_worker(worker, self.store.root(), kind)?;
        document
            .check_capabilities(&record.study_id, &capabilities)
            .map_err(|e| SupervisorError::Protocol(e.to_string()))?;
        let stdout = OpenOptions::new()
            .create(true)
            .append(true)
            .open(directory.join("worker.stdout.json"))?;
        let stderr = OpenOptions::new()
            .create(true)
            .append(true)
            .open(directory.join("worker.stderr.log"))?;
        let mut command = Command::new(worker);
        command
            .arg("--jobs-root")
            .arg(self.store.root())
            .arg("run")
            .arg("--project")
            .arg(snapshot)
            .arg("--study")
            .arg(&record.study_id)
            .arg("--job-id")
            .arg(&record.id)
            .arg("--wait-for-execution")
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr);
        detach_command(&mut command);
        if let Some(limits) = record.execution_limits {
            crate::worker_limits::configure(&mut command, limits)?;
        }
        Ok(command.spawn()?)
    }

    /// Advances queue supervision once, without waiting for a solver to finish.
    ///
    /// # Errors
    /// Returns service I/O/store errors; invalid queued work becomes diagnostic failure.
    pub fn tick(&mut self) -> Result<ServiceStatus, SupervisorError> {
        let stop = self.store.root().join("service-stop.request").exists();
        if let Some(active) = &mut self.active {
            if let Some(status) = active.poll(&self.store)? {
                self.last_exit = Some((active.id.clone(), status.to_string()));
                self.active = None;
                self.recovering = true;
                self.last_activity = Instant::now();
            } else {
                let id = active.id.clone();
                return self.publish(
                    if stop {
                        ServicePhase::Stopping
                    } else {
                        ServicePhase::Executing
                    },
                    Some(id),
                    true,
                );
            }
        }
        if self.recovering {
            let execution = match self.store.execution_lease() {
                Ok(owner) => owner,
                Err(JobStoreError::Busy) => {
                    return self.publish(
                        if stop {
                            ServicePhase::Stopping
                        } else {
                            ServicePhase::WaitingForExecution
                        },
                        None,
                        true,
                    );
                }
                Err(e) => return Err(e.into()),
            };
            self.store.recover_quiescent(&execution)?;
            if let Some((id, exit)) = self.last_exit.take() {
                self.store.fail_queued(
                    &id,
                    format!("worker exited {exit} before execution; see worker.stderr.log"),
                )?;
            }
            self.recovering = false;
        }
        if stop {
            std::fs::remove_file(self.store.root().join("service-stop.request"))?;
            return self.publish(ServicePhase::Stopped, None, false);
        }
        if let Some(record) = self
            .store
            .list()?
            .into_iter()
            .find(|r| r.state == JobState::Queued)
        {
            self.last_activity = Instant::now();
            match self.dispatch(&record) {
                Ok(child) => {
                    self.active = Some(ActiveWorker {
                        id: record.id.clone(),
                        child,
                        cancelling_since: None,
                        stop_sent: false,
                    });
                    self.last_activity = Instant::now();
                    return self.publish(ServicePhase::Executing, Some(record.id), true);
                }
                Err(error) => match self.fail_queued(&record.id, error.to_string()) {
                    Ok(()) => {}
                    Err(SupervisorError::Store(JobStoreError::Busy)) => {}
                    Err(e) => return Err(e),
                },
            }
        }
        if self
            .config
            .idle_timeout
            .is_some_and(|timeout| self.last_activity.elapsed() >= timeout)
        {
            return self.publish(ServicePhase::Stopped, None, false);
        }
        self.publish(ServicePhase::Idle, None, true)
    }

    /// Runs the local service until its explicitly configured idle exit.
    ///
    /// # Errors
    /// Returns supervision/persistence errors. Active solver processes are left alive.
    pub fn serve(mut self) -> Result<(), SupervisorError> {
        while self.tick()?.running {
            std::thread::sleep(Duration::from_millis(250));
        }
        Ok(())
    }
}

impl Drop for LocalSupervisor {
    fn drop(&mut self) {
        // A library host may drop supervision while remaining alive. Reap
        // the detached child eventually, without waiting here or cancelling it.
        if let Some(ActiveWorker { mut child, .. }) = self.active.take() {
            let _ = std::thread::Builder::new()
                .name("speaker-worker-reaper".into())
                .spawn(move || {
                    let _ = child.wait();
                });
        }
    }
}
