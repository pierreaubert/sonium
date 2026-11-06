//! Worker-owned liveness and cooperative cancellation for the shared job service.
//!
//! The bounded monitor thread never runs solver code. It samples progress and
//! observes exact-job cancellation while the worker retains its execution lease.

// Rust guideline compliant 2026-02-21

use crate::job_service::{JobProgress, JobState, JobStore, JobStoreError};
use std::sync::mpsc::{self, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

/// A worker monitor stopped and joined before terminal publication.
#[derive(Debug)]
#[must_use = "retain the monitor through execution and stop it before publication"]
pub struct WorkerMonitor {
    stop: Sender<()>,
    thread: Option<JoinHandle<Result<(), JobStoreError>>>,
}

impl WorkerMonitor {
    /// Starts a single monitor with a 250 ms cancellation polling interval.
    ///
    /// This cadence bounds service polling overhead while keeping native
    /// cancellation responsive. Solver checkpoint latency remains separate.
    ///
    /// # Errors
    /// Returns an I/O error if the monitor thread cannot be started.
    pub fn start(
        store: JobStore,
        id: String,
        mut sample: impl FnMut() -> Option<JobProgress> + Send + 'static,
        mut cancel: impl FnMut() + Send + 'static,
    ) -> Result<Self, std::io::Error> {
        let (stop, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("speaker-job-monitor".into())
            .spawn(move || {
                loop {
                    let record = match store.update_worker(&id, sample()) {
                        Ok(record) => record,
                        Err(error) => {
                            cancel();
                            return Err(error);
                        }
                    };
                    if record.state == JobState::Cancelling {
                        cancel();
                    }
                    if record.state.is_terminal() {
                        return Ok(());
                    }
                    match receiver.recv_timeout(Duration::from_millis(250)) {
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        _ => return Ok(()),
                    }
                }
            })?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    /// Stops the monitor and reports errors before publishing a job outcome.
    ///
    /// # Errors
    /// Returns a stored I/O/status error.
    ///
    /// # Panics
    /// Resumes a monitor panic caused by a programming error.
    pub fn stop(mut self) -> Result<(), JobStoreError> {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            match thread.join() {
                Ok(outcome) => outcome?,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        Ok(())
    }
}

impl Drop for WorkerMonitor {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take()
            && let Err(payload) = thread.join()
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_progress_requests_solver_stop_and_prevents_clean_monitor_completion() {
        let folder = tempfile::tempdir().expect("store directory");
        let store = JobStore::open(folder.path()).expect("store");
        let lease = store.execution_lease().expect("owner");
        store.submit("active", "p", "s", b"input").expect("submit");
        store.start_queued("active").expect("running");
        let (sender, receiver) = mpsc::sync_channel(1);
        let monitor = WorkerMonitor::start(
            store.clone(),
            "active".into(),
            || {
                Some(JobProgress {
                    phase: "invalid".into(),
                    completed: 2,
                    total: 1,
                    frequency_hz: None,
                })
            },
            move || {
                let _ = sender.try_send(());
            },
        )
        .expect("monitor");
        receiver
            .recv_timeout(Duration::from_secs(2))
            .expect("solver must be stopped");
        assert!(monitor.stop().is_err());
        assert!(!folder.path().join("active/result.json").exists());
        drop(lease);
        store
            .recover_after_restart()
            .expect("recover failed worker");
        assert_eq!(
            store.load("active").expect("record").state,
            JobState::Interrupted
        );
    }
}
