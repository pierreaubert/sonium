//! Indexed reads from a completely verified whole-speaker object generation.
//!
//! Opening verifies every member and the whole-object digest. Each later preview
//! verifies the requested member digest and the original file generation before
//! and after reading. Linux fast reads additionally require a live kernel watch;
//! timestamps alone are insufficient on coarse filesystems. Generation checks
//! conservatively refuse metadata-only changes too.
//! They are not substitutes for a whole-object digest when publishing an archive.
//! Without a kernel watch, reads retain full verification of every byte. Full exports continue to use `Run::copy_file`.

// Rust guideline compliant 2026-10-09

use super::Run;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Seek, SeekFrom},
    sync::{Arc, Mutex},
    time::SystemTime,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Generation {
    bytes: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}
impl Generation {
    fn capture(file: &File) -> Result<Self, String> {
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        if !metadata.is_file() {
            return Err("Whole-speaker object is not a regular file".into());
        }
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            bytes: metadata.len(),
            modified: metadata.modified().map_err(|e| e.to_string())?,
            #[cfg(unix)]
            identity: (
                metadata.dev(),
                metadata.ino(),
                metadata.ctime(),
                metadata.ctime_nsec(),
            ),
        })
    }
}

#[cfg(target_os = "linux")]
struct ChangeWatch {
    inotify: inotify::Inotify,
    invalid: bool,
}
#[cfg(target_os = "linux")]
impl ChangeWatch {
    fn open(file: &File) -> Option<Mutex<Self>> {
        use std::os::fd::AsRawFd;
        let inotify = inotify::Inotify::init().ok()?;
        let flags = inotify::WatchMask::MODIFY
            | inotify::WatchMask::ATTRIB
            | inotify::WatchMask::MOVE_SELF
            | inotify::WatchMask::DELETE_SELF;
        // Follow this process's already-open descriptor to watch the actual inode,
        // including writes through other handles and timestamp restoration.
        inotify
            .watches()
            .add(format!("/proc/self/fd/{}", file.as_raw_fd()), flags)
            .ok()?;
        Some(Mutex::new(Self {
            inotify,
            invalid: false,
        }))
    }
    fn unchanged(&mut self) -> Result<(), String> {
        if self.invalid {
            return Err("Whole-speaker object change watch invalidated".into());
        }
        // One inode event fits comfortably; any event (including overflow,
        // unmount or watch removal) permanently invalidates this generation.
        let mut buffer = [0_u8; 4096];
        loop {
            match self.inotify.read_events(&mut buffer) {
                Ok(mut events) => {
                    if events.next().is_none() {
                        return Ok(());
                    }
                    self.invalid = true;
                    return Err("Whole-speaker object change watch invalidated".into());
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    self.invalid = true;
                    return Err(error.to_string());
                }
            }
        }
    }
}
#[cfg(target_os = "linux")]
impl std::fmt::Debug for ChangeWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChangeWatch")
            .field("invalid", &self.invalid)
            .finish_non_exhaustive()
    }
}

/// Immutable manifest and generation evidence for a previously verified file.
#[derive(Debug)]
pub struct VerifiedObject {
    run: Arc<Run>,
    generation: Generation,
    fallback: Mutex<()>,
    #[cfg(target_os = "linux")]
    watch: Option<Mutex<ChangeWatch>>,
}
impl VerifiedObject {
    /// Verify the complete archive before enabling any indexed preview reads.
    ///
    /// Scientific input/result binding remains the caller's separate obligation.
    /// The retained manifest cannot be mutated through this object. The file may
    /// be reopened for reads; its captured generation must still match.
    ///
    /// # Errors
    /// Rejects unsafe/noncontiguous inventories, nonregular or wrong-sized files,
    /// changed digests, I/O errors and changes during initial verification.
    pub fn open(run: Arc<Run>, file: &mut File) -> Result<Self, String> {
        Self::open_policy(run, file, true)
    }

    /// Keep full-object verification on every preview, even where watches are available.
    ///
    /// # Errors
    /// Rejects the same invalid inventories, files and initial digests as `open`.
    pub fn open_full(run: Arc<Run>, file: &mut File) -> Result<Self, String> {
        Self::open_policy(run, file, false)
    }

    fn open_policy(run: Arc<Run>, file: &mut File, _allow_watch: bool) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        let watch = if _allow_watch {
            ChangeWatch::open(file)
        } else {
            None
        };
        run.validate_object_layout()?;
        let generation = Generation::capture(file)?;
        if generation.bytes != run.object_bytes {
            return Err("Whole-speaker object size differs".into());
        }
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        run.copy_file(&mut *file, None, std::io::sink())?;
        if Generation::capture(file)? != generation {
            return Err("Whole-speaker object changed during verification".into());
        }
        let result = Self {
            run,
            generation,
            fallback: Mutex::new(()),
            #[cfg(target_os = "linux")]
            watch,
        };
        result.unchanged(file)?;
        Ok(result)
    }

    /// Actual preview verification path, for diagnostics and reproducible benchmarks.
    pub fn preview_policy(&self) -> &'static str {
        if self.watched() {
            "watched_members"
        } else {
            "complete_object_per_read"
        }
    }
    fn watched(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.watch.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
    fn unchanged(&self, file: &File) -> Result<(), String> {
        if Generation::capture(file)? != self.generation {
            return Err(
                "Whole-speaker object generation changed; reopen and verify the original".into(),
            );
        }
        #[cfg(target_os = "linux")]
        if let Some(watch) = &self.watch {
            watch
                .lock()
                .map_err(|_| "Whole-speaker watch lock unavailable")?
                .unchanged()?;
        }
        Ok(())
    }

    /// Read one bounded original with member-digest and generation verification.
    ///
    /// Watched Linux reads use positional I/O. Other reads serialize and restore the cursor.
    /// No byte buffer is returned until all checks pass. Generation metadata is
    /// a conservative change detector, not a cryptographic digest of unread bytes;
    /// full publication and initial opening always verify the complete object.
    ///
    /// # Errors
    /// Rejects unknown members, budget overflow, changed file generations, short
    /// reads, member-digest mismatch and I/O failures. Without a kernel watch,
    /// every archived byte is reverified through the existing full-object verifier.
    pub fn read(&self, file: &File, name: &str, limit: usize) -> Result<Vec<u8>, String> {
        let member = self
            .run
            .files
            .iter()
            .find(|f| f.name == name)
            .ok_or("Original field member missing")?;
        let size =
            usize::try_from(member.bytes).map_err(|_| "Original exceeds addressable memory")?;
        if size > limit {
            return Err(
                "Original exceeds the display budget; original exports remain available".into(),
            );
        }
        self.unchanged(file)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|e| e.to_string())?;
        if self.watched() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                bytes.resize(size, 0);
                file.read_exact_at(&mut bytes, member.offset)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            // Serialize and restore the shared cursor on the portable full-scan path.
            let _guard = self
                .fallback
                .lock()
                .map_err(|_| "Whole-speaker reader lock unavailable")?;
            let mut source = file;
            let position = source.stream_position().map_err(|e| e.to_string())?;
            source.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            let result = self.run.copy_file(&mut source, Some(name), &mut bytes);
            source
                .seek(SeekFrom::Start(position))
                .map_err(|e| e.to_string())?;
            result?;
        }
        if bytes.len() != size || format!("{:x}", Sha256::digest(&bytes)) != member.sha256 {
            return Err(format!("Changed whole-speaker original file: {name}"));
        }
        self.unchanged(file)?;
        Ok(bytes)
    }
}
