//! Kernel-backed limits for isolated native workers, independent of scientific input.
//!
//! Linux/GNU64 uses RLIMIT_AS before exec and disables core dumps for limited
//! jobs. Unsupported targets reject configured limits. No sampled-RSS or GPU
//! quota is inferred. All libc boundary code is confined to the native backend.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::job::ExecutionLimits;
use std::{io, process::Command};

/// Actual kernel limits observed by a worker before it starts scientific work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct InstalledLimits {
    /// Finite soft virtual address-space bytes.
    pub address_space_soft_bytes: u64,
    /// Finite hard virtual address-space bytes.
    pub address_space_hard_bytes: u64,
    /// Maximum core-file bytes; zero for configured limited workers.
    pub core_file_bytes: u64,
    /// Actual process virtual size checked before entering running state.
    pub virtual_bytes_at_start: u64,
}

/// Rejects invalid requests and targets without an enforcement backend.
///
/// # Errors
/// Returns invalid-input or unsupported-platform errors; no fallback is used.
pub fn validate(limits: ExecutionLimits) -> io::Result<()> {
    limits
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if !sonium_speaker_contract::job::supports_execution_limits() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Configured worker address-space limits require the Linux/GNU64 backend",
        ));
    }
    Ok(())
}

/// Installs a child-only pre-exec guard, preserving tighter inherited limits.
///
/// All preparation occurs in the parent. The child hook only invokes the
/// async-signal-safe setrlimit boundary and reads errno. Spawn fails if the
/// kernel rejects enforcement; the supervisor and viewer are never limited.
///
/// # Errors
/// Rejects invalid/unsupported limits or failure to inspect inherited bounds.
pub fn configure(command: &mut Command, limits: ExecutionLimits) -> io::Result<()> {
    validate(limits)?;
    native::configure(command, limits)
}

/// Verifies actual bounds before a limited job can become running.
///
/// Direct executors cannot bypass a frozen policy by omitting launcher flags.
/// A process with stricter inherited limits is accepted without raising them.
///
/// # Errors
/// Rejects unsupported requests, failed kernel reads or missing/looser guards.
pub fn verify(limits: ExecutionLimits) -> io::Result<InstalledLimits> {
    validate(limits)?;
    native::verify(limits)
}

#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
mod native {
    use super::*;
    use std::os::unix::process::CommandExt;

    fn read(resource: libc::__rlimit_resource_t) -> io::Result<libc::rlimit> {
        let mut value = std::mem::MaybeUninit::<libc::rlimit>::uninit();
        // SAFETY: the kernel writes exactly one rlimit into valid aligned
        // storage. We assume initialization only after a successful return.
        if unsafe { libc::getrlimit(resource, value.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: successful getrlimit initializes both fields above.
        Ok(unsafe { value.assume_init() })
    }

    pub(super) fn configure(command: &mut Command, requested: ExecutionLimits) -> io::Result<()> {
        let inherited = read(libc::RLIMIT_AS)?;
        let maximum = requested
            .max_address_space_bytes
            .min(inherited.rlim_cur)
            .min(inherited.rlim_max);
        let address = libc::rlimit {
            rlim_cur: maximum,
            rlim_max: maximum,
        };
        // Allocation failure may abort a worker. Disable ordinary core files;
        // host piped core collectors have their own policy outside this limit.
        let core = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: this hook performs only GNU libc's AS-safe setrlimit calls
        // with copied stack values and errno access; no allocation, logging,
        // locking, formatting or Rust destructor runs between fork and exec.
        // GNU safety: sourceware.org/glibc/manual/latest/html_node/Limits-on-Resources.html
        unsafe {
            command.pre_exec(move || {
                if libc::setrlimit(libc::RLIMIT_AS, &address) != 0
                    || libc::setrlimit(libc::RLIMIT_CORE, &core) != 0
                {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        Ok(())
    }

    pub(super) fn verify(requested: ExecutionLimits) -> io::Result<InstalledLimits> {
        use std::io::Read;
        let address = read(libc::RLIMIT_AS)?;
        let core = read(libc::RLIMIT_CORE)?;
        // Lowering RLIMIT_AS does not remove existing mappings. Verify the
        // exec image also fits, rather than certifying only future allocations.
        let mut status = String::new();
        std::fs::File::open("/proc/self/status")?
            .take(64 * 1024)
            .read_to_string(&mut status)?;
        let virtual_bytes_at_start = status
            .lines()
            .find_map(|line| line.strip_prefix("VmSize:"))
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .and_then(|kib| kib.checked_mul(1024))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cannot verify current virtual address space",
                )
            })?;
        if address.rlim_cur > requested.max_address_space_bytes
            || address.rlim_max > requested.max_address_space_bytes
            || core.rlim_cur != 0
            || virtual_bytes_at_start > address.rlim_cur
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Frozen worker limits are not installed; launch this job through the resource-aware service",
            ));
        }
        Ok(InstalledLimits {
            address_space_soft_bytes: address.rlim_cur,
            address_space_hard_bytes: address.rlim_max,
            core_file_bytes: core.rlim_cur,
            virtual_bytes_at_start,
        })
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
mod native {
    use super::*;
    pub(super) fn configure(_: &mut Command, _: ExecutionLimits) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "No worker limit backend",
        ))
    }
    pub(super) fn verify(_: ExecutionLimits) -> io::Result<InstalledLimits> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "No worker limit backend",
        ))
    }
}
