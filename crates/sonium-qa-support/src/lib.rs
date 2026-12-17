//! Common reporting and reference helpers for crate-owned validation tests.

use sha2::{Digest, Sha256};

pub mod golden;
#[cfg(feature = "numerics")]
pub mod numeric;
#[cfg(feature = "proptest-support")]
pub mod proptest_support;
#[cfg(feature = "proptest-support")]
pub use proptest_support::{CASES_ENV, case_count, cases};
pub mod result;
pub mod subprocess;
pub mod validation;
pub mod wolfram_audio;

pub use result::{
    QA_RESULT_SCHEMA_ID, QA_RESULT_SCHEMA_VERSION, QaArtifactProvenance, QaBackendOutcome,
    QaContextReuse, QaEvidence, QaExecutionCounts, QaFailureStage, QaHardwareProvenance,
    QaMemoryEvidence, QaResult, QaRuntimeCounters, QaRuntimeEvidence, QaStatus,
    QaThresholdDirection, is_supported_schema_version,
};

/// Read a non-empty provenance value from the environment.
fn provenance_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

/// Collect host/compiler metadata shared by native CPU and accelerator cases.
pub fn host_hardware_provenance() -> QaHardwareProvenance {
    let cpu_model = provenance_env("SONIUM_QA_CPU_MODEL").or_else(|| {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|contents| {
                contents.lines().find_map(|line| {
                    line.split_once(':')
                        .filter(|(key, _)| key.trim() == "model name" || key.trim() == "Hardware")
                        .map(|(_, value)| value.trim().to_owned())
                })
            })
    });
    let microcode = provenance_env("SONIUM_QA_MICROCODE").or_else(|| {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|contents| {
                contents.lines().find_map(|line| {
                    line.split_once(':')
                        .filter(|(key, _)| key.trim() == "microcode")
                        .map(|(_, value)| value.trim().to_owned())
                })
            })
    });
    let compiler = provenance_env("SONIUM_QA_COMPILER").or_else(|| {
        std::process::Command::new("rustc")
            .arg("--version")
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    });

    QaHardwareProvenance {
        cpu_model,
        microcode,
        os: Some(
            provenance_env("SONIUM_QA_OS")
                .unwrap_or_else(|| format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)),
        ),
        compiler,
        target_features: provenance_env("SONIUM_QA_TARGET_FEATURES"),
        runtime_dispatch: provenance_env("SONIUM_QA_RUNTIME_DISPATCH"),
        thread_policy: Some(
            provenance_env("SONIUM_QA_THREAD_POLICY").unwrap_or_else(|| "unspecified".into()),
        ),
        affinity_policy: Some(
            provenance_env("SONIUM_QA_AFFINITY_POLICY").unwrap_or_else(|| "unspecified".into()),
        ),
        numa_policy: Some(
            provenance_env("SONIUM_QA_NUMA_POLICY").unwrap_or_else(|| "unspecified".into()),
        ),
        deterministic_mode: Some(
            provenance_env("SONIUM_QA_DETERMINISTIC_MODE").unwrap_or_else(|| "unspecified".into()),
        ),
        ..QaHardwareProvenance::default()
    }
}

/// Write a release artifact beneath `SONIUM_OUTPUT_DIR` and return its
/// relative path plus a content checksum suitable for `QaResult` provenance.
pub fn write_qa_artifact(relative: &str, bytes: &[u8]) -> Result<(String, String), String> {
    let directory = std::env::var_os("SONIUM_OUTPUT_DIR")
        .ok_or_else(|| "SONIUM_OUTPUT_DIR is required for release evidence".to_owned())?;
    let path = std::path::Path::new(relative);
    if relative.trim().is_empty()
        || path.is_absolute()
        || path.components().any(|component| {
            matches!(component, std::path::Component::ParentDir)
                || matches!(component, std::path::Component::RootDir)
        })
        || relative.contains('\\')
        || relative.contains(':')
        || path
            .components()
            .any(|component| matches!(component, std::path::Component::CurDir))
    {
        return Err(format!("unsafe QA artifact path {relative:?}"));
    }
    let output = std::path::PathBuf::from(directory).join(path);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create QA artifact directory: {error}"))?;
    }
    std::fs::write(&output, bytes).map_err(|error| format!("write QA artifact: {error}"))?;
    let digest = Sha256::digest(bytes);
    Ok((
        relative.to_owned(),
        format!(
            "sha256:{}",
            digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        ),
    ))
}

/// Add CUDA device/toolkit fields exported by the validated accelerator lane.
#[cfg(feature = "cuda")]
pub fn cuda_hardware_provenance() -> QaHardwareProvenance {
    QaHardwareProvenance {
        device: provenance_env("SONIUM_QA_CUDA_DEVICE_NAME"),
        driver: provenance_env("SONIUM_QA_CUDA_DRIVER_VERSION"),
        toolkit: provenance_env("SONIUM_QA_CUDA_TOOLKIT_VERSION"),
        topology: provenance_env("SONIUM_QA_CUDA_TOPOLOGY"),
        peak_flops: provenance_env("SONIUM_QA_CUDA_PEAK_FLOPS"),
        memory_bandwidth: provenance_env("SONIUM_QA_CUDA_MEMORY_BANDWIDTH"),
        ..host_hardware_provenance()
    }
}

/// Initialize a required CUDA backend, honoring the checked device selector.
///
/// `SONIUM_CUDA_FORCE_FALLBACK=1` is a deliberate fault-injection switch used
/// by CI.  It must turn a required accelerator case into a process failure;
/// it must never silently return a CPU-backed result.
#[cfg(feature = "cuda")]
pub fn required_cuda_backend() -> Result<sonium_compute::CudaBackend, String> {
    if std::env::var("SONIUM_CUDA_FORCE_FALLBACK").as_deref() == Ok("1") {
        return Err("CUDA fallback fault injection is active".into());
    }
    let ordinal = std::env::var("SONIUM_CUDA_DEVICE_ORDINAL")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()
        .map_err(|error| format!("invalid SONIUM_CUDA_DEVICE_ORDINAL: {error}"))?;
    sonium_compute::CudaBackend::new(ordinal)
        .map_err(|error| format!("required CUDA backend initialization failed: {error}"))
}

#[cfg(feature = "cuda")]
pub fn cuda_runtime_evidence(
    stats: sonium_compute::CudaRuntimeStatsSnapshot,
    counts: QaExecutionCounts,
) -> QaRuntimeEvidence {
    QaRuntimeEvidence {
        context_reuse: QaContextReuse::Reused,
        counts,
        counters: QaRuntimeCounters {
            allocations: stats
                .allocation_operations
                .saturating_add(stats.staging_allocation_operations)
                as u64,
            h2d_transfers: stats.transfer.h2d_operations as u64,
            d2h_transfers: stats.transfer.d2h_operations as u64,
            d2d_transfers: stats.transfer.d2d_operations as u64,
            synchronizations: stats.synchronization_calls as u64,
            launches: (stats.kernel_launches + stats.library_operations) as u64,
        },
        memory: QaMemoryEvidence {
            peak_bytes: stats
                .allocation_high_water_bytes
                .saturating_add(stats.staging_high_water_bytes) as u64,
            live_bytes: stats
                .live_allocation_bytes
                .saturating_add(stats.live_staging_bytes) as u64,
        },
        hardware: cuda_hardware_provenance(),
        ..QaRuntimeEvidence::default()
    }
}
pub use validation::*;

#[cfg(feature = "sim-wolfram")]
pub mod sim_reference;

/// Location of the shared reference corpus in a Sonium checkout.
pub fn corpus_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).with_file_name("sonium-qa")
}
