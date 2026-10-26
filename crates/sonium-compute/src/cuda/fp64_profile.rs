//! Hardware profiles and version gates for FP64 emulation.

// Rust guideline compliant 2026-02-21
/// Identifies GPU families with distinct native FP64 and emulation capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaGpuMathProfile {
    /// Ampere and Ada, including both HPC and inference-oriented variants.
    AmpereAda,
    /// H100, H200, and GH200, with native FP64 Tensor Cores.
    Hopper,
    /// B200 and GB200, with high INT8 throughput for FP64 emulation.
    Blackwell,
    /// B300 and GB300, with reduced native FP64 and INT8 throughput.
    BlackwellUltra,
    /// Rubin GPUs in the Vera Rubin platform; FP64 emulation also uses TI16.
    Rubin,
    /// Blackwell Jetson GPUs.
    BlackwellJetson,
    /// RTX Blackwell and GB10; native FP64 throughput is limited.
    BlackwellRtx,
    /// An unrecognized capability; automatic emulation remains disabled.
    Unknown,
}

impl CudaGpuMathProfile {
    pub(crate) fn from_capability(capability: Option<(i32, i32)>) -> Self {
        // NVIDIA's compute-capability table distinguishes B200 (10.0), B300
        // (10.3), and RTX Blackwell (12.x). Rubin is 10.7, NOT Jetson's 11.0:
        // https://developer.nvidia.com/cuda/gpus
        // https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
        match capability {
            Some((8, _)) => Self::AmpereAda,
            Some((9, 0)) => Self::Hopper,
            Some((10, 0)) => Self::Blackwell,
            Some((10, 3)) => Self::BlackwellUltra,
            Some((10, 7)) => Self::Rubin,
            Some((11, 0)) => Self::BlackwellJetson,
            Some((12, 0 | 1)) => Self::BlackwellRtx,
            _ => Self::Unknown,
        }
    }

    pub(crate) fn supports_emulation(self, cublas_version: i32) -> bool {
        // CUDA 13.0u2 shipped cuBLAS 13.1.0, the first FP64 emulation release.
        // CUDA 13.4 shipped cuBLAS 13.7.0: Ozaki-II and Rubin/TI16 support.
        // Conservatively require that release for B300 too: older published
        // FP64 emulation tables list 10.0, and B300's INT8 profile differs.
        // Component versions are encoded major*10000 + minor*100 + patch.
        let minimum_version = match self {
            Self::BlackwellUltra | Self::Rubin => 130_700,
            Self::Unknown => return false,
            _ => 130_100,
        };
        cublas_version >= minimum_version
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp64_math_profiles_distinguish_hopper_blackwell_ultra_and_rubin() {
        for (capability, expected) in [
            ((9, 0), CudaGpuMathProfile::Hopper),
            ((10, 0), CudaGpuMathProfile::Blackwell),
            ((10, 3), CudaGpuMathProfile::BlackwellUltra),
            ((10, 7), CudaGpuMathProfile::Rubin),
            ((11, 0), CudaGpuMathProfile::BlackwellJetson),
            ((12, 0), CudaGpuMathProfile::BlackwellRtx),
            ((12, 1), CudaGpuMathProfile::BlackwellRtx),
        ] {
            assert_eq!(
                CudaGpuMathProfile::from_capability(Some(capability)),
                expected
            );
        }
    }

    #[test]
    fn fp64_math_support_uses_loaded_component_version() {
        assert!(!CudaGpuMathProfile::Hopper.supports_emulation(130_099));
        assert!(CudaGpuMathProfile::Hopper.supports_emulation(130_100));
        assert!(CudaGpuMathProfile::Blackwell.supports_emulation(130_600));
        assert!(CudaGpuMathProfile::BlackwellRtx.supports_emulation(130_600));
        for profile in [
            CudaGpuMathProfile::BlackwellUltra,
            CudaGpuMathProfile::Rubin,
        ] {
            assert!(!profile.supports_emulation(130_600));
            assert!(profile.supports_emulation(130_700));
        }
    }

    #[test]
    fn fp64_math_unknown_gpus_remain_native() {
        for capability in [None, Some((7, 5)), Some((10, 1)), Some((13, 0))] {
            let profile = CudaGpuMathProfile::from_capability(capability);
            assert_eq!(profile, CudaGpuMathProfile::Unknown);
            assert!(!profile.supports_emulation(i32::MAX));
        }
    }
}
