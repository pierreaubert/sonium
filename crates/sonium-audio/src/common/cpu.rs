//! Runtime CPU feature probes for architecture-specialized audio kernels.

// Runtime x86 feature probes used by the SIMD dispatchers in this module.
// `std::is_x86_feature_detected!` checks both CPUID and OS context-switch
// support and caches the result, so these are cheap enough to evaluate at
// each block-level dispatch point.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    has_avx2() && std::is_x86_feature_detected!("fma")
}
