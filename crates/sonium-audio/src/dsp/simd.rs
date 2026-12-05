mod analog;
mod apply;
mod complex;
mod flush;
mod misc;
mod scale;
mod scoped_ftz;
#[cfg(test)]
mod tests;
mod window;

pub use analog::*;
pub use apply::*;
pub use complex::*;
pub use flush::*;
pub use misc::*;
pub use scale::*;
pub use scoped_ftz::*;
pub use window::*;

#[cfg(target_arch = "x86_64")]
use crate::common::cpu::{has_avx2, has_avx2_fma};

// AArch64 FCMA is an optional extension above the NEON baseline, so it gets
// the same runtime treatment as the optional x86 extensions. On target OSes
// without std feature detection, fall back to the compile-time baseline:
// the kernel may only run when the whole binary already requires FCMA.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn has_fcma() -> bool {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "watchos"
    ))]
    {
        std::arch::is_aarch64_feature_detected!("fcma")
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "watchos"
    )))]
    {
        cfg!(target_feature = "fcma")
    }
}
