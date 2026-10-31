//! Surface membership filtering for two-surface TYPE25 interfaces.

// Rust guideline compliant 2026-02-21
/// Membership flags used by the TYPE25 ILEV=2 candidate filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SurfaceMembership {
    Neither = 0,
    First = 1,
    Second = 2,
    Both = 3,
}

/// Checks I25S1S2 cross-surface membership, before geometric contact admission.
///
/// A first-surface main face requires a second-surface secondary node, or vice
/// versa. A member of both surfaces can pair with either. This rule applies
/// to ILEV=2; self-contact does not use it. Passing does not establish an
/// impact: activity, adjacency exclusions, geometry and owner selection remain.
pub fn cross_surface_pair(main: SurfaceMembership, secondary: SurfaceMembership) -> bool {
    let main = main as u8;
    let secondary = secondary as u8;
    (main & 1 != 0 && secondary & 2 != 0) || (main & 2 != 0 && secondary & 1 != 0)
}
