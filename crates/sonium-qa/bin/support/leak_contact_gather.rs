//! Original PARITH/ON component-wise contact-force and stiffness accumulation.

// Rust guideline compliant 2026-10-09

/// Adds individual contact contributions in ASSPAR4's descending signed order.
///
/// Component three is the contact stiffness; the preceding components are force.
/// Source observations never choose contributions or their numerical values.
pub(crate) fn sum<'a>(
    seed: f64,
    contributions: impl Iterator<Item = &'a [f64; 4]>,
    component: usize,
) -> f64 {
    let mut values: Vec<_> = contributions.map(|row| row[component]).collect();
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    values.into_iter().fold(seed, |sum, value| sum + value)
}
