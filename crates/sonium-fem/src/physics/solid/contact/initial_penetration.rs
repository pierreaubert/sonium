//! Initial-overlap exclusion for penalty-contact secondary nodes.

// Rust guideline compliant 2026-02-21

/// Decide whether an initial penetration limit excludes a secondary node.
///
/// Penetration is the positive overlap of the contact envelopes, including
/// their gap. A zero limit fraction disables this exclusion rule. Equality
/// remains active; only penetration strictly above the limit is excluded.
/// This implements the FPENMAX rule, not other initial-gap adjustments.
///
/// # Errors
/// Rejects nonfinite arguments, nonpositive gaps, and negative limit fractions.
pub fn excludes_secondary_node(
    gap: f64,
    penetration: f64,
    limit_fraction: f64,
) -> Result<bool, String> {
    if ![gap, penetration, limit_fraction]
        .iter()
        .all(|v| v.is_finite())
        || gap <= 0.0
        || limit_fraction < 0.0
    {
        return Err("invalid initial contact penetration limit".into());
    }
    Ok(limit_fraction > 0.0 && penetration / gap > limit_fraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusion_has_strict_boundary_and_disabled_limit() {
        assert!(excludes_secondary_node(1., 1., 0.1).unwrap());
        assert!(!excludes_secondary_node(1., 0.1, 0.1).unwrap());
        assert!(!excludes_secondary_node(1., -0.5, 0.1).unwrap());
        assert!(!excludes_secondary_node(1., 10., 0.).unwrap());
        assert!(excludes_secondary_node(1., f64::NAN, 0.1).is_err());
        assert!(excludes_secondary_node(0., 1., 0.1).is_err());
        assert!(excludes_secondary_node(1., 1., -0.1).is_err());
    }
}
