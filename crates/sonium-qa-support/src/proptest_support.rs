//! Shared proptest plumbing for deep-tier (T1/T2) property suites.
//!
//! Downstream crates dev-depend on this crate with the `proptest-support`
//! feature and write `proptest_config(sonium_qa_support::cases(1024))`
//! instead of `ProptestConfig::with_cases(1024)`. At T0 (no env override)
//! behaviour is unchanged; nightly/weekly jobs scale every migrated suite
//! at once by setting `PROPTEST_CASES` (see `20261217-testing.md` §2/§5).

use proptest::prelude::*;

/// Environment variable that overrides proptest case counts.
pub const CASES_ENV: &str = "PROPTEST_CASES";

/// Pure parsing core of [`case_count`]: `Some` valid positive `u32` wins,
/// anything else (missing, unparsable, zero) falls back to `default`.
fn parse_case_count(raw: Option<&str>, default: u32) -> u32 {
    raw.and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(default)
}

/// Case count for a suite whose T0 default is `default`.
///
/// Reads [`CASES_ENV`] (`PROPTEST_CASES`); a missing, unparsable, or zero
/// value falls back to `default`, so T0 runs are unchanged.
pub fn case_count(default: u32) -> u32 {
    parse_case_count(std::env::var(CASES_ENV).ok().as_deref(), default)
}

/// `ProptestConfig` with [`case_count`] applied: drop-in replacement for
/// `ProptestConfig::with_cases(default)` in `proptest_config(...)`.
pub fn cases(default: u32) -> ProptestConfig {
    ProptestConfig::with_cases(case_count(default))
}

/// Finite `f64` across magnitude regimes: signed zeros, subnormals, tiny
/// normals, ordinary values, and extreme scaling up to `1e300`.
pub fn finite_f64_all_regimes() -> impl Strategy<Value = f64> {
    let signed_zero = prop_oneof![Just(0.0_f64), Just(-0.0_f64)];
    let subnormal = (any::<bool>(), 1_u64..(1_u64 << 52)).prop_map(|(neg, mant)| {
        let sign = if neg { 1_u64 << 63 } else { 0 };
        f64::from_bits(sign | mant)
    });
    let tiny = (any::<bool>(), -308.0_f64..-12.0_f64).prop_map(|(neg, exp)| {
        let v = 10.0_f64.powf(exp);
        if neg { -v } else { v }
    });
    let ordinary = -10.0_f64..=10.0_f64;
    let extreme = (any::<bool>(), 3.0_f64..=300.0_f64).prop_map(|(neg, exp)| {
        let v = 10.0_f64.powf(exp);
        if neg { -v } else { v }
    });
    prop_oneof![
        1 => signed_zero,
        2 => subnormal,
        2 => tiny,
        4 => ordinary,
        3 => extreme,
    ]
}

/// Finite `f32` analogue of [`finite_f64_all_regimes`].
pub fn finite_f32_all_regimes() -> impl Strategy<Value = f32> {
    let signed_zero = prop_oneof![Just(0.0_f32), Just(-0.0_f32)];
    let subnormal = (any::<bool>(), 1_u32..(1_u32 << 23)).prop_map(|(neg, mant)| {
        let sign = if neg { 1_u32 << 31 } else { 0 };
        f32::from_bits(sign | mant)
    });
    let tiny = (any::<bool>(), -37.0_f32..-6.0_f32).prop_map(|(neg, exp)| {
        let v = 10.0_f32.powf(exp);
        if neg { -v } else { v }
    });
    let ordinary = -10.0_f32..=10.0_f32;
    let extreme = (any::<bool>(), 3.0_f32..=38.0_f32).prop_map(|(neg, exp)| {
        let v = 10.0_f32.powf(exp);
        if neg { -v } else { v }
    });
    prop_oneof![
        1 => signed_zero,
        2 => subnormal,
        2 => tiny,
        4 => ordinary,
        3 => extreme,
    ]
}

/// Finite regimes plus non-finite specials (`±∞`, NaNs, `±MAX`).
pub fn any_f64_with_specials() -> impl Strategy<Value = f64> {
    prop_oneof![
        10 => finite_f64_all_regimes(),
        1 => prop_oneof![
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(f64::NAN),
            Just(f64::MAX),
            Just(-f64::MAX),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_case_count_prefers_valid_env_value() {
        assert_eq!(parse_case_count(Some("4096"), 256), 4096);
        assert_eq!(parse_case_count(Some(" 16384 "), 256), 16384);
        assert_eq!(parse_case_count(Some("1"), 256), 1);
    }

    #[test]
    fn parse_case_count_falls_back_on_missing_or_invalid() {
        assert_eq!(parse_case_count(None, 256), 256);
        assert_eq!(parse_case_count(Some(""), 1024), 1024);
        assert_eq!(parse_case_count(Some("abc"), 1024), 1024);
        assert_eq!(parse_case_count(Some("-5"), 1024), 1024);
        assert_eq!(parse_case_count(Some("3.5"), 1024), 1024);
        assert_eq!(parse_case_count(Some("99999999999999999999"), 1024), 1024);
        // Zero would make proptest run no cases; treat as invalid.
        assert_eq!(parse_case_count(Some("0"), 1024), 1024);
    }

    #[test]
    fn cases_config_carries_default_without_env_override() {
        // Env-independent: the pure core is tested above; here only assert
        // the config is constructible and positive (env may legitimately
        // override the exact value on deep-tier runners).
        assert!(cases(256).cases > 0);
        assert_eq!(parse_case_count(None, cases(256).cases), cases(256).cases);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn finite_f64_strategy_stays_finite(x in finite_f64_all_regimes()) {
            prop_assert!(x.is_finite());
        }

        #[test]
        fn finite_f32_strategy_stays_finite(x in finite_f32_all_regimes()) {
            prop_assert!(x.is_finite());
        }
    }
}
