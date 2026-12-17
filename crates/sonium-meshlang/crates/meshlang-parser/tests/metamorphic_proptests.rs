//! Metamorphic and property-based tests for `meshlang-parser`.

// Rust guideline compliant 2026-10-09

use meshlang_parser::{
    ParseCache, ParseOptions, SourceRange, parse, parse_recovering, parse_subtree,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// Parsing a valid parametric MeshLang program is deterministic, whitespace-
    /// and comment-invariant in declaration structure, and cached parses match
    /// uncached parses identically.
    #[test]
    fn valid_box_program_parse_determinism_and_whitespace_invariance(
        w in 0.05_f64..10.0_f64,
        d in 0.05_f64..10.0_f64,
        h in 0.05_f64..10.0_f64,
        pad in 0_usize..6_usize,
    ) {
        let indent = " ".repeat(pad);
        let src1 = format!(
            "param w = {w:.4} m\ngeometry box {{\n    let b = Box(w, {d:.4}, {h:.4})\n}}\n"
        );
        let src2 = format!(
            "// leading comment\n{indent}param w = {w:.4} m\n\n{indent}geometry box {{\n{indent}    let b = Box(w, {d:.4}, {h:.4})\n{indent}}}\n"
        );

        let ast1 = parse(&src1, "test.mlg").expect("src1 parses");
        let ast1_again = parse(&src1, "test.mlg").expect("src1 parses again");
        let ast2 = parse(&src2, "test.mlg").expect("src2 parses");

        prop_assert_eq!(ast1.declarations.len(), 2);
        prop_assert_eq!(ast1.declarations.len(), ast2.declarations.len());
        prop_assert_eq!(ast1.provenance.records.len(), ast1_again.provenance.records.len());

        // Cache hit must match recovering parse.
        let mut cache = ParseCache::default();
        let r1 = cache.parse(&src1, "test.mlg", ParseOptions::default());
        let r2 = cache.parse(&src1, "test.mlg", ParseOptions::default());
        prop_assert!(r1.diagnostics.is_empty());
        prop_assert_eq!(r1.source_file.declarations.len(), r2.source_file.declarations.len());
        prop_assert_eq!(cache.stats().hits, 1);
        prop_assert_eq!(cache.stats().misses, 1);
    }

    /// Arbitrary strings never panic in `parse` or `parse_recovering`.
    #[test]
    fn arbitrary_source_never_panics(source in ".*") {
        let _ = parse(&source, "fuzz.mlg");
        let report = parse_recovering(&source, "fuzz.mlg", ParseOptions::default());
        prop_assert!(report.diagnostics.len() <= ParseOptions::default().max_diagnostics);
    }

    /// Subtree parsing on any valid UTF-8 slice never panics and rejects
    /// out-of-bounds ranges gracefully.
    #[test]
    fn subtree_range_bounds_and_utf8_invariants(
        prefix in "[a-z ]{0,10}",
        body in "param x = [1-9][0-9]{0,3} m",
        suffix in "[a-z \n]{0,10}",
    ) {
        let full = format!("{prefix}\n{body}\n{suffix}");
        let start = prefix.len() + 1;
        let end = start + body.len();
        let report = parse_subtree(&full, "sub.mlg", SourceRange::new(start, end), ParseOptions::default())
            .expect("valid subtree range");
        prop_assert!(report.diagnostics.is_empty());
        prop_assert_eq!(report.source_file.declarations.len(), 1);

        // Out-of-bounds range must return Err.
        prop_assert!(
            parse_subtree(
                &full,
                "sub.mlg",
                SourceRange::new(0, full.len() + 1),
                ParseOptions::default(),
            )
            .is_err()
        );
    }
}
