#![no_main]

use libfuzzer_sys::fuzz_target;
use meshlang_parser::{
    ParseOptions, ParseReport, parse_recovering, parse_report_json, parse_with_options,
};

fuzz_target!(|bytes: &[u8]| {
    // Keep the fuzz target aligned with the parser's bounded-release contract;
    // larger inputs are covered by the explicit source-size rejection path.
    if bytes.len() > 4096 {
        return;
    }
    let source = String::from_utf8_lossy(bytes);
    let options = ParseOptions {
        file_id: 211,
        max_diagnostics: 24,
        max_nesting: 48,
        max_source_bytes: 4096,
    };
    let first = parse_recovering(&source, "fuzz-invariants.mlg", options);
    assert!(first.diagnostics.len() <= options.max_diagnostics);
    assert!(first.source_file.structural_hash().is_ok());
    for span in first
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.span)
        .chain(
            first
                .source_file
                .comments
                .iter()
                .map(|comment| comment.span),
        )
    {
        assert_eq!(span.file_id, options.file_id);
        assert!(
            source.get(span.start..span.end).is_some(),
            "span {span} is not in decoded source"
        );
    }
    if let Ok(strict) = parse_with_options(&source, "fuzz-invariants.mlg", options) {
        assert!(first.is_success());
        assert_eq!(
            parse_report_json(ParseReport {
                source_file: strict,
                diagnostics: Vec::new()
            })
            .unwrap(),
            parse_report_json(first.clone()).unwrap()
        );
    }
    // Coordinate-convention differential (2026-12-04 review): prepend a
    // multibyte comment line and re-parse. Spans advertise UTF-8 byte
    // offsets, so every span from the original run must reappear shifted by
    // exactly the prefix's byte length; a parser counting characters, or
    // mishandling the lossy-decode boundary, breaks this equivalence. The
    // check is skipped near the source-size cap, where adding the prefix
    // would legitimately change admission.
    let prefix = "// \u{e9}\u{e9}\u{e9}\u{1f600}\n";
    let shift = prefix.len();
    if source.len() + shift <= options.max_source_bytes {
        let prefixed_source = format!("{prefix}{source}");
        let prefixed = parse_recovering(&prefixed_source, "fuzz-invariants.mlg", options);
        assert!(prefixed.diagnostics.len() <= options.max_diagnostics);
        assert!(prefixed.source_file.structural_hash().is_ok());
        for span in prefixed
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.span)
            .chain(
                prefixed
                    .source_file
                    .comments
                    .iter()
                    .map(|comment| comment.span),
            )
        {
            assert_eq!(span.file_id, options.file_id);
            assert!(
                prefixed_source.get(span.start..span.end).is_some(),
                "prefixed span {span} is not in decoded source"
            );
        }
        for original in first.diagnostics.iter().map(|diagnostic| diagnostic.span) {
            assert!(
                prefixed.diagnostics.iter().any(|diagnostic| {
                    diagnostic.span.start == original.start + shift
                        && diagnostic.span.end == original.end + shift
                }),
                "diagnostic span {original} did not shift by the multibyte prefix"
            );
        }
        for original in &first.source_file.comments {
            assert!(
                prefixed.source_file.comments.iter().any(|comment| {
                    comment.span.start == original.span.start + shift
                        && comment.span.end == original.span.end + shift
                }),
                "comment span {} did not shift by the multibyte prefix",
                original.span
            );
        }
        // A clean parse must stay clean under a leading comment line.
        if parse_with_options(&source, "fuzz-invariants.mlg", options).is_ok() {
            assert!(
                parse_with_options(&prefixed_source, "fuzz-invariants.mlg", options).is_ok(),
                "multibyte comment prefix broke a clean parse"
            );
        }
    }

    let first_json = parse_report_json(first).expect("serialize first fuzz report");
    let second = parse_recovering(&source, "fuzz-invariants.mlg", options);
    assert_eq!(
        first_json,
        parse_report_json(second).expect("serialize second fuzz report")
    );
});
