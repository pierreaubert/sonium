use meshlang_parser::{MAX_CACHED_FILES, PARSE_JSON_SCHEMA_VERSION, ParseCache, ParseOptions};
use serde_json::Value;

const SOURCE: &str = "geometry model { let body = Box(1.0, 1.0, 1.0) }";

#[test]
fn cached_json_reuses_typed_report_and_preserves_envelope() {
    let mut cache = ParseCache::default();
    let first: Value = serde_json::from_str(
        &cache
            .parse_json(SOURCE, "cache.mlg", ParseOptions::default())
            .expect("first cached parse"),
    )
    .expect("first JSON envelope");
    let second: Value = serde_json::from_str(
        &cache
            .parse_json(SOURCE, "cache.mlg", ParseOptions::default())
            .expect("cache hit parse"),
    )
    .expect("second JSON envelope");

    assert_eq!(first, second);
    assert_eq!(first["parse_schema"], PARSE_JSON_SCHEMA_VERSION);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.len(), 1);
}

#[test]
fn cache_invalidation_forces_recovery_again_without_losing_other_entries() {
    let mut cache = ParseCache::default();
    let options = ParseOptions::default();
    cache.parse_json(SOURCE, "one.mlg", options).unwrap();
    cache.parse_json(SOURCE, "two.mlg", options).unwrap();
    assert!(cache.invalidate("one.mlg"));
    assert!(!cache.invalidate("missing.mlg"));

    cache.parse_json(SOURCE, "one.mlg", options).unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.stats().misses, 3);
    assert_eq!(cache.stats().hits, 0);
}

#[test]
fn file_map_is_capacity_bounded() {
    let mut cache = ParseCache::default();
    let options = ParseOptions::default();
    for index in 0..(MAX_CACHED_FILES + 4) {
        cache.parse(SOURCE, &format!("file-{index}.mlg"), options);
    }
    assert!(cache.len() <= MAX_CACHED_FILES);
    assert!(cache.stats().evictions >= 1);
}

#[test]
fn cache_options_are_part_of_the_deterministic_key() {
    let mut cache = ParseCache::default();
    let mut strict = ParseOptions::default();
    strict.max_diagnostics = 1;
    cache
        .parse_json(SOURCE, "options.mlg", ParseOptions::default())
        .unwrap();
    cache.parse_json(SOURCE, "options.mlg", strict).unwrap();
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.stats().hits, 0);
}

#[test]
fn cached_editor_edits_match_clean_spans_diagnostics_and_repair() {
    use meshlang_parser::{parse_recovering, parse_report_json};

    let base = "geometry modèle { let corps = Box(1.0, 1.0, 1.0) }";
    let broken = base.replace(") }", " }");
    let prefix = "// révision 東京\n";
    let prefixed = format!("{prefix}{broken}");
    let repaired = format!("{prefix}{base}");
    let options = ParseOptions {
        file_id: 17,
        ..ParseOptions::default()
    };
    let mut cache = ParseCache::default();
    let mut first_diagnostic_span = None;
    for (source, success) in [
        (base, true),
        (&broken, false),
        (&prefixed, false),
        (&repaired, true),
    ] {
        let clean = parse_recovering(source, "editor.mlg", options);
        let cached = cache.parse(source, "editor.mlg", options);
        assert_eq!(cached.is_success(), success);
        assert_eq!(
            cached.source_file.structural_hash().unwrap(),
            clean.source_file.structural_hash().unwrap()
        );
        assert_eq!(
            parse_report_json(cached.clone()).unwrap(),
            parse_report_json(clean).unwrap()
        );
        if let Some(diagnostic) = cached.diagnostics.first() {
            let span = diagnostic.span;
            assert_eq!(span.file_id, 17);
            assert!(source.get(span.start..span.end).is_some());
            if source == prefixed {
                let original: meshlang_ast::span::Span =
                    first_diagnostic_span.expect("diagnostic before prefix");
                assert_eq!(span.start, original.start + prefix.len());
                assert_eq!(span.end, original.end + prefix.len());
            } else {
                first_diagnostic_span = Some(span);
            }
        }
    }
}

#[test]
fn lossy_decoding_uses_decoded_utf8_byte_spans() {
    use meshlang_parser::{parse_recovering, parse_with_options};

    let bytes = b"// text \xFF\ngeometry model { let body = Box(1.0, 1.0, 1.0) }";
    let source = String::from_utf8_lossy(bytes);
    assert_eq!(source.len(), bytes.len() + 2);
    let options = ParseOptions::default();
    let report = parse_recovering(&source, "lossy.mlg", options);
    assert!(report.is_success());
    for comment in &report.source_file.comments {
        assert_eq!(
            source.get(comment.span.start..comment.span.end),
            Some("// text \u{fffd}")
        );
    }
    assert_eq!(report.source_file.comments.len(), 1);
    assert_eq!(
        serde_json::to_value(&report.source_file).unwrap(),
        serde_json::to_value(parse_with_options(&source, "lossy.mlg", options).unwrap()).unwrap()
    );
}
