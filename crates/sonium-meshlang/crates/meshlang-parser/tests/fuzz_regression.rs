//! Adversarial and fuzz-regression tests for `meshlang-parser`.

// Rust guideline compliant 2026-10-09

use meshlang_parser::{
    ParseOptions, SourceRange, lex, parse, parse_json, parse_recovering, parse_subtree,
    parse_with_options,
};

#[test]
fn adversarial_malformed_dsl_inputs_never_panic() {
    let deep_parens = format!("param x = {}1{}", "(".repeat(256), ")".repeat(256));
    let deep_braces = format!("geometry g {} {}", "{".repeat(256), "}".repeat(256));
    let huge_number = format!("param x = 9{}.0 m", "9".repeat(500));

    let samples: [&str; 14] = [
        "",
        " ",
        "\0\0\0",
        "param",
        "param = =",
        "geometry { let a = Box(1, 2, ",
        "\"unterminated string",
        "/* unterminated block comment",
        "param x = 1e9999999999999999999999 m",
        "version 99999999999999999999999999",
        "param x = NaN\nparam y = inf",
        &deep_parens,
        &deep_braces,
        &huge_number,
    ];

    for sample in samples {
        let _ = lex(sample);
        let _ = parse(sample, "adversarial.mlg");
        let _ = parse_recovering(sample, "adversarial.mlg", ParseOptions::default());
        let _ = parse_json(sample, "adversarial.mlg", ParseOptions::default());
    }
}

#[test]
fn resource_limits_and_utf8_boundary_checks_return_err() {
    let opts = ParseOptions {
        max_source_bytes: 8,
        ..ParseOptions::default()
    };
    assert!(parse_with_options("param width = 1.0 m", "big.mlg", opts).is_err());

    let unicode = "param α = 1.0 m";
    // Byte 7 is inside the 2-byte UTF-8 sequence for 'α' (bytes 6..8).
    assert!(parse_subtree(unicode, "u.mlg", SourceRange::new(7, unicode.len()), ParseOptions::default()).is_err());
    // Inverted range must be rejected.
    let inverted = SourceRange { start: 5, end: 2 };
    assert!(parse_subtree(unicode, "u.mlg", inverted, ParseOptions::default()).is_err());
}
