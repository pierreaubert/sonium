//! Deterministic fuzz-regression tests for `meshlang-ast`.
//!
//! Note: MeshLang text parsing (and any pretty-print → parse round-trip)
//! lives in `meshlang-parser`, not in this crate, so this file targets the
//! AST-level surface this crate actually owns: `VersionedAst` JSON
//! encode/decode totality, structural-hash invariants, and adversarial
//! node construction. A seeded xorshift PRNG drives the sweeps under plain
//! `cargo test` without cargo-fuzz or nightly; the oracles are:
//!
//! * arbitrary, truncated or mutated bytes decode to a typed `SchemaError`
//!   or an `Ok` envelope — never a panic;
//! * any admitted envelope re-encodes and re-decodes with the same
//!   structural hash (extending `metamorphic_proptests.rs` deterministically);
//! * generated ASTs with adversarial spans/names/literals round-trip
//!   losslessly, and non-finite float literals fail hashing cleanly.

// Rust guideline compliant 2026-12-17

use meshlang_ast::span::Span;
use meshlang_ast::{
    AstSchemaVersion, BinaryExpr, BinaryOp, CURRENT_AST_SCHEMA_VERSION, Comment, CommentKind,
    Declaration, Expr, Ident, Literal, LiteralExpr, ParamDecl, SchemaError, SourceFile,
    StructuralHash, VersionedAst,
};

/// Minimal deterministic xorshift64 PRNG for reproducible adversarial sweeps.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_byte(&mut self) -> u8 {
        (self.next_u64() >> 32) as u8
    }
}

fn ident(name: &str, span: Span) -> Ident {
    Ident {
        name: name.to_owned(),
        span,
    }
}

fn param(name: &str, value: Expr, span: Span) -> Declaration {
    Declaration::Param(ParamDecl {
        name: ident(name, span),
        type_ann: None,
        value,
        unit: None,
        span,
    })
}

fn valid_envelope_bytes() -> Vec<u8> {
    let span = Span::with_file(0, 42, 3);
    let mut source = SourceFile::new(
        vec![param(
            "width",
            Expr::Literal(LiteralExpr::new(Literal::Int(7), span)),
            span,
        )],
        span,
    );
    source.push_comment(Comment::new(CommentKind::Line, "// seed", span));
    VersionedAst::current(source)
        .to_json_vec()
        .expect("seed envelope serializes")
}

#[test]
fn arbitrary_and_mutated_bytes_never_panic_and_ok_reencodes_stably() {
    let seed = valid_envelope_bytes();
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);

    let mut corpus: Vec<Vec<u8>> = vec![Vec::new(), b" ".to_vec(), b"null".to_vec(), b"[]".to_vec(), b"{}".to_vec()];
    // Every truncation of a valid envelope.
    for len in 0..seed.len() {
        corpus.push(seed[..len].to_vec());
    }
    // Single- and multi-byte mutations of a valid envelope.
    for _ in 0..512 {
        let mut mutated = seed.clone();
        for _ in 0..1 + (rng.next_u64() % 8) {
            let pos = (rng.next_u64() as usize) % mutated.len();
            mutated[pos] = rng.next_byte();
        }
        corpus.push(mutated);
    }
    // Pure random byte strings.
    for _ in 0..512 {
        let len = (rng.next_u64() % 128) as usize;
        corpus.push((0..len).map(|_| rng.next_byte()).collect());
    }

    for bytes in &corpus {
        // The never-panics oracle is the call itself.
        if let Ok((decoded, _report)) = VersionedAst::from_json_slice(bytes) {
            assert_eq!(decoded.schema_version, CURRENT_AST_SCHEMA_VERSION);
            let hash = StructuralHash::of(&decoded).expect("admitted envelope must hash");
            let reencoded = decoded.to_json_vec().expect("admitted envelope must re-encode");
            let (again, _) =
                VersionedAst::from_json_slice(&reencoded).expect("re-encoded envelope must decode");
            assert_eq!(
                StructuralHash::of(&again).expect("re-hash"),
                hash,
                "re-encoded envelope changed the structural hash"
            );
        }
    }
}

#[test]
fn malformed_envelopes_error_cleanly_with_typed_errors() {
    // Empty and non-JSON input is a typed JSON error, not a panic.
    assert!(VersionedAst::from_json_slice(b"").is_err());
    assert!(VersionedAst::from_json_slice(b"not json").is_err());
    // A future schema version is explicitly unsupported.
    let future = serde_json::json!({
        "schema_version": CURRENT_AST_SCHEMA_VERSION.0 + 1,
        "source_file": SourceFile::new(Vec::new(), Span::new(0, 0)),
    });
    let err = VersionedAst::from_json_slice(&serde_json::to_vec(&future).expect("json"))
        .expect_err("future version must be rejected");
    assert!(
        matches!(err, SchemaError::UnsupportedVersion(v) if v == AstSchemaVersion(CURRENT_AST_SCHEMA_VERSION.0 + 1)),
        "future version must be UnsupportedVersion, got {err}"
    );
    // An envelope without a source file, and a non-object envelope, error.
    let missing = serde_json::json!({ "schema_version": CURRENT_AST_SCHEMA_VERSION.0 });
    assert!(VersionedAst::from_json_slice(&serde_json::to_vec(&missing).expect("json")).is_err());
    assert!(matches!(
        VersionedAst::from_json_slice(b"[1,2,3]"),
        Err(SchemaError::InvalidEnvelope)
    ));
    // Size limits: an exact-size limit admits, one byte less rejects.
    let seed = valid_envelope_bytes();
    assert!(VersionedAst::from_json_slice_with_limit(&seed, seed.len()).is_ok());
    assert!(matches!(
        VersionedAst::from_json_slice_with_limit(&seed, seed.len() - 1),
        Err(SchemaError::ResourceLimit { .. })
    ));
    assert!(matches!(
        VersionedAst::from_json_slice_with_limit(&seed, 0),
        Err(SchemaError::ResourceLimit { .. })
    ));
    // Serializing a non-current envelope is rejected, not guessed.
    let legacy = VersionedAst {
        schema_version: AstSchemaVersion(1),
        source_file: SourceFile::new(Vec::new(), Span::new(0, 0)),
    };
    assert!(matches!(
        legacy.to_json_vec(),
        Err(SchemaError::UnsupportedVersion(_))
    ));
}

#[test]
fn generated_ast_serialization_round_trips_losslessly() {
    let spans = [
        Span::DUMMY,
        Span::new(0, 0),
        Span::new(10, 3), // reversed range: construction must not panic
        Span::new(usize::MAX - 1, usize::MAX),
        Span::with_file(5, 9, u32::MAX),
    ];
    let names = ["", "x", "width_mm", "λ_µm", "a\u{0}b", "long_name_0123456789"];
    let literals = [
        Literal::Int(i64::MIN),
        Literal::Int(i64::MAX),
        Literal::Int(0),
        Literal::Float(0.0),
        Literal::Float(-0.0),
        Literal::Float(5e-324),
        Literal::Float(1.797_693_134_862_315_7e308),
        Literal::Bool(true),
        Literal::String(String::new()),
        Literal::String("héllo 🌍 \u{0} tail".to_owned()),
    ];

    let mut rng = XorShift64(0x2545_f491_4f6c_dd1d);
    for case in 0..256 {
        let span = spans[(rng.next_u64() as usize) % spans.len()];
        let name = names[(rng.next_u64() as usize) % names.len()];
        let literal = literals[(rng.next_u64() as usize) % literals.len()].clone();
        // Alternate bare literals with a nested binary expression.
        let value = if case % 2 == 0 {
            Expr::Literal(LiteralExpr::new(literal, span))
        } else {
            Expr::Binary(BinaryExpr {
                left: Box::new(Expr::Literal(LiteralExpr::new(literal, span))),
                op: BinaryOp::Add,
                right: Box::new(Expr::literal(Literal::Int(-1), span)),
                span,
            })
        };
        let mut source = SourceFile::new(vec![param(name, value, span)], span);
        if case % 3 == 0 {
            source.push_comment(Comment::new(
                CommentKind::DocLine,
                "/// adversarial",
                span,
            ));
        }
        let document = VersionedAst::current(source.clone());
        let hash_before = StructuralHash::of(&document).expect("generated AST must hash");
        let bytes = document.to_json_vec().expect("generated AST must serialize");
        let (decoded, report) =
            VersionedAst::from_json_slice(&bytes).expect("generated AST must decode");
        assert!(!report.was_migrated(), "current envelope must not migrate");
        assert_eq!(
            StructuralHash::of(&decoded).expect("hash after round trip"),
            hash_before,
            "round trip changed the structural hash (case {case})"
        );
        assert_eq!(
            serde_json::to_value(&decoded.source_file).expect("decoded source JSON"),
            serde_json::to_value(&source).expect("original source JSON"),
            "round trip changed the source content (case {case})"
        );
    }
}

#[test]
fn nonfinite_float_literals_fail_hashing_cleanly_without_panic() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let span = Span::new(0, 1);
        let source = SourceFile::new(
            vec![param(
                "x",
                Expr::Literal(LiteralExpr::new(Literal::Float(value), span)),
                span,
            )],
            span,
        );
        // The structural hasher rejects non-finite floats with a typed
        // error rather than hashing a lossy JSON `null`.
        assert!(
            StructuralHash::of(&source).is_err(),
            "non-finite literal {value} must fail hashing cleanly"
        );
        // Serialization itself must not panic; if it produces bytes, the
        // decode must refuse the lossy payload rather than admit it.
        if let Ok(bytes) = VersionedAst::current(source).to_json_vec() {
            assert!(
                VersionedAst::from_json_slice(&bytes).is_err(),
                "lossy non-finite payload {value} must not decode"
            );
        }
    }
}

#[test]
fn span_and_identity_invariants_under_adversarial_spans() {
    // Cross-file merges are a typed error; same-file merges cover both.
    let a = Span::with_file(0, 5, 1);
    let b = Span::with_file(3, 9, 2);
    assert!(a.try_merge(b).is_err());
    let merged = Span::with_file(0, 5, 1)
        .try_merge(Span::with_file(3, 9, 1))
        .expect("same-file merge");
    assert!(merged.start <= 0 && merged.end >= 9 && merged.file_id == 1);
    // Duplicate source identities are de-duplicated; re-adding is stable.
    let mut source = SourceFile::new(Vec::new(), Span::DUMMY);
    let before = serde_json::to_value(&source).expect("source JSON");
    source.add_source_identity(source.metadata.identity.clone());
    source.add_source_identity(source.metadata.identity.clone());
    assert!(source.source_identities.len() <= 1);
    let _ = before;
    // Hashing an empty file succeeds and is deterministic.
    assert_eq!(
        StructuralHash::of(&source).expect("empty source hashes"),
        StructuralHash::of(&source).expect("empty source re-hashes")
    );
}
