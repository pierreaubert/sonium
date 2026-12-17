//! Metamorphic property tests for `meshlang-ast`.
//!
//! Envelope round-trip and decode-admission oracles for the versioned AST
//! persistence layer: current-version bytes must decode without migration
//! and preserve the structural hash and source content, and arbitrary bytes
//! must yield a typed SchemaError or Ok — never a panic. Construction
//! mirrors version_migration_matrix.rs and hash_and_decode_limits.rs
//! (SourceFile::new with empty declarations; comments via the Comment::new
//! constructor provenance_contract.rs uses).

// Rust guideline compliant 2026-12-15

use meshlang_ast::span::Span;
use meshlang_ast::{
    CURRENT_AST_SCHEMA_VERSION, Comment, CommentKind, SourceFile, StructuralHash, VersionedAst,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// A current-version envelope round-trips losslessly: no migration,
    /// same schema version, same structural hash, identical source content,
    /// and an exact-size byte limit always admits the payload.
    #[test]
    fn current_envelope_round_trips_without_migration(
        span_start in any::<u32>(),
        span_end in any::<u32>(),
        comment_bytes in prop::collection::vec(any::<u8>(), 24),
    ) {
        // Construction pattern from the mirror tests: empty declarations;
        // the span and provenance comments are the free knobs.
        let mut source =
            SourceFile::new(Vec::new(), Span::new(span_start as usize, span_end as usize));
        let count = usize::from(comment_bytes.first().copied().unwrap_or(0)) % 4;
        let mut cursor = 1;
        for _ in 0..count {
            let kind = match usize::from(comment_bytes.get(cursor).copied().unwrap_or(0)) % 4 {
                0 => CommentKind::Line,
                1 => CommentKind::Block,
                2 => CommentKind::DocLine,
                _ => CommentKind::DocBlock,
            };
            cursor += 1;
            let len = usize::from(comment_bytes.get(cursor).copied().unwrap_or(0)) % 9;
            cursor += 1;
            let text =
                String::from_utf8_lossy(comment_bytes.get(cursor..cursor + len).unwrap_or(&[]))
                    .into_owned();
            cursor += len;
            let comment_start = usize::from(comment_bytes.get(cursor).copied().unwrap_or(0));
            let comment_end = usize::from(comment_bytes.get(cursor + 1).copied().unwrap_or(0));
            source.push_comment(Comment::new(kind, text, Span::new(comment_start, comment_end)));
        }

        let document = VersionedAst::current(source.clone());
        let hash_before = StructuralHash::of(&document).expect("hash before serialization");
        let bytes = document.to_json_vec().expect("serialize current AST");

        let (decoded, report) = VersionedAst::from_json_slice(&bytes)
            .expect("current-version bytes must decode");
        prop_assert!(
            !report.was_migrated(),
            "current-version bytes must not migrate"
        );
        prop_assert_eq!(decoded.schema_version, CURRENT_AST_SCHEMA_VERSION);
        prop_assert_eq!(
            StructuralHash::of(&decoded).expect("hash after round trip"),
            hash_before,
            "round trip changed the structural hash"
        );
        prop_assert_eq!(
            serde_json::to_value(&decoded.source_file).expect("decoded source JSON"),
            serde_json::to_value(&source).expect("original source JSON"),
            "round trip changed the source content"
        );

        // An exact-size limit must always admit the same payload.
        let (limited, _) = VersionedAst::from_json_slice_with_limit(&bytes, bytes.len())
            .expect("exact-size limit must admit");
        prop_assert_eq!(
            StructuralHash::of(&limited).expect("hash via limited decode"),
            hash_before,
            "limited decode changed the structural hash"
        );
        prop_assert!(
            VersionedAst::from_json_slice_with_limit(&bytes, bytes.len() - 1).is_err(),
            "one-byte-short limit must reject payload"
        );
    }

    /// Arbitrary bytes must never panic the decoder: the result is a typed
    /// SchemaError or Ok, and anything admitted must re-encode stably.
    #[test]
    fn arbitrary_bytes_yield_typed_result_or_stable_round_trip(
        bytes in prop::collection::vec(any::<u8>(), 64),
    ) {
        // The never-panics oracle is the test itself: proptest catches any
        // panic. The Ok branch sharpens admission into a re-encode invariant.
        if let Ok((decoded, _report)) = VersionedAst::from_json_slice(&bytes) {
            prop_assert_eq!(decoded.schema_version, CURRENT_AST_SCHEMA_VERSION);
            let hash = StructuralHash::of(&decoded).expect("admitted envelope must hash");
            let reencoded =
                decoded.to_json_vec().expect("admitted envelope must re-encode");
            let (again, _report) = VersionedAst::from_json_slice(&reencoded)
                .expect("re-encoded envelope must decode");
            prop_assert_eq!(
                StructuralHash::of(&again).expect("re-hash"),
                hash,
                "re-encoded envelope changed the structural hash"
            );
        }
    }
}
