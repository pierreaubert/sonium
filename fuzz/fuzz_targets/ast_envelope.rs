#![no_main]

// Rust guideline compliant 2026-12-15

use libfuzzer_sys::fuzz_target;
use meshlang_ast::{CURRENT_AST_SCHEMA_VERSION, StructuralHash, VersionedAst};

const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() > MAX_INPUT_BYTES {
        return;
    }
    // Robustness oracle: untrusted bytes must yield typed errors, never panics.
    if let Ok((envelope, _report)) = VersionedAst::from_json_slice(bytes) {
        // Round-trip oracle: re-encoding a decoded current-version envelope must
        // succeed, decode again, and preserve the structural hash.
        if envelope.schema_version != CURRENT_AST_SCHEMA_VERSION {
            return;
        }
        let reencoded = envelope
            .to_json_vec()
            .expect("current-version envelope must re-encode");
        let Ok((round_trip, _)) = VersionedAst::from_json_slice(&reencoded) else {
            panic!("valid envelope did not re-decode");
        };
        let hash_decoded = StructuralHash::of(&envelope).expect("decoded envelope must hash");
        let hash_round = StructuralHash::of(&round_trip).expect("round-tripped envelope must hash");
        assert_eq!(
            hash_decoded, hash_round,
            "structural hash changed across the re-encode round trip"
        );
    }
});
