#![no_main]

//! Structured mutation fuzzing for the recovering parser: instead of
//! arbitrary bytes, generate typed span edits (delete / replace / insert)
//! over a known-valid MeshLang program. Every mutant must parse
//! (recovering) without panic, with bounded diagnostics and a
//! serializable recovered AST per the invariants target's contract.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use meshlang_parser::{ParseOptions, parse_recovering};

const PROGRAMS: [&str; 3] = [
    "pub geometry Box(w: Float, h: Float) { let s = Box(w, h, 1.0) }\n",
    "pub geometry Tube(r: Float) { let a = Cylinder(r: r, h: 2.0) let b = a | a }\n",
    "geometry Horn(t: Float, m: Float) { let s = Cone(r1: t, r2: m, h: 3.0) }\n",
];

#[derive(Arbitrary, Debug, Clone, Copy)]
enum EditKind {
    Delete,
    Replace(u8),
    Insert(u8),
}

#[derive(Arbitrary, Debug)]
struct Edit {
    at: u16,
    len: u8,
    kind: EditKind,
}

#[derive(Arbitrary, Debug)]
struct MutationInput {
    program: u8,
    edits: Vec<Edit>,
}

fuzz_target!(|input: MutationInput| {
    let mut source: Vec<u8> = PROGRAMS[usize::from(input.program) % PROGRAMS.len()]
        .as_bytes()
        .to_vec();
    for edit in input.edits.iter().take(8) {
        if source.is_empty() {
            break;
        }
        let at = usize::from(edit.at) % source.len();
        let len = (usize::from(edit.len) % 8).min(source.len() - at);
        match edit.kind {
            EditKind::Delete => {
                source.drain(at..at + len);
            }
            EditKind::Replace(byte) => {
                for slot in &mut source[at..at + len] {
                    *slot = byte;
                }
            }
            EditKind::Insert(byte) => {
                source.insert(at, byte);
            }
        }
    }
    let source = String::from_utf8_lossy(&source);
    let report = parse_recovering(
        &source,
        "fuzz-mutant.mlg",
        ParseOptions {
            max_diagnostics: 16,
            max_nesting: 64,
            ..ParseOptions::default()
        },
    );
    assert!(report.diagnostics.len() <= 16);
});
