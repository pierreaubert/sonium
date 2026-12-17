//! Fuzz corpus replay and adversarial regression tests for `meshlang-compiler`.

// Rust guideline compliant 2026-10-09

use meshlang_compiler::{
    CompileOptions, compile_to_geo_full_with_options, compile_to_python_full_with_options,
    preview_canonical_ir,
};

const SEED_CODEGEN: &str = include_str!("../fuzz/corpus/compiler_pipeline/codegen-boundary.mlg");
const SEED_IMPORTS: &str = include_str!("../fuzz/corpus/compiler_pipeline/import-boundaries.mlg");
const SEED_NAME: &str = include_str!("../fuzz/corpus/compiler_pipeline/name-boundary.mlg");
const SEED_TYPE: &str = include_str!("../fuzz/corpus/compiler_pipeline/type-boundary.mlg");
const SEED_VALID: &str = include_str!("../fuzz/corpus/compiler_pipeline/valid-geometry.mlg");

#[test]
fn replay_compiler_pipeline_fuzz_corpus_never_panics() {
    let opts = CompileOptions::default();
    for (name, src) in [
        ("codegen-boundary.mlg", SEED_CODEGEN),
        ("import-boundaries.mlg", SEED_IMPORTS),
        ("name-boundary.mlg", SEED_NAME),
        ("type-boundary.mlg", SEED_TYPE),
        ("valid-geometry.mlg", SEED_VALID),
    ] {
        let _ = compile_to_geo_full_with_options(src, name, &opts);
        let _ = compile_to_python_full_with_options(src, name, &opts);
        let _ = preview_canonical_ir(src, name);
    }

    // The valid-geometry seed must compile cleanly.
    assert!(compile_to_geo_full_with_options(SEED_VALID, "valid-geometry.mlg", &opts).is_ok());
}

#[test]
fn adversarial_compiler_inputs_return_err_never_panic() {
    let opts = CompileOptions::default();
    let adversarial = [
        "",
        "   ",
        "{{{",
        "import \"/etc/passwd\"",
        "import \"../../../../nonexistent.mlg\"",
        "geometry g { let a = UnknownPrimitive(1, 2, 3) }",
        "geometry g { let a = Box(-1.0 m, 0.0 m, 1.0 m) }",
        "geometry g { let a = Box(1.0 m, 1.0 m, 1.0 m)\n let a = Box(2.0 m, 2.0 m, 2.0 m) }",
        "param x = 1.0 / 0.0\ngeometry g { let a = Box(x, 1.0 m, 1.0 m) }",
        "\0\x01\x02",
    ];
    for (i, src) in adversarial.iter().enumerate() {
        let name = format!("adversarial_{i}.mlg");
        let _ = compile_to_geo_full_with_options(src, &name, &opts);
        let _ = compile_to_python_full_with_options(src, &name, &opts);
        let _ = preview_canonical_ir(src, &name);
    }
}
