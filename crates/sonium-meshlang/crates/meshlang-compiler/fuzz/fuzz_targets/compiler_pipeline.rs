#![no_main]

use libfuzzer_sys::fuzz_target;
use meshlang_ast::Declaration;
use meshlang_compiler::imports::ImportResolver;
use meshlang_compiler::{
    lower_to_canonical_ir, name_resolution, DiagLevel, GeoCodegen, PythonCodegen, TypeChecker,
};
use meshlang_parser::{parse_with_options, ParseOptions};
use std::path::Path;

fn exercise(bytes: &[u8]) -> &'static str {
    if bytes.len() > 1_048_576 {
        return "source limit";
    }
    let source = String::from_utf8_lossy(bytes);
    let Ok(ast) = parse_with_options(
        &source,
        "fuzz-input.mlg",
        ParseOptions {
            max_diagnostics: 16,
            max_nesting: 64,
            ..ParseOptions::default()
        },
    ) else {
        return "parse";
    };

    // Exercise import-path validation without loading arbitrary files.
    let resolver = ImportResolver::new();
    for declaration in &ast.declarations {
        if let Declaration::Import(import) = declaration {
            let _ = resolver.resolve_path(&import.path, Path::new("/__meshlang_fuzz__/root.mlg"));
        }
    }

    if name_resolution::resolve(&ast).is_err() {
        return "name resolution";
    }
    let mut checker = TypeChecker::new();
    if checker
        .check(&ast)
        .iter()
        .any(|diagnostic| diagnostic.level == DiagLevel::Error)
    {
        return "type checking";
    }
    let Ok(ir) = lower_to_canonical_ir(&ast) else {
        return "canonical lowering";
    };

    let mut geo = GeoCodegen::new();
    let geo_ok = geo
        .apply_canonical_plan(&ir)
        .and_then(|()| geo.emit_source_file(&ast))
        .is_ok();
    let mut python = PythonCodegen::new();
    let python_ok = python
        .apply_canonical_plan(&ir)
        .and_then(|()| python.emit_source_file(&ast))
        .is_ok();
    match (geo_ok, python_ok) {
        (true, true) => "both backends emitted",
        (true, false) => "GEO only",
        (false, true) => "Python only",
        (false, false) => "backend rejected",
    }
}

fuzz_target!(|bytes: &[u8]| {
    let stage = exercise(bytes);
    if std::env::var_os("MESHLANG_FUZZ_TRACE").is_some() {
        eprintln!("compiler_pipeline: {stage}");
    }
});
