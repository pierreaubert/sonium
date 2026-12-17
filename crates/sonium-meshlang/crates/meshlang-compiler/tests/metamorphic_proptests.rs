//! Metamorphic and property-based tests for `meshlang-compiler`.

// Rust guideline compliant 2026-10-09

use meshlang_compiler::{
    compile_to_geo_full, compile_to_python_full, lower_to_canonical_ir,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Compiling a valid MeshLang program to GEO and Python is deterministic
    /// and yields identical canonical IR structural hashes across both backends.
    #[test]
    fn geo_and_python_compilation_determinism_and_ir_hash_equivalence(
        w in 0.1_f64..5.0_f64,
        d in 0.1_f64..5.0_f64,
        h in 0.1_f64..5.0_f64,
    ) {
        let src = format!(
            "param w = {w:.4} m\nparam d = {d:.4} m\nparam h = {h:.4} m\n\
             geometry enclosure {{\n\
                 let box_solid = Box(w, d, h)\n\
             }}\n"
        );

        let geo1 = compile_to_geo_full(&src, "enclosure.mlg").expect("geo1");
        let geo2 = compile_to_geo_full(&src, "enclosure.mlg").expect("geo2");
        let py = compile_to_python_full(&src, "enclosure.mlg").expect("python");

        prop_assert_eq!(&geo1.code, &geo2.code);
        prop_assert_eq!(geo1.canonical_ir_hash, geo2.canonical_ir_hash);
        prop_assert_eq!(geo1.canonical_ir_hash, py.canonical_ir_hash);
        prop_assert_eq!(&geo1.canonical_ir_json, &py.canonical_ir_json);
        prop_assert!(!geo1.code.is_empty());
        prop_assert!(!py.code.is_empty());
    }

    /// Equivalent SI unit spellings (meters vs millimeters) lower to valid
    /// canonical IR and compile cleanly without errors.
    #[test]
    fn equivalent_unit_spellings_compile_cleanly(
        w_mm in 50_u32..2000_u32,
        d_mm in 50_u32..2000_u32,
        h_mm in 50_u32..2000_u32,
    ) {
        let src_mm = format!(
            "param w = {w_mm} mm\nparam d = {d_mm} mm\nparam h = {h_mm} mm\n\
             geometry box_mm {{\n    let b = Box(w, d, h)\n}}\n"
        );
        let src_m = format!(
            "param w = {:.6} m\nparam d = {:.6} m\nparam h = {:.6} m\n\
             geometry box_m {{\n    let b = Box(w, d, h)\n}}\n",
            f64::from(w_mm) / 1000.0,
            f64::from(d_mm) / 1000.0,
            f64::from(h_mm) / 1000.0,
        );

        let ast_mm = meshlang_parser::parse(&src_mm, "mm.mlg").expect("parse mm");
        let ast_m = meshlang_parser::parse(&src_m, "m.mlg").expect("parse m");
        let ir_mm = lower_to_canonical_ir(&ast_mm).expect("lower mm");
        let ir_m = lower_to_canonical_ir(&ast_m).expect("lower m");
        prop_assert_eq!(ir_mm.entities.len(), ir_m.entities.len());
    }
}
