#![no_main]

use libfuzzer_sys::fuzz_target;
use meshlang_ast::{EntityDimension, IrArgumentName, IrValue, VersionedCanonicalIr};
use meshlang_compiler::{compile_to_geo_full, compile_to_python_full};

fuzz_target!(|bytes: &[u8]| {
    let [radius_a, radius_b, variant, ..] = bytes else {
        return;
    };
    let steps = [1 + u32::from(radius_a % 16), 1 + u32::from(radius_b % 16)];
    let size = |count| {
        if variant & 1 == 0 {
            format!("{}.0 mm", count * 125)
        } else {
            format!("{:.3} m", f64::from(count) * 0.125)
        }
    };

    let a = "let first = Sphere(r: radius_first)";
    let b = "let second = Sphere(r: radius_second)";
    let (first, second) = if variant & 2 == 0 { (a, b) } else { (b, a) };
    let source = format!(
        "param radius_first = {}
        param radius_second = {}
        geometry model {{ {first}\n{second} }}
        physical_region volume alpha {{ entities: model.first material: Steel }}
        physical_region volume beta {{ entities: model.second material: Aluminum }}",
        size(steps[0]),
        size(steps[1]),
    );

    let geo = compile_to_geo_full(&source, "parametric.mlg").expect("generated GEO fixture");
    let python =
        compile_to_python_full(&source, "parametric.mlg").expect("generated Python fixture");
    assert_eq!(geo.canonical_ir_json, python.canonical_ir_json);
    let (versioned, _) =
        VersionedCanonicalIr::from_json_slice(geo.canonical_ir_json.as_bytes()).unwrap();
    let ir = versioned.ir;
    assert_eq!(ir.entities.len(), 2);
    assert_eq!(ir.physical_groups.len(), 2);
    for ((region, entity), step) in [("alpha", "model.first"), ("beta", "model.second")]
        .into_iter()
        .zip(steps)
    {
        let node = ir.entities.iter().find(|node| node.name == entity).unwrap();
        let group = ir
            .physical_groups
            .iter()
            .find(|group| group.name == region)
            .unwrap();
        assert_eq!(group.dimension, EntityDimension::Volume);
        assert_eq!(group.entities, [node.id]);
        assert!(group.material.is_some());
        let radius = &node
            .arguments
            .iter()
            .find(|arg| arg.name == IrArgumentName::Radius)
            .unwrap()
            .value;
        let IrValue::Parameter(id) = radius else {
            panic!("expected a parameterized sphere radius");
        };
        let parameter = ir
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .unwrap();
        let IrValue::Scalar { value, .. } = parameter.value else {
            panic!("expected a scalar length parameter");
        };
        assert!((value - f64::from(step) * 0.125).abs() <= f64::EPSILON);
        assert!(geo.code.contains(&format!("Physical Volume(\"{region}\")")));
        assert!(python.code.contains(&format!("name='{region}'")));
    }
});
