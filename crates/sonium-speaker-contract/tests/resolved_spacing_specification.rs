//! Explicit physical spacing remains bound to original experiment intent.

// Rust guideline compliant 2026-10-09

use sonium_speaker_contract::resolved_convergence::{
    PhysicalMeshSpacing, SolveInitialization, Specification,
};

#[test]
fn historical_uniform_and_explicit_cosine_specifications_keep_their_meaning() {
    let source = include_str!(
        "../../../../reference/speaker/validation/resolved-convergence-qa-v1/physical-specification.json"
    );
    let historical: Specification = serde_json::from_str(source).unwrap();
    historical.validate().unwrap();
    assert_eq!(
        historical.physical_mesh_spacing,
        PhysicalMeshSpacing::Uniform
    );
    assert_eq!(historical.solve_initialization, SolveInitialization::Native);
    assert!(
        serde_json::to_value(&historical)
            .unwrap()
            .get("physical_mesh_spacing")
            .is_none()
    );
    let mut graded = serde_json::from_str::<serde_json::Value>(source).unwrap();
    graded["physical_mesh_spacing"] = "cosine".into();
    let specified: Specification = serde_json::from_value(graded.clone()).unwrap();
    specified.validate().unwrap();
    assert_eq!(specified.physical_mesh_spacing, PhysicalMeshSpacing::Cosine);
    assert_eq!(serde_json::to_value(specified).unwrap(), graded);
    graded["solve_initialization"] = "sparse_lu".into();
    let reference: Specification = serde_json::from_value(graded.clone()).unwrap();
    assert_eq!(
        reference.solve_initialization,
        SolveInitialization::SparseLu
    );
    assert_eq!(serde_json::to_value(reference).unwrap(), graded);
    graded["solve_initialization"] = "sparse_lu_equilibrated".into();
    let scaled: Specification = serde_json::from_value(graded.clone()).unwrap();
    assert_eq!(
        scaled.solve_initialization,
        SolveInitialization::SparseLuEquilibrated
    );
    assert_eq!(serde_json::to_value(scaled).unwrap(), graded);
    graded["solve_initialization"] = "sparse_lu_jacobi".into();
    let diagonal: Specification = serde_json::from_value(graded.clone()).unwrap();
    assert_eq!(
        diagonal.solve_initialization,
        SolveInitialization::SparseLuJacobi
    );
    assert_eq!(serde_json::to_value(diagonal).unwrap(), graded);
    graded["physical_mesh_spacing"] = "cosine_exterior".into();
    let exterior: Specification = serde_json::from_value(graded.clone()).unwrap();
    assert_eq!(
        exterior.physical_mesh_spacing,
        PhysicalMeshSpacing::CosineExterior
    );
    assert_eq!(serde_json::to_value(exterior).unwrap(), graded);
    graded["physical_mesh_spacing"] = "unknown".into();
    assert!(serde_json::from_value::<Specification>(graded).is_err());
}
