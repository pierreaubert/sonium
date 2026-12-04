#[path = "../../sonium-qa/wolfram/structural_eigenproblem_reference.rs"]
mod reference;
use reference::{assert_spectrum_close, wolfram_reference};
use sonium_fem::{
    mesh::generators::rectangular_mesh_triangles,
    physics::{
        solid::eigenmodes::{StructuralModalConfig, build_structural_modal_problem},
        solid::elasticity::IsotropicMaterial,
    },
};
use sonium_solvers::LobpcgConfig;
fn solve_plane_stress_cantilever() -> Vec<f64> {
    let mesh = rectangular_mesh_triangles(0.0, 1.0, 0.0, 0.2, 48, 10);
    let problem = build_structural_modal_problem(
        &mesh,
        IsotropicMaterial::new(10.0, 0.25),
        &StructuralModalConfig::plane_stress(2.0, vec![1, 2, 3, 4]),
    );
    let mut eigenvalues = problem
        .solve(&LobpcgConfig {
            num_eigenvalues: 3,
            max_iterations: 1_000,
            tolerance: 1.0e-8,
            block_padding: 5,
        })
        .expect("Sonium should solve the constrained plane-stress modes")
        .eigenvalues;
    eigenvalues.sort_by(f64::total_cmp);
    eigenvalues
}

#[test]
fn sonium_reproduces_wolfram_structural_eigenproblem_families() {
    let structural = solve_plane_stress_cantilever();
    assert!(
        structural
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
    );

    if let Some(reference) = wolfram_reference() {
        assert_eq!(reference.schema_version, 1);
        assert_spectrum_close(
            "Constrained plane-stress rectangle",
            &structural,
            &reference.structural,
            0.06,
        );
    }
}
