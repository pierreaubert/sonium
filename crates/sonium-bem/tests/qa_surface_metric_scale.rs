//! Missing sphere traces must fail the release oracle under surface-unit changes.
#[path = "support/qa_sphere.rs"]
mod qa_sphere;
use num_complex::Complex64;
use sonium_bem::core::BemProblem;

#[test]
fn missing_surface_field_fails_for_small_and_large_quadrature_weights() {
    let problem = BemProblem::rigid_sphere_scattering(1.0, 100.0, 343.0, 1.21);
    let zero = vec![Complex64::default(); problem.mesh.elements.len()];
    for weight_scale in [1e-200, 1.0, 1e200] {
        let mut elements = problem.mesh.elements.clone();
        for e in &mut elements {
            e.area *= weight_scale;
        }
        let error = qa_sphere::rigid_sphere_surface_relative_l2_error(
            &zero,
            &elements,
            problem.physics.wave_number,
            1.0,
            24,
        );
        assert!((error - 1.).abs() < 1e-14, "scale {weight_scale}: {error}");
    }
}
