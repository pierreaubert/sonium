#[path = "support/qa_sphere.rs"]
mod sphere;
use sphere::*;
#[test]
fn rigid_sphere_surface_error_compares_each_element_at_its_own_angle() {
    use sonium_bem::analytical::sphere_scattering_3d;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;

    let radius = 0.5;
    let wavenumber = 2.0;
    let mesh = generate_icosphere_mesh(radius, 1);
    let theta: Vec<f64> = mesh
        .elements
        .iter()
        .map(|element| {
            let [x, y, z] = element.center;
            (z / (x * x + y * y + z * z).sqrt()).clamp(-1.0, 1.0).acos()
        })
        .collect();
    let exact = sphere_scattering_3d(wavenumber, radius, 40, vec![radius], theta).pressure;

    let error =
        rigid_sphere_surface_relative_l2_error(&exact, &mesh.elements, wavenumber, radius, 40);
    assert!(error < 1e-14, "aligned exact field error = {error}");
}

#[test]
fn rigid_sphere_surface_error_detects_global_complex_sign_mutation() {
    use sonium_bem::analytical::sphere_scattering_3d;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;

    let radius = 0.5;
    let wavenumber = 2.0;
    let mesh = generate_icosphere_mesh(radius, 1);
    let theta: Vec<f64> = mesh
        .elements
        .iter()
        .map(|element| {
            let [x, y, z] = element.center;
            (z / (x * x + y * y + z * z).sqrt()).clamp(-1.0, 1.0).acos()
        })
        .collect();
    let exact = sphere_scattering_3d(wavenumber, radius, 40, vec![radius], theta).pressure;
    let sign_flipped: Vec<_> = exact.iter().map(|value| -*value).collect();

    let error = rigid_sphere_surface_relative_l2_error(
        &sign_flipped,
        &mesh.elements,
        wavenumber,
        radius,
        40,
    );
    assert!(
        error > 1.0,
        "a global complex-sign mutation must exceed every production surface-error budget; got {error}"
    );
}

#[test]
fn rigid_sphere_surface_error_rejects_invalid_physical_reference_inputs() {
    use num_complex::Complex64;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;

    let mesh = generate_icosphere_mesh(0.5, 1);
    let computed = vec![Complex64::new(0.0, 0.0); mesh.elements.len()];
    for (wavenumber, radius, num_terms) in [(0.0, 0.5, 20), (1.0, 0.0, 20), (1.0, 0.5, 0)] {
        assert!(
            rigid_sphere_surface_relative_l2_error(
                &computed,
                &mesh.elements,
                wavenumber,
                radius,
                num_terms,
            )
            .is_infinite()
        );
    }
}
