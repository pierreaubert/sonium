use sonium_qa_support::numeric::weighted_relative_l2_error;
/// Triangle-area-weighted complex surface-pressure error against the exact
/// rigid-sphere Mie trace at each element's own collocation direction.
///
/// This deliberately compares aligned complex fields. Averaging numerical
/// magnitudes over every triangle and comparing that scalar with a handful of
/// analytical angles can hide phase, quadrature, and directional errors.
pub fn rigid_sphere_surface_relative_l2_error(
    computed: &[num_complex::Complex64],
    elements: &[sonium_bem::core::types::Element],
    wavenumber: f64,
    radius: f64,
    num_terms: usize,
) -> f64 {
    if computed.len() != elements.len()
        || computed.is_empty()
        || !wavenumber.is_finite()
        || wavenumber <= 0.0
        || !radius.is_finite()
        || radius <= 0.0
        || num_terms == 0
    {
        return f64::INFINITY;
    }

    let mut theta = Vec::with_capacity(elements.len());
    let mut weights = Vec::with_capacity(elements.len());
    for element in elements {
        let [x, y, z] = element.center;
        let center_radius = (x * x + y * y + z * z).sqrt();
        if !center_radius.is_finite() || center_radius <= 0.0 || !element.area.is_finite() {
            return f64::INFINITY;
        }
        theta.push((z / center_radius).clamp(-1.0, 1.0).acos());
        weights.push(element.area);
    }

    let reference = sonium_bem::analytical::sphere_scattering_3d(
        wavenumber,
        radius,
        num_terms,
        vec![radius],
        theta,
    )
    .pressure;
    weighted_relative_l2_error(computed, &reference, &weights)
}
