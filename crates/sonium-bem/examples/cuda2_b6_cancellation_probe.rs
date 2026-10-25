//! Diagnose subtraction conditioning beyond the frozen near-field distance sweep.
// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use serde_json::json;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::{
        CudaBemPreparedFieldWorkspace, prepared::try_adaptive_field_coefficients,
    };
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        MemoryPoolConfig::with_cap(128 << 20),
    )?;
    let mut element = generate_icosphere_mesh(1., 0).elements.remove(0);
    element.connectivity = vec![0, 1, 2];
    element.dof_addresses = vec![0];
    element.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(0., 0.)]);
    let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let ratios = [1e-3, 1e-4, 1e-5, 1e-6];
    let points: Vec<_> = ratios
        .iter()
        .map(|d| [0.333333333333333, 0.333333333333333, d * 2.0_f64.sqrt()])
        .collect();
    let physics = PhysicsParams::new(0.5 * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &[element],
        &vertices,
        &points,
        &physics,
        true,
        Default::default(),
        4,
    )?;
    let mut pressure = pool.try_alloc::<Complex64>(1)?;
    pool.backend()
        .try_copy_h2d(&[Complex64::new(1., 0.)], pressure.raw_mut())?;
    let output = field.try_evaluate_scattered(pool.backend(), pressure.raw(), &physics)?;
    let mut actual = vec![Complex64::new(0., 0.); 16];
    pool.backend().try_copy_d2h(output, &mut actual)?;
    let mut rows = Vec::new();
    for (i, &point) in points.iter().enumerate() {
        let expected =
            try_adaptive_field_coefficients(vertices, point, 0.5, true, Default::default())?;
        let numerator = (0..3)
            .map(|axis| (actual[4 * i + 1 + axis] - expected.values[2 + 2 * axis]).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let denominator = (0..3)
            .map(|axis| expected.values[2 + 2 * axis].norm_sqr())
            .sum::<f64>()
            .sqrt();
        rows.push(json!({"d_over_h":ratios[i],"relative_gradient_disagreement_same_adaptive_rule":numerator/denominator,"normal_gradient_native":[actual[4*i+3].re,actual[4*i+3].im],"normal_gradient_cpu":[expected.values[6].re,expected.values[6].im],"leaves":expected.leaves}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"scope":"conditioning diagnostic beyond validated d/h>=.001; no timing or physical accuracy claim","rows":rows})
        )?
    );
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() {
    std::process::exit(2);
}
