//! Physical rigid, soft and impedance sphere fields at valid exterior radii.
// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use serde_json::json;
    use sonium_bem::core::bem_solver::BemSolutionRepresentation;
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::CudaBemPreparedFieldWorkspace;
    use sonium_bem::core::types::BoundaryCondition;
    use sonium_bem::core::{
        AssemblyMethod, BemProblem, BemSolver, BoundaryConditionType, SolverMethod,
    };
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_wave::analytical::{
        try_impedance_sphere_scattering_3d, try_soft_sphere_scattering_3d, try_sphere_scattering_3d,
    };
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    let bc = args.get(1).map_or("impedance", String::as_str);
    let subdivision: usize = args.get(2).map_or("3", String::as_str).parse()?;
    if subdivision > 3 {
        return Err("bounded subdivision<=3".into());
    }
    let kind = match bc {
        "rigid" => BoundaryConditionType::Rigid,
        "soft" => BoundaryConditionType::Soft,
        "impedance" => BoundaryConditionType::Impedance,
        _ => return Err("rigid|soft|impedance".into()),
    };
    let radius = 0.2;
    let frequency = 0.5 * 343. / (2. * std::f64::consts::PI * radius);
    let mut problem = BemProblem::try_rigid_sphere_scattering(radius, frequency, 343., 1.21)?
        .with_boundary_condition(kind);
    problem.mesh = generate_icosphere_mesh(radius, subdivision);
    let h = problem
        .mesh
        .elements
        .iter()
        .map(|e| {
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|a| {
                            (problem.mesh.nodes[e.connectivity[i]][a]
                                - problem.mesh.nodes[e.connectivity[(i + 1) % 3]][a])
                                .powi(2)
                        })
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(0., f64::max)
        })
        .fold(0., f64::max);
    let ratios = [10., 1., 0.1, 0.01, 0.001];
    let radii: Vec<_> = ratios.iter().map(|d| radius + d * h).chain([2.4]).collect();
    let theta: Vec<_> = (0..9)
        .map(|i| 0.1 + i as f64 * (std::f64::consts::PI - 0.2) / 8.)
        .collect();
    let points: Vec<_> = radii
        .iter()
        .flat_map(|&r| theta.iter().map(move |&t| [r * t.sin(), 0., r * t.cos()]))
        .collect();
    let reference = |terms| match bc {
        "rigid" => try_sphere_scattering_3d(
            problem.physics.wave_number,
            radius,
            terms,
            radii.clone(),
            theta.clone(),
        ),
        "soft" => try_soft_sphere_scattering_3d(
            problem.physics.wave_number,
            radius,
            terms,
            radii.clone(),
            theta.clone(),
        ),
        _ => try_impedance_sphere_scattering_3d(
            problem.physics.wave_number,
            radius,
            terms,
            Complex64::new(1., 0.),
            radii.clone(),
            theta.clone(),
        ),
    };
    let a = reference(40)?;
    let b = reference(80)?;
    let norm = |z: &[Complex64]| z.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let reference_change = norm(
        &a.pressure
            .iter()
            .zip(&b.pressure)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm(&b.pressure);
    if reference_change > 1e-11 {
        return Err("sphere reference did not converge".into());
    }
    let started = Instant::now();
    let solution = BemSolver::new()
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_solver_method(SolverMethod::Direct)
        .with_tolerance(1e-10)
        .solve(&problem)?;
    let solve_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut elements = solution.elements.clone();
    let mut pressure = solution.surface_pressure.clone();
    if solution.representation == BemSolutionRepresentation::IndirectSingleLayer {
        for (e, &sigma) in elements.iter_mut().zip(&pressure) {
            e.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::new(
                -sigma.im / solution.physics.pressure_factor,
                sigma.re / solution.physics.pressure_factor,
            )]);
        }
        pressure.fill(Complex64::new(0., 0.));
    }
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        MemoryPoolConfig::with_cap(1 << 30),
    )?;
    let mut device_pressure = pool.try_alloc::<Complex64>(pressure.len())?;
    pool.backend()
        .try_copy_h2d(&pressure, device_pressure.raw_mut())?;
    let started = Instant::now();
    let mut field = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &elements,
        &solution.nodes,
        &points,
        &solution.physics,
        false,
        Default::default(),
        elements.len() * points.len(),
    )?;
    let setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let output =
        field.try_evaluate_scattered(pool.backend(), device_pressure.raw(), &solution.physics)?;
    let field_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut values = vec![Complex64::new(0., 0.); points.len()];
    pool.backend().try_copy_d2h(output, &mut values)?;
    fn triangle_distance(point: [f64; 3], v: [[f64; 3]; 3]) -> f64 {
        let subtract = |a: [f64; 3], b: [f64; 3]| std::array::from_fn::<_, 3, _>(|i| a[i] - b[i]);
        let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f64>();
        let a = subtract(v[1], v[0]);
        let b = subtract(v[2], v[0]);
        let q = subtract(point, v[0]);
        let aa = dot(a, a);
        let ab = dot(a, b);
        let bb = dot(b, b);
        let determinant = aa * bb - ab * ab;
        let u = (dot(q, a) * bb - dot(q, b) * ab) / determinant;
        let t = (dot(q, b) * aa - dot(q, a) * ab) / determinant;
        if u >= 0. && t >= 0. && u + t <= 1. {
            let projection = std::array::from_fn(|i| v[0][i] + u * a[i] + t * b[i]);
            return dot(subtract(point, projection), subtract(point, projection)).sqrt();
        }
        (0..3)
            .map(|edge| {
                let direction = subtract(v[(edge + 1) % 3], v[edge]);
                let offset = subtract(point, v[edge]);
                let t = (dot(offset, direction) / dot(direction, direction)).clamp(0., 1.);
                let delta = std::array::from_fn(|i| offset[i] - t * direction[i]);
                dot(delta, delta).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    }
    let mut rows = Vec::new();
    for (shell, &r) in radii.iter().enumerate() {
        let offset = shell * theta.len();
        let expected: Vec<_> = (0..theta.len())
            .map(|i| {
                b.pressure[offset + i]
                    - Complex64::from_polar(
                        1.,
                        solution.physics.wave_number * points[offset + i][2],
                    )
            })
            .collect();
        let errors: Vec<_> = (0..theta.len())
            .map(|i| values[offset + i] - expected[i])
            .collect();
        let relative = norm(&errors) / norm(&expected);
        let floor = expected.iter().map(|z| z.norm()).fold(0., f64::max) * 1e-6;
        let phase = (0..theta.len())
            .filter(|&i| expected[i].norm() > floor && values[offset + i].norm() > floor)
            .map(|i| (values[offset + i] * expected[i].conj()).arg().abs())
            .fold(0., f64::max);
        let distances: Vec<_> = (0..theta.len())
            .map(|i| {
                solution
                    .elements
                    .iter()
                    .map(|e| {
                        triangle_distance(
                            points[offset + i],
                            [
                                solution.nodes[e.connectivity[0]],
                                solution.nodes[e.connectivity[1]],
                                solution.nodes[e.connectivity[2]],
                            ],
                        )
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let minimum_facet_distance = distances.iter().copied().fold(f64::INFINITY, f64::min);
        let maximum_facet_distance = distances.iter().copied().fold(0., f64::max);
        rows.push(json!({"analytic_radial_offset_over_h":ratios.get(shell),"analytic_radial_offset":r-radius,"minimum_actual_facet_distance":minimum_facet_distance,"maximum_actual_facet_distance":maximum_facet_distance,"minimum_actual_facet_distance_over_h":minimum_facet_distance/h,"minimum_extra_clearance_from_faceting":minimum_facet_distance-(r-radius),"radius":r,"relative_scattered_pressure_error":relative,"physical_pass":relative<=1e-2,"max_absolute_error_pa":errors.iter().map(|z|z.norm()).fold(0.,f64::max),"max_phase_rad":phase}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.b6-sphere/v1","boundary":bc,"normalized_admittance":if bc=="impedance" {Some(1.)} else {None},"N":elements.len(),"ka":0.5,"h":h,"reference40_80_change":reference_change,"targets":"radial points strictly outside exact sphere, never facet-normal points inside analytic obstacle","solve_ms":solve_ms,"prepared_setup_ms":setup_ms,"field_ms":field_ms,"correction_pairs":field.correction_pairs(),"max_pair_leaves":field.maximum_pair_leaves(),"pool_bytes":pool.bytes_in_use(),"rows":rows,"scope":"discrete quadrature certified independently; physical rows include constant-trace and faceted-geometry errors; single diagnostic run only"})
        )?
    );
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("requires native --features cuda");
    std::process::exit(2);
}
