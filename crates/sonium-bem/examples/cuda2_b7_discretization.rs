//! Bounded production collocation/Galerkin study against converged sphere Mie fields.
//!
//! One case per process: subdivision, rigid/soft, constant/linear/quadratic,
//! and ka. Timings are diagnostic single trials, never promotion evidence.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_bem::core::mesh::element::{
    compute_element_area, compute_element_center, compute_element_normal,
};
use sonium_bem::core::mesh::generators::{
    generate_cubed_sphere_quad_mesh, generate_icosphere_mesh,
};
use sonium_bem::core::{
    AssemblyMethod, BasisOrder, BemProblem, BemSolver, BoundaryConditionType, IncidentField,
    SolverMethod,
};
use sonium_wave::analytical::{try_soft_sphere_scattering_3d, try_sphere_scattering_3d};
use std::time::Instant;

fn norm(values: &[Complex64]) -> f64 {
    values.iter().fold(0.0, |value, z| value.hypot(z.norm()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let subdivision: usize = args.get(1).map_or("1", String::as_str).parse()?;
    let boundary = args.get(2).map_or("rigid", String::as_str);
    let basis = args.get(3).map_or("constant", String::as_str);
    let ka: f64 = args.get(4).map_or("0.5", String::as_str).parse()?;
    let geometry = args.get(5).map_or("sphere", String::as_str);
    let quad = geometry == "quad";
    let nonsmooth = match geometry {
        "quad" => false,
        "sphere" => false,
        "nonsmooth" if boundary == "soft" => true,
        _ => return Err("geometry must be sphere, quad, or soft-boundary nonsmooth".into()),
    };
    if subdivision > 3 || !ka.is_finite() || ka <= 0.0 {
        return Err("bounded study requires subdivision<=3 and finite positive ka".into());
    }
    let radius = 0.2;
    let frequency = ka * 343.0 / (2.0 * std::f64::consts::PI * radius);
    let bc = match boundary {
        "rigid" => BoundaryConditionType::Rigid,
        "soft" => BoundaryConditionType::Soft,
        _ => return Err("boundary must be rigid or soft".into()),
    };
    let mut problem = BemProblem::try_rigid_sphere_scattering(radius, frequency, 343.0, 1.21)?
        .with_boundary_condition(bc);
    problem.mesh = if quad {
        generate_cubed_sphere_quad_mesh(radius, subdivision.max(1))
    } else {
        generate_icosphere_mesh(radius, subdivision)
    };
    if nonsmooth {
        // Project radially to an infinity-norm cube. The resulting closed
        // polyhedron has edges/corners and contains the source at the origin.
        for point in &mut problem.mesh.nodes {
            let maximum = point.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            for coordinate in point {
                *coordinate *= radius / maximum;
            }
        }
        for element in &mut problem.mesh.elements {
            element.area = compute_element_area(
                &problem.mesh.nodes,
                &element.connectivity,
                element.element_type,
            );
            element.center = compute_element_center(&problem.mesh.nodes, &element.connectivity);
            element.normal = compute_element_normal(
                &problem.mesh.nodes,
                &element.connectivity,
                element.element_type,
            );
            element.node_normals = vec![element.normal; element.connectivity.len()];
        }
        problem.incident_field = IncidentField::point_source([0.0, 0.0, 0.0], 1.0);
    }
    problem.validate()?;
    let solver = BemSolver::new()
        .with_solver_method(SolverMethod::Direct)
        .with_assembly_method(AssemblyMethod::Tbem)
        .with_tolerance(1e-10);
    let solver = match basis {
        "constant" => solver.with_basis_order(BasisOrder::Constant),
        "linear" => solver.with_continuous_linear(),
        "quadratic" => solver.with_continuous_quadratic(),
        _ => return Err("basis must be constant, linear or quadratic".into()),
    };
    let mut geometry_digest = Sha256::new();
    geometry_digest.update(geometry.as_bytes());
    geometry_digest.update(b"/coordinates-and-connectivity/v2");
    for point in &problem.mesh.nodes {
        for coordinate in point {
            geometry_digest.update(coordinate.to_le_bytes());
        }
    }
    for element in &problem.mesh.elements {
        geometry_digest.update((element.connectivity.len() as u64).to_le_bytes());
        for &index in &element.connectivity {
            geometry_digest.update((index as u64).to_le_bytes());
        }
    }
    let geometry_hash = format!("{:x}", geometry_digest.finalize());
    let theta: Vec<f64> = (0..19)
        .map(|i| 0.05 + i as f64 * (std::f64::consts::PI - 0.1) / 18.0)
        .collect();
    let receiver_radius = 2.4;
    let points: Vec<_> = theta
        .iter()
        .map(|t| [receiver_radius * t.sin(), 0.0, receiver_radius * t.cos()])
        .collect();
    let reference = |terms| {
        let f = if bc == BoundaryConditionType::Soft {
            try_soft_sphere_scattering_3d
        } else {
            try_sphere_scattering_3d
        };
        f(
            problem.physics.wave_number,
            radius,
            terms,
            vec![receiver_radius],
            theta.clone(),
        )
    };
    let (expected, reference_change, reference_name) = if nonsmooth {
        // For a source inside the excluded obstacle, -G is outgoing and has
        // exactly the prescribed Dirichlet trace. Exterior uniqueness gives
        // p_scattered=-G and p_total=0 for any enclosing closed geometry.
        let expected: Vec<_> = points
            .iter()
            .map(|point| {
                let distance = point[0].hypot(point[1]).hypot(point[2]);
                -Complex64::from_polar(
                    1.0 / (4.0 * std::f64::consts::PI * distance),
                    problem.physics.wave_number * distance,
                )
            })
            .collect();
        (
            expected,
            None,
            "manufactured outgoing Dirichlet -G from enclosed origin source; total field zero",
        )
    } else {
        let fine = reference(80)?;
        let coarse = reference(40)?;
        let change = norm(
            &fine
                .pressure
                .iter()
                .zip(&coarse.pressure)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm(&fine.pressure);
        if !change.is_finite() || change > 1e-11 {
            return Err("independent Mie series did not converge".into());
        }
        let expected = fine
            .pressure
            .iter()
            .zip(&points)
            .map(|(total, p)| {
                *total - Complex64::from_polar(1.0, problem.physics.wave_number * p[2])
            })
            .collect();
        (
            expected,
            Some(change),
            "independent rigid/soft sphere Mie series, terms40 and80",
        )
    };
    let diameter = 2.0
        * problem
            .mesh
            .nodes
            .iter()
            .map(|p| p[0].hypot(p[1]).hypot(p[2]))
            .fold(0.0_f64, f64::max);
    // Sample the actual mapped surface, keeping geometry error separate from
    // field error. Bilinear Quad4 panels can be nonplanar; radial nodal normals
    // do not project their mapped coordinates onto the analytic sphere.
    let mut geometry_radial_error = 0.0_f64;
    let mut warped_panels = 0;
    if !nonsmooth {
        for element in &problem.mesh.elements {
            for (u, v) in [(0.0_f64, 0.0_f64), (0.3, 0.2), (-0.3, -0.2)] {
                let (u, v) = if quad { (u, v) } else { (u.abs(), v.abs()) };
                let point = element.local_to_global(u, v, &problem.mesh.nodes);
                geometry_radial_error = geometry_radial_error
                    .max((point[0].hypot(point[1]).hypot(point[2]) / radius - 1.0).abs());
            }
            if quad {
                let a = problem.mesh.nodes[element.connectivity[0]];
                let d = problem.mesh.nodes[element.connectivity[3]];
                let distance = (0..3)
                    .map(|axis| (d[axis] - a[axis]) * element.normal[axis])
                    .sum::<f64>()
                    .abs();
                warped_panels += usize::from(distance > radius * 1e-10);
            }
        }
    }
    let started = Instant::now();
    let result = solver.solve(&problem);
    let solve_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut output = json!({
        "schema":"sonium.cuda2-bem.discretization/v1", "geometry":if nonsmooth {"closed nonsmooth cube projection"} else if quad {"bilinear mapped cubed sphere Quad4"} else {"faceted icosphere"},
        "geometry_hash":geometry_hash,"panels":problem.mesh.elements.len(),
        "geometry_order":1,"geometry_mapping":if quad {"bilinear tensor product, including nonplanar panels"} else {"affine triangles"},
        "sampled_relative_geometry_radial_error":if nonsmooth {None} else {Some(geometry_radial_error)},"warped_quad_panels":warped_panels,
        "subdivision":subdivision,"boundary":boundary,"basis":basis,
        "continuity":if basis=="constant" {"discontinuous"} else {"continuous"},
        "formulation":if bc==BoundaryConditionType::Soft && basis!="constant" {
            "production indirect single-layer Galerkin"
        } else if bc==BoundaryConditionType::Soft {
            "production indirect single-layer constant collocation"
        } else {"production direct Burton-Miller collocation"},
        "backend":"CPU","dtype":"c64","ka":ka,"kD":problem.physics.wave_number*diameter,
        "diameter":diameter,"diameter_definition":"twice maximum radius; fixture is centrally symmetric",
        "solve_ms":solve_ms,"field_target":1e-2,"reference_40_80_change":reference_change,
        "reference":reference_name,
        "source":if nonsmooth {"unit Green source at excluded origin; manufactured boundary forcing"} else {"unit plane wave +z"},
        "timing_scope":"single diagnostic assembly+preconditioner/factor+solve; field timed separately",
        "decision":"study_only_no_default_or_discretization_promotion"
    });
    match result {
        Err(error) => {
            output["solve_error"] = json!(format!("{error:?}"));
            output["physical_accuracy_pass"] = json!(false);
        }
        Ok(solution) => {
            output["N"] = json!(solution.num_dofs());
            let started = Instant::now();
            let fields = solution.evaluate_pressure_field_checked(&points)?;
            output["field_ms"] = json!(started.elapsed().as_secs_f64() * 1e3);
            let actual: Vec<_> = fields.iter().map(|p| p.p_scattered).collect();
            let errors: Vec<_> = actual.iter().zip(&expected).map(|(a, b)| a - b).collect();
            let relative = norm(&errors) / norm(&expected);
            let absolute = errors.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
            let amplitude_floor = expected.iter().map(|z| z.norm()).fold(0.0_f64, f64::max) * 1e-6;
            let phase = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.norm() > amplitude_floor && b.norm() > amplitude_floor)
                .map(|(a, b)| (*a * b.conj()).arg().abs())
                .fold(0.0_f64, f64::max);
            output["field_relative_l2_error"] = json!(relative);
            output["field_max_absolute_error_pa"] = json!(absolute);
            output["phase_amplitude_floor_pa"] = json!(amplitude_floor);
            output["max_phase_error_rad_above_floor"] = json!(phase);
            output["physical_accuracy_pass"] = json!(relative.is_finite() && relative <= 1e-2);
            if nonsmooth {
                output["max_total_pressure_pa_reference_zero"] = json!(
                    fields
                        .iter()
                        .map(|p| p.p_total.norm())
                        .fold(0.0_f64, f64::max)
                );
            }
            output["complex_scattered_field"] = json!(actual);
            output["complex_reference_field"] = json!(expected);
            output["dense_matrix_bytes"] = json!(
                solution
                    .num_dofs()
                    .checked_mul(solution.num_dofs())
                    .and_then(|n| n.checked_mul(16))
            );
        }
    }
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
