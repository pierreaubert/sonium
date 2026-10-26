//! Native receiver-heavy radiation from independently prescribed monopole velocity.
//!
//! This uses the public low-level velocity-driven solve session. It does not
//! reinterpret the public scattering API, which prepares its own boundary data.
// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use sonium_bem::core::assembly::tbem::CudaTbemSolveSession;
    use sonium_bem::core::mesh::element::{
        compute_element_area, compute_element_center, compute_element_normal,
    };
    use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
    use sonium_bem::core::postprocess::pressure::prepared::FieldQuadratureConfig;
    use sonium_bem::core::postprocess::pressure::{
        CudaBemFieldWorkspace, CudaBemPreparedFieldWorkspace,
    };
    use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    let geometry = args.get(1).map_or("sphere", String::as_str);
    let receivers: usize = args.get(2).map_or("512", String::as_str).parse()?;
    let mode = args.get(3).map_or("mixed", String::as_str);
    let smoke = args.get(4).is_some_and(|v| v == "smoke");
    if !["sphere", "enclosure"].contains(&geometry)
        || !["far", "mixed"].contains(&mode)
        || receivers == 0
        || receivers > 16384
    {
        return Err("bounded usage: sphere|enclosure receivers<=16384 far|mixed [smoke]".into());
    }
    let radius = 0.2;
    let k = 2.5;
    let physics = PhysicsParams::new(k * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let mut mesh = generate_icosphere_mesh(radius, 2);
    if geometry == "enclosure" {
        // Closed cuboid enclosure, 0.4 x 0.3 x 0.5 m, with planar faces,
        // edges and corners. The source lies strictly inside the excluded body.
        for p in &mut mesh.nodes {
            let maximum = p.iter().map(|x| x.abs()).fold(0., f64::max);
            for (axis, x) in p.iter_mut().enumerate() {
                *x *= [0.2, 0.15, 0.25][axis] / maximum;
            }
        }
    }
    let monopole = |point: [f64; 3]| {
        let r = point.iter().map(|v| v * v).sum::<f64>().sqrt();
        Complex64::from_polar(1. / (4. * std::f64::consts::PI * r), k * r)
    };
    for (i, e) in mesh.elements.iter_mut().enumerate() {
        e.area = compute_element_area(&mesh.nodes, &e.connectivity, e.element_type);
        e.center = compute_element_center(&mesh.nodes, &e.connectivity);
        e.normal = compute_element_normal(&mesh.nodes, &e.connectivity, e.element_type);
        e.node_normals = vec![e.normal; 3];
        e.dof_addresses = vec![i];
        let r = e.center.iter().map(|v| v * v).sum::<f64>().sqrt();
        let projection = (0..3)
            .map(|axis| e.center[axis] * e.normal[axis] / r)
            .sum::<f64>();
        let derivative = monopole(e.center) * Complex64::new(-1. / r, k) * projection;
        e.boundary_condition = BoundaryCondition::Velocity(vec![
            derivative / Complex64::new(0., physics.pressure_factor),
        ]);
    }
    let mut points = Vec::with_capacity(receivers);
    let mut near = Vec::with_capacity(receivers);
    for i in 0..receivers {
        let e = &mesh.elements[(i / 4) % mesh.elements.len()];
        let h = (0..3)
            .map(|j| {
                (0..3)
                    .map(|axis| {
                        (mesh.nodes[e.connectivity[j]][axis]
                            - mesh.nodes[e.connectivity[(j + 1) % 3]][axis])
                            .powi(2)
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0., f64::max);
        let is_near = mode == "mixed" && i % 4 == 0;
        let point = if is_near && geometry == "enclosure" {
            let u = (((i as f64 + 0.5) * 0.6180339887498949).fract()).sqrt();
            let v = ((i as f64 + 0.5) * 0.4142135623730951).fract();
            let weights = [1. - u, u * (1. - v), u * v];
            std::array::from_fn(|axis| {
                (0..3)
                    .map(|j| weights[j] * mesh.nodes[e.connectivity[j]][axis])
                    .sum::<f64>()
                    + 0.1 * h * e.normal[axis]
            })
        } else {
            // Unique Fibonacci directions cover the sphere even when receiver
            // count exceeds panel count. Analytic near radii stay outside the
            // exact sphere as well as its inscribed faceted approximation.
            let z = 1. - 2. * (i as f64 + 0.5) / receivers as f64;
            let azimuth = i as f64 * std::f64::consts::PI * (3. - 5.0_f64.sqrt());
            let xy = (1. - z * z).sqrt();
            let target_radius = if is_near { radius + 0.1 * h } else { 2.4 };
            [
                target_radius * xy * azimuth.cos(),
                target_radius * xy * azimuth.sin(),
                target_radius * z,
            ]
        };
        points.push(point);
        near.push(is_near);
    }
    let mut geometry_digest = Sha256::new();
    for point in &mesh.nodes {
        for coordinate in point {
            geometry_digest.update(coordinate.to_le_bytes());
        }
    }
    for element in &mesh.elements {
        for &index in &element.connectivity {
            geometry_digest.update((index as u64).to_le_bytes());
        }
    }
    let geometry_hash = format!("{:x}", geometry_digest.finalize());
    let expected: Vec<_> = points.iter().copied().map(monopole).collect();
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        MemoryPoolConfig::with_cap(2 << 30),
    )?;
    let backend = pool.backend();
    let started = Instant::now();
    let mut solve = CudaTbemSolveSession::new(&mesh.elements, &mesh.nodes, &physics, backend)?;
    let solve_setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let mut legacy = CudaBemFieldWorkspace::try_new(&pool, &mesh.elements, &mesh.nodes, &points)?;
    let legacy_setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let baseline_bytes = pool.bytes_in_use();
    let started = Instant::now();
    let mut prepared = CudaBemPreparedFieldWorkspace::try_new(
        &pool,
        &mesh.elements,
        &mesh.nodes,
        &points,
        &physics,
        false,
        FieldQuadratureConfig::default(),
        receivers * mesh.elements.len(),
    )?;
    let prepared_setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let prepared_bytes = pool.bytes_in_use() - baseline_bytes;
    let source = pool.try_alloc::<f64>(0)?;
    let beta = physics.burton_miller_beta_scaled(0.2);
    let mut measure = |candidate: bool,
                       round: usize,
                       sample: usize|
     -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let start_stats = backend.begin_runtime_stats();
        let total = Instant::now();
        let report = solve.solve(&mesh.elements, &mesh.nodes, &physics, beta, backend, 1e-9)?;
        let solve_ms = total.elapsed().as_secs_f64() * 1000.;
        let field = Instant::now();
        let pressure = solve.solution().ok_or("solve did not publish pressure")?;
        let output = if candidate {
            prepared.try_evaluate_scattered(backend, pressure, &physics)?
        } else {
            legacy.try_evaluate(backend, pressure, &physics, source.raw(), 0)?
        };
        let field_ms = field.elapsed().as_secs_f64() * 1000.;
        let mut values = vec![Complex64::new(0., 0.); receivers];
        let download = Instant::now();
        backend.try_copy_d2h(output, &mut values)?;
        let download_ms = download.elapsed().as_secs_f64() * 1000.;
        let total_ms = total.elapsed().as_secs_f64() * 1000.;
        let stats = backend.runtime_stats_since(start_stats);
        let error = |selection: Option<bool>| {
            let mut numerator = 0.;
            let mut denominator = 0.;
            for i in 0..receivers {
                if selection.is_some_and(|v| v != near[i]) {
                    continue;
                }
                numerator += (values[i] - expected[i]).norm_sqr();
                denominator += expected[i].norm_sqr();
            }
            if denominator == 0. {
                None
            } else {
                Some((numerator / denominator).sqrt())
            }
        };
        let near_error = error(Some(true));
        let far_error = error(Some(false));
        let physical_pass = [near_error, far_error]
            .into_iter()
            .flatten()
            .all(|v| v <= 1e-2);
        let floor = expected.iter().map(|z| z.norm()).fold(0., f64::max) * 1e-6;
        let phase = values
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.norm() > floor && b.norm() > floor)
            .map(|(a, b)| (*a * b.conj()).arg().abs())
            .fold(0., f64::max);
        Ok(
            json!({"arm":if candidate {"prepared"} else {"legacy7"},"round":round,"sample":sample,"solve_ms":solve_ms,"field_ms":field_ms,"download_ms":download_ms,"total_ms":total_ms,"relative_residual":report.relative_residual,"factorization_reused":report.factorization_reused,"physical_error":error(None),"near_error":near_error,"far_error":far_error,"physical_pass":physical_pass,"max_phase_rad":phase,"phase_amplitude_floor_pa":floor,"allocations":stats.allocation_operations,"h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes,"launches":stats.kernel_launches,"syncs":stats.synchronization_calls,"live_device_bytes":stats.live_allocation_bytes}),
        )
    };
    let cold = vec![measure(false, 0, 0)?, measure(true, 0, 0)?];
    let qualified = cold.iter().all(|v| v["physical_pass"] == true);
    let mut rows = Vec::new();
    if !smoke && qualified {
        for round in 0..3 {
            for sample in 0..10 {
                for order in 0..2 {
                    rows.push(measure((round + sample + order) % 2 == 1, round, sample)?);
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.b6-receiver-workflow/v1","geometry":geometry,"geometry_hash":geometry_hash,"unique_receivers":true,"source":"outgoing monopole at origin, prescribed centroid normal velocity, zero incident","N":mesh.elements.len(),"receivers":receivers,"mode":mode,"k":k,"field_target":1e-2,"integral_target":1e-6,"solve_setup_ms":solve_setup_ms,"legacy_setup_ms":legacy_setup_ms,"prepared_setup_ms":prepared_setup_ms,"legacy_pool_bytes":baseline_bytes,"prepared_additional_pool_bytes":prepared_bytes,"correction_pairs":prepared.correction_pairs(),"maximum_pair_leaves":prepared.maximum_pair_leaves(),"cold":cold,"warm":rows,"both_arms_physically_qualified":qualified,"comparison":"same native velocity-driven TBEM solve, certified residual, resident pressure handoff, native requested pressure, output download","no_dispatch_change":true,"smoke":smoke})
        )?
    );
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("requires native --features cuda");
    std::process::exit(2);
}
