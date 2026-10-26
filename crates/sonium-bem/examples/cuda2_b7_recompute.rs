//! Bound the time/memory tradeoff of repeated direct quadrature versus materialization.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::hmatrix::apply_tbem_stabilized_exact;
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::PhysicsParams;
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rows = Vec::new();
    for subdivision in [1, 2] {
        let mut mesh = generate_icosphere_mesh(1.0, subdivision);
        for (i, element) in mesh.elements.iter_mut().enumerate() {
            element.dof_addresses = vec![i];
        }
        let n = mesh.elements.len();
        let mut hash = Sha256::new();
        for point in &mesh.nodes {
            for coordinate in point {
                hash.update(coordinate.to_le_bytes());
            }
        }
        for element in &mesh.elements {
            for &node in &element.connectivity {
                hash.update((node as u64).to_le_bytes());
            }
        }
        let geometry_hash = format!("{:x}", hash.finalize());
        for k in [0.5, 5.0] {
            let physics = PhysicsParams::try_new(
                k * 343.0 / (2.0 * std::f64::consts::PI),
                343.0,
                1.21,
                false,
            )?;
            let x: Vec<_> = (0..n)
                .map(|i| Complex64::new((i as f64).sin(), (0.7 * i as f64).cos()))
                .collect();
            let start = Instant::now();
            let matrix =
                build_tbem_system_stabilized(&mesh.elements, &mesh.nodes, &physics, 1.0, 0.2)
                    .matrix;
            let setup_ms = start.elapsed().as_secs_f64() * 1e3;
            let materialized = || -> Vec<Complex64> {
                (0..n)
                    .map(|i| (0..n).map(|j| matrix[[i, j]] * x[j]).sum())
                    .collect()
            };
            let reference =
                apply_tbem_stabilized_exact(&mesh.elements, &mesh.nodes, &physics, 1.0, 0.2, &x)?;
            let observed = materialized();
            let error = observed
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt()
                / reference.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            assert!(error < 1e-10, "materialization parity {error}");
            let mut samples = Vec::new();
            for round in 0..3 {
                for sample in 0..10 {
                    for order in 0..2 {
                        let retained = (round + sample + order) % 2 == 0;
                        let start = Instant::now();
                        let result = if retained {
                            materialized()
                        } else {
                            apply_tbem_stabilized_exact(
                                &mesh.elements,
                                &mesh.nodes,
                                &physics,
                                1.0,
                                0.2,
                                &x,
                            )?
                        };
                        black_box(result);
                        samples.push(json!({"round":round,"sample":sample,"arm":if retained {"materialized"} else {"recompute"},"ms":start.elapsed().as_secs_f64()*1e3}));
                    }
                }
            }
            rows.push(json!({"N":n,"kD":2.0*k,"geometry_hash":geometry_hash,"setup_ms":setup_ms,
                "materialized_matrix_bytes":16*n*n,"relative_action_error":error,"samples":samples,
                "reference_scope":"same complete production quadrature; execution tradeoff, no independent physical field claim"}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.recompute/v1","task":"B1/B7","backend":"CPU","dtype":"c64","basis":"constant Tri3","beta_scale":0.2,"rows":rows,
        "scope":"Actual production O(N^2) integral recomputation versus retained matrix; does not benchmark a new CUDA tiled matrix-free kernel",
        "missing_metrics":{"peak_host_bytes":"not instrumented; explicit dense bytes reported","field_error":"operator execution comparison","gpu_overlap":"CPU-only experiment"}})
        )?
    );
    Ok(())
}
