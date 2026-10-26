//! Export bounded complete H-matrix operands for the vendor grouped-GEMM audit.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::hmatrix::{
    AcaVariant, LowRankFactors, LowRankPrecision, build_hmatrix_with_variant_precision_and_beta,
};
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::types::PhysicsParams;
use std::io::Write;
use std::time::Instant;
#[path = "cuda2_b2_support/mod.rs"]
#[expect(
    dead_code,
    reason = "Shared B2 fixtures also serve other bounded experiments"
)]
mod support;

fn integer(bytes: &mut Vec<u8>, value: usize) -> Result<(), Box<dyn std::error::Error>> {
    bytes.write_all(&u64::try_from(value)?.to_le_bytes())?;
    Ok(())
}
fn coefficients(bytes: &mut Vec<u8>, values: &[Complex64]) -> std::io::Result<()> {
    for z in values {
        bytes.write_all(&z.re.to_le_bytes())?;
        bytes.write_all(&z.im.to_le_bytes())?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let subdivision: usize = args.get(1).map_or("3", String::as_str).parse()?;
    let geometry = args.get(2).map_or("sphere", String::as_str);
    let path = args.get(3).ok_or("output path required")?;
    if subdivision > 3 || !["sphere", "ellipsoid"].contains(&geometry) {
        return Err("bounded sphere/ellipsoid subdivision<=3 required".into());
    }
    let (elements, nodes) = support::fixture(subdivision, geometry)?;
    let diameter = nodes
        .iter()
        .enumerate()
        .flat_map(|(i, a)| {
            nodes[i + 1..].iter().map(move |b| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
        .fold(0.0_f64, f64::max);
    let k = 10.0 / diameter;
    let physics =
        PhysicsParams::try_new(k * 343.0 / (2.0 * std::f64::consts::PI), 343.0, 1.21, false)?;
    let sign = PhysicsParams::optimal_formulation_sign(k);
    let started = Instant::now();
    let h = build_hmatrix_with_variant_precision_and_beta(
        &elements,
        &nodes,
        &support::clusters(&elements),
        &physics,
        1e-5,
        64,
        AcaVariant::Hca,
        LowRankPrecision::F64,
        sign,
        physics.burton_miller_beta_scaled(1.0),
    );
    let prepare_ms = started.elapsed().as_secs_f64() * 1e3;
    let direct = build_tbem_system_stabilized(&elements, &nodes, &physics, sign, 1.0).matrix;
    let mut probe_errors = Vec::new();
    for (name, x) in support::probes(elements.len()) {
        let expected = direct.matvec(&x);
        let observed = h.matvec_checked(&x)?;
        let error = support::relative(&expected, &observed);
        if !error.is_finite() || error > 1e-3 {
            return Err(format!("independent operator probe failed: {name} {error}").into());
        }
        probe_errors.push(json!({"name":name,"relative_error":error}));
    }
    let mut bytes = b"B7GRP001".to_vec();
    integer(&mut bytes, h.num_dofs)?;
    integer(&mut bytes, h.dense_blocks.len())?;
    integer(&mut bytes, h.low_rank_blocks.len())?;
    for b in &h.dense_blocks {
        let rows = &h.cluster_dof_indices[b.source_cluster];
        let cols = &h.cluster_dof_indices[b.field_cluster];
        for n in [0, rows.len(), cols.len(), 0] {
            integer(&mut bytes, n)?;
        }
        for &index in rows.iter().chain(cols) {
            integer(&mut bytes, index)?;
        }
        coefficients(&mut bytes, b.matrix.as_slice())?;
    }
    for b in &h.low_rank_blocks {
        let rows = &h.cluster_dof_indices[b.source_cluster];
        let cols = &h.cluster_dof_indices[b.field_cluster];
        let LowRankFactors::F64 { u, v } = &b.factors else {
            return Err("c64 factors required".into());
        };
        for n in [1, rows.len(), cols.len(), b.rank] {
            integer(&mut bytes, n)?;
        }
        for &index in rows.iter().chain(cols) {
            integer(&mut bytes, index)?;
        }
        coefficients(&mut bytes, u.as_slice())?;
        coefficients(&mut bytes, v.as_slice())?;
    }
    std::fs::write(path, &bytes)?;
    let mut geometry_hash = Sha256::new();
    for node in &nodes {
        for x in node {
            geometry_hash.update(x.to_le_bytes());
        }
    }
    for e in &elements {
        for &i in &e.connectivity {
            geometry_hash.update((i as u64).to_le_bytes());
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.grouped-export/v1","geometry":geometry,"geometry_hash":format!("{:x}",geometry_hash.finalize()),"N":h.num_dofs,"kD":10.0,"k":k,"diameter":diameter,"basis":"constant discontinuous Tri3","geometry_order":1,"formulation":"stabilized Burton-Miller beta_scale1","sign":sign,"prepare_ms":prepare_ms,"dense_blocks":h.dense_blocks.len(),"low_rank_blocks":h.low_rank_blocks.len(),"factor_and_dense_bytes":h.memory_bytes,"probes":probe_errors,"compression_budget":1e-3,"file_bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes)),"scope":"complete represented operator; independent corrected production TBEM probe certificate, no acoustic field promotion"})
        )?
    );
    Ok(())
}
