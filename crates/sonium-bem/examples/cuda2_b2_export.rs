//! Export actual HCA factors for the benchmark-only scaled-c32 CUDA study.
// Rust guideline compliant 2026-02-21
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::hmatrix::{
    AcaVariant, LowRankFactors, LowRankPrecision, build_hmatrix_with_variant_precision_and_beta,
};
use sonium_bem::core::types::PhysicsParams;
#[path = "cuda2_b2_support/mod.rs"]
#[allow(
    dead_code,
    reason = "shared fixtures also serve the other B2 experiments"
)]
mod support;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (elements, nodes) = support::fixture(3, "sphere")?;
    let c = support::clusters(&elements);
    let k = 5.;
    let p = PhysicsParams::new(k * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let h = build_hmatrix_with_variant_precision_and_beta(
        &elements,
        &nodes,
        &c,
        &p,
        1e-5,
        64,
        AcaVariant::Hca,
        LowRankPrecision::F64,
        PhysicsParams::optimal_formulation_sign(k),
        p.burton_miller_beta_scaled(1.),
    );
    let mut blocks = h
        .low_rank_blocks
        .iter()
        .filter(|b| b.rank > 0)
        .collect::<Vec<_>>();
    blocks.sort_by_key(|b| std::cmp::Reverse(b.rank));
    blocks.truncate(256);
    let mut bytes = b"B2MIXED1".to_vec();
    bytes.extend((blocks.len() as u64).to_le_bytes());
    let mut ranks = Vec::new();
    for b in &blocks {
        let LowRankFactors::F64 { u, v } = &b.factors else {
            return Err("c64 export required".into());
        };
        for n in [u.nrows(), v.nrows(), b.rank] {
            bytes.extend((n as u64).to_le_bytes());
        }
        for z in u.as_slice().iter().chain(v.as_slice()) {
            bytes.extend(z.re.to_le_bytes());
            bytes.extend(z.im.to_le_bytes());
        }
        ranks.push(b.rank);
    }
    let path = std::env::var("SONIUM_B2_FACTOR_FILE")?;
    std::fs::write(&path, &bytes)?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.factor-export/v1","N":elements.len(),"geometry":"sphere","kD":10.,"basis":"constant Tri3","blocks":blocks.len(),"ranks":ranks,"file":path,"file_bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes)),"scope":"largest256 accepted HCA blocks; benchmark-only local block actions, not an assembled physical solve"})
        )?
    );
    Ok(())
}
