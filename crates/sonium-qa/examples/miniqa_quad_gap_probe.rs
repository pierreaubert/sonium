//! Export finite-gap quad contact responses for independent source controls.
//!
//! Reads a JSON array of contact geometries from stdin. This evaluates only
//! the shared contact operator and supplies no complete-case qualification.

// Rust guideline compliant 2026-02-21
use serde::Deserialize;
use sonium_fem::physics::solid::contact::{
    gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
};

#[derive(Deserialize)]
struct Probe {
    master: [[f64; 3]; 4],
    secondary: [f64; 3],
    gap: f64,
    stiffness: f64,
    #[serde(default)]
    master_velocity: [[f64; 3]; 4],
    #[serde(default)]
    secondary_velocity: [f64; 3],
    #[serde(default)]
    secondary_mass: f64,
    #[serde(default)]
    damping: [f64; 4],
}

fn main() -> Result<(), String> {
    let input = std::io::read_to_string(std::io::stdin()).map_err(|e| e.to_string())?;
    let probes: Vec<Probe> = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let mut responses = Vec::with_capacity(probes.len());
    for probe in probes {
        let response = quad_gap_response(
            probe.master,
            probe.master_velocity,
            probe.secondary,
            probe.secondary_velocity,
            probe.secondary_mass,
            probe.stiffness,
            probe.gap,
            GapContactDamping {
                normal_ratio: probe.damping[0],
                quadratic_ratio: probe.damping[1],
                tangential_ratio: probe.damping[2],
                friction: probe.damping[3],
            },
        )?;
        responses.push(response.map(|r| {
            serde_json::json!({
                "overlap": r.overlap,
                "secondary_force": r.secondary_force,
                "master_forces": r.master_forces,
                "elastic_force": r.response.elastic.force,
                "tangent": r.response.elastic.tangent,
                "energy": r.response.elastic.energy,
            })
        }));
    }
    println!(
        "{}",
        serde_json::to_string(&responses).map_err(|e| e.to_string())?
    );
    Ok(())
}
