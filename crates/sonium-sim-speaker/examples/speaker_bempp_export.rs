//! Export the frozen CEA cabinet for an independent Bempp-cl comparison.

use serde_json::json;
use sonium_sim_speaker::cea2034_output::generate_eval_points;
use sonium_sim_speaker::mesh_gen::{MeshRegion, generate_loudspeaker_mesh};
#[path = "../qualification/frozen_cabinet.rs"]
mod frozen_cabinet;

use sonium_sim_speaker::simulation::{
    SolverConfig as SpeakerSolverConfig, try_run_simulation_with_config,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = frozen_cabinet::frozen_cabinet();
    let frequency = model.simulation.freq_start;
    let rho = model.simulation.air_density;
    let c = model.simulation.speed_of_sound;
    model.validate()?;

    let eval_points = generate_eval_points(model.baffle_center());

    let output = std::env::args_os().nth(1).ok_or("expected output path")?;
    let mesh = generate_loudspeaker_mesh(&model);
    let result = try_run_simulation_with_config(
        &model,
        &eval_points,
        &SpeakerSolverConfig {
            direct_threshold: 10_000,
            hmatrix_threshold: usize::MAX,
            ..SpeakerSolverConfig::default()
        },
    )?;
    let wall = model
        .materials
        .cabinet
        .try_outward_surface_admittance_at(frequency, rho, c)?;
    let regions: Vec<_> = mesh
        .region
        .iter()
        .map(|region| match region {
            MeshRegion::CabinetWall => "cabinet",
            MeshRegion::WooferAperture => "woofer",
            MeshRegion::TweeterAperture => "tweeter",
            _ => unreachable!("frozen cabinet fixture has only wall and two drivers"),
        })
        .collect();
    let complex_pressure_pa: Vec<_> = result
        .complex_pressure
        .row(0)
        .iter()
        .map(|pressure| [pressure.re, pressure.im])
        .collect();
    let payload = json!({
        "nodes": mesh.nodes, "connectivity": mesh.triangles, "regions": regions,
        "receiver_positions_m": eval_points, "frequency_hz": frequency,
        "air_density": rho, "speed_of_sound": c,
        "woofer_outward_peak_velocity_m_per_s": model.woofer.piston_velocity,
        "cabinet_outward_velocity_admittance": [wall.re, wall.im],
        "sonium_pressure_peak_pa": complex_pressure_pa, "sonium_spl_db": result.spl.row(0),
        "sonium_provenance": result.provenance,
    });
    std::fs::write(output, serde_json::to_vec_pretty(&payload)?)?;
    Ok(())
}
