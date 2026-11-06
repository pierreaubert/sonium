//! Export original equations and fields for a bounded spatial-coupling comparison.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use serde_json::{Value, json};
use sonium_fem::mesh::Mesh;
use sonium_sim_speaker_modeling::{
    axisymmetric_linear::{AxisymmetricLinearConfig, AxisymmetricLinearModel},
    resolved_acoustics::{ResolvedAcousticConfig, ResolvedAcousticModel},
    spatial_coupling::{Motion, System, trace::Mortar},
};
use std::{error::Error, fs, path::PathBuf};

fn pair(z: C) -> [f64; 2] {
    [z.re, z.im]
}
fn mesh(m: &Mesh) -> Value {
    json!({"nodes": m.nodes.iter().map(|p| [p.x,p.y,p.z]).collect::<Vec<_>>(),
        "elements": m.elements.iter().map(|e| json!({"nodes":e.nodes,"marker":e.marker})).collect::<Vec<_>>(),
        "boundaries": m.boundaries.iter().map(|e| json!({"nodes":e.nodes,"marker":e.marker})).collect::<Vec<_>>()})
}
fn map(m: &Mortar) -> Value {
    json!({"source_nodes":m.source().nodes(),"source_radii_m":m.source().radii_m(),
        "source_axial_m":m.source().axial_position_m(),
        "target_nodes":m.target().nodes(),"target_radii_m":m.target().radii_m(),
        "target_axial_m":m.target().axial_position_m(),"entries":m.entries(),"area_m2":m.mapped_area_m2()})
}
fn main() -> Result<(), Box<dyn Error>> {
    let output = PathBuf::from(std::env::args().nth(1).ok_or("Output directory required")?);
    fs::create_dir_all(&output)?;
    let source = AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
        magnetic_radial_cells: 4,
        magnetic_axial_cells: 4,
        structural_radial_cells: 7,
        structural_axial_cells: 2,
        acoustic_axial_cells: 2,
        ..Default::default()
    })?;
    fs::write(
        output.join("source.json"),
        serde_json::to_vec(
            &json!({"config":format!("{:?}",source.config),"density_kg_per_m3":source.config.fluid_density_kg_per_m3,"speed_of_sound_m_per_s":source.config.sound_speed_m_per_s,"structural_mesh":mesh(&source.structural_mesh)}),
        )?,
    )?;
    let mut summaries = Vec::new();
    // Two modest grids are a sensitivity observation, not a convergence ladder.
    for (cells, pml) in [(4, 12), (6, 24)] {
        let mut config = ResolvedAcousticConfig {
            diaphragm_radius_m: source.config.diaphragm_radius_m,
            cells_per_physical_interval: cells,
            pml_cells: pml,
            radial_pml_thickness_m: 0.2,
            upper_pml_thickness_m: 0.2,
            lower_pml_thickness_m: 0.2,
            ..Default::default()
        };
        config.fluid.density = source.config.fluid_density_kg_per_m3;
        config.fluid.speed_of_sound = source.config.sound_speed_m_per_s;
        config.configure_pml_for_sweep(100., 1e-6)?;
        let fluid = ResolvedAcousticModel::build(config)?;
        fs::write(
            output.join(format!("mesh-{cells}-{pml}.json")),
            serde_json::to_vec(
                &json!({"config":format!("{:?}",fluid.config),"mesh":mesh(&fluid.mesh),"fingerprint":fluid.mesh_fingerprint()}),
            )?,
        )?;
        for frequency in [100., 250.] {
            for motion in [Motion::DistributedP1, Motion::FaceAverage] {
                let system = System::assemble(&source, &fluid, frequency, C::new(1., 0.), motion)?;
                let solution = system.solve()?;
                let acoustic = system.acoustics(&fluid, &solution)?;
                let name = format!("{cells}-{pml}-{frequency}-{motion:?}");
                let summary = json!({"name":name,"frequency_hz":frequency,"motion":motion,
                    "physical_cells":cells,"pml_cells":pml,"fluid_dofs":system.fluid_dofs(),"solid_dofs":system.solid_dofs(),
                    "residuals":solution.residuals,"work":solution.interface_work,
                    "current_rms_a":pair(solution.current_rms_a),"electrical_input_w":solution.electrical_input_power_w,
                    "electrical_loss_w":solution.electrical_loss_w,"solid_loss_w":solution.solid_loss_w,
                    "acoustic_input_w":solution.acoustic_input_power_w,"electrical_power_residual_w":solution.power_residual_w,
                    "refinement_steps":solution.refinement_steps,"acoustics":acoustic});
                let matrix = system.matrix();
                let mut x = solution.pressure_rms_pa.clone();
                x.extend(solution.displacement_rz_m.iter().flatten().copied());
                x.push(solution.current_rms_a);
                fs::write(
                    output.join(format!("{name}.json")),
                    serde_json::to_vec(&json!({
                        "summary":summary,"front":map(system.front()),"rear":map(system.rear()),
                        "matrix":{"rows":matrix.num_rows,"row_ptrs":matrix.row_ptrs,"col_indices":matrix.col_indices,"values":matrix.values.iter().map(|v|pair(*v)).collect::<Vec<_>>()},
                        "rhs":system.rhs().iter().map(|v|pair(*v)).collect::<Vec<_>>(),
                        "x":x.iter().map(|v|pair(*v)).collect::<Vec<_>>(),
                        "velocity_rz_m_per_s":solution.velocity_rz_m_per_s.iter().map(|v|[pair(v[0]),pair(v[1])]).collect::<Vec<_>>(),
                        "opposing_force_z_n":solution.opposing_force_z_n.iter().map(|v|pair(*v)).collect::<Vec<_>>()
                    }))?,
                )?;
                summaries.push(summary);
            }
        }
    }
    fs::write(
        output.join("summary.json"),
        serde_json::to_vec_pretty(&json!({"schema":1,
        "scope":"Headless planar two-face spatial reference. Production integration, convergence and measured L150 validation remain open.",
        "cases":summaries}))?,
    )?;
    Ok(())
}
