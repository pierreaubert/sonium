//! Retain original matched-continuum P1/P2 resolved coupled equations and fields.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use serde_json::{Value, json};
use sonium_fem::{
    assembly::TripletMatrix,
    basis::PolynomialDegree,
    mesh::Mesh,
    spaces::{FunctionSpace, H1Space},
};
use sonium_sim_speaker_modeling::{
    axisymmetric_linear::{AxisymmetricLinearConfig, AxisymmetricLinearModel},
    resolved_acoustics::{ResolvedAcousticConfig, ResolvedAcousticModel},
    spatial_coupling::{Motion, System, source::Source, trace::Mortar},
};
use std::{
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
};
fn pair(z: C) -> [f64; 2] {
    [z.re, z.im]
}
fn triplet(a: &TripletMatrix<f64>) -> Value {
    json!({"rows":a.num_rows,"cols":a.num_cols,"row_indices":a.rows,"col_indices":a.cols,"values":a.values})
}
fn mesh(m: &Mesh) -> Value {
    json!({"nodes":m.nodes.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>(),
    "elements":m.elements.iter().map(|e|json!({"nodes":e.nodes,"marker":e.marker})).collect::<Vec<_>>(),
    "boundaries":m.boundaries.iter().map(|e|json!({"nodes":e.nodes,"marker":e.marker})).collect::<Vec<_>>()})
}
fn map(m: &Mortar) -> Value {
    json!({"source_degree":m.source().degree(),"source_dofs":m.source().nodes(),
    "source_radii_m":m.source().radii_m(),"source_axial_m":m.source().axial_position_m(),"source_dof_count":m.source().mesh_node_count(),
    "target_degree":m.target().degree(),"target_dofs":m.target().nodes(),"target_radii_m":m.target().radii_m(),
    "target_axial_m":m.target().axial_position_m(),"target_dof_count":m.target().mesh_node_count(),"entries":m.entries(),"area_m2":m.mapped_area_m2()})
}
fn write(path: &Path, value: &Value) -> Result<(), Box<dyn Error>> {
    let mut f = fs::File::create_new(path)?;
    serde_json::to_writer(&mut f, value)?;
    f.write_all(b"\n")?;
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let output = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("new output directory required")?,
    );
    fs::create_dir(&output)?;
    let mut fluid_config = ResolvedAcousticConfig {
        diaphragm_radius_m: AxisymmetricLinearConfig::default().diaphragm_radius_m,
        cells_per_physical_interval: 4,
        pml_cells: 12,
        radial_pml_thickness_m: 0.2,
        upper_pml_thickness_m: 0.2,
        lower_pml_thickness_m: 0.2,
        ..Default::default()
    };
    fluid_config.configure_pml_for_sweep(100., 1e-6)?;
    let fluid = ResolvedAcousticModel::build(fluid_config)?;
    write(
        &output.join("fluid.json"),
        &json!({"config":format!("{:?}",fluid.config),"fingerprint":fluid.mesh_fingerprint(),"mesh":mesh(&fluid.mesh)}),
    )?;
    let frequencies = [100., 170.3125, 175.];
    let mut points = Vec::new();
    for radial in [6, 12, 24] {
        let base = AxisymmetricLinearModel::build(AxisymmetricLinearConfig {
            magnetic_radial_cells: 4,
            magnetic_axial_cells: 4,
            structural_radial_cells: radial,
            structural_axial_cells: 2,
            acoustic_axial_cells: 2,
            ..Default::default()
        })?;
        for degree in [PolynomialDegree::P1, PolynomialDegree::P2] {
            let source = Source::new(&base, degree)?;
            let prefix = format!("p{}-r{radial}-a2", degree.degree());
            let source_name = format!("{prefix}-source.json");
            write(
                &output.join(&source_name),
                &json!({"schema_version":1,"config":format!("{:?}",base.config),
                "degree":degree.degree(),"quadrature_order":5,"motor_force":"uniform marked-coil volume density, consistent full-2pi-r integration",
                "bias_bl_tm":base.magnetic_bias.distributed_bl_tm,"mesh":mesh(source.mesh()),"dof_coordinates":source.coordinates(),
                "interpolation_cells":H1Space::new(degree).local_to_global_all(source.mesh()),
                "constraints":source.constraints(),"mass":triplet(source.mass()),"motor":triplet(source.motor()),
                "regions":source.regions().iter().map(|(marker,k)|json!({"marker":marker,"stiffness":triplet(k)})).collect::<Vec<_>>()}),
            )?;
            let distributed = if degree == PolynomialDegree::P1 {
                Motion::DistributedP1
            } else {
                Motion::DistributedP2
            };
            for motion in [distributed, Motion::FaceAverage] {
                for frequency in frequencies {
                    let system = System::assemble_source(
                        &source,
                        &fluid,
                        frequency,
                        C::new(1., 0.),
                        motion,
                    )?;
                    let solved = system.solve()?;
                    let acoustics = system.acoustics(&fluid, &solved)?;
                    let name = format!("{prefix}-{frequency}-{motion:?}.json");
                    let a = system.matrix();
                    let mut x = solved.pressure_rms_pa.clone();
                    x.extend(solved.displacement_rz_m.iter().flatten().copied());
                    x.push(solved.current_rms_a);
                    let summary = json!({"file":name,"source":source_name,"degree":degree.degree(),"radial_cells":radial,"axial_cells":2,
                        "frequency_hz":frequency,"motion":motion,"fluid_dofs":system.fluid_dofs(),"solid_dofs":system.solid_dofs(),
                        "current_rms_a":pair(solved.current_rms_a),"residuals":solved.residuals,"work":solved.interface_work,
                        "electrical_input_w":solved.electrical_input_power_w,"electrical_loss_w":solved.electrical_loss_w,"solid_loss_w":solved.solid_loss_w,
                        "acoustic_input_w":solved.acoustic_input_power_w,"electrical_power_residual_w":solved.power_residual_w,"acoustics":acoustics});
                    write(
                        &output.join(&name),
                        &json!({"schema_version":1,"summary":summary,"front":map(system.front()),"rear":map(system.rear()),
                        "matrix":{"rows":a.num_rows,"row_ptrs":a.row_ptrs,"col_indices":a.col_indices,"values":a.values.iter().map(|v|pair(*v)).collect::<Vec<_>>()},
                        "rhs":system.rhs().iter().map(|v|pair(*v)).collect::<Vec<_>>(),"x":x.iter().map(|v|pair(*v)).collect::<Vec<_>>(),
                        "velocity_rz_m_per_s":solved.velocity_rz_m_per_s.iter().map(|v|[pair(v[0]),pair(v[1])]).collect::<Vec<_>>(),
                        "opposing_force_z_n":solved.opposing_force_z_n.iter().map(|v|pair(*v)).collect::<Vec<_>>() }),
                    )?;
                    println!(
                        "{name}: {} solid DOFs, current {:?}",
                        system.solid_dofs(),
                        solved.current_rms_a
                    );
                    points.push(summary);
                }
            }
        }
    }
    write(
        &output.join("study.json"),
        &json!({"schema_version":1,"scope":"matched-continuum P1/P2 engine reference; no native/canonical P2 promotion or physical qualification",
        "frequencies_hz":frequencies,"voltage_rms_v":[1.,0.],"fluid_mesh_sha256":fluid.mesh_fingerprint(),"relative_criterion":0.01,
        "points":points,"paper_examples_verified":[]}),
    )?;
    Ok(())
}
