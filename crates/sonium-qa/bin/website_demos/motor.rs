//! Motor cross-section movie driven by the sim-motor operating-point solver.

// Rust guideline compliant 2026-02-21
use super::{CellKind, FrameFields, Path, SimpleMesh, write_frame, write_manifest};
use sonium_fem::physics::electromagnetics::rotating_machine::{
    MotorMesh, MotorMeshOptions, TransientFrame,
};
use sonium_sim_motor::{MotorDesign, MotorSimulator, OperatingPoint, SimOptions};

/// Export discontinuous cell means without blending across material boundaries.
fn field_mesh(motor: &MotorMesh, frame: &TransientFrame) -> Result<(SimpleMesh, Vec<f64>), String> {
    let mesh = &motor.mesh;
    let mut integral = vec![0.0; mesh.num_elements()];
    let mut area = vec![0.0; mesh.num_elements()];
    for point in &frame.quadrature_state {
        let index = point.element_index;
        let magnitude = point.flux_density_t[0].hypot(point.flux_density_t[1]);
        if index >= integral.len() || !magnitude.is_finite() {
            return Err("invalid motor quadrature field".into());
        }
        integral[index] += magnitude * point.integration_weight_m2;
        area[index] += point.integration_weight_m2;
    }

    // P2 triangles have three corners followed by the three edge midpoints.
    // Four linear subtriangles preserve those curved-boundary sample positions.
    const SUBTRIANGLES: [[usize; 3]; 4] = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]];
    let mut points = Vec::with_capacity(mesh.num_elements() * 6);
    let mut cells = Vec::with_capacity(mesh.num_elements() * 4);
    let mut values = Vec::with_capacity(mesh.num_elements() * 6);
    for (index, element) in mesh.elements.iter().enumerate() {
        if element.nodes.len() != 6 || !area[index].is_finite() || area[index] <= 0.0 {
            return Err(format!(
                "motor element {index} requires P2 geometry and a finite area"
            ));
        }
        let value = integral[index] / area[index];
        if !value.is_finite() {
            return Err(format!("non-finite flux density in motor element {index}"));
        }
        let offset = points.len() as u64;
        for &node_index in &element.nodes {
            let node = mesh.nodes[node_index];
            points.push([node.x, node.y, 0.0]);
            values.push(value);
        }
        for triangle in SUBTRIANGLES {
            cells.push((
                CellKind::Triangle,
                triangle.map(|local| offset + local as u64).to_vec(),
            ));
        }
    }
    Ok((SimpleMesh { points, cells }, values))
}

pub(super) fn run(out_dir: &Path) -> Result<(), String> {
    let design = MotorDesign::geo30mm().map_err(|e| e.to_string())?;
    let options = SimOptions::default();
    let point = OperatingPoint::default();
    let mut simulator = MotorSimulator::with_mesh_options(design, options, mesh_options()?)
        .map_err(|e| e.to_string())?;
    #[cfg(feature = "cuda")]
    {
        simulator.set_linear_backend(
            sonium_fem::physics::electromagnetics::rotating_machine::AzLinearBackend::IterativeCuda,
        );
        simulator.set_inexact_newton(true);
    }
    eprintln!(
        "motor: starting calibration and operating-point solve; requested_device={} inexact_newton={} steps_per_period={}",
        if cfg!(feature = "cuda") {
            "Cuda"
        } else {
            "Cpu"
        },
        cfg!(feature = "cuda"),
        options.steps_per_period
    );
    let report = simulator.simulate(point).map_err(|e| e.to_string())?;
    eprintln!(
        "motor backend={}",
        if cfg!(feature = "cuda") {
            "Cuda"
        } else {
            "Cpu"
        }
    );
    if report.transient.frames.len() != options.steps_per_period {
        return Err("motor solve returned an incomplete electrical period".into());
    }
    let mut motor = simulator.motor_mesh().clone();
    let pitch_deg = motor.shift_angle_deg(1);
    let start_deg = report.transient.frames[0].rotor_angle_deg;
    let omega_deg_s = point.rpm * 360.0 / 60.0;
    let mut files = Vec::new();
    let mut times = Vec::new();
    let mut peak = 0.0_f64;
    for (index, frame) in report.transient.frames.iter().enumerate() {
        // Restore both rotor coordinates and sliding-band connectivity for this
        // frame. The simulator's retained mesh is at the final solved angle.
        let shift = (frame.rotor_angle_deg / pitch_deg).round() as i64;
        motor.set_rotor_shift(shift);
        let (mesh, values) = field_mesh(&motor, frame)?;
        peak = values.iter().copied().fold(peak, f64::max);
        let fields = FrameFields {
            point_scalars: vec![("flux_density_t", values)],
            point_vectors: Vec::new(),
            cell_scalars: Vec::new(),
        };
        files.push(write_frame(
            out_dir,
            &format!("frame_{index:04}"),
            &mesh,
            &fields,
        )?);
        times.push((frame.rotor_angle_deg - start_deg) / omega_deg_s);
    }
    write_manifest(
        out_dir,
        "motor",
        "Permanent-magnet motor",
        &files,
        &times,
        "flux_density_t",
        (0.0, peak),
    )?;
    // Keep the physical operating point and headline report beside the movie
    // inputs so an exported animation can be traced back to its native solve.
    let metadata = serde_json::json!({
        "design": "GEO_30MM",
        "mesh_scale": super::demo_mesh_scale()?,
        "mesh_nodes": motor.mesh.num_nodes(),
        "mesh_elements": motor.mesh.num_elements(),
        "linear_backend": if cfg!(feature = "cuda") { "Cuda" } else { "Cpu" },
        "inexact_newton": cfg!(feature = "cuda"),
        "current_rms_a": point.i_phase_rms_a,
        "gamma_deg": point.gamma_deg,
        "rpm": point.rpm,
        "coil_temp_c": point.coil_temp_c,
        "daxis_deg": report.daxis_deg,
        "electrical_frequency_hz": report.transient.f_elec_hz,
        "torque_nm": report.torque_nm,
        "iron_loss_w": report.iron_loss_w,
        "dc_copper_loss_w": report.copper_loss_w,
        "shaft_power_w": report.shaft_power_w,
        "efficiency_fe_cu_only_pct": report.efficiency_pct,
    });
    std::fs::write(out_dir.join("motor-report.json"), metadata.to_string())
        .map_err(|e| format!("motor report write: {e}"))
}

fn mesh_options() -> Result<MotorMeshOptions, String> {
    let scale = super::demo_mesh_scale()? as f64;
    let [n_ring, n_outer] = super::demo_grid("motor")?;
    let mut options = MotorMeshOptions {
        n_ring,
        n_outer,
        ..MotorMeshOptions::default()
    };
    options.gap_size_m /= scale;
    options.iron_size_m /= scale;
    options.outer_size_m /= scale;
    options.planar.quantize_m /= scale;
    options.planar.snap_tolerance_m /= scale;
    options.planar.decimate_tolerance_m /= scale;
    Ok(options)
}
