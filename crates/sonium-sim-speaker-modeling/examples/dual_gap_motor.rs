//! Export shared-domain magnetic fields and their reduced two-coil response.

// Rust guideline compliant 2026-10-09
use clap::Parser;
use num_complex::Complex64;
use sonium_sim_speaker_modeling::dual_coil::{Connection, Polarity};
use sonium_sim_speaker_modeling::dual_gap_motor::{
    Bounds, ElectricalState, Geometry, Region, Resolution, Winding, extract_assembly,
};
use sonium_sim_speaker_modeling::{
    AcousticMedium, MovingSystemSpec, baffled_piston_mechanical_radiation_impedance,
};

#[derive(Debug, Parser)]
struct Args {
    /// dual-gap, reversed-magnet, air-ring or air-coils; all are assumed fixtures.
    #[arg(long, default_value = "dual-gap")]
    fixture: String,
    /// Maximum background cell size, in meters.
    #[arg(long, default_value_t = 0.004)]
    cell_size_m: f64,
    /// Minimum subdivisions between each pair of feature coordinates.
    #[arg(long, default_value_t = 4)]
    subdivisions: usize,
    /// Independent triangle quadrature order.
    #[arg(long, default_value_t = 4)]
    quadrature_order: usize,
    /// Explicit P1 node admission budget; quadrature storage is bounded separately.
    #[arg(long, default_value_t = 100_000)]
    maximum_nodes: usize,
    /// Explicit maximum recovered quadrature samples in a field state.
    #[arg(long, default_value_t = 4_000_000)]
    maximum_quadrature_states: usize,
    /// Override exterior radial truncation distance, in meters.
    #[arg(long)]
    outer_radius_m: Option<f64>,
    /// Override symmetric exterior axial half-height, in meters.
    #[arg(long)]
    half_height_m: Option<f64>,
    /// Common axial winding displacement, in meters.
    #[arg(long, default_value_t = 0.0)]
    displacement_m: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut geometry = Geometry::assumed_symmetric_dual_gap();
    match args.fixture.as_str() {
        "dual-gap" => {}
        "reversed-magnet" => {
            geometry
                .regions
                .iter_mut()
                .find(|r| r.name == "upper magnet")
                .ok_or("fixture has no upper magnet")?
                .remanence_rz_t[1] *= -1.0
        }
        "air-ring" | "air-coils" => {
            geometry = Geometry {
                outer_radius_m: 0.160,
                axial_domain_m: [-0.160, 0.160],
                regions: vec![Region {
                    name: "reference annulus".into(),
                    bounds: Bounds {
                        radius_m: [0.020, 0.040],
                        axial_m: [-0.008, 0.008],
                    },
                    relative_permeability: 1.0,
                    remanence_rz_t: [0.0, if args.fixture == "air-ring" { 1.0 } else { 0.0 }],
                }],
                windings: [
                    Winding {
                        bounds: Bounds {
                            radius_m: [0.016, 0.018],
                            axial_m: [-0.014, -0.010],
                        },
                        turns: 30,
                        orientation: Polarity::Forward,
                    },
                    Winding {
                        bounds: Bounds {
                            radius_m: [0.016, 0.018],
                            axial_m: [0.010, 0.014],
                        },
                        turns: 30,
                        orientation: Polarity::Reversed,
                    },
                ],
            };
        }
        _ => return Err("Unsupported fixture".into()),
    }
    if let Some(radius) = args.outer_radius_m {
        geometry.outer_radius_m = radius;
    }
    if let Some(height) = args.half_height_m {
        geometry.axial_domain_m = [-height, height];
    }
    if !args.displacement_m.is_finite() {
        return Err("Displacement must be finite".into());
    }
    for winding in &mut geometry.windings {
        for z in &mut winding.bounds.axial_m {
            *z += args.displacement_m;
        }
    }
    let resolution = Resolution {
        maximum_cell_size_m: args.cell_size_m,
        subdivisions_per_strip: args.subdivisions,
        maximum_nodes: args.maximum_nodes,
        quadrature_order: args.quadrature_order,
        maximum_quadrature_states: args.maximum_quadrature_states,
    };
    let electrical = ElectricalState {
        resistance_20c_ohm: [3.0, 3.0],
        resistance_temperature_coefficient_per_k: [0.00393; 2],
        temperature_c: [20.0; 2],
    };
    let moving = MovingSystemSpec {
        moving_mass_kg: 0.1,
        mechanical_resistance_kg_per_s: 2.5,
        stiffness_n_per_m: 5000.0,
        xmax_m: None,
    };
    let (field, assembly) = extract_assembly(&geometry, resolution, electrical, moving)?;
    let mut response = Vec::new();
    for frequency_hz in [20.0, 50.0, 100.0, 300.0, 1100.0] {
        let load = baffled_piston_mechanical_radiation_impedance(
            0.165,
            frequency_hz,
            AcousticMedium::standard_air(),
        )?;
        response.push(serde_json::json!({"frequency_hz":frequency_hz,"external_mechanical_impedance":load,
            "forward_terminal_wiring":assembly.solve(frequency_hz,Complex64::new(2.83,0.0),load,Connection::Series(Polarity::Forward))?,
            "opposite_terminal_wiring":assembly.solve(frequency_hz,Complex64::new(2.83,0.0),load,Connection::Series(Polarity::Reversed))?}));
    }
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({"schema":1,"fixture":args.fixture,
        "scope":"Assumed linear-permeability shared-domain Atheta FEM. Fresh signed BL and full inductance matrix feed a reduced rigid assembly. No saturation, eddy currents, cooling, spiders, breakup or measured L150 identification.",
        "field":field,"electrical":electrical,"moving_system":moving,"reduced_assembly":assembly,"response":response}),
    )?;
    Ok(())
}
