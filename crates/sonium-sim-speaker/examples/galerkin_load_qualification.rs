//! Diagnose exterior load accuracy independently of field or network residuals.
//!
//! This illustrative two-aperture box is not an L150 geometry or measurement.
//! The JSON explicitly distinguishes algebraic checks from physical load gates.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_sim_speaker::{
    galerkin_exterior::GalerkinExteriorOperator,
    mesh_gen::{refine_planar_surface_mesh, try_generate_loudspeaker_mesh},
    model::{
        CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
        SpeakerMaterialAssignment,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let order = arguments
        .first()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let maximum_level = arguments
        .get(1)
        .map(|s| s.parse::<u8>())
        .transpose()?
        .unwrap_or(0);
    let angular_order = arguments.get(2).map(|s| s.parse::<usize>()).transpose()?;
    if arguments.len() > 3 || maximum_level > 1 {
        return Err(
            "usage: galerkin_load_qualification [quadrature_order [maximum_level_0_to_1 [radiation_angular_order]]]".into(),
        );
    }
    let model = LoudspeakerModel {
        cabinet: CabinetDimensions {
            width: 0.22,
            height: 0.40,
            depth: 0.28,
        },
        woofer: DriverConfig {
            radius: 0.065,
            x_offset: 0.0,
            y_offset: -0.08,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        tweeter: DriverConfig {
            radius: 0.013,
            x_offset: 0.0,
            y_offset: 0.10,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        additional_drivers: Vec::new(),
        product_design: None,
        separator: SeparatorConfig {
            y_position: 0.02,
            thickness: 0.018,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment::default(),
        simulation: SimulationConfig {
            freq_start: 120.0,
            freq_end: 120.0,
            freq_points: 1,
            speed_of_sound: 343.0,
            air_density: 1.21,
            max_mesh_frequency: Some(300.0),
        },
    };
    let base = try_generate_loudspeaker_mesh(&model)?;
    let (base, conformity) = sonium_sim_speaker::mesh_gen::conform_planar_surface_mesh(&base)?;
    let mut records = Vec::new();
    for level in 0..=maximum_level {
        let mesh = refine_planar_surface_mesh(&base, level, 1024)?;
        let operator = match angular_order {
            Some(a) => GalerkinExteriorOperator::build_radiation_consistent(
                &mesh, 2, 120., 1.21, 343., order, a,
            )?,
            None => GalerkinExteriorOperator::build(&mesh, 2, 120.0, 1.21, 343.0, order)?,
        };
        let load = operator.load();
        let values: Vec<Vec<_>> = load
            .impedance_pa_s_per_m3
            .iter()
            .map(|row| row.iter().map(|v| Complex64::new(v[0], v[1])).collect())
            .collect();
        let scale = values
            .iter()
            .flatten()
            .map(|z| z.norm())
            .fold(0.0_f64, f64::max);
        let defect = (values[0][1] - values[1][0]).norm() / scale;
        let hermitian_off = (values[0][1] + values[1][0].conj()) * 0.5;
        let a = values[0][0].re;
        let d = values[1][1].re;
        // Exact two-by-two Hermitian eigenvalue; detects dark active modes
        // even if one chosen drive happens to deliver positive work.
        let minimum_resistance_eigenvalue =
            0.5 * (a + d - ((a - d).powi(2) + 4.0 * hermitian_off.norm_sqr()).sqrt());
        let resistance_scale = a.abs().max(d.abs()).max(hermitian_off.norm());
        let reciprocal = defect <= 1e-6;
        let passive = minimum_resistance_eigenvalue >= -1e-10 * resistance_scale.max(1e-30);
        let passed = reciprocal && passive;
        let directions: Vec<[f64; 3]> = (0..256)
            .map(|i| {
                let y = 1. - 2. * (i as f64 + 0.5) / 256.;
                let angle = i as f64 * std::f64::consts::PI * (3. - 5.0_f64.sqrt());
                [
                    (1. - y * y).sqrt() * angle.cos(),
                    y,
                    (1. - y * y).sqrt() * angle.sin(),
                ]
            })
            .collect();
        let mut work_checks = Vec::new();
        for (label, relative) in [
            ("source 0", [Complex64::new(1., 0.), Complex64::new(0., 0.)]),
            ("source 1", [Complex64::new(0., 0.), Complex64::new(1., 0.)]),
            ("in phase", [Complex64::new(1., 0.), Complex64::new(1., 0.)]),
            (
                "quadrature",
                [Complex64::new(1., 0.), Complex64::new(0., 1.)],
            ),
            ("opposed", [Complex64::new(1., 0.), Complex64::new(-1., 0.)]),
        ] {
            let flows = relative.map(|q| q * 1e-5);
            let mut radii = Vec::new();
            for radius in [20., 40.] {
                let points: Vec<_> = directions.iter().map(|p| p.map(|x| x * radius)).collect();
                let response = operator.response(&flows, &points)?;
                let work = response
                    .aperture_pressure_rms_pa
                    .iter()
                    .zip(flows)
                    .map(|(p, q)| (*p * q.conj()).re)
                    .sum::<f64>();
                let power = response
                    .receiver_pressure_rms_pa
                    .iter()
                    .map(Complex64::norm_sqr)
                    .sum::<f64>()
                    / 256.
                    * (4. * std::f64::consts::PI * radius * radius)
                    / (1.21 * 343.);
                radii.push(json!({"receiver_radius_m":radius,"receiver_positions_m":points,
                        "pressure_rms_pa":response.receiver_pressure_rms_pa.iter().map(|p|[p.re,p.im]).collect::<Vec<_>>(),
                        "aperture_work_w":work,"far_sphere_pressure_power_w":power,"relative_difference":(work-power).abs()/work.abs().max(1e-30)}));
            }
            work_checks.push(
                json!({"case":label,"flows_rms_m3_per_s":flows.map(|q|[q.re,q.im]),"radii":radii}),
            );
        }

        records.push(json!({
            "quadrature_order": order, "mesh_subdivision_levels": level,
            "triangles": mesh.triangles.len(), "load": load,
            "reciprocity_relative_defect": defect,
            "minimum_hermitian_resistance_eigenvalue_pa_s_per_m3": minimum_resistance_eigenvalue,
            "reciprocity_gate": 1e-6,
            "strict_load_gate_passed": passed,
            "reciprocity_gate_passed": reciprocal,
            "resistance_passivity_gate_passed": passive,
            "resistance_passivity_relative_tolerance": 1e-10,
            "diagnostics": operator.diagnostics(), "work_checks": work_checks,
        }));
    }
    let qualified = records
        .iter()
        .any(|row| row["strict_load_gate_passed"] == true);
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "fixture": "illustrative 0.22 x 0.40 x 0.28 m box, two planar apertures; not an L150",
            "frequency_hz": 120.0,
            "model": model, "planar_conformity": conformity,
            "boundary_condition":"All non-source surfaces are perfectly rigid. Material assignments in the mesh-builder model are not consumed by this reference.",
            "amplitude_and_phase_convention": "RMS exp(+i omega t), impedance p_average / Q_outward",
            "physical_load_gate_passed_any_sample": qualified,
            "scope": "Boundary-load discretization diagnostic; no mesh convergence, angular or measured-speaker qualification",
            "records": records,
        }))?
    );
    Ok(())
}
