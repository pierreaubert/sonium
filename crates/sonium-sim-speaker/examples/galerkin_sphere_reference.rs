//! Independent pulsating-sphere limit for the variational exterior reference.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_bem::core::{
    assembly::galerkin::{RadiationConsistentQuadrature, RadiationReferenceLimits},
    mesh::generators::generate_icosphere_mesh,
};
use sonium_sim_speaker::{
    galerkin_exterior::{GalerkinExteriorOperator, GalerkinExteriorReferenceConfig},
    mesh_gen::{MeshRegion, SpeakerMesh},
};

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceLimitsInput {
    max_trace_dofs: usize,
    max_panels: usize,
    max_dense_storage_bytes: usize,
}

impl From<ReferenceLimitsInput> for RadiationReferenceLimits {
    fn from(input: ReferenceLimitsInput) -> Self {
        Self {
            max_trace_dofs: input.max_trace_dofs,
            max_panels: input.max_panels,
            max_dense_storage_bytes: input.max_dense_storage_bytes,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let level = args
        .first()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let order = args
        .get(1)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(3);
    let frequency = args
        .get(2)
        .map(|s| s.parse::<f64>())
        .transpose()?
        .unwrap_or(120.);
    let angular_order = args.get(3).map(|s| s.parse::<usize>()).transpose()?;
    let degree = args
        .get(4)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    let reference_limits = args
        .get(5)
        .map(|path| -> Result<_, Box<dyn std::error::Error>> {
            let limits: ReferenceLimitsInput = serde_json::from_slice(&std::fs::read(path)?)?;
            Ok(limits.into())
        })
        .transpose()?;
    if reference_limits.is_some() && angular_order.is_none() {
        return Err("explicit reference limits require shared radiation quadrature".into());
    }
    if level > 2
        || args.len() > 6
        || !(1..=2).contains(&degree)
        || (degree == 2 && angular_order.is_none())
    {
        return Err("sphere level must be 0..2".into());
    }
    let radius = 0.1;
    let rho = 1.21;
    let c = 343.;
    let generated = generate_icosphere_mesh(radius, level);
    let triangles = generated
        .elements
        .iter()
        .map(|e| [e.connectivity[0], e.connectivity[1], e.connectivity[2]])
        .collect::<Vec<_>>();
    let mesh = SpeakerMesh {
        region: vec![MeshRegion::DriverAperture(0); triangles.len()],
        node_normals: vec![[0.; 3]; generated.nodes.len()],
        nodes: generated.nodes,
        triangles,
    };
    let operator = match angular_order {
        Some(a) if reference_limits.is_some() => {
            GalerkinExteriorOperator::build_radiation_consistent_reference(
                &mesh,
                1,
                frequency,
                rho,
                c,
                GalerkinExteriorReferenceConfig {
                    pressure_degree: degree,
                    quadrature: RadiationConsistentQuadrature {
                        triangle_order: order,
                        angular_order: a,
                        separated_pairs: None,
                    },
                    limits: reference_limits.expect("guarded explicit limits"),
                },
            )?
        }
        Some(a) if degree == 2 => GalerkinExteriorOperator::build_radiation_consistent_quadratic(
            &mesh, 1, frequency, rho, c, order, a,
        )?,
        Some(a) => GalerkinExteriorOperator::build_radiation_consistent(
            &mesh, 1, frequency, rho, c, order, a,
        )?,
        None => GalerkinExteriorOperator::build(&mesh, 1, frequency, rho, c, order)?,
    };
    let ka = std::f64::consts::TAU * frequency * radius / c;
    let exact = rho * c / (4. * std::f64::consts::PI * radius * radius)
        * Complex64::new(ka * ka, ka)
        / (1. + ka * ka);
    let raw = operator.load().impedance_pa_s_per_m3[0][0];
    let actual = Complex64::new(raw[0], raw[1]);
    let flow = 1e-5;
    let receivers = [[0., 0., 1.], [0., 0., 2.], [1.5, 0., 0.]];
    let response = operator.response(&[Complex64::new(flow, 0.)], &receivers)?;
    let fields:Vec<_>=receivers.iter().zip(&response.receiver_pressure_rms_pa).map(|(point,p)| {
        let r=point.iter().map(|x|x*x).sum::<f64>().sqrt();
        let expected=exact*flow*(radius/r)*Complex64::from_polar(1.,-std::f64::consts::TAU*frequency*(r-radius)/c);
        json!({"position_m":point,"pressure_rms_pa":[p.re,p.im],"analytic_pressure_rms_pa":[expected.re,expected.im],"complex_relative_error":(*p-expected).norm()/expected.norm()})
    }).collect();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"radius_m":radius,"air_density_kg_per_m3":rho,"sound_speed_m_per_s":c,"source_volume_flow_rms_m3_per_s":flow,"receivers":fields,"frequency_hz":frequency,"level":level,"diagnostics":operator.diagnostics(),"load":operator.load(),"sphere_analytic_impedance_pa_s_per_m3":[exact.re,exact.im],"complex_relative_error":(actual-exact).norm()/exact.norm()})
        )?
    );
    Ok(())
}
