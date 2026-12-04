//! Source comparison for finite-step QBAT velocities and active NPT1 numerical forces.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared material response fields are checked by the separate quad loading diagnostic."
)]
#[path = "../bin/support/leak_fabric19_quad.rs"]
mod quad;
use quad::kernel as native;

use flate2::read::GzDecoder;
use native::flat_velocity::Npt1Parameters;
use serde::Deserialize;
use sonium_fem::physics::solid::plasticity::fabric19::ExplicitFabric19;
use sonium_fem::physics::solid::shell::fabric_reference::FabricQuadReference;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Shape {
    corners: [[f64; 3]; 4],
    unfolded: [[f64; 3]; 4],
}

#[derive(Deserialize)]
struct Control {
    geometry: usize,
    dt: f64,
    damping: f64,
    velocity: [[f64; 3]; 4],
    angular: [[f64; 3]; 4],
    packed: [f64; 20],
    rates: [[f64; 8]; 4],
    stress: [[f64; 8]; 4],
    force: [f64; 24],
    reported_work: f64,
    stabilization_work: f64,
    primary_constitutive_work: f64,
    coupled_force: [f64; 24],
    material_work: f64,
    reported_numerical_work: f64,
    history_force: [f64; 24],
    history_material_work: f64,
    history_reported_numerical_work: f64,
    history_viscous_work: f64,
    history_primary_work: f64,
    history_stabilization_work: f64,
}

#[derive(Deserialize)]
struct Reference {
    commit: String,
    full_case_qualified: bool,
    density: f64,
    shear_modulus: f64,
    poisson: f64,
    sound_speed: f64,
    thickness: f64,
    geometries: Vec<Shape>,
    controls: Vec<Control>,
}

fn compare(
    a: f64,
    b: f64,
    name: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / (1. + b.abs());
    if !a.is_finite() || !b.is_finite() || error > 1e-12 {
        return Err(format!("{name}: {a} != {b}, scaled error {error}"));
    }
    let entry = worst.entry(name).or_default();
    *entry = entry.max(error);
    Ok(())
}

fn quad_parameters(data: &Reference, control: &Control) -> quad::Npt1Parameters {
    quad::Npt1Parameters {
        density: data.density,
        shear_modulus: data.shear_modulus,
        sound_speed: data.sound_speed,
        poisson: data.poisson,
        thickness: data.thickness,
        damping: control.damping,
    }
}

fn initialize_quad(data: &Reference, control: &Control) -> Result<quad::Fabric19Quad, String> {
    let shape = &data.geometries[control.geometry];
    let law = ExplicitFabric19::new([0.38; 2], 0.35, [0.14; 3], 8e-7, 0.01, 1.)?;
    let mut q = quad::Fabric19Quad::new(
        shape.corners,
        shape.unfolded,
        law,
        [0.6, 0.8],
        data.thickness,
        5. / 6.,
    )?;
    q.advance(
        quad::VelocityStep {
            corners: shape.corners,
            velocity: [[0.; 3]; 4],
            angular: [[0.; 3]; 4],
            dt: 0.,
            time: 0.,
            reference_start: 0.,
        },
        quad_parameters(data, control),
    )?;
    Ok(q)
}

fn validate(data: &Reference) -> Result<BTreeMap<&'static str, f64>, String> {
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.geometries.len() != 603
        || data.controls.len() != 7236
    {
        return Err("invalid original finite-step/NPT1 control scope".into());
    }
    let geometries: Vec<_> = data
        .geometries
        .iter()
        .map(|s| {
            let reference = FabricQuadReference::from_corners(s.corners, s.unfolded, 0)?;
            native::Geometry::from_small_strain_reference(s.corners, reference.local)
        })
        .collect::<Result<_, String>>()?;
    let mut worst = BTreeMap::new();
    let mut coverage = vec![0usize; 603];
    let mut sequence = None;
    for (id, control) in data.controls.iter().enumerate() {
        if control.geometry != id / 12 {
            return Err("invalid consecutive geometry history ordering".into());
        }
        let g = geometries
            .get(control.geometry)
            .ok_or("invalid geometry index")?;
        coverage[control.geometry] += 1;
        let k = g.flat_kinematics(control.velocity, control.angular, control.dt)?;
        for (a, b) in k.reference_fields().into_iter().zip(control.packed) {
            compare(a, b, "kinematics", &mut worst).map_err(|e| format!("control {id}: {e}"))?;
        }
        for gauss in 0..4 {
            let rates = g.flat_strain_rates(gauss, &k)?;
            for (a, b) in rates.into_iter().zip(control.rates[gauss]) {
                compare(a, b, "rates", &mut worst)
                    .map_err(|e| format!("control {id} Gauss {gauss}: {e}"))?;
            }
        }
        let response = g.npt1_numerical_response(
            &k,
            Npt1Parameters {
                density: data.density,
                shear_modulus: data.shear_modulus,
                sound_speed: data.sound_speed,
                poisson: data.poisson,
                thickness: data.thickness,
                damping: control.damping,
            },
            control.dt,
        )?;
        for (a, b) in response.force.into_iter().zip(control.force) {
            compare(a, b, "force", &mut worst).map_err(|e| format!("control {id}: {e}"))?;
        }
        for (a, b) in response
            .stress
            .iter()
            .flatten()
            .zip(control.stress.iter().flatten())
        {
            compare(*a, *b, "NPT1 numerical stress", &mut worst)?;
        }
        compare(
            response.reported_work,
            control.reported_work,
            "reported viscous work",
            &mut worst,
        )?;
        compare(
            response.stabilization_work,
            control.stabilization_work,
            "NPT1 modal work",
            &mut worst,
        )?;
        compare(
            response.primary_constitutive_work,
            control.primary_constitutive_work,
            "primary constitutive work",
            &mut worst,
        )?;
        let shape = &data.geometries[control.geometry];
        let mut q = initialize_quad(data, control)?;
        let combined = q.advance(
            quad::VelocityStep {
                corners: shape.corners,
                velocity: control.velocity,
                angular: control.angular,
                dt: control.dt,
                time: 1.,
                reference_start: 0.,
            },
            quad_parameters(data, control),
        )?;
        for (a, b) in combined.force.into_iter().zip(control.coupled_force) {
            compare(a, b, "coupled material/numerical force", &mut worst)?;
        }
        compare(
            combined.material.material_work,
            control.material_work,
            "coupled material work",
            &mut worst,
        )?;
        compare(
            combined.reported_numerical_work,
            control.reported_numerical_work,
            "coupled reported numerical work",
            &mut worst,
        )?;
        compare(
            combined.source_viscous_work,
            control.reported_work,
            "coupled source EVIS work",
            &mut worst,
        )?;
        compare(
            combined.primary_constitutive_work,
            control.primary_constitutive_work,
            "coupled primary work",
            &mut worst,
        )?;
        compare(
            combined.stabilization_work,
            control.stabilization_work,
            "coupled NPT1 work",
            &mut worst,
        )?;
        if id % 12 == 0 {
            sequence = Some(initialize_quad(data, control)?);
        }
        let cumulative = sequence
            .as_mut()
            .ok_or("missing initialized quad history")?
            .advance(
                quad::VelocityStep {
                    corners: shape.corners,
                    velocity: control.velocity,
                    angular: control.angular,
                    dt: control.dt,
                    time: 1. + (id % 12) as f64,
                    reference_start: 0.,
                },
                quad_parameters(data, control),
            )?;
        for (a, b) in cumulative.force.into_iter().zip(control.history_force) {
            compare(a, b, "history force", &mut worst)?;
        }
        compare(
            cumulative.material.material_work,
            control.history_material_work,
            "history material energy",
            &mut worst,
        )?;
        compare(
            cumulative.reported_numerical_work,
            control.history_reported_numerical_work,
            "history reported numerical work",
            &mut worst,
        )?;
        compare(
            cumulative.source_viscous_work,
            control.history_viscous_work,
            "history source EVIS work",
            &mut worst,
        )?;
        compare(
            cumulative.primary_constitutive_work,
            control.history_primary_work,
            "history primary work",
            &mut worst,
        )?;
        compare(
            cumulative.stabilization_work,
            control.history_stabilization_work,
            "history NPT1 work",
            &mut worst,
        )?;
    }
    if coverage.iter().any(|n| *n != 12) {
        return Err("incomplete per-geometry timestep/mode coverage".into());
    }
    Ok(worst)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args()
        .nth(1)
        .ok_or("expected finite-step/NPT1 source JSON.gz")?;
    let data: Reference = serde_json::from_reader(GzDecoder::new(File::open(input)?))?;
    let worst = validate(&data)?;
    let result = serde_json::json!({"full_case_qualified":false,
        "scope":"Explicit flat ISMSTR11 finite-step velocities and active NPT1 numerical operators only",
        "geometries":603,"controls":7236,"scaled_component_tolerance":1e-12,"worst_scaled_errors":worst});
    if let Some(output) = std::env::args().nth(2) {
        std::fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{result}");
    println!("SUCCESS: finite-step/NPT1 operators; original bag transient remains unqualified");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference() -> Reference {
        serde_json::from_reader(GzDecoder::new(
            &include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/qbat_velocity_source.json.gz")
                [..],
        ))
        .unwrap()
    }
    #[test]
    fn all_finite_step_rates_and_npt1_forces_work_match_compiled_source() {
        validate(&reference()).unwrap();
    }
    #[test]
    fn corrupted_modal_work_is_rejected() {
        let mut data = reference();
        data.controls[110].stabilization_work += 1e-6;
        assert!(validate(&data).is_err());
    }

    #[test]
    fn failed_numerical_update_does_not_commit_material_or_numerical_histories() {
        let data = reference();
        let control = &data.controls[7];
        let shape = &data.geometries[control.geometry];
        let mut q = initialize_quad(&data, control).unwrap();
        let old = q.material_states();
        let step = quad::VelocityStep {
            corners: shape.corners,
            velocity: control.velocity,
            angular: control.angular,
            dt: control.dt,
            time: 1.,
            reference_start: 0.,
        };
        let mut invalid = quad_parameters(&data, control);
        invalid.shear_modulus = -1.;
        assert!(q.advance(step, invalid).is_err());
        assert_eq!(q.material_states(), old);
        let combined = q.advance(step, quad_parameters(&data, control)).unwrap();
        let mut worst = BTreeMap::new();
        compare(
            combined.material.material_work,
            control.material_work,
            "material work",
            &mut worst,
        )
        .unwrap();
        compare(
            combined.source_viscous_work,
            control.reported_work,
            "EVIS work",
            &mut worst,
        )
        .unwrap();
        for (a, b) in combined.force.into_iter().zip(control.coupled_force) {
            compare(a, b, "force", &mut worst).unwrap();
        }
    }
}
