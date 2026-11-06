//! Original LAW58 quad startup with independently reconstructed reference material state.
//!
//! This diagnostic validates the zero-time force caller, not a full bag trajectory.

// Rust guideline compliant 2026-10-09

#[path = "../bin/support/leak_fabric58_ordinary_quad.rs"]
mod native;

use flate2::read::GzDecoder;
use serde_json::Value;
use sonium_fem::physics::solid::{
    plasticity::fabric58::{ExplicitFabric58, Fabric58Card},
    shell::fabric58_geometry::{Fabric58QuadInput, Fabric58QuadReference},
};
use std::{collections::BTreeMap, fs::File};

fn array<const N: usize>(v: &Value) -> Result<[f64; N], String> {
    if v.as_array().is_none_or(|a| a.len() != N) {
        return Err("invalid physical input arity".into());
    }
    let mut result = [0.; N];
    for i in 0..N {
        result[i] = v[i].as_f64().ok_or("invalid physical scalar")?;
    }
    Ok(result)
}
fn check(a: f64, b: f64, label: &str, worst: &mut f64) -> Result<(), String> {
    let error = (a - b).abs() / (1e-12 + 1e-10 * a.abs().max(b.abs()));
    if !error.is_finite() || error > 1. {
        return Err(format!("{label}: {a} != {b}, budget {error}"));
    }
    *worst = worst.max(error);
    Ok(())
}
fn original_law() -> Result<ExplicitFabric58, String> {
    ExplicitFabric58::new(Fabric58Card {
        young: [0.38; 2],
        softening: [0.; 2],
        flex: 0.01,
        shear: [0.095, 0.19],
        locking_angle: 45.,
        damping: 0.05,
        yarn_count: [1; 2],
        crimp: [0.1; 2],
        minimum_area: 0.,
        zero_stress: 1.,
    })
}
fn create_quad(
    input: &Value,
    q: &Value,
    law: ExplicitFabric58,
) -> Result<
    (
        native::Fabric58OrdinaryQuad,
        [[f64; 3]; 4],
        Fabric58QuadReference,
    ),
    String,
> {
    let mut folded = [[0.; 3]; 4];
    let mut reference = [[0.; 3]; 4];
    for n in 0..4 {
        folded[n] = array(&input["nodes"][q["nodes"][n].to_string()])?;
        reference[n] = array(&input["reference_nodes"][q["nodes"][n].to_string()])?;
    }
    let preload = Fabric58QuadReference::initialize(
        law,
        Fabric58QuadInput {
            folded,
            reference,
            vector: [1., 0., 0.],
            angles: [0., std::f64::consts::FRAC_PI_2],
            thickness: 0.3,
            characteristic_length: 0.,
            iterations: 0,
        },
    )?;
    let point = native::Fabric58OrdinaryQuad::new(
        preload,
        native::Parameters {
            law,
            membrane_damping: 0.07500000000000001,
            hourglass: native::hourglass::Parameters {
                density: 8e-7,
                young: 0.38,
                thickness: 0.3,
                sound_speed: (0.38_f64 / 8e-7).sqrt(),
                membrane_coefficient: 0.01,
                flexural_coefficient: 0.01,
                v_shape_coefficient: 0.,
                hvisc: 0.5,
                helas: 0.5,
            },
        },
    )?;
    Ok((point, folded, preload))
}
fn validate() -> Result<Value, String> {
    let input: Value = serde_json::from_str(include_str!(
        "../../sonium-fem/tests/fixtures/fabric58_reference_inputs.json"
    ))
    .map_err(|e| e.to_string())?;
    let observed: Value = serde_json::from_reader(GzDecoder::new(
        File::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_numerical_controls.json.gz"
        ))
        .map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if input["commit"] != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || observed["commit"] != input["commit"]
        || observed["full_case_qualified"] != false
    {
        return Err("changed original startup provenance".into());
    }
    let mut controls = BTreeMap::new();
    for c in observed["controls"]
        .as_array()
        .ok_or("missing actual controls")?
    {
        if c["cycle"] == 0 {
            controls.insert(c["element"].as_u64().ok_or("missing element")?, c);
        }
    }
    if controls.len() != 588 {
        return Err("missing original quad startup epochs".into());
    }
    let law = original_law()?;
    let mut worst: f64 = 0.;
    let mut count = 0;
    let mut maximum_force: f64 = 0.;
    for q in input["quads"].as_array().ok_or("missing physical quads")? {
        let id = q["element"].as_u64().ok_or("invalid quad id")?;
        let c = controls[&id];
        let (mut point, folded, _) = create_quad(&input, q, law)?;
        let r = point.advance(native::VelocityStep {
            corners: folded,
            velocity: [[0.; 3]; 4],
            angular: [[0.; 3]; 4],
            dt: 0.,
            time: 0.,
            reference_start: 0.,
        })?;
        let mut after = [0.; 49];
        // The mode4 audit deliberately masks unused SMSTR slots34..40.
        for i in (0..34).chain(40..49) {
            after[i] = c["after"][i]
                .as_f64()
                .ok_or("invalid active caller observation")?;
        }
        check(r.geometry.area, after[16], "startup area", &mut worst)?;
        check(
            r.material.material.sound_speed,
            after[12],
            "startup sound",
            &mut worst,
        )?;
        for i in 0..3 {
            check(
                r.strain.total[i],
                after[23 + i],
                "startup shell strain",
                &mut worst,
            )?;
            check(
                r.shell_stress[i],
                after[26 + i],
                "startup shell stress",
                &mut worst,
            )?;
        }
        for (a, b) in r.geometry.frame.into_iter().flatten().zip(&after[40..49]) {
            check(a, *b, "startup frame", &mut worst)?;
        }
        if r.reported_work_increment != 0.
            || r.reported_work != 0.
            || r.hourglass.reported_work != 0.
            || r.kinematics.raw != [0.; 8]
            || r.viscosity_coefficient != 0.
        {
            return Err("nonzero startup work or rates".into());
        }
        if !point.initial_energy().is_finite()
            || !point.material_state().shear_tangent.is_finite()
            || r.timestep.dt <= 0.
        {
            return Err("invalid native startup state or stability".into());
        }
        for force in r.force {
            maximum_force = maximum_force.max(force.abs());
        }
        count += 1;
    }
    if count != 588 {
        return Err("incomplete physical quad startup".into());
    }
    Ok(
        serde_json::json!({"quads":count,"worst_component_budget":worst,"maximum_startup_force":maximum_force,"full_case_qualified":false,"physical_work_certified":false,"scope":"Independent complete588-quad zero-time caller only; no END40 trajectory."}),
    )
}
fn validate_runtime(path: Option<&std::path::Path>) -> Result<Value, String> {
    let input: Value = serde_json::from_str(include_str!(
        "../../sonium-fem/tests/fixtures/fabric58_reference_inputs.json"
    ))
    .map_err(|e| e.to_string())?;
    let observed: Value = serde_json::from_reader(GzDecoder::new(
        File::open(path.unwrap_or_else(|| {
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_quad_runtime.json.gz"
            ))
        }))
        .map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    if observed["commit"] != input["commit"] || observed["full_case_qualified"] != false {
        return Err("changed runtime provenance".into());
    }
    let mut quads = BTreeMap::new();
    for q in input["quads"].as_array().ok_or("missing physical quads")? {
        quads.insert(q["element"].as_u64().ok_or("invalid element")?, q);
    }
    let controls = observed["controls"]
        .as_array()
        .ok_or("missing runtime controls")?;
    let diagnostic_subset = observed["diagnostic_subset"].as_bool().unwrap_or(false);
    if (!diagnostic_subset && controls.len() != 588) || controls.is_empty() || controls.len() > 588
    {
        return Err("incomplete runtime quad histories".into());
    }
    let expected_updates = if diagnostic_subset {
        let mut updates = 0;
        for control in controls {
            let steps = control["steps"]
                .as_array()
                .ok_or("missing diagnostic steps")?;
            if steps.is_empty()
                || steps.len() > 512
                || steps
                    .iter()
                    .enumerate()
                    .any(|(cycle, step)| step["cycle"].as_u64() != Some(cycle as u64))
            {
                return Err("contiguous bounded diagnostic operator epochs required".into());
            }
            updates += steps.len();
        }
        updates
    } else {
        3528
    };
    // Older traces read EANI(I), while MHVIS3 writes NFT+NUMELS+I.
    // Only the corrected observer can validate per-element hourglass work.
    let hourglass_work_verified = observed["source_provenance"][0]["runtime_trace"]["hourglass_work_source"]
        == "EANI(NFT+NUMELS+I), updated by MHVIS3";
    let law = original_law()?;
    let mut worst: f64 = 0.;
    let mut count = 0;
    let mut maximum_force: f64 = 0.;
    let mut errors = BTreeMap::<String, Value>::new();
    let mut scalar_errors = BTreeMap::<String, Value>::new();
    for c in controls {
        let id = c["element"].as_u64().ok_or("invalid runtime element")?;
        let (mut point, folded, reference) = create_quad(&input, quads[&id], law)?;
        let volume = native::kernel::Geometry::from_current(folded)?.area * 0.3;
        check(
            volume,
            c["initial_volume"]
                .as_f64()
                .ok_or("missing initial volume")?,
            "initial folded volume",
            &mut worst,
        )?;
        for s in c["steps"].as_array().ok_or("missing runtime steps")? {
            let mut corners = [[0.; 3]; 4];
            let mut velocity = [[0.; 3]; 4];
            let mut angular = [[0.; 3]; 4];
            for n in 0..4 {
                corners[n] = array(&s["corners"][n])?;
                velocity[n] = array(&s["velocity"][n])?;
                angular[n] = array(&s["angular"][n])?;
            }
            let r = point.advance(native::VelocityStep {
                corners,
                velocity,
                angular,
                dt: s["dt"].as_f64().ok_or("missing dt")?,
                time: s["time"].as_f64().ok_or("missing time")?,
                reference_start: 0.,
            })?;
            let before = array::<78>(&s["before"])?;
            let after = array::<107>(&s["after"])?;
            let label = format!("element{id}/cycle{}", s["cycle"]);
            for (name, native, source) in [
                ("area", r.geometry.area, after[6]),
                ("volume", r.geometry.area * 0.3, after[7]),
                ("sound", r.material.material.sound_speed, after[78]),
                ("viscosity factor", r.timestep.viscosity_factor, after[79]),
                ("adjusted length", r.timestep.adjusted_length, after[80]),
                (
                    "translation stiffness",
                    r.timestep.translation_stiffness,
                    after[81],
                ),
                (
                    "rotation stiffness",
                    r.timestep.rotation_stiffness,
                    after[82],
                ),
                (
                    "timestep",
                    r.timestep.dt,
                    s["element_dt"].as_f64().ok_or("missing element timestep")?,
                ),
                (
                    "reported material work",
                    point.initial_energy() + r.reported_work,
                    after[75],
                ),
            ] {
                let key = format!("cycle{}/{name}", s["cycle"]);
                let error = (native - source).abs();
                if scalar_errors
                    .get(&key)
                    .and_then(|v| v["absolute_error"].as_f64())
                    .unwrap_or(-1.)
                    < error
                {
                    scalar_errors.insert(key, serde_json::json!({"absolute_error":error,"element":id,"native":native,"source":source}));
                }
                check(native, source, &format!("{label}/{name}"), &mut worst)?;
            }
            if hourglass_work_verified {
                check(
                    r.hourglass.work_increment,
                    after[77] - before[77],
                    &format!("{label}/hourglass work increment"),
                    &mut worst,
                )?;
            }
            for (name, values, expected) in [
                ("strain", r.strain.total.to_vec(), &after[45..53]),
                (
                    "directions",
                    reference
                        .yarn_axes
                        .directions(&corners, r.geometry.frame)?
                        .directions()
                        .into_iter()
                        .flatten()
                        .collect(),
                    &after[61..65],
                ),
                ("increment", r.strain.increment.to_vec(), &after[53..61]),
                ("shell stress", r.shell_stress.to_vec(), &after[65..70]),
                (
                    "hourglass state",
                    point.hourglass_state().history.to_vec(),
                    &after[70..75],
                ),
                ("force", r.force.to_vec(), &after[83..107]),
            ] {
                for (component, (a, b)) in values.into_iter().zip(expected).enumerate() {
                    let key = format!("cycle{}/{name}", s["cycle"]);
                    let error = (a - *b).abs();
                    if errors
                        .get(&key)
                        .and_then(|v| v["absolute_error"].as_f64())
                        .unwrap_or(-1.)
                        < error
                    {
                        errors.insert(key, serde_json::json!({"absolute_error":error,"element":id,"component":component,"native":a,"source":b}));
                    }
                    check(a, *b, &format!("{label}/{name}"), &mut worst)?;
                }
            }
            for f in r.force {
                maximum_force = maximum_force.max(f.abs());
            }
            count += 1;
        }
    }
    if count != expected_updates {
        return Err("incomplete combined runtime coverage".into());
    }
    Ok(
        serde_json::json!({"diagnostic_subset":diagnostic_subset,"absolute_errors":errors,"scalar_errors":scalar_errors,"quad_updates":count,"worst_component_budget":worst,"maximum_force":maximum_force,"volume_caller_verified":true,"hourglass_work_verified":hourglass_work_verified,"full_case_qualified":false,"physical_work_certified":false,"scope":"Prescribed actual startup positions/velocities; native material, strain and hourglass histories. No independent nodal trajectory or END40 qualification."}),
    )
}
fn main() -> Result<(), String> {
    let runtime_path = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"startup":validate()?,"runtime":validate_runtime(runtime_path.as_deref())?})
        )
        .map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original LAW58 quad startup; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn every_original_quad_runtime_force_and_work_caller_matches_source() {
        super::validate_runtime(None).unwrap();
    }
    #[test]
    fn adaptive_force_epochs_and_corrected_hourglass_work_match_source() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_adaptive_quad_runtime.json.gz"
        ));
        let result = super::validate_runtime(Some(path)).unwrap();
        assert_eq!(result["hourglass_work_verified"], true);
        // All actual adaptive startup operators must retain source arithmetic.
        for (field, error) in result["absolute_errors"].as_object().unwrap() {
            assert_eq!(error["absolute_error"], 0., "{field}: {error}");
        }
    }
    #[test]
    fn extended_adaptive_operators_and_sound_speeds_match_source_exactly() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_adaptive_quad_extended_runtime.json.gz"
        ));
        let result = super::validate_runtime(Some(path)).unwrap();
        assert_eq!(result["diagnostic_subset"], true);
        assert_eq!(result["quad_updates"], 1026);
        for (field, error) in result["absolute_errors"].as_object().unwrap() {
            assert_eq!(error["absolute_error"], 0., "{field}: {error}");
        }
        for (field, error) in result["scalar_errors"].as_object().unwrap() {
            if field.ends_with("/sound") {
                assert_eq!(error["absolute_error"], 0., "{field}: {error}");
            }
        }
    }
    #[test]
    fn every_original_quad_startup_matches_actual_source_caller() {
        super::validate().unwrap();
    }
}
