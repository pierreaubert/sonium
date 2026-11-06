//! Complete original BOXBEAM shell-operation and full-mesh assembly checks.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/boxbeam_shells.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Old {
    material: native::material::State,
    hourglass: [f64; 5],
    hourglass_work: f64,
    mass_increment: f64,
}
#[derive(Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    nodes: [i64; 4],
    dt: f64,
    thickness: f64,
    corner_mass: f64,
    corners: [[f64; 3]; 4],
    velocity: [[f64; 6]; 4],
    old: Old,
    new_material: native::material::State,
    membrane: [f64; 3],
    curvature: [f64; 3],
    shear: [f64; 2],
    axes: [[f64; 3]; 3],
    gradient: [f64; 4],
    area: f64,
    checkerboard: [f64; 2],
    stiffness: [f64; 2],
    mass_increment: f64,
    force: [[f64; 6]; 4],
    hourglass_work: f64,
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}
fn material_values(state: &native::material::State) -> Vec<f64> {
    state
        .points
        .iter()
        .flat_map(|p| p.stress.into_iter().chain([p.plastic]))
        .chain(state.force)
        .chain(state.moment)
        .chain(state.energy)
        .chain([state.thickness])
        .collect()
}
fn validate() -> Result<serde_json::Value, String> {
    let state = native::State::original()?;
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/shell_runtime_source.json.gz");
    let fixture: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(p).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.source_history_values_unchanged != 30438
        || fixture.controls.len() != 5382
    {
        return Err("Original full shell control scope changed".into());
    }
    let mut worst = [0_f64; 9];
    let mut mass_error = 0_f64;
    for (i, c) in fixture.controls.iter().enumerate() {
        if c.cycle != [0, 1, 2, 100, 1000, 4000][i / 897] || c.element != (i % 897 + 1) as i64 {
            return Err("Incomplete original shell epoch".into());
        }
        let q = state
            .model
            .quads
            .get(&c.element)
            .ok_or("missing physical shell")?;
        if c.nodes != q.nodes || c.thickness != q.geometry.thickness {
            return Err("Original physical connectivity or section changed".into());
        }
        mass_error = mass_error.max(
            (q.geometry.lumped_masses(state.model.material.density)[0] - c.corner_mass).abs()
                / c.corner_mass,
        );
        let old = native::Element {
            material: c.old.material.clone(),
            hourglass: c.old.hourglass,
            hourglass_work: c.old.hourglass_work,
            mass_increment: c.old.mass_increment,
        };
        let out = native::element(
            c.corners,
            c.velocity,
            q,
            &state.model.material,
            &old,
            native::Controls {
                dt: c.dt,
                target: 0.0015,
                factor: 0.67,
            },
        )?;
        let actual = [
            out.frame.axes.into_iter().flatten().collect::<Vec<_>>(),
            out.frame.px.into_iter().chain(out.frame.py).collect(),
            [out.frame.area]
                .into_iter()
                .chain(out.frame.checkerboard)
                .collect(),
            out.increment
                .membrane
                .into_iter()
                .chain(out.increment.curvature)
                .chain(out.increment.shear)
                .collect(),
            material_values(&out.element.material),
            out.force.into_iter().flatten().collect(),
            out.stiffness.to_vec(),
            vec![out.element.mass_increment],
            vec![out.element.hourglass_work],
        ];
        let expected = [
            c.axes.into_iter().flatten().collect::<Vec<_>>(),
            c.gradient.to_vec(),
            [c.area].into_iter().chain(c.checkerboard).collect(),
            c.membrane
                .into_iter()
                .chain(c.curvature)
                .chain(c.shear)
                .collect(),
            material_values(&c.new_material),
            c.force.into_iter().flatten().collect(),
            c.stiffness.to_vec(),
            vec![c.mass_increment],
            vec![c.hourglass_work],
        ];
        for k in 0..9 {
            for (a, b) in actual[k].iter().zip(&expected[k]) {
                let error = (a - b).abs() / b.abs().max(1.);
                worst[k] = worst[k].max(error);
                if !error.is_finite() || error > 2e-12 {
                    return Err(format!(
                        "Shell cycle {},element {},field {k}:native {a},source {b},error {error}",
                        c.cycle, c.element
                    ));
                }
            }
        }
    }
    if mass_error > 2e-14 {
        return Err("Native physical corner mass differs from original MSC".into());
    }
    let positions: BTreeMap<_, _> = state
        .model
        .nodes
        .iter()
        .map(|(&id, n)| (id, n.position))
        .collect();
    let velocity: BTreeMap<_, _> = state
        .model
        .nodes
        .keys()
        .map(|&id| {
            (
                id,
                [
                    0.,
                    0.,
                    if state.model.driven.contains(&id) {
                        state.model.imposed_velocity
                    } else {
                        0.
                    },
                    0.,
                    0.,
                    0.,
                ],
            )
        })
        .collect();
    let initial = state.evaluate(
        &positions,
        &velocity,
        native::Controls {
            dt: 0.,
            target: 0.0015,
            factor: 0.67,
        },
    )?;
    let startup_force = initial
        .force
        .values()
        .flatten()
        .map(|v| v.abs())
        .fold(0_f64, f64::max);
    if initial.elements.len() != 897
        || initial.force.len() != 979
        || initial.stiffness.len() != 897
        || !initial.timestep.is_finite()
        || initial.timestep <= 0.
        || startup_force > 1e-20
    {
        return Err("Original full-mesh shell startup failed".into());
    }
    Ok(
        serde_json::json!({"shell_controls":5382,"nodal_force_moment_controls":129168,"nodes":979,"shells":897,
        "error_fields":["frame","gradient","area_checkerboard","strain_curvature_shear","material_resultants_work","global_force_moment","stiffness","mass_increment","hourglass_work"],
        "worst_scaled_errors":worst,"worst_relative_corner_mass_error":mass_error,"startup_force_roundoff":startup_force,"source_history_values_unchanged":30438,
        "full_case_qualified":false,"physical_work_certified":false,
        "scope":"Full897-shell native kinematics,material/hourglass histories,global restoring forces/moments and AMS increments. Six-epoch observed-state operator controls and complete979-node assembly only;contact,nonlocal acceleration,prescribed-motion integration and original full-case history/work qualification remain incomplete."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: full original BOXBEAM shell force assembly;no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_original_shell_operation_matches_source() {
        validate().unwrap();
    }
    #[test]
    fn membrane_patch_has_analytical_traction_and_energy() {
        let state = native::State::original().unwrap();
        let q = &state.model.quads[&1];
        let t = q.geometry.thickness;
        let x = [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]];
        let v = x.map(|p| [1e-5 * p[0], 0., 0., 0., 0., 0.]);
        let old = native::Element {
            material: native::material::State::new(t).unwrap(),
            hourglass: [0.; 5],
            hourglass_work: 0.,
            mass_increment: 0.,
        };
        let out = native::element(
            x,
            v,
            q,
            &state.model.material,
            &old,
            native::Controls {
                dt: 1.,
                target: 0.0015,
                factor: 0.67,
            },
        )
        .unwrap();
        let e = state.model.material.young;
        let nu = state.model.material.poisson;
        let a = e / (1. - nu * nu);
        let sx = a * 1e-5;
        let sy = nu * sx;
        assert!((out.force[0][0] + sx * t).abs() < 1e-14);
        assert!((out.force[0][1] + sy * t).abs() < 1e-14);
        assert!((out.force[2][0] - sx * t).abs() < 1e-14);
        assert!((out.element.material.energy[0] - 0.5 * sx * 1e-5 * 4. * t).abs() < 1e-18);
        assert!(out.element.material.points.iter().all(|p| p.plastic == 0.));
    }
    #[test]
    fn incomplete_or_invalid_late_mesh_state_cannot_commit() {
        let state = native::State::original().unwrap();
        let mut x: BTreeMap<_, _> = state
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        let v = state.model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let controls = native::Controls {
            dt: 0.001,
            target: 0.0015,
            factor: 0.67,
        };
        x.get_mut(&990).unwrap()[0] = f64::NAN;
        assert!(state.evaluate(&x, &v, controls).is_err());
        assert!(
            state.elements.values().all(
                |e| e.mass_increment == 0. && e.material.points.iter().all(|p| p.plastic == 0.)
            )
        );
        x.remove(&990);
        assert!(state.evaluate(&x, &v, controls).is_err());
    }
}
