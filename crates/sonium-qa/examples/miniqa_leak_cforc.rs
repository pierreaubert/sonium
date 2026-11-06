//! Compiled-source controls for the original ordinary IHBE4 quadrilateral operators.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/cforc_geometry.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Shape {
    corners: [[f64; 3]; 4],
    reference_local: [f64; 6],
}
#[derive(Deserialize)]
struct Control {
    geometry: usize,
    dt: f64,
    velocity: [[f64; 3]; 4],
    angular: [[f64; 3]; 4],
    initial_strain: [f64; 8],
    stress: [f64; 5],
    moment: [f64; 3],
    thickness: f64,
    hourglass_force: [[f64; 3]; 3],
    hourglass_moment: [[f64; 4]; 2],
    geometry_fields: Vec<f64>,
    raw: Vec<f64>,
    strain: Vec<f64>,
    force: [f64; 24],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    #[serde(default = "frozen_mode")]
    strain_mode: u8,
    full_case_qualified: bool,
    shapes: Vec<Shape>,
    controls: Vec<Control>,
}
fn frozen_mode() -> u8 {
    11
}
fn compare(
    a: f64,
    b: f64,
    label: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / b.abs().max(1.);
    if !error.is_finite() || error > 1e-12 {
        return Err(format!("{label}: {a} != {b},error {error}"));
    }
    let value = worst.entry(label).or_default();
    *value = value.max(error);
    Ok(())
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    validate_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/cforc_runtime_source.json.gz"
    ))
}
fn validate_path(path: &str) -> Result<BTreeMap<&'static str, f64>, String> {
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    let expected_shapes = match f.strain_mode {
        11 => 1773,
        4 => 1764,
        2 => 1050,
        _ => return Err("unsupported fixture strain mode".into()),
    };
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.shapes.len() != expected_shapes
        || f.controls.len() != 12 * expected_shapes
    {
        return Err("ordinary quad fixture scope/provenance".into());
    }
    let mut worst = BTreeMap::new();
    for (id, c) in f.controls.iter().enumerate() {
        let shape = f
            .shapes
            .get(c.geometry)
            .ok_or("unknown ordinary quad shape")?;
        let g = if f.strain_mode != 11 {
            native::Geometry::from_current(shape.corners)?
        } else {
            native::Geometry::from_corners(shape.corners, shape.reference_local)?
        };
        if c.geometry_fields.len() != 30 || c.raw.len() != 28 || c.strain.len() != 16 {
            return Err("ordinary quad fixture arity".into());
        }
        for (a, b) in g
            .frame
            .into_iter()
            .flatten()
            .chain(g.local)
            .chain(g.coefficient)
            .chain([g.area])
            .chain(g.hourglass)
            .chain(g.displacement.into_iter().flatten())
            .zip(&c.geometry_fields)
        {
            compare(a, *b, "geometry", &mut worst).map_err(|e| format!("control{id}: {e}"))?;
        }
        let k = if f.strain_mode == 2 {
            g.stabilized_kinematics(c.velocity, c.angular, c.dt)?
        } else {
            g.kinematics(c.velocity, c.angular, c.dt)?
        };
        for (a, b) in k
            .raw
            .into_iter()
            .chain(k.velocity.into_iter().flatten())
            .chain(k.rotation.into_iter().flatten())
            .zip(&c.raw)
        {
            compare(a, *b, "deformation and local velocities", &mut worst)
                .map_err(|e| format!("control{id}: {e}"))?;
        }
        let strains = g.strains(&k, c.initial_strain, c.dt)?;
        for (a, b) in strains
            .increment
            .into_iter()
            .chain(strains.total)
            .zip(&c.strain)
        {
            compare(a, *b, "increment and total strains", &mut worst)
                .map_err(|e| format!("control{id}: {e}"))?;
        }
        let loads = native::HourglassLoads {
            force: c.hourglass_force,
            moment: c.hourglass_moment,
        };
        let force = if f.strain_mode == 2 {
            g.multilayer_force(c.stress, c.moment, c.thickness, loads)?
        } else {
            g.internal_force(c.stress, c.moment, c.thickness, loads)?
        };
        for (a, b) in force.into_iter().zip(c.force) {
            compare(a, b, "global forces and moments", &mut worst)
                .map_err(|e| format!("control{id}: {e}"))?;
        }
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    let result = match std::env::args().nth(1) {
        Some(path) => validate_path(&path)?,
        None => validate()?,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: selected ordinary-quad operator controls; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn corners() -> [[f64; 3]; 4] {
        [[0., 0., 0.], [2., 0., 0.], [2., 3., 0.], [0., 3., 0.]]
    }
    fn geometry() -> native::Geometry {
        native::Geometry::from_corners(corners(), [2., 0., 2., 3., 0., 3.]).unwrap()
    }
    #[test]
    fn all_original_and_distorted_operators_match_compiled_source() {
        validate().unwrap();
    }
    #[test]
    fn finite_strain_original_law58_operators_match_compiled_source() {
        validate_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_cforc_source.json.gz"
        ))
        .unwrap();
    }
    #[test]
    fn idel_stabilized_multilayer_operators_match_compiled_source() {
        validate_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/INTERF/INT_7/idel7=2/quad_operators_source.json.gz"
        ))
        .unwrap();
    }
    #[test]
    fn translation_and_zero_step_rigid_rotation_have_zero_strain_rates() {
        let g = geometry();
        let k = g
            .kinematics([[0.2, -0.3, 0.4]; 4], [[0.; 3]; 4], 0.005)
            .unwrap();
        assert!(k.raw.iter().all(|v| v.abs() < 1e-14));
        let omega = [0.01, -0.02, 0.03];
        let v = corners().map(|[x, y, z]| {
            [
                omega[1] * z - omega[2] * y,
                omega[2] * x - omega[0] * z,
                omega[0] * y - omega[1] * x,
            ]
        });
        let k = g.kinematics(v, [omega; 4], 0.).unwrap();
        assert!(k.raw.iter().all(|v| v.abs() < 1e-14));
    }
    #[test]
    fn membrane_total_is_refreshed_while_shear_and_curvature_accumulate() {
        let current = corners().map(|[x, y, z]| [1.1 * x, 1.2 * y, z]);
        let g = native::Geometry::from_corners(current, [2., 0., 2., 3., 0., 3.]).unwrap();
        let k = g.kinematics([[0.; 3]; 4], [[0.; 3]; 4], 0.).unwrap();
        let s = g.strains(&k, [99.; 8], 0.).unwrap();
        assert!((s.total[0] - 0.1).abs() < 1e-14);
        assert!((s.total[1] - 0.2).abs() < 1e-14);
        assert!(s.total[2].abs() < 1e-14);
        assert_eq!(&s.total[3..], &[99.; 5]);
    }
    #[test]
    fn finite_geometry_updates_area_and_accumulates_membrane_strain() {
        let current = corners().map(|[x, y, z]| [1.1 * x, 1.2 * y, z]);
        let g = native::Geometry::from_current(current).unwrap();
        assert!((g.area - 7.92).abs() < 1e-14);
        let v = current.map(|[x, y, _]| [0.02 * x, -0.03 * y, 0.]);
        let k = g.kinematics(v, [[0.; 3]; 4], 0.005).unwrap();
        let s = g.strains(&k, [0.4; 8], 0.005).unwrap();
        assert!((s.total[0] - 0.4001).abs() < 1e-14);
        assert!((s.total[1] - 0.39985).abs() < 1e-14);
        assert!((s.total[2] - 0.4).abs() < 1e-14);
        let zero = g.kinematics([[0.; 3]; 4], [[0.; 3]; 4], 0.).unwrap();
        assert_eq!(g.strains(&zero, s.total, 0.).unwrap().total, s.total);
        assert!(native::Geometry::from_current([[0.; 3]; 4]).is_err());
        assert!(native::Geometry::from_current([[f64::NAN; 3]; 4]).is_err());
    }
    #[test]
    fn material_force_and_rate_operators_are_work_duals() {
        let g = geometry();
        let velocity = [
            [0.02, 0.03, -0.01],
            [-0.03, 0.01, 0.04],
            [0.02, -0.01, 0.05],
            [0.01, 0.04, -0.02],
        ];
        let angular = [
            [0.01, 0.02, 0.],
            [-0.03, 0.04, 0.],
            [0.02, -0.01, 0.],
            [0.02, 0.01, 0.],
        ];
        let k = g.kinematics(velocity, angular, 0.).unwrap();
        let stress = [0.02, -0.01, 0.04, -0.005, 0.007];
        let moment = [0.003, -0.004, 0.002];
        let t = 0.3;
        let force = g
            .internal_force(stress, moment, t, Default::default())
            .unwrap();
        let mut nodal_power = 0.;
        for n in 0..4 {
            for axis in 0..3 {
                nodal_power += force[n * 6 + axis] * velocity[n][axis]
                    + force[n * 6 + axis + 3] * angular[n][axis];
            }
        }
        let power = t * stress.iter().zip(k.raw).map(|(s, v)| s * v).sum::<f64>()
            + t * t
                * moment
                    .iter()
                    .zip(&k.raw[5..])
                    .map(|(m, v)| m * v)
                    .sum::<f64>();
        assert!((nodal_power - power).abs() < 1e-14);
        for axis in 0..3 {
            assert!((0..4).map(|n| force[6 * n + axis]).sum::<f64>().abs() < 1e-15);
        }
    }
    #[test]
    fn rejects_invalid_geometry_inputs_and_overflow() {
        assert!(native::Geometry::from_corners([[0.; 3]; 4], [2., 0., 2., 3., 0., 3.]).is_err());
        assert!(native::Geometry::from_corners(corners(), [0.; 6]).is_err());
        let g = geometry();
        assert!(g.kinematics([[f64::NAN; 3]; 4], [[0.; 3]; 4], 0.).is_err());
        assert!(g.kinematics([[0.; 3]; 4], [[0.; 3]; 4], -1.).is_err());
        assert!(
            g.internal_force([f64::MAX; 5], [f64::MAX; 3], f64::MAX, Default::default())
                .is_err()
        );
    }
}
