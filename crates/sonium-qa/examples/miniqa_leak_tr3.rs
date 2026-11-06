//! Source controls for the selected legacy-frame TR3 runtime operators.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/tr3_geometry.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Shape {
    corners: [[f64; 3]; 3],
    reference_local: [f64; 3],
}
#[derive(Deserialize)]
struct Control {
    geometry: usize,
    dt: f64,
    velocity: [[f64; 3]; 3],
    angular: [[f64; 3]; 3],
    initial_strain: [f64; 8],
    stress: [f64; 5],
    moment: [f64; 3],
    thickness: f64,
    geometry_fields: Vec<f64>,
    raw: Vec<f64>,
    strain: Vec<f64>,
    force: [f64; 18],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    #[serde(default = "original_material")]
    material: u8,
    full_case_qualified: bool,
    shapes: Vec<Shape>,
    controls: Vec<Control>,
}
fn original_material() -> u8 {
    19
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
    let e = worst.entry(label).or_default();
    *e = e.max(error);
    Ok(())
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    validate_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/tr3_runtime_source.json.gz"
    ))
}
fn validate_path(path: &str) -> Result<BTreeMap<&'static str, f64>, String> {
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    let shapes = match f.material {
        19 => 81,
        58 => 72,
        _ => return Err("unsupported triangle material".into()),
    };
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.shapes.len() != shapes
        || f.controls.len() != 12 * shapes
    {
        return Err("TR3 control scope/provenance".into());
    }
    let mut worst = BTreeMap::new();
    for (id, c) in f.controls.iter().enumerate() {
        let s = f.shapes.get(c.geometry).ok_or("unknown TR3 shape")?;
        let g = if f.material == 58 {
            native::Geometry::from_current(s.corners)?
        } else {
            native::Geometry::from_corners(s.corners, s.reference_local)?
        };
        let values: Vec<_> = g
            .frame
            .into_iter()
            .flatten()
            .chain(g.local)
            .chain(g.coefficient)
            .chain([g.area, g.characteristic_length])
            .chain(g.displacement)
            .collect();
        if values.len() != 20
            || c.geometry_fields.len() != 20
            || c.raw.len() != 11
            || c.strain.len() != 16
        {
            return Err("TR3 control field arity".into());
        }
        for (a, b) in values.into_iter().zip(&c.geometry_fields) {
            compare(a, *b, "geometry", &mut worst).map_err(|e| format!("control {id}: {e}"))?;
        }
        let k = g.kinematics(c.velocity, c.angular, c.dt)?;
        for (a, b) in k.raw.into_iter().chain(k.velocity_modes).zip(&c.raw) {
            compare(a, *b, "raw deformation", &mut worst)
                .map_err(|e| format!("control {id}: {e}"))?;
        }
        let strain = g.strains(&k, c.initial_strain, c.dt)?;
        for (a, b) in strain
            .increment
            .into_iter()
            .chain(strain.total)
            .zip(&c.strain)
        {
            compare(a, *b, "increment/total strains", &mut worst)
                .map_err(|e| format!("control {id}: {e}"))?;
        }
        for (a, b) in g
            .internal_force(c.stress, c.moment, c.thickness)?
            .into_iter()
            .zip(c.force)
        {
            compare(a, b, "global force/moment", &mut worst)
                .map_err(|e| format!("control {id}: {e}"))?;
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
    println!("SUCCESS: selected TR3 runtime operator controls; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn geometry() -> native::Geometry {
        native::Geometry::from_corners([[0., 0., 0.], [2., 0., 0.], [0.2, 3., 0.]], [2., 0.2, 3.])
            .unwrap()
    }
    #[test]
    fn all_original_and_distorted_shapes_match_compiled_source() {
        validate().unwrap();
    }
    #[test]
    fn law58_current_triangle_operators_match_compiled_source() {
        validate_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_tr3_geometry_source.json.gz"
        ))
        .unwrap();
    }
    #[test]
    fn zero_step_rigid_motion_and_translation_do_not_strain_the_shell() {
        let g = geometry();
        let corners = [[0., 0., 0.], [2., 0., 0.], [0.2, 3., 0.]];
        let k = g
            .kinematics([[0.1, 0.2, 0.3]; 3], [[0.; 3]; 3], 0.03)
            .unwrap();
        assert!(k.raw.iter().all(|v| v.abs() < 1e-14));
        let omega = [0.01, -0.02, 0.03];
        let v = corners.map(|[x, y, z]| {
            [
                omega[1] * z - omega[2] * y,
                omega[2] * x - omega[0] * z,
                omega[0] * y - omega[1] * x,
            ]
        });
        let k = g.kinematics(v, [omega; 3], 0.).unwrap();
        assert!(k.raw.iter().all(|v| v.abs() < 1e-14));
    }
    #[test]
    fn membrane_total_comes_from_displacement_while_other_strains_accumulate() {
        let g = native::Geometry::from_corners(
            [[0., 0., 0.], [2.2, 0., 0.], [0.3, 3.3, 0.]],
            [2., 0.2, 3.],
        )
        .unwrap();
        let k = g.kinematics([[0.; 3]; 3], [[0.; 3]; 3], 0.).unwrap();
        let a = g.strains(&k, [99.; 8], 0.).unwrap();
        assert!((a.total[0] - 0.1).abs() < 1e-14);
        assert!((a.total[1] - 0.1).abs() < 1e-14);
        assert!(a.total[..3].iter().all(|v| v.abs() < 1.));
        assert_eq!(&a.total[3..], &[99.; 5]);
    }
    #[test]
    fn force_operator_is_dual_to_membrane_shear_and_curvature_rates() {
        let g = geometry();
        let v = [[0.1, 0.2, 0.3], [0.4, -0.3, 0.2], [-0.2, 0.3, 0.1]];
        let r = [
            [0.01, -0.02, 0.03],
            [0.03, 0.02, -0.01],
            [-0.01, 0.04, 0.02],
        ];
        let stress = [0.03, -0.02, 0.01, 0.004, -0.006];
        let moment = [0.003, -0.002, 0.001];
        let t = 0.3;
        let k = g.kinematics(v, r, 0.).unwrap();
        let f = g.internal_force(stress, moment, t).unwrap();
        let mut power = 0.;
        for i in 0..3 {
            for j in 0..3 {
                power += f[6 * i + j] * v[i][j] + f[6 * i + 3 + j] * r[i][j];
            }
        }
        let expected = t * stress.iter().zip(k.raw).map(|(s, e)| s * e).sum::<f64>()
            + t * t
                * moment
                    .iter()
                    .zip(&k.raw[5..])
                    .map(|(s, e)| s * e)
                    .sum::<f64>();
        assert!((power - expected).abs() < 1e-14, "{power} != {expected}");
        for i in 0..3 {
            assert!((f[i] + f[6 + i] + f[12 + i]).abs() < 1e-15);
        }
    }
    #[test]
    fn rejects_invalid_geometry_state_and_overflow() {
        assert!(native::Geometry::from_corners([[0.; 3]; 3], [2., 0.2, 3.]).is_err());
        assert!(
            native::Geometry::from_corners([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]], [0.; 3])
                .is_err()
        );
        let g = geometry();
        assert!(g.kinematics([[f64::NAN; 3]; 3], [[0.; 3]; 3], 0.).is_err());
        assert!(g.kinematics([[0.; 3]; 3], [[0.; 3]; 3], -1.).is_err());
        assert!(
            g.internal_force([f64::MAX; 5], [f64::MAX; 3], f64::MAX)
                .is_err()
        );
    }
}
