//! Compiled DKT operator controls using LEAK geometries; original LEAK selects TR3.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/dkt_geometry.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Shape {
    corners: [[f64; 3]; 3],
    reference_local: [f64; 4],
}
#[derive(Deserialize)]
struct Control {
    geometry: usize,
    mode: usize,
    dt: f64,
    velocity: [[f64; 3]; 3],
    angular: [[f64; 3]; 3],
    stress: [f64; 3],
    moment: [f64; 3],
    thickness: f64,
    packed: Vec<f64>,
    gauss: Vec<Vec<f64>>,
    force: [f64; 18],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    shapes: Vec<Shape>,
    controls: Vec<Control>,
}
fn compare(
    a: f64,
    b: f64,
    label: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / b.abs().max(1.);
    if !error.is_finite() || error > 1e-12 {
        return Err(format!("{label}: {a} != {b}, scaled error {error}"));
    }
    let value = worst.entry(label).or_default();
    *value = value.max(error);
    Ok(())
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/dkt_source.json.gz"
    );
    let data: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || data.full_case_qualified
        || data.shapes.len() != 81
        || data.controls.len() != 1944
    {
        return Err("DKT fixture scope/provenance".into());
    }
    let mut worst = BTreeMap::new();
    for (id, c) in data.controls.iter().enumerate() {
        let s = data.shapes.get(c.geometry).ok_or("unknown DKT geometry")?;
        let local = [
            [s.reference_local[0], s.reference_local[1]],
            [s.reference_local[2], s.reference_local[3]],
        ];
        let frozen = match c.mode {
            1 => Some(local),
            11 => None,
            _ => return Err("unknown DKT mode".into()),
        };
        let g = native::Geometry::new(s.corners, frozen)?;
        let k = g.kinematics(c.velocity, c.angular, c.dt)?;
        let mut actual = Vec::new();
        actual.extend(g.frame.into_iter().flatten());
        actual.extend(g.local.into_iter().flatten());
        actual.extend([g.area, g.determinant, g.integration_area]);
        actual.extend(g.gradient);
        actual.extend(k.x);
        actual.extend(k.y);
        actual.extend(k.z);
        actual.extend(k.rx);
        actual.extend(k.ry);
        actual.extend(g.membrane_increment(&k, c.dt));
        actual.push(g.characteristic_length(c.thickness, 0.35));
        if actual.len() != 36 || c.packed.len() != 36 || c.gauss.len() != 3 {
            return Err("DKT geometry output arity".into());
        }
        for (a, b) in actual.into_iter().zip(&c.packed) {
            compare(a, *b, "geometry/velocity/increments", &mut worst)
                .map_err(|e| format!("control {id}: {e}"))?;
        }
        for ((ksi_eta, expected), point) in
            native::gauss_points().into_iter().zip(&c.gauss).zip(0..)
        {
            let b = g.bending(ksi_eta[0], ksi_eta[1]);
            let values: Vec<_> =
                b.z.into_iter()
                    .flatten()
                    .chain(b.rx.into_iter().flatten())
                    .chain(b.ry.into_iter().flatten())
                    .chain(b.curvature(&k))
                    .collect();
            if values.len() != 27 || expected.len() != 27 {
                return Err("DKT Gauss output arity".into());
            }
            for (a, b) in values.into_iter().zip(expected) {
                compare(a, *b, "bending/curvature", &mut worst)
                    .map_err(|e| format!("control {id} Gauss {point}: {e}"))?;
            }
        }
        for (a, b) in g
            .internal_force(c.stress, c.moment, c.thickness)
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
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: 1944 compiled DKT operator controls; original LEAK uses TR3");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_and_distorted_triangles_match_all_compiled_operators() {
        validate().unwrap();
    }
    #[test]
    fn rigid_translation_and_zero_step_rotation_have_no_deformation() {
        let corners = [[0., 0., 0.], [2., 0.1, 0.3], [0.2, 3., -0.1]];
        let g = native::Geometry::new(corners, None).unwrap();
        let k = g
            .kinematics([[0.1, 0.2, 0.3]; 3], [[0.; 3]; 3], 0.03)
            .unwrap();
        assert_eq!(g.membrane_increment(&k, 0.03), [0.; 3]);
        for [ksi, eta] in native::gauss_points() {
            assert_eq!(g.bending(ksi, eta).curvature(&k), [0.; 3]);
        }
        let velocity = corners.map(|[x, y, _]| [-0.02 * y, 0.02 * x, 0.]);
        let k = g.kinematics(velocity, [[0., 0., 0.02]; 3], 0.).unwrap();
        assert!(g.membrane_increment(&k, 1.).iter().all(|v| v.abs() < 1e-14));
        for [ksi, eta] in native::gauss_points() {
            assert!(
                g.bending(ksi, eta)
                    .curvature(&k)
                    .iter()
                    .all(|v| v.abs() < 1e-14)
            );
        }
    }
    #[test]
    fn force_operator_is_dual_to_membrane_and_curvature_rates() {
        let g =
            native::Geometry::new([[0., 0., 0.], [2., 0.1, 0.3], [0.2, 3., -0.1]], None).unwrap();
        let v = [[0.1, 0.2, 0.3], [0.4, -0.3, 0.2], [-0.2, 0.3, 0.1]];
        let r = [
            [0.01, -0.02, 0.03],
            [0.03, 0.02, -0.01],
            [-0.01, 0.04, 0.02],
        ];
        let k = g.kinematics(v, r, 0.).unwrap();
        let stress = [0.03, -0.02, 0.01];
        let moment = [0.003, -0.002, 0.001];
        let t = 0.3;
        let f = g.internal_force(stress, moment, t);
        let mut power = 0.;
        for i in 0..3 {
            for j in 0..3 {
                power += f[6 * i + j] * v[i][j] + f[6 * i + 3 + j] * r[i][j];
            }
        }
        let mut expected = g.area
            * t
            * stress
                .iter()
                .zip(g.membrane_increment(&k, 1.))
                .map(|(s, e)| s * e)
                .sum::<f64>();
        for [ksi, eta] in native::gauss_points() {
            expected += (g.area * t / 3.)
                * t
                * moment
                    .iter()
                    .zip(g.bending(ksi, eta).curvature(&k))
                    .map(|(s, e)| s * e)
                    .sum::<f64>();
        }
        assert!((power - expected).abs() < 1e-14);
        for j in 0..3 {
            assert!((f[j] + f[6 + j] + f[12 + j]).abs() < 1e-15);
        }
    }
    #[test]
    fn mode11_uses_current_shape_and_mode1_retains_reference_shape() {
        let corners = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]];
        let current = native::Geometry::new(corners, None).unwrap();
        let frozen = native::Geometry::new(corners, Some([[1., 0.], [0., 1.]])).unwrap();
        assert_eq!(current.area, 2.);
        assert_eq!(frozen.area, 0.5);
        assert_eq!(current.integration_area, frozen.integration_area);
        assert!(native::Geometry::new([[0.; 3]; 3], None).is_err());
        assert!(native::Geometry::new(corners, Some([[0.; 2]; 2])).is_err());
        assert!(
            current
                .kinematics([[f64::NAN; 3]; 3], [[0.; 3]; 3], 0.)
                .is_err()
        );
        assert!(current.kinematics([[0.; 3]; 3], [[0.; 3]; 3], -1.).is_err());
    }
}
