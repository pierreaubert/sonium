//! Symmetric convected Q4 geometry shared by original crash fixtures.

// Rust guideline compliant 2026-02-21
use sonium_fem::mesh::Point;
use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;
use sonium_fem::physics::solid::shell::{QuadShellElement, ShellSection};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
// Symmetric convected frame bisects the two current covariant directions.
// Geometry is still evaluated by the production Q4 center operator.
pub fn symmetric_geometry(
    corners: [[f64; 3]; 4],
    section: ShellSection,
) -> Result<Q4CrashGeom, String> {
    let points = corners.map(|p| Point::new_3d(p[0], p[1], p[2]));
    let mut quad = QuadShellElement::from_points_with_section(
        [0, 1, 2, 3],
        &points[0],
        &points[1],
        &points[2],
        &points[3],
        section,
    );
    let a = sub(add(corners[1], corners[2]), add(corners[0], corners[3]));
    let b = sub(add(corners[2], corners[3]), add(corners[0], corners[1]));
    let normalize = |v: [f64; 3]| -> Result<[f64; 3], String> {
        let n = dot(v, v).sqrt();
        if !n.is_finite() || n <= 0. {
            return Err("degenerate convected frame".into());
        }
        Ok(v.map(|x| x / n))
    };
    let ez = normalize(cross(a, b))?;
    let ex = normalize(add(normalize(a)?, cross(normalize(b)?, ez)))?;
    let ey = cross(ez, ex);
    quad.rotation = [
        ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2],
    ];
    for (n, p) in corners.iter().enumerate() {
        let d = sub(*p, quad.origin);
        quad.local_coords[n] = (dot(d, ex), dot(d, ey));
        quad.warp[n] = dot(d, ez);
    }
    Q4CrashGeom::from_quad(&quad).map_err(|e| e.to_string())
}
