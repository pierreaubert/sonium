#![no_main]

// Rust guideline compliant 2026-12-16

use libfuzzer_sys::fuzz_target;
use sonium_mesher::mesh::{ElementType, gmsh::from_msh_bytes, validate::try_check_orientation};

// Loads arbitrary bytes as a Gmsh MSH file. Err (structural/typed rejection)
// is valid behavior; a panic is not. On the Ok branch the loader must have
// emitted a mesh that passes its own admission gate (try_check_orientation
// validates admission first), carries no badly oriented elements, and every
// reachable cell type has a strictly positive measure under an INDEPENDENT
// hand-rolled kernel (defense in depth against the crate's own orientation
// kernel): tetrahedra via signed scalar-triple-product volume, triangles via
// half the cross-product magnitude, quads via the concavity-safe planar
// polygon vector area. Hexahedra and P2 elements are covered by the crate
// orientation kernel above; independent kernels are omitted there because the
// 5-tet decomposition and mid-side node conventions add correctness risk that
// outweighs their (deep) reachability in the mutation space.
const MAX_INPUT_BYTES: usize = 256 * 1024;

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() > MAX_INPUT_BYTES {
        return;
    }
    let Ok(mesh) = from_msh_bytes(bytes) else {
        return;
    };

    let inverted =
        try_check_orientation(&mesh).expect("a mesh returned Ok by the loader must pass admission");
    assert!(
        inverted.is_empty(),
        "loader emitted {} badly oriented element(s), first index {}",
        inverted.len(),
        inverted[0]
    );

    for (idx, elem) in mesh.elements.iter().enumerate() {
        let pts: Vec<[f64; 3]> = elem
            .nodes
            .iter()
            .map(|&i| {
                let n = mesh.nodes[i];
                [n.x, n.y, n.z]
            })
            .collect();
        match (elem.element_type, pts.len()) {
            (ElementType::Tetrahedron, 4) => {
                let vol = signed_tet_volume(&pts);
                assert!(
                    vol > 0.0,
                    "element {idx}: tetrahedron signed volume {vol} is not strictly positive"
                );
            }
            (ElementType::Triangle, 3) => {
                let area = triangle_area(&pts);
                assert!(
                    area > 0.0,
                    "element {idx}: triangle area {area} is not strictly positive"
                );
            }
            (ElementType::Quadrilateral, 4) => {
                let area = polygon_area_3d(&pts);
                assert!(
                    area > 0.0,
                    "element {idx}: quadrilateral area {area} is not strictly positive"
                );
            }
            _ => {}
        }
    }
});

fn signed_tet_volume(p: &[[f64; 3]]) -> f64 {
    let ab = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let ac = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let ad = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    (cx * ad[0] + cy * ad[1] + cz * ad[2]) / 6.0
}

fn triangle_area(p: &[[f64; 3]]) -> f64 {
    let u = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let v = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let cx = u[1] * v[2] - u[2] * v[1];
    let cy = u[2] * v[0] - u[0] * v[2];
    let cz = u[0] * v[1] - u[1] * v[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

/// Planar-polygon area via half the magnitude of the vector-area sum;
/// concavity-safe (unlike a fixed diagonal split).
fn polygon_area_3d(p: &[[f64; 3]]) -> f64 {
    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut az = 0.0;
    for i in 0..p.len() {
        let a = p[i];
        let b = p[(i + 1) % p.len()];
        ax += a[1] * b[2] - a[2] * b[1];
        ay += a[2] * b[0] - a[0] * b[2];
        az += a[0] * b[1] - a[1] * b[0];
    }
    0.5 * (ax * ax + ay * ay + az * az).sqrt()
}
