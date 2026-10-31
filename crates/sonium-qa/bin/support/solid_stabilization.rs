//! Selected Isolid=1, Iframe=2, ISMSTR=4 solid stabilization shared by native fixtures.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::nonlinear_solid::{HexExplicitGeom, HexExplicitParams};

// MQVISCB uses a volume length for bulk viscosity, distinct from the
// characteristic length used to bound the stable explicit time step.
pub(super) fn configure_bulk(geom: &mut HexExplicitGeom, params: &mut HexExplicitParams) {
    geom.char_length = geom.volume.cbrt();
    // Original PROP/SOLID defaults qa=1.1 and qb=.05; MQVISCB squares qa.
    params.bulk_c0 = 1.1 * 1.1;
    params.bulk_c1 = 0.05;
}

// Iframe=2 uses the orthogonalized isoparametric directions. Normalize the
// three centroid tangents, perform three symmetric cross-product corrections,
// then enforce orthogonality. Rows map global vectors into the element frame.
fn solid_frame(coords: &[[f64; 3]; 8]) -> [[f64; 3]; 3] {
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let unit = |a: [f64; 3]| {
        let norm = a[0].hypot(a[1]).hypot(a[2]);
        a.map(|v| v / norm)
    };
    let signs = [
        [-1., -1., 1., 1., -1., -1., 1., 1.],
        [-1., -1., -1., -1., 1., 1., 1., 1.],
        [-1., 1., 1., -1., -1., 1., 1., -1.],
    ];
    let mut axes = signs.map(|s| {
        unit(std::array::from_fn(|d| {
            (0..8).map(|n| s[n] * coords[n][d]).sum()
        }))
    });
    for _ in 0..3 {
        axes = std::array::from_fn(|i| {
            let normal = cross(axes[(i + 1) % 3], axes[(i + 2) % 3]);
            unit(std::array::from_fn(|d| axes[i][d] + normal[d]))
        });
    }
    axes[2] = unit(cross(axes[0], axes[1]));
    axes[1] = cross(axes[2], axes[0]);
    axes
}

// SHVIS3, nonfluid ISMSTR=4/JHBE=1: three projected modes and one
// unprojected trilinear mode, with linear and quadratic modal viscosity.
pub(super) fn solid_hourglass(
    geom: &HexExplicitGeom,
    velocity: &[f64; 24],
    density: f64,
    sound_speed: f64,
) -> ([f64; 24], f64) {
    let patterns = [
        [1., -1., 1., -1., 1., -1., 1., -1.],
        [1., 1., -1., -1., -1., -1., 1., 1.],
        [1., -1., -1., 1., -1., 1., 1., -1.],
        [1., -1., 1., -1., -1., 1., -1., 1.],
    ];
    let caq = 0.25 * 0.1; // Original h=.1; SHVIS3 uses one quarter of h.
    let base = caq * density * geom.volume.powf(2. / 3.);
    let linear = base * sound_speed;
    let quadratic = base * caq * 100.;
    let frame = solid_frame(&geom.coords);
    let mut force = [0.; 24];
    let mut power = 0.;
    for (mode, pattern) in patterns.iter().enumerate() {
        let position: [f64; 3] =
            std::array::from_fn(|d| (0..8).map(|n| pattern[n] * geom.coords[n][d]).sum());
        let gamma: [f64; 8] = std::array::from_fn(|n| {
            pattern[n]
                - if mode < 3 {
                    (0..3).map(|d| geom.grad_b[n][d] * position[d]).sum::<f64>()
                } else {
                    0.
                }
        });
        for axis in frame {
            let rate: f64 = (0..8)
                .map(|n| gamma[n] * (0..3).map(|d| axis[d] * velocity[3 * n + d]).sum::<f64>())
                .sum();
            let modal_force = rate * (linear + quadratic * rate.abs());
            power += modal_force * rate;
            for n in 0..8 {
                for d in 0..3 {
                    force[3 * n + d] += gamma[n] * modal_force * axis[d];
                }
            }
        }
    }
    (force, power)
}
