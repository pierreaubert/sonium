//! Corner-based SUPG momentum convection used by the original LAW49 ALE case.
//!
//! AMOMT2 evaluates the material velocity gradient at each corner and contracts
//! it with material-minus-grid velocity. UPWIND supplies the local stabilization
//! time. Outputs are the T contributions before QCUMU2 assembly; their positive
//! residual sign is distinct from the negative force used for acceleration.

// Rust guideline compliant 2026-02-21
#[derive(Debug, Clone, Copy)]
pub struct Parameters {
    pub density: f64,
    /// Current dynamic viscosity supplied by the element update.
    pub viscosity: f64,
    /// Current DELTAX supplied by element geometry.
    pub length: f64,
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Computes QDLEN2's area divided by the longest edge or diagonal.
///
/// # Errors
/// Rejects nonfinite, inverted, or collapsed geometry.
pub fn characteristic_length(position: [[f64; 2]; 4]) -> Result<f64, String> {
    if position.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite momentum geometry".into());
    }
    let area = (0..4)
        .map(|i| cross(position[i], position[(i + 1) % 4]))
        .sum::<f64>()
        * 0.5;
    let longest2 = (0..4)
        .flat_map(|i| {
            (i + 1..4)
                .map(move |j| dot(sub(position[i], position[j]), sub(position[i], position[j])))
        })
        .fold(0., f64::max);
    if area <= 0. || longest2 <= 0. || !area.is_finite() || !longest2.is_finite() {
        return Err("invalid momentum geometry".into());
    }
    Ok(area / longest2.sqrt())
}

fn stabilization(relative: [f64; 2], s: [f64; 2], t: [f64; 2], p: Parameters) -> f64 {
    let speed2 = dot(relative, relative);
    let directional = dot(s, relative).hypot(dot(t, relative));
    // UPWIND uses CUPWM=1, CH2=1/2, CH1=1/6 and the EM20 viscosity floor.
    let factor = 0.5 * p.density / p.viscosity.max(1e-20);
    let peclet = factor * directional;
    if peclet <= 1e-3 {
        factor * p.length * p.length / 6.
    } else if peclet < 3. {
        factor * directional * directional / (6. * speed2)
    } else {
        0.5 * directional / speed2
    }
}

/// Evaluates original SUPG convection in spatial radial/axial coordinates.
///
/// This is the AMOMT2 residual, not an independently integrated cell momentum.
/// No additional radius multiplier is introduced beyond the original routine.
///
/// # Errors
/// Rejects invalid material data, nonfinite states, and inverted corner Jacobians.
pub fn residual(
    position: [[f64; 2]; 4],
    material: [[f64; 2]; 4],
    grid: [[f64; 2]; 4],
    p: Parameters,
) -> Result<[[f64; 2]; 4], String> {
    if !p.density.is_finite()
        || p.density <= 0.
        || !p.viscosity.is_finite()
        || p.viscosity < 0.
        || !p.length.is_finite()
        || p.length <= 0.
        || position
            .iter()
            .chain(&material)
            .chain(&grid)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid momentum convection input".into());
    }
    let edge: [[f64; 2]; 4] = std::array::from_fn(|i| sub(position[(i + 1) % 4], position[i]));
    let s = std::array::from_fn(|d| 0.5 * (edge[0][d] - edge[2][d]));
    let t = std::array::from_fn(|d| 0.5 * (edge[1][d] - edge[3][d]));
    let mut result = [[0.; 2]; 4];
    for i in 0..4 {
        let next = (i + 1) % 4;
        let previous = (i + 3) % 4;
        let jacobian = cross(
            sub(position[next], position[i]),
            sub(position[previous], position[i]),
        );
        if jacobian <= 0. || !jacobian.is_finite() {
            return Err("inverted momentum corner".into());
        }
        let relative = sub(material[i], grid[i]);
        let tau = stabilization(relative, s, t, p);
        let mut cofactor = [[0.; 2]; 4];
        cofactor[i] = [
            position[next][1] - position[previous][1],
            position[previous][0] - position[next][0],
        ];
        cofactor[next] = [
            position[previous][1] - position[i][1],
            position[i][0] - position[previous][0],
        ];
        cofactor[previous] = [
            position[i][1] - position[next][1],
            position[next][0] - position[i][0],
        ];
        let directional: [f64; 4] = cofactor.map(|g| dot(g, relative));
        let advective: [f64; 2] = std::array::from_fn(|d| {
            p.density * (0..4).map(|j| directional[j] * material[j][d]).sum::<f64>()
        });
        for (j, force) in result.iter_mut().enumerate() {
            let weight = 1. / 16. + 0.25 * tau / jacobian * directional[j];
            for d in 0..2 {
                force[d] += weight * advective[d];
            }
        }
    }
    if result.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite momentum residual".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    const SQUARE: [[f64; 2]; 4] = [[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
    const P: Parameters = Parameters {
        density: 1.,
        viscosity: 0.,
        length: 1.,
    };

    #[test]
    fn affine_flow_has_exact_integrated_convective_residual() {
        let material = SQUARE.map(|x| [x[0] - 1., 0.]);
        let r = residual(SQUARE, material, [[0.; 2]; 4], P).unwrap();
        // Integral u du/dr over this unit square is 1/2. SUPG redistributes
        // that residual to the downstream nodes without changing its sum.
        for (a, expected) in r.iter().zip([0., 0.25, 0.25, 0.]) {
            assert!((a[0] - expected).abs() < 1e-14);
            assert_eq!(a[1], 0.);
        }
    }

    #[test]
    fn rigid_translation_and_lagrangian_motion_have_no_convection() {
        let velocity = [[2., -3.]; 4];
        assert!(
            residual(SQUARE, velocity, [[0.; 2]; 4], P)
                .unwrap()
                .iter()
                .flatten()
                .all(|v| v.abs() < 1e-14)
        );
        assert_eq!(residual(SQUARE, SQUARE, SQUARE, P).unwrap(), [[0.; 2]; 4]);
    }

    #[test]
    fn common_velocity_offset_preserves_residual() {
        let v = SQUARE.map(|x| [0.3 * x[0] + 0.7 * x[1], -0.2 * x[0]]);
        let w = SQUARE.map(|x| [0.1 * x[1], -0.1 * x[0]]);
        let r = residual(SQUARE, v, w, P).unwrap();
        let shift = |x: [f64; 2]| [x[0] + 5., x[1] - 7.];
        let shifted = residual(SQUARE, v.map(shift), w.map(shift), P).unwrap();
        for (a, b) in r.iter().flatten().zip(shifted.iter().flatten()) {
            assert!((a - b).abs() < 1e-13);
        }
    }

    #[test]
    fn geometry_length_includes_diagonals() {
        assert!((characteristic_length(SQUARE).unwrap() - 1. / 2_f64.sqrt()).abs() < 1e-14);
        let rectangle = [[0., 0.], [2., 0.], [2., 1.], [0., 1.]];
        assert!((characteristic_length(rectangle).unwrap() - 2. / 5_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn stabilization_covers_all_peclet_branches() {
        let p = Parameters { viscosity: 1., ..P };
        let s = [1., 0.];
        let t = [0., 1.];
        assert!((stabilization([0., 0.], s, t, p) - 1. / 12.).abs() < 1e-14);
        assert!((stabilization([2., 0.], s, t, p) - 1. / 12.).abs() < 1e-14);
        assert!((stabilization([10., 0.], s, t, p) - 0.05).abs() < 1e-14);
        assert!(
            residual(
                SQUARE,
                SQUARE,
                SQUARE,
                Parameters {
                    viscosity: -1.,
                    ..P
                }
            )
            .is_err()
        );
        let mut inverted = SQUARE;
        inverted.swap(1, 3);
        assert!(residual(inverted, SQUARE, SQUARE, P).is_err());
    }
}
