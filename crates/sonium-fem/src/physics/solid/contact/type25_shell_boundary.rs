//! TYPE25 shell boundary shape correction after face/corner geometry selection.

// Rust guideline compliant 2026-02-21
/// Contact direction and penetration before or after a boundary correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryCorrection {
    pub normal: [f64; 3],
    pub penetration: f64,
}

/// Resolved I25DST3_3 boundary inputs, before initial-penetration adjustment.
#[derive(Debug, Clone, Copy)]
pub struct ShellBoundaryInput {
    /// Source ISHARP/Ishape value 1, 2 or 3.
    pub shape: u8,
    pub secondary: [f64; 3],
    /// Closest point XP on the selected subtriangle.
    pub closest: [f64; 3],
    /// Projection XH onto the selected face plane.
    pub plane_projection: [f64; 3],
    pub face_normal: [f64; 3],
    /// Resolved free-edge or corner normal NN1/NN2/NN3.
    pub boundary_normal: [f64; 3],
    /// BB: positive inward plane depth.
    pub plane_depth: f64,
    /// NNE: signed distance along the boundary normal, before subtracting GAPS.
    pub boundary_distance: f64,
    pub gap: f64,
    pub secondary_gap: f64,
    pub initial: BoundaryCorrection,
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Applies the source shell boundary-shape branch without changing search or weights.
///
/// The caller must first resolve free-edge/corner geometry and the general-case
/// contact result. Exact source inequalities and the 1e-4 deck-unit distance
/// threshold are preserved. Some branches intentionally retain `initial`.
///
/// # Errors
/// Rejects unknown shape modes, nonfinite inputs, negative gaps/penetration,
/// and arithmetic overflow. Zero source normals remain valid.
pub fn correct_shell_boundary(
    input: ShellBoundaryInput,
) -> Result<BoundaryCorrection, &'static str> {
    let p = input;
    if !(1..=3).contains(&p.shape)
        || [
            p.secondary,
            p.closest,
            p.plane_projection,
            p.face_normal,
            p.boundary_normal,
            p.initial.normal,
        ]
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
        || [
            p.plane_depth,
            p.boundary_distance,
            p.gap,
            p.secondary_gap,
            p.initial.penetration,
        ]
        .iter()
        .any(|v| !v.is_finite())
        || p.gap < 0.
        || p.secondary_gap < 0.
        || p.initial.penetration < 0.
    {
        return Err("invalid TYPE25 shell boundary input");
    }
    let mut result = p.initial;
    let shifted = p.boundary_distance - p.secondary_gap;
    let horizontal = BoundaryCorrection {
        normal: p.boundary_normal,
        penetration: (-shifted).max(0.),
    };
    let vertical = BoundaryCorrection {
        normal: p.face_normal,
        penetration: (p.gap + p.plane_depth).max(0.),
    };
    match p.shape {
        3 => {
            if p.boundary_distance > 0. {
                result.penetration = 0.;
            }
        }
        1 => {
            let main_gap = p.gap - p.secondary_gap;
            if p.boundary_distance > 0. && p.plane_depth + main_gap < 0. {
                let center: [f64; 3] =
                    std::array::from_fn(|i| p.closest[i] + main_gap * p.face_normal[i]);
                let direction: [f64; 3] = std::array::from_fn(|i| p.secondary[i] - center[i]);
                let distance = norm(direction);
                if !distance.is_finite() {
                    return Err("TYPE25 shell boundary distance overflow");
                }
                if distance > 1e-4 {
                    let inverse = 1. / distance;
                    result = BoundaryCorrection {
                        normal: direction.map(|v| v * inverse),
                        penetration: (p.secondary_gap - distance).max(0.),
                    };
                } else if -p.plane_depth < p.gap + shifted {
                    result = horizontal;
                } else {
                    result = vertical;
                }
            } else if shifted >= 0. {
                result.penetration = 0.;
            } else if p.gap + shifted > 0. {
                result = if -p.plane_depth < p.gap + shifted {
                    horizontal
                } else {
                    vertical
                };
            }
        }
        2 => {
            if shifted < 0. {
                if p.plane_depth > 0. {
                    result = if -p.plane_depth < p.gap + shifted {
                        horizontal
                    } else {
                        vertical
                    };
                } else if p.gap + shifted > 0. {
                    let center: [f64; 3] = std::array::from_fn(|i| {
                        p.plane_projection[i] - (p.gap + shifted) * p.boundary_normal[i]
                    });
                    let direction: [f64; 3] = std::array::from_fn(|i| p.secondary[i] - center[i]);
                    let distance = norm(direction);
                    if !distance.is_finite() {
                        return Err("TYPE25 shell boundary distance overflow");
                    }
                    if distance > 1e-4 {
                        let inverse = 1. / distance;
                        result = BoundaryCorrection {
                            normal: direction.map(|v| v * inverse),
                            penetration: (p.gap - distance).max(0.),
                        };
                    }
                }
            }
        }
        _ => unreachable!("shape validated"),
    }
    if !shifted.is_finite()
        || !(p.gap + p.plane_depth).is_finite()
        || !(p.gap + shifted).is_finite()
        || !result.penetration.is_finite()
        || result.normal.iter().any(|v| !v.is_finite())
    {
        return Err("TYPE25 shell boundary arithmetic overflow");
    }
    Ok(result)
}
