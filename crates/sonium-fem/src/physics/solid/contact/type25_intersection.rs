//! Source-compatible TYPE25 swept shell and solid intersection tests.

// Rust guideline compliant 2026-02-21
/// Current and previous shell geometry for the source linear-volume intersection test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellSweep {
    /// Three nodes for a triangle or four for a quadrilateral.
    pub current: [[f64; 3]; 4],
    pub previous: [[f64; 3]; 4],
    pub current_point: [f64; 3],
    pub previous_point: [f64; 3],
    /// Triangles use the first three nodes; slot four must repeat slot three.
    pub triangle: bool,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn center(nodes: [[f64; 3]; 4], triangle: bool) -> [f64; 3] {
    if triangle {
        nodes[2]
    } else {
        std::array::from_fn(|k| 0.25 * (nodes[0][k] + nodes[1][k] + nodes[2][k] + nodes[3][k]))
    }
}

/// Detects front/reverse shell crossings using original INTERSECB_25 rules.
///
/// The source estimates intersection time by linearly interpolating signed
/// subtriangle volumes, then tests barycentric coordinates in the interpolated
/// geometry. This intentionally differs from an exact cubic moving-triangle
/// intersection. Quad tolerance is 1e-4; triangle tolerance is 0.025. Coplanar
/// endpoints follow source precedence, including front admission for zero volumes.
/// Inputs represent the geometry supplied to INTERSECB_25; INACTI=0 gap offsets
/// must be applied by the caller. Original INACTI=5 uses unshifted coordinates.
///
/// # Errors
/// Rejects nonfinite input, mismatched triangle duplicates, or arithmetic overflow.
pub fn shell_intersections(sweep: ShellSweep) -> Result<[bool; 2], &'static str> {
    intersection_flags(sweep, SweepMode::Shell)
}

/// Solid crossing result, including the source missed-intersection marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolidIntersection {
    pub intersects: bool,
    /// Source ICONT_R: activates subsequent high-penetration exclusion.
    pub repeated: bool,
}

/// Detects a solid crossing and conditionally applies INTERSECV0_25.
///
/// The initial INTERSECA_25 check accepts only front crossings. If it finds
/// none and prior contact status is nonnegative, the fallback tests the old
/// projection for positive old volume and nonnegative current volume. Its
/// tolerance is 1e-4 for both triangles and quads, unlike the primary triangle
/// check's 0.025 tolerance. The result does not perform gap admission.
///
/// # Errors
/// Rejects nonfinite input, mismatched triangle duplicates, or arithmetic overflow.
pub fn solid_intersection(
    sweep: ShellSweep,
    negative_contact_status: bool,
) -> Result<SolidIntersection, &'static str> {
    let primary = intersection_flags(sweep, SweepMode::Solid)?[0];
    let repeated =
        !primary && !negative_contact_status && intersection_flags(sweep, SweepMode::Repeated)?[0];
    Ok(SolidIntersection {
        intersects: primary || repeated,
        repeated,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SweepMode {
    Shell,
    Solid,
    Repeated,
}

fn intersection_flags(sweep: ShellSweep, mode: SweepMode) -> Result<[bool; 2], &'static str> {
    if sweep
        .current
        .iter()
        .flatten()
        .chain(sweep.previous.iter().flatten())
        .chain(&sweep.current_point)
        .chain(&sweep.previous_point)
        .any(|x| !x.is_finite())
        || (sweep.triangle
            && (sweep.current[2] != sweep.current[3] || sweep.previous[2] != sweep.previous[3]))
    {
        return Err("invalid TYPE25 shell sweep");
    }
    let current_center = center(sweep.current, sweep.triangle);
    let previous_center = center(sweep.previous, sweep.triangle);
    let tolerance = if sweep.triangle && mode != SweepMode::Repeated {
        0.025
    } else {
        0.0001
    };
    let mut result = [false; 2];
    for i in 0..if sweep.triangle { 1 } else { 4 } {
        let j = (i + 1) % 4;
        let volume = |nodes: [[f64; 3]; 4], center: [f64; 3], point: [f64; 3]| {
            dot(
                cross(sub(nodes[i], center), sub(nodes[j], center)),
                sub(center, point),
            )
        };
        let current_volume = volume(sweep.current, current_center, sweep.current_point);
        let previous_volume = volume(sweep.previous, previous_center, sweep.previous_point);
        if !current_volume.is_finite() || !previous_volume.is_finite() {
            return Err("TYPE25 sweep volume overflow");
        }
        let eligible = match mode {
            SweepMode::Shell => {
                let product = previous_volume * current_volume;
                if !product.is_finite() {
                    return Err("TYPE25 sweep volume product overflow");
                }
                product <= 0.
            }
            SweepMode::Solid => previous_volume <= 0. && current_volume >= 0.,
            SweepMode::Repeated => previous_volume > 0. && current_volume >= 0.,
        };
        if !eligible {
            continue;
        }
        let alpha = if mode == SweepMode::Repeated || previous_volume.abs() < 1e-20 {
            1.
        } else if current_volume.abs() < 1e-20 {
            0.
        } else {
            current_volume / (current_volume - previous_volume)
        };
        let interpolate = |now: [f64; 3], old: [f64; 3]| -> [f64; 3] {
            if mode == SweepMode::Repeated {
                old
            } else {
                std::array::from_fn(|k| now[k] + alpha * (old[k] - now[k]))
            }
        };
        let first = interpolate(sweep.current[i], sweep.previous[i]);
        let second = interpolate(sweep.current[j], sweep.previous[j]);
        let center = interpolate(current_center, previous_center);
        let point = interpolate(sweep.current_point, sweep.previous_point);
        let normal = cross(sub(first, center), sub(second, center));
        let first_offset = sub(first, point);
        let second_offset = sub(second, point);
        let center_offset = sub(center, point);
        let norm_squared = dot(normal, normal);
        let inverse = 1. / norm_squared.max(1e-30);
        let b = dot(normal, cross(second_offset, center_offset)) * inverse;
        let c = dot(normal, cross(center_offset, first_offset)) * inverse;
        let a = 1. - b - c;
        if !alpha.is_finite()
            || !norm_squared.is_finite()
            || [a, b, c].iter().any(|x| !x.is_finite())
        {
            return Err("TYPE25 shell sweep projection overflow");
        }
        if [a, b, c]
            .iter()
            .all(|&x| x >= -tolerance && x <= 1. + tolerance)
        {
            let side = usize::from(
                mode == SweepMode::Shell && !(previous_volume <= 0. && current_volume >= 0.),
            );
            result[side] = true;
        }
    }
    Ok(result)
}
