//! Original three- and five-point LAW2 plastic-work accumulation from MULAWC.
//!
//! This reporting ledger is separate from material internal energy. The
//! physical section stays constant under original ITHK zero controls.

// Rust guideline compliant 2026-10-09
use super::material::Point;

/// Accumulates original stress-averaged equivalent plastic work over the section.
///
/// Original LAW2 has no separate equivalent-stress history, so MULAWC uses
/// plane-stress Von Mises values from the old and new stress tensors. It
/// multiplies each plastic-strain increment by its physical integration width
/// and current area. Transverse stress does not enter this reporting formula.
///
/// # Errors
/// Rejects nonfinite or nonphysical inputs, decreasing plastic strain, or overflow.
pub(crate) fn advance(
    previous: f64,
    old: &[Point; 5],
    new: &[Point; 5],
    area: f64,
    thickness: f64,
) -> Result<f64, String> {
    advance_points(
        previous,
        old,
        new,
        area,
        thickness,
        [0.125, 0.25, 0.25, 0.25, 0.125],
    )
}

/// Accumulates original NPT3 LAW2 stress-averaged equivalent plastic work.
///
/// # Errors
/// Rejects nonfinite/nonphysical inputs, decreasing plastic strain or overflow.
pub(crate) fn advance_three(
    previous: f64,
    old: &[Point; 3],
    new: &[Point; 3],
    area: f64,
    thickness: f64,
) -> Result<f64, String> {
    advance_points(previous, old, new, area, thickness, [0.25, 0.5, 0.25])
}
fn advance_points<const N: usize>(
    previous: f64,
    old: &[Point; N],
    new: &[Point; N],
    area: f64,
    thickness: f64,
    weights: [f64; N],
) -> Result<f64, String> {
    if !previous.is_finite()
        || previous < 0.
        || [area, thickness].iter().any(|v| !v.is_finite() || *v <= 0.)
        || old.iter().chain(new).any(|p| {
            !p.plastic.is_finite() || p.plastic < 0. || p.stress.iter().any(|v| !v.is_finite())
        })
    {
        return Err("invalid original BOXBEAM plastic-work state".into());
    }
    // Original COQINI piecewise-linear section widths, not Gauss weights.
    let mut work = previous;
    for ((old, new), weight) in old.iter().zip(new).zip(weights) {
        let vm = |p: &Point| {
            let [x, y, xy, _, _] = p.stress;
            (x * x + y * y - x * y + 3. * xy * xy).sqrt()
        };
        let increment = new.plastic - old.plastic;
        if increment < 0. {
            return Err("original equivalent plastic strain cannot decrease".into());
        }
        let width = weight * thickness;
        work += 0.5 * (vm(old) + vm(new)) * increment * width * area;
        if !work.is_finite() {
            return Err("overflow in original BOXBEAM plastic work".into());
        }
    }
    Ok(work)
}
