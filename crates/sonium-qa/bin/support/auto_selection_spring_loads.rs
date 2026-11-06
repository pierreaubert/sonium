//! Original SPR_BEAM global nodal forces and shear-induced moments.
//!
//! Local forces act along the full current spring frame. Both nodes receive
//! the shear couple required for angular balance. The source assembles the
//! current stored force even on its rupture epoch; the next constitutive update
//! applies the inactive flag. No activation flag is applied again here.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Input {
    /// Local axes X, Y, Z in global coordinates.
    pub(crate) frame: [[f64; 3]; 3],
    pub(crate) length: f64,
    /// Axial/shear forces followed by local torsion/bending moments.
    pub(crate) resultants: [f64; 6],
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Loads {
    /// Forces acting on the first and second physical nodes.
    pub(crate) force: [[f64; 3]; 2],
    pub(crate) moment: [[f64; 3]; 2],
}
fn global(frame: [[f64; 3]; 3], local: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        frame[0][i] * local[0] + frame[1][i] * local[1] + frame[2][i] * local[2]
    })
}
/// Maps the six physical spring resultants to both nodes.
///
/// # Errors
/// Rejects nonfinite input, negative length, or nonfinite global loads.
pub(crate) fn loads(input: Input) -> Result<Loads, String> {
    if input
        .frame
        .iter()
        .flatten()
        .chain(&input.resultants)
        .any(|v| !v.is_finite())
        || !input.length.is_finite()
        || input.length < 0.
    {
        return Err("invalid original spring force assembly input".into());
    }
    let [fx, fy, fz, mx, my, mz] = input.resultants;
    let force = global(input.frame, [fx, fy, fz]);
    let first = global(
        input.frame,
        [
            mx,
            my - 0.5 * input.length * fz,
            mz + 0.5 * input.length * fy,
        ],
    );
    let second = global(
        input.frame,
        [
            mx,
            my + 0.5 * input.length * fz,
            mz - 0.5 * input.length * fy,
        ],
    );
    let result = Loads {
        force: [force, force.map(|v| -v)],
        moment: [first, second.map(|v| -v)],
    };
    if result
        .force
        .iter()
        .chain(&result.moment)
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite original spring global load".into());
    }
    Ok(result)
}
