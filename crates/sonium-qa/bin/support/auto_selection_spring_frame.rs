//! Original finite-rotation SPR_BEAM frames at full and half force epochs.
//!
//! R4EVEC3 projects the stored transverse direction onto the current chord,
//! transports mean axial spin, then normalizes both local bases. Physical
//! positions and velocities drive this operator; no response history is read.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Increment {
    pub(crate) previous_y: [f64; 3],
    pub(crate) previous_error: [f64; 3],
    pub(crate) nodes: [[f64; 3]; 2],
    pub(crate) velocity: [[f64; 3]; 2],
    pub(crate) angular: [[f64; 3]; 2],
    pub(crate) dt: f64,
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Frame {
    pub(crate) y: [f64; 3],
    pub(crate) error: [f64; 3],
    pub(crate) full: [[f64; 3]; 3],
    pub(crate) half: [[f64; 3]; 3],
    pub(crate) length: f64,
    pub(crate) half_length: f64,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}
// The source protects spring directions and normalizations at1e-15.
const FLOOR: f64 = 1e-15;
fn basis(chord: [f64; 3], mut y: [f64; 3]) -> ([[f64; 3]; 3], f64) {
    let size = length(chord);
    let x = if size <= FLOOR {
        y = [0., 1., 0.];
        [1., 0., 0.]
    } else {
        chord.map(|v| v / size)
    };
    let z = cross(x, y);
    ([x, cross(z, x), z], size)
}
// Kept as a free helper so frame transport owns no hidden mutable state.
fn rotated(basis: [[f64; 3]; 3], cosine: f64, sine: f64) -> [[f64; 3]; 3] {
    let c = cosine / length(basis[1]).max(FLOOR);
    let s = sine / length(basis[2]).max(FLOOR);
    let y = std::array::from_fn(|i| basis[1][i] * c + basis[2][i] * s);
    let yn = length(y).max(FLOOR);
    let y = y.map(|v| v / yn);
    let z = cross(basis[0], y);
    let zn = length(z).max(FLOOR);
    [basis[0], y, z.map(|v| v / zn)]
}
/// Transports the source's original finite-displacement spring frame.
///
/// # Errors
/// Rejects nonfinite kinematics, negative timesteps, or nonfinite output.
pub(crate) fn advance(input: Increment) -> Result<Frame, String> {
    if input
        .previous_y
        .iter()
        .chain(&input.previous_error)
        .chain(input.nodes.iter().flatten())
        .chain(input.velocity.iter().flatten())
        .chain(input.angular.iter().flatten())
        .any(|v| !v.is_finite())
        || !input.dt.is_finite()
        || input.dt < 0.
    {
        return Err("invalid original spring frame input".into());
    }
    let half_dt = 0.5 * input.dt;
    let chord = std::array::from_fn(|i| input.nodes[1][i] - input.nodes[0][i]);
    let half_chord =
        std::array::from_fn(|i| chord[i] - half_dt * (input.velocity[1][i] - input.velocity[0][i]));
    let old_y = std::array::from_fn(|i| input.previous_y[i] + input.previous_error[i]);
    let (full, size) = basis(chord, old_y);
    let (half, half_size) = basis(half_chord, old_y);
    let angle = (dot(half[0], input.angular[0]) + dot(half[0], input.angular[1])) / 2. * half_dt;
    let c = angle.cos();
    let s = angle.sin();
    let full = rotated(full, 2. * c * c - 1., 2. * c * s);
    let half = rotated(half, c, s);
    let result = Frame {
        y: full[1],
        error: [0.; 3],
        full,
        half,
        length: size,
        half_length: half_size,
    };
    if result
        .full
        .iter()
        .flatten()
        .chain(result.half.iter().flatten())
        .chain([size, half_size].iter())
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite original spring frame".into());
    }
    Ok(result)
}
