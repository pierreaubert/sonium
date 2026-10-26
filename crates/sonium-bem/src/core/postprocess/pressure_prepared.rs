//! Prepared adaptive constant-triangle Cauchy potential coefficients.
//!
//! Geometry, frequency, targets, requested derivatives, and quadrature settings
//! are immutable. Reprepare after changing any of them. Coefficients describe
//! the fixed faceted surface and constant traces, not a smooth interpolant.

// Rust guideline compliant 2026-02-21
use super::point_on_flat_triangle;
use crate::core::integration::gauss::triangle_quadrature;
use num_complex::Complex64;

/// Bounds for complete geometric subdivision of a field panel.
#[derive(Debug, Clone, Copy)]
pub struct FieldQuadratureConfig {
    /// Maximum leaf diameter divided by a conservative target distance.
    pub diameter_distance_ratio: f64,
    /// Maximum phase variation over a leaf.
    pub maximum_phase: f64,
    /// Maximum number of accepted leaves per source-target pair.
    pub maximum_leaves: usize,
    /// Maximum subdivision depth; exhaustion returns an error.
    pub maximum_depth: usize,
}

impl Default for FieldQuadratureConfig {
    fn default() -> Self {
        Self {
            // Seven-point degree-five integration is certified separately by
            // converged direct rules; these are explicit accuracy parameters.
            diameter_distance_ratio: 0.125,
            maximum_phase: 0.5,
            maximum_leaves: 100_000,
            maximum_depth: 24,
        }
    }
}

impl FieldQuadratureConfig {
    /// Validate the finite geometric scale and complete-chart bounds.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite scales, zero leaves and depth above 48.
    pub fn validate(self) -> Result<(), String> {
        if !self.diameter_distance_ratio.is_finite()
            || self.diameter_distance_ratio <= 0.0
            || !self.maximum_phase.is_finite()
            || self.maximum_phase <= 0.0
            || self.maximum_leaves == 0
            || self.maximum_depth > 48
        {
            return Err("invalid field quadrature bounds".into());
        }
        Ok(())
    }
}

/// Fixed-panel double/single-layer coefficients and requested spatial derivatives.
///
/// Layout is `[D, S, dxD, dxS, dyD, dyS, dzD, dzS]`, with
/// `S = integral G`. Apply `tau * (D*p - i*pressure_factor*S*v)`.
/// Gradient channels are zero when they were not requested.
#[derive(Debug, Clone, Copy)]
pub struct FieldPanelCoefficients {
    /// Potential and derivative coefficients.
    pub values: [Complex64; 8],
    /// Number of complete accepted subtriangles.
    pub leaves: usize,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn norm(a: [f64; 3]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dimensions(v: [[f64; 3]; 3], x: [f64; 3]) -> (f64, f64) {
    let center = std::array::from_fn(|i| (v[0][i] + v[1][i] + v[2][i]) / 3.0);
    let radius = v.iter().map(|&p| norm(sub(p, center))).fold(0.0, f64::max);
    let diameter = (0..3)
        .map(|i| norm(sub(v[i], v[(i + 1) % 3])))
        .fold(0.0, f64::max);
    (diameter, (norm(sub(x, center)) - radius).max(0.0))
}

/// Whether the seven-point base panel requires prepared correction.
#[must_use]
pub fn field_panel_needs_correction(
    v: [[f64; 3]; 3],
    x: [f64; 3],
    k: f64,
    config: FieldQuadratureConfig,
) -> bool {
    let (h, distance) = dimensions(v, x);
    h > config.diameter_distance_ratio * distance || k.abs() * h > config.maximum_phase
}

/// Evaluate one weighted Helmholtz source sample and optional derivatives.
#[must_use]
pub fn field_sample_coefficients(
    x: [f64; 3],
    y: [f64; 3],
    normal: [f64; 3],
    weight: f64,
    k: f64,
    gradient: bool,
) -> [Complex64; 8] {
    let rvec = sub(y, x);
    let r = norm(rvec);
    let unit = rvec.map(|v| v / r);
    let a = Complex64::new(-1.0 / r, k);
    let b = a * a + Complex64::new(1.0 / (r * r), 0.0);
    let g = Complex64::from_polar(weight / (4.0 * std::f64::consts::PI * r), k * r);
    let projection = (0..3).map(|i| normal[i] * unit[i]).sum::<f64>();
    let mut result = [Complex64::new(0.0, 0.0); 8];
    result[0] = g * a * projection;
    result[1] = g;
    if gradient {
        for i in 0..3 {
            result[2 + 2 * i] =
                -g * (b * projection * unit[i] + a * (normal[i] - projection * unit[i]) / r);
            result[3 + 2 * i] = -g * a * unit[i];
        }
    }
    result
}

/// Compute seven-point coefficients for a single valid off-surface triangle.
///
/// # Errors
/// Rejects nonfinite inputs, degenerate triangles, and on-surface targets.
pub fn try_seven_point_field_coefficients(
    v: [[f64; 3]; 3],
    x: [f64; 3],
    k: f64,
    gradient: bool,
) -> Result<FieldPanelCoefficients, String> {
    validate(v, x, k)?;
    Ok(integrate(v, x, k, gradient, &triangle_quadrature(3)))
}
fn validate(v: [[f64; 3]; 3], x: [f64; 3], k: f64) -> Result<(), String> {
    if !k.is_finite() || v.iter().flatten().chain(x.iter()).any(|a| !a.is_finite()) {
        return Err("nonfinite field geometry or wave number".into());
    }
    if norm(cross(sub(v[1], v[0]), sub(v[2], v[0]))) < 1e-15 {
        return Err("degenerate field triangle".into());
    }
    if point_on_flat_triangle(x, v) {
        return Err(
            "field target lies on the surface; a boundary-limit operator is required".into(),
        );
    }
    Ok(())
}
fn integrate(
    v: [[f64; 3]; 3],
    x: [f64; 3],
    k: f64,
    gradient: bool,
    rule: &[(f64, f64, f64)],
) -> FieldPanelCoefficients {
    let raw = cross(sub(v[1], v[0]), sub(v[2], v[0]));
    let jac = norm(raw);
    let normal = raw.map(|a| a / jac);
    let mut result = FieldPanelCoefficients {
        values: [Complex64::new(0.0, 0.0); 8],
        leaves: 1,
    };
    for &(s, t, w) in rule {
        let y = std::array::from_fn(|i| (1.0 - s - t) * v[0][i] + s * v[1][i] + t * v[2][i]);
        let values = field_sample_coefficients(x, y, normal, jac * w, k, gradient);
        for (out, value) in result.values.iter_mut().zip(values) {
            *out += value;
        }
    }
    result
}

/// Integrate a complete panel with bounded, target-aware adaptive subdivision.
///
/// Subdivision resolves distance and phase before integration. Bounds apply to
/// the whole chart; exhaustion never returns a partial potential. This rule
/// provides a controllable quadrature scale, not a posteriori error guarantees.
/// Certify the chosen parameters against an independent converged direct rule.
///
/// # Errors
/// Rejects invalid geometry/settings, on-surface targets, exhausted bounds,
/// and nonfinite coefficients.
pub fn try_adaptive_field_coefficients(
    v: [[f64; 3]; 3],
    x: [f64; 3],
    k: f64,
    gradient: bool,
    config: FieldQuadratureConfig,
) -> Result<FieldPanelCoefficients, String> {
    validate(v, x, k)?;
    config.validate()?;
    let mut result = FieldPanelCoefficients {
        values: [Complex64::new(0.0, 0.0); 8],
        leaves: 0,
    };
    let mut compensation = [Complex64::new(0.0, 0.0); 8];
    let mut pending = vec![(v, 0)];
    let rule = triangle_quadrature(3);
    while let Some((vertices, depth)) = pending.pop() {
        if field_panel_needs_correction(vertices, x, k, config) {
            if depth == config.maximum_depth
                || result.leaves + pending.len() + 4 > config.maximum_leaves
            {
                return Err(
                    "complete adaptive field chart exceeds configured depth or leaf budget".into(),
                );
            }
            let [a, b, c] = vertices;
            let ab = std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
            let bc = std::array::from_fn(|i| (b[i] + c[i]) * 0.5);
            let ca = std::array::from_fn(|i| (c[i] + a[i]) * 0.5);
            for child in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                pending.push((child, depth + 1));
            }
        } else {
            let leaf = integrate(vertices, x, k, gradient, &rule);
            // Compensated summation limits cancellation in near derivative channels.
            for ((value, compensation), leaf_value) in result
                .values
                .iter_mut()
                .zip(&mut compensation)
                .zip(leaf.values)
            {
                let term = leaf_value - *compensation;
                let sum = *value + term;
                *compensation = (sum - *value) - term;
                *value = sum;
            }
            result.leaves += 1;
        }
    }
    if result
        .values
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("nonfinite adaptive field coefficients".into());
    }
    Ok(result)
}
