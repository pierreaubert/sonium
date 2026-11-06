//! Operating quantities from the original spatial current and axial displacement fields.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Spatial terminal impedance and sampled peak axial excursion over interpolation nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operating {
    /// Undefined or unrepresentable impedance remains absent, never a finite substitute.
    pub impedance_ohm: Option<[f64; 2]>,
    pub peak_axial_excursion_m: f64,
    pub peak_axial_node: usize,
    pub peak_axial_displacement_rms_m: [f64; 2],
    pub moving_nodes: usize,
}
fn impedance(voltage: f64, current: [f64; 2]) -> Option<[f64; 2]> {
    let scale = current[0].abs().max(current[1].abs());
    if scale == 0. {
        return None;
    }
    let a = current[0] / scale;
    let b = current[1] / scale;
    let factor = (voltage / scale) / (a * a + b * b);
    let value = [factor * a, -factor * b];
    value.iter().all(|v| v.is_finite()).then_some(value)
}
impl Operating {
    /// Reduce original RMS fields with the existing peak axial excursion convention.
    ///
    /// The caller supplies every moving scalar interpolation node in original order.
    /// Excursion is sqrt(2) times the maximum axial phasor magnitude, without
    /// averaging either face. Ties retain the first original node.
    ///
    /// # Errors
    /// Rejects nonfinite fields, nonpositive drive, an empty mesh or excursion overflow.
    pub fn from_state(
        voltage_rms_v: f64,
        current_rms_a: [f64; 2],
        axial_displacement_rms_m: &[[f64; 2]],
    ) -> Result<Self, String> {
        if !voltage_rms_v.is_finite()
            || voltage_rms_v <= 0.
            || current_rms_a.iter().any(|v| !v.is_finite())
            || axial_displacement_rms_m.is_empty()
            || axial_displacement_rms_m
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("Invalid original spatial operating fields".into());
        }
        let mut node = 0;
        let mut magnitude = 0.;
        for (i, u) in axial_displacement_rms_m.iter().enumerate() {
            let value = u[0].hypot(u[1]);
            if value > magnitude {
                node = i;
                magnitude = value;
            }
        }
        let peak = std::f64::consts::SQRT_2 * magnitude;
        if !peak.is_finite() {
            return Err("Spatial peak excursion overflow".into());
        }
        Ok(Self {
            impedance_ohm: impedance(voltage_rms_v, current_rms_a),
            peak_axial_excursion_m: peak,
            peak_axial_node: node,
            peak_axial_displacement_rms_m: axial_displacement_rms_m[node],
            moving_nodes: axial_displacement_rms_m.len(),
        })
    }
    /// Check report reductions against the original current, drive and mesh size.
    ///
    /// Full argmax verification uses the original archived displacement state.
    ///
    /// # Errors
    /// Rejects changed impedance, nonfinite metrics, invalid node identity or peak conversion.
    pub fn validate(&self, voltage: f64, current: [f64; 2], nodes: usize) -> Result<(), String> {
        let close = |a: f64, b: f64| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-14 + 1e-12 * a.abs().max(b.abs())
        };
        let expected = impedance(voltage, current);
        let same = match (self.impedance_ohm, expected) {
            (None, None) => true,
            (Some(a), Some(b)) => a.into_iter().zip(b).all(|(a, b)| close(a, b)),
            _ => false,
        };
        if !voltage.is_finite()
            || voltage <= 0.
            || current.iter().any(|v| !v.is_finite())
            || self.moving_nodes != nodes
            || nodes == 0
            || self.peak_axial_node >= nodes
            || self
                .peak_axial_displacement_rms_m
                .iter()
                .any(|v| !v.is_finite())
            || self.peak_axial_excursion_m < 0.
            || !close(
                self.peak_axial_excursion_m,
                std::f64::consts::SQRT_2
                    * self.peak_axial_displacement_rms_m[0]
                        .hypot(self.peak_axial_displacement_rms_m[1]),
            )
            || !same
        {
            return Err("Spatial operating reductions differ from original state".into());
        }
        Ok(())
    }
}
