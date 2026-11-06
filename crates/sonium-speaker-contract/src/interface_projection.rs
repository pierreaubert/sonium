//! Original complex work retained and lost by a scalar mean-velocity closure.
//!
//! RMS phasors use exp(+iωt). The compact force acts on the structure, so
//! acoustic work has the opposite sign. These are algebraic observations of
//! the actual fields, not an error bound or a correction to either model.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Unrounded original structural velocity, compact force and averaging weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub structural_dof: usize,
    pub mean_weight: f64,
    pub velocity_rms_m_per_s: [f64; 2],
    pub compact_force_on_structure_n: [f64; 2],
}

/// Original fields reduced without replacing nonuniform velocity by its mean.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    /// Consistent area-averaged structural axial velocity, in RMS m/s.
    pub mean_velocity_rms_m_per_s: [f64; 2],
    /// Sum of compact-fluid nodal forces acting on the structure, in RMS N.
    pub compact_force_on_structure_n: [f64; 2],
    /// Negative sum of original nodal force times conjugate velocity, in W.
    pub compact_complex_work_w: [f64; 2],
    /// Actual rank-one correction impedance, in N s/m; may have either sign.
    pub correction_impedance_n_s_per_m: [f64; 2],
    /// Original resolved front-minus-rear opposing force, in RMS N.
    pub resolved_opposing_force_n: [f64; 2],
    /// Full original structural DOF order, including zero-weight radial DOFs.
    pub samples: Vec<Sample>,
}

/// Exact work decomposition; neither term is discarded to repair a failed gate.
#[derive(Debug, Clone, PartialEq)]
pub struct Terms {
    pub compact_mean_work_w: [f64; 2],
    pub nonuniform_compact_work_w: [f64; 2],
    pub correction_work_w: [f64; 2],
    pub distributed_total_work_w: [f64; 2],
    pub resolved_work_w: [f64; 2],
    /// Net-force fixed-point mismatch, distinct from nonuniform compact work.
    pub piston_balance_w: [f64; 2],
    pub transfer_difference_w: [f64; 2],
}
fn work(force: [f64; 2], velocity: [f64; 2]) -> [f64; 2] {
    [
        force[0] * velocity[0] + force[1] * velocity[1],
        force[1] * velocity[0] - force[0] * velocity[1],
    ]
}
fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
impl Diagnostic {
    /// Decompose original complex work into projection and fixed-point contributions.
    ///
    /// Zero mean velocity remains meaningful: nonuniform work can survive it.
    ///
    /// # Errors
    /// Rejects nonfinite original fields or arithmetic overflow; no floor or clipping.
    pub fn terms(&self) -> Result<Terms, String> {
        let velocity = self.mean_velocity_rms_m_per_s;
        let fields = [
            velocity,
            self.compact_force_on_structure_n,
            self.compact_complex_work_w,
            self.correction_impedance_n_s_per_m,
            self.resolved_opposing_force_n,
        ];
        if fields.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Nonfinite original interface projection fields".into());
        }
        let mut weight = 0.;
        let mut sampled_velocity = [0.; 2];
        let mut force = [0.; 2];
        let mut sampled_work = [0.; 2];
        if self.samples.is_empty() {
            return Err("Original interface samples missing".into());
        }
        for (index, sample) in self.samples.iter().enumerate() {
            if sample.structural_dof != index
                || !sample.mean_weight.is_finite()
                || sample.mean_weight < 0.
                || sample
                    .velocity_rms_m_per_s
                    .iter()
                    .chain(&sample.compact_force_on_structure_n)
                    .any(|v| !v.is_finite())
            {
                return Err("Invalid original interface sample".into());
            }
            weight += sample.mean_weight;
            let term = work(
                sample.compact_force_on_structure_n,
                sample.velocity_rms_m_per_s,
            );
            for k in 0..2 {
                sampled_velocity[k] += sample.mean_weight * sample.velocity_rms_m_per_s[k];
                force[k] += sample.compact_force_on_structure_n[k];
                sampled_work[k] -= term[k];
            }
        }
        // Reduction closure, separate from every physical acceptance gate.
        let close = |a: f64, b: f64| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-14 + 1e-10 * a.abs().max(b.abs())
        };
        if !close(weight, 1.)
            || (0..2).any(|k| {
                !close(sampled_velocity[k], velocity[k])
                    || !close(force[k], self.compact_force_on_structure_n[k])
                    || !close(sampled_work[k], self.compact_complex_work_w[k])
            })
        {
            return Err("Interface projection reductions differ from original samples".into());
        }
        let mean = work(self.compact_force_on_structure_n.map(|v| -v), velocity);
        let remainder = sub(self.compact_complex_work_w, mean);
        let speed_squared = velocity[0] * velocity[0] + velocity[1] * velocity[1];
        let correction = self
            .correction_impedance_n_s_per_m
            .map(|z| z * speed_squared);
        let total = add(self.compact_complex_work_w, correction);
        let resolved = work(self.resolved_opposing_force_n, velocity);
        let piston = sub(add(mean, correction), resolved);
        let difference = sub(total, resolved);
        if [
            mean, remainder, correction, total, resolved, piston, difference,
        ]
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
        {
            return Err("Interface projection work overflow".into());
        }
        Ok(Terms {
            compact_mean_work_w: mean,
            nonuniform_compact_work_w: remainder,
            correction_work_w: correction,
            distributed_total_work_w: total,
            resolved_work_w: resolved,
            piston_balance_w: piston,
            transfer_difference_w: difference,
        })
    }

    /// Bind reductions to the original scalar report without changing its physical gate.
    pub(crate) fn validate_point(&self, point: &serde_json::Value) -> Result<(), String> {
        let terms = self.terms()?;
        // Floating-point reduction/serialization closure only. The physical
        // transfer criterion is evaluated separately on the original powers.
        let close = |a: f64, b: f64| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-14 + 1e-10 * a.abs().max(b.abs())
        };
        for (key, expected) in [
            (
                "distributed_acoustic_work_w",
                terms.distributed_total_work_w[0],
            ),
            (
                "distributed_interface_load_work_w",
                terms.correction_work_w[0],
            ),
            ("resolved_driver_input_power_w", terms.resolved_work_w[0]),
            (
                "interface_transfer_difference_w",
                terms.transfer_difference_w[0],
            ),
        ] {
            if !point[key]
                .as_f64()
                .is_some_and(|value| close(value, expected))
            {
                return Err(format!(
                    "Interface projection differs from original power: {key}"
                ));
            }
        }
        for (key, expected) in [
            (
                "diaphragm_velocity_rms_m_per_s",
                self.mean_velocity_rms_m_per_s,
            ),
            (
                "acoustic_load_delta_n_s_per_m",
                self.correction_impedance_n_s_per_m,
            ),
        ] {
            for (component, expected) in ["re", "im"].into_iter().zip(expected) {
                if !point[key][component]
                    .as_f64()
                    .is_some_and(|value| close(value, expected))
                {
                    return Err(format!(
                        "Interface projection differs from original field: {key}"
                    ));
                }
            }
        }
        Ok(())
    }
}
