//! Portable annular radiation data, with no numerical solver dependency.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

// Matches the core dense aperture admission bound.
const MAX_PANELS: usize = 128;

/// Explicit cubature and capacity for the infinite-baffle aperture operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaffledRadiationPolicy {
    /// Annular P0 normal-velocity capacity, between one and 128.
    pub max_annular_panels: usize,
    /// P0 velocity panels per existing mouth edge, one to four; not cubature order.
    ///
    /// One preserves the original trace partition and serialized study identity.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub velocity_subdivisions: usize,
    /// Radial Gauss order, between four and 64, including singular Duffy rules.
    pub radial_order: usize,
    /// Midpoint samples over the symmetric azimuthal half-circle, between 32 and 1024.
    pub azimuth_order: usize,
    /// Gauss order in cos(theta), between 16 and 128; a doubled rule checks power.
    pub hemisphere_order: usize,
    /// Equal intervals over 0..90 degrees for saved far-field coefficients, one to 720.
    pub far_field_angle_intervals: usize,
}
fn one() -> usize {
    1
}
fn is_one(value: &usize) -> bool {
    *value == 1
}

impl BaffledRadiationPolicy {
    /// Checks portable policy bounds.
    ///
    /// # Errors
    /// Rejects unsupported aperture sizes or quadrature orders.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_PANELS).contains(&self.max_annular_panels)
            || !(1..=4).contains(&self.velocity_subdivisions)
            || !(4..=64).contains(&self.radial_order)
            || !(32..=1024).contains(&self.azimuth_order)
            || !(16..=128).contains(&self.hemisphere_order)
            || !(1..=720).contains(&self.far_field_angle_intervals)
        {
            return Err("Invalid infinite-baffle aperture policy: <=128 annuli, velocity subdivisions 1..4, radial 4..64, azimuth 32..1024, hemisphere 16..128, angles 1..720".into());
        }
        Ok(())
    }
}

/// Retained aperture load, velocity, constitutive checks and half-space far field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaffledRadiationPoint {
    /// Exact radial velocity-panel boundaries, in meters.
    pub annuli_m: Vec<[f64; 2]>,
    /// Integral r dr per panel; physical area is 2*pi times this value.
    pub panel_weights_m2: Vec<f64>,
    /// Solved constant normal velocity per annulus, complex m/s RMS.
    pub velocity_rms_m_per_s: Vec<[f64; 2]>,
    /// FEM trace-average pressure per annulus, complex pascals RMS.
    pub average_pressure_rms_pa: Vec<[f64; 2]>,
    /// Reciprocal load E for a=sqrt(weight)*velocity, in Pa s/m.
    pub normalized_impedance_pa_s_per_m: Vec<Vec<[f64; 2]>>,
    /// Norm-infinity product ||E||*||E^-1||, not a singular-value condition number.
    pub inverse_condition_estimate: f64,
    /// Independently recomputed inverse identity defect.
    pub inverse_relative_residual: f64,
    /// Relative defect in E*a=H^T*p using the original aperture matrix.
    pub pressure_velocity_relative_residual: f64,
    /// Least eigenvalue of the real symmetric radiation resistance, in Pa s/m.
    pub minimum_resistance_eigenvalue: f64,
    /// Largest absolute resistance eigenvalue, used to scale passivity roundoff.
    pub resistance_spectral_scale: f64,
    /// RMS power from the aperture load, in watts, with no peak-amplitude half factor.
    pub radiation_power_w: f64,
    /// Independently integrated asymptotic hemispherical acoustic power, in watts.
    pub far_field_power_w: f64,
    /// Relative aperture/far-field power disagreement.
    pub relative_radiation_power_difference: f64,
    /// Relative change between base and doubled hemisphere integration orders.
    pub hemisphere_refinement_relative_change: f64,
    /// Saved polar angles from the mouth normal, in degrees, over the radiating hemisphere.
    pub far_field_angles_degrees: Vec<f64>,
    /// Range-factored outgoing coefficient lim R*p(R,theta)*exp(+ikR), complex Pa m RMS.
    pub far_field_pressure_radius_product_pa_m: Vec<[f64; 2]>,
    /// Actual dynamic kernel samples evaluated for this frequency.
    pub kernel_evaluations: usize,
    /// Actual dense aperture matrix numeric payload, excluding workspaces and process RSS.
    pub aperture_matrix_payload_bytes: usize,
}

pub(super) fn validate_point(
    data: &BaffledRadiationPoint,
    policy: &BaffledRadiationPolicy,
    mesh: &super::GuideMesh,
    point: &super::GuidePoint,
) -> Result<(), String> {
    let m = data.annuli_m.len();
    if !(1..=policy.max_annular_panels).contains(&m)
        || data.panel_weights_m2.len() != m
        || data.velocity_rms_m_per_s.len() != m
        || data.average_pressure_rms_pa.len() != m
        || data.normalized_impedance_pa_s_per_m.len() != m
        || data
            .normalized_impedance_pa_s_per_m
            .iter()
            .any(|r| r.len() != m)
        || data.far_field_angles_degrees.len() != policy.far_field_angle_intervals + 1
        || data.far_field_pressure_radius_product_pa_m.len() != data.far_field_angles_degrees.len()
        || data.aperture_matrix_payload_bytes != 16 * m * m
        || data.kernel_evaluations == 0
        || data.kernel_evaluations > 256_000_000
    {
        return Err(
            "Invalid retained infinite-baffle array dimensions or resource diagnostics".into(),
        );
    }
    if data
        .annuli_m
        .iter()
        .flatten()
        .chain(data.panel_weights_m2.iter())
        .chain(data.velocity_rms_m_per_s.iter().flatten())
        .chain(data.average_pressure_rms_pa.iter().flatten())
        .chain(
            data.normalized_impedance_pa_s_per_m
                .iter()
                .flatten()
                .flatten(),
        )
        .chain(data.far_field_angles_degrees.iter())
        .chain(data.far_field_pressure_radius_product_pa_m.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err("Nonfinite retained infinite-baffle field".into());
    }
    for (index, &angle) in data.far_field_angles_degrees.iter().enumerate() {
        if (angle - 90. * index as f64 / policy.far_field_angle_intervals as f64).abs() > 1e-12 {
            return Err(
                "Retained far-field angles do not match the declared hemisphere grid".into(),
            );
        }
    }
    for (value, limit) in [
        (data.inverse_condition_estimate, 1e10),
        (data.inverse_relative_residual, 1e-9),
        (data.pressure_velocity_relative_residual, 1e-9),
        (data.relative_radiation_power_difference, 1e-6),
        (data.hemisphere_refinement_relative_change, 1e-6),
    ] {
        if !value.is_finite() || !(0.0..=limit).contains(&value) {
            return Err("Failed retained infinite-baffle algebraic or power gate".into());
        }
    }
    if !data.resistance_spectral_scale.is_finite()
        || data.resistance_spectral_scale <= 0.
        || !data.minimum_resistance_eigenvalue.is_finite()
        || data.minimum_resistance_eigenvalue < -1e-10 * data.resistance_spectral_scale
        || [data.radiation_power_w, data.far_field_power_w]
            .iter()
            .any(|p| !p.is_finite() || *p <= 0.)
    {
        return Err("Failed retained radiation passivity or positive-power gate".into());
    }
    for (a, b) in [
        (data.radiation_power_w, data.far_field_power_w),
        (data.radiation_power_w, point.mouth_power_w),
    ] {
        if (a - b).abs() > 1e-6 * a.max(b) {
            return Err("Retained aperture, far-field and mouth powers disagree".into());
        }
    }
    let boundaries = mesh
        .metadata
        .get("boundaries")
        .and_then(|v| v.as_array())
        .ok_or("Missing retained guide boundary connectivity")?;
    let mut edges = Vec::new();
    for edge in boundaries
        .iter()
        .filter(|e| e["marker"].as_u64() == Some(2))
    {
        let ids = edge["nodes"].as_array().ok_or("Missing mouth edge nodes")?;
        if !(2..=3).contains(&ids.len()) {
            return Err("Invalid mouth edge degree".into());
        }
        let ids = ids
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n < mesh.nodes.len())
                    .ok_or("Invalid mouth node index")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut radii = [mesh.nodes[ids[0]].x, mesh.nodes[ids[1]].x];
        radii.sort_by(f64::total_cmp);
        edges.push((radii, ids));
    }
    edges.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    if edges.len().checked_mul(policy.velocity_subdivisions) != Some(m) {
        return Err("Aperture annuli do not match mouth mesh".into());
    }
    let mut projected = Vec::with_capacity(m);
    for (edge_index, (radii, ids)) in edges.iter().enumerate() {
        let count = policy.velocity_subdivisions;
        for part in 0..count {
            let i = edge_index * count + part;
            let [lo, hi] = *radii;
            let a = if part == 0 {
                lo
            } else {
                lo + (hi - lo) * part as f64 / count as f64
            };
            let b = if part + 1 == count {
                hi
            } else {
                lo + (hi - lo) * (part + 1) as f64 / count as f64
            };
            let w = (b * b - a * a) / 2.;
            if a < 0.
                || b <= a
                || [a, b] != data.annuli_m[i]
                || (w - data.panel_weights_m2[i]).abs() > 1e-12 * w
                || (i > 0 && (a - data.annuli_m[i - 1][1]).abs() > 1e-12 * b)
            {
                return Err("Retained annular geometry or weights changed".into());
            }
            let ra = mesh.nodes[ids[0]].x;
            let rb = mesh.nodes[ids[1]].x;
            let length = b - a;
            let moments = if count != 1 {
                let mut moments = vec![0.; ids.len()];
                for u in [(1. - 1. / 3_f64.sqrt()) / 2., (1. + 1. / 3_f64.sqrt()) / 2.] {
                    let r = a + (b - a) * u;
                    let t = (r - ra) / (rb - ra);
                    let shape = if ids.len() == 3 {
                        vec![
                            (1. - t) * (1. - 2. * t),
                            t * (2. * t - 1.),
                            4. * t * (1. - t),
                        ]
                    } else {
                        vec![1. - t, t]
                    };
                    for (moment, n) in moments.iter_mut().zip(shape) {
                        *moment += (b - a) * 0.5 * r * n;
                    }
                }
                moments
            } else if ids.len() == 3 {
                vec![length * ra / 6., length * rb / 6., length * (ra + rb) / 3.]
            } else {
                vec![length * (2. * ra + rb) / 6., length * (ra + 2. * rb) / 6.]
            };
            let mut trace = [0., 0.];
            for (&id, moment) in ids.iter().zip(moments) {
                for (j, value) in trace.iter_mut().enumerate() {
                    *value += moment * point.pressure_rms_pa[id][j];
                }
            }
            let mean = data.average_pressure_rms_pa[i];
            if (trace[0] / w - mean[0]).hypot(trace[1] / w - mean[1])
                > 1e-9 * mean[0].hypot(mean[1]).max(1e-30)
            {
                return Err(
                    "Retained aperture pressure disagrees with the original FEM trace".into(),
                );
            }
            projected.push(trace.map(|v| v / w.sqrt()));
        }
    }
    let amplitudes: Vec<_> = data
        .velocity_rms_m_per_s
        .iter()
        .zip(&data.panel_weights_m2)
        .map(|(v, w)| v.map(|x| x * w.sqrt()))
        .collect();
    let mut defect = 0.;
    let mut norm = 0.;
    let mut power = 0.;
    for (i, row) in data.normalized_impedance_pa_s_per_m.iter().enumerate() {
        let mut action = [0., 0.];
        for (j, (e, a)) in row.iter().zip(&amplitudes).enumerate() {
            let other = data.normalized_impedance_pa_s_per_m[j][i];
            if (e[0] - other[0]).hypot(e[1] - other[1]) > 1e-10 * e[0].hypot(e[1]).max(1e-30) {
                return Err("Retained aperture impedance is not reciprocal".into());
            }
            action[0] += e[0] * a[0] - e[1] * a[1];
            action[1] += e[0] * a[1] + e[1] * a[0];
        }
        defect += (action[0] - projected[i][0]).powi(2) + (action[1] - projected[i][1]).powi(2);
        norm += projected[i][0].powi(2) + projected[i][1].powi(2);
        power += amplitudes[i][0] * action[0] + amplitudes[i][1] * action[1];
    }
    let residual = (defect / norm).sqrt();
    if !residual.is_finite()
        || residual > 1e-9
        || (std::f64::consts::TAU * power - data.radiation_power_w).abs()
            > 1e-9 * data.radiation_power_w
    {
        return Err("Retained aperture velocity, impedance and pressure are inconsistent".into());
    }
    Ok(())
}
