//! Paired-port outlet-average velocity curves and 1D-validity diagnostics.
//!
//! The paper's port figure reports the average acoustic velocity across
//! the port outlets versus frequency at declared operating levels. This
//! module turns solved per-port RMS volume flows into that observable:
//! `v_avg,rms = |Q_rms| / S_mouth` per port, with the peak value
//! `√2·v_rms` reported separately. Spatial maxima inside the duct or at
//! the flare are different quantities and are never substituted here.
//!
//! Each point also carries the checks that bound a plane-wave reading of
//! the result: first higher-mode cutoff margin `f_c/f` with
//! `f_c = 1.8412·c/(2π·R)`, `ka = 2πfR/c`, peak Mach number `v_peak/c`,
//! and oscillatory displacement over radius `ξ_peak/R = v_peak/(ωR)`.
//! Falling below cutoff alone does not validate a 1D model near flares;
//! the diagnostics make the regime auditable instead of encoding a
//! universal velocity audibility threshold (the paper's "< 11 m/s" is a
//! reported maximum for its geometry, not a guarantee).
//!
//! Level bookkeeping stays explicit: [`voltage_for_target_spl_db`]
//! converts a solved reference level to the voltage that reaches a
//! target SPL only under linear scaling. Nonlinear operating points
//! (86/96/102 dB) must re-solve at that voltage; scaling a linear flow
//! field to a nonlinear level is a screening estimate, labelled as such
//! by the caller.

// Rust guideline compliant 2026-02-21

use std::f64::consts::{PI, SQRT_2, TAU};

use num_complex::Complex64;

use super::duct1d::FIRST_HIGHER_MODE_ROOT;
use super::error::PortFlowError;
use crate::AcousticMedium;

/// Outlet-average velocity and regime diagnostics for one port at one
/// frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutletVelocityPoint {
    /// Frequency (Hz).
    pub frequency_hz: f64,
    /// RMS volume flow through this port (m³/s, outward positive phasor).
    pub volume_flow_rms_m3_per_s: Complex64,
    /// Mouth area used for the average (m²).
    pub mouth_area_m2: f64,
    /// Area-equivalent mouth radius `sqrt(S/π)` (m).
    pub mouth_radius_m: f64,
    /// Average RMS velocity magnitude `|Q|/S` (m/s).
    pub average_velocity_rms_m_per_s: f64,
    /// Average peak velocity magnitude `√2·|Q|/S` (m/s).
    pub average_velocity_peak_m_per_s: f64,
    /// Peak Mach number `v_peak/c`.
    pub mach_peak: f64,
    /// Peak oscillatory displacement `v_peak/ω` (m).
    pub displacement_peak_m: f64,
    /// Displacement over radius `ξ_peak/R`; order-one values warn that
    /// mouth near-field and separation physics dominate a 1D reading.
    pub displacement_over_radius: f64,
    /// First higher-mode cutoff `1.8412·c/(2πR)` (Hz).
    pub cutoff_hz: f64,
    /// Plane-wave margin `f_c/f` (> 1 is necessary, not sufficient).
    pub plane_wave_margin: f64,
    /// Helmholtz number `ka = 2πfR/c`.
    pub ka: f64,
}

/// Computes outlet velocities for every identified port over a sweep.
///
/// `volume_flows_rms[port][frequency_index]` pairs with
/// `mouth_areas_m2[port]` on the shared `frequencies_hz` grid. Ports stay
/// distinct: two ports sharing one chamber keep separate curves, and a
/// volume-equivalent single port is never substituted for them.
///
/// # Errors
/// Rejects empty/mismatched grids, non-positive areas or frequencies,
/// non-finite flows, and invalid media.
pub fn paired_outlet_velocities(
    frequencies_hz: &[f64],
    volume_flows_rms: &[Vec<Complex64>],
    mouth_areas_m2: &[f64],
    medium: AcousticMedium,
) -> Result<Vec<Vec<OutletVelocityPoint>>, PortFlowError> {
    if frequencies_hz.is_empty()
        || volume_flows_rms.is_empty()
        || volume_flows_rms.len() != mouth_areas_m2.len()
    {
        return Err(PortFlowError::InvalidConfig(
            "frequencies, port flows and mouth areas must be non-empty and matched".into(),
        ));
    }
    if frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(PortFlowError::InvalidConfig(
            "frequencies must be strictly increasing and positive".into(),
        ));
    }
    let sound_speed = medium.sound_speed_m_per_s;
    if !sound_speed.is_finite() || sound_speed <= 0.0 {
        return Err(PortFlowError::InvalidConfig(
            "sound speed must be finite and positive".into(),
        ));
    }
    let mut ports = Vec::with_capacity(volume_flows_rms.len());
    for (port, (flows, &area)) in volume_flows_rms.iter().zip(mouth_areas_m2).enumerate() {
        if flows.len() != frequencies_hz.len() {
            return Err(PortFlowError::InvalidConfig(format!(
                "port {port} flow count does not match the frequency grid"
            )));
        }
        if !area.is_finite() || area <= 0.0 {
            return Err(PortFlowError::InvalidConfig(format!(
                "port {port} mouth area must be finite and positive"
            )));
        }
        if flows
            .iter()
            .any(|flow| !flow.re.is_finite() || !flow.im.is_finite())
        {
            return Err(PortFlowError::InvalidConfig(format!(
                "port {port} contains a non-finite volume flow"
            )));
        }
        let radius = (area / PI).sqrt();
        let cutoff = FIRST_HIGHER_MODE_ROOT * sound_speed / (TAU * radius);
        let mut points = Vec::with_capacity(frequencies_hz.len());
        for (&frequency, &flow) in frequencies_hz.iter().zip(flows) {
            let velocity_rms = flow.norm() / area;
            let velocity_peak = SQRT_2 * velocity_rms;
            let omega = TAU * frequency;
            let displacement_peak = velocity_peak / omega;
            let point = OutletVelocityPoint {
                frequency_hz: frequency,
                volume_flow_rms_m3_per_s: flow,
                mouth_area_m2: area,
                mouth_radius_m: radius,
                average_velocity_rms_m_per_s: velocity_rms,
                average_velocity_peak_m_per_s: velocity_peak,
                mach_peak: velocity_peak / sound_speed,
                displacement_peak_m: displacement_peak,
                displacement_over_radius: displacement_peak / radius,
                cutoff_hz: cutoff,
                plane_wave_margin: cutoff / frequency,
                ka: omega * radius / sound_speed,
            };
            if !point.average_velocity_peak_m_per_s.is_finite()
                || !point.displacement_peak_m.is_finite()
            {
                return Err(PortFlowError::InvalidConfig(format!(
                    "port {port} outlet velocity overflowed at {frequency} Hz"
                )));
            }
            points.push(point);
        }
        ports.push(points);
    }
    Ok(ports)
}

/// Worst (largest) average peak velocity over a set of port curves, with
/// its `(port index, frequency)` location. Returns `None` for empty input.
pub fn worst_outlet_velocity(
    ports: &[Vec<OutletVelocityPoint>],
) -> Option<(usize, &OutletVelocityPoint)> {
    ports
        .iter()
        .enumerate()
        .flat_map(|(port, points)| points.iter().map(move |point| (port, point)))
        .max_by(|(_, a), (_, b)| {
            a.average_velocity_peak_m_per_s
                .total_cmp(&b.average_velocity_peak_m_per_s)
        })
}

/// Voltage that scales a solved reference level to a target SPL.
///
/// `V = V_ref · 10^((L_target − L_ref)/20)`. Valid as an exact statement
/// only for a linear system at the calibration condition; at nonlinear
/// operating levels the result is the voltage to *attempt*, after which
/// the achieved fundamental level must be re-measured from the new solve.
///
/// # Errors
/// Rejects non-positive reference voltage and non-finite levels.
pub fn voltage_for_target_spl_db(
    reference_voltage_rms_v: f64,
    reference_spl_db: f64,
    target_spl_db: f64,
) -> Result<f64, PortFlowError> {
    if !reference_voltage_rms_v.is_finite() || reference_voltage_rms_v <= 0.0 {
        return Err(PortFlowError::InvalidConfig(
            "reference voltage must be finite and positive".into(),
        ));
    }
    if !reference_spl_db.is_finite() || !target_spl_db.is_finite() {
        return Err(PortFlowError::InvalidConfig(
            "reference and target SPL must be finite".into(),
        ));
    }
    let voltage = reference_voltage_rms_v * 10.0f64.powf((target_spl_db - reference_spl_db) / 20.0);
    if !voltage.is_finite() || voltage <= 0.0 {
        return Err(PortFlowError::InvalidConfig(
            "scaled voltage overflowed the finite range".into(),
        ));
    }
    Ok(voltage)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn air() -> AcousticMedium {
        AcousticMedium::standard_air()
    }

    #[test]
    fn identical_paired_ports_split_velocity_while_single_port_does_not() {
        // Total flow 2e-3 m³/s RMS through mouths of radius 25 mm.
        let radius = 0.025;
        let area = PI * radius * radius;
        let frequencies = [40.0];
        let half = Complex64::new(1.0e-3, 0.0);
        let paired = paired_outlet_velocities(
            &frequencies,
            &[vec![half], vec![half]],
            &[area, area],
            air(),
        )
        .unwrap();
        let single = paired_outlet_velocities(
            &frequencies,
            &[vec![Complex64::new(2.0e-3, 0.0)]],
            &[area],
            air(),
        )
        .unwrap();
        for port in &paired {
            assert!((port[0].average_velocity_rms_m_per_s - 1.0e-3 / area).abs() < 1e-15);
            assert!(
                (port[0].average_velocity_peak_m_per_s
                    - 0.5 * single[0][0].average_velocity_peak_m_per_s)
                    .abs()
                    < 1e-15
            );
        }
        let (port, worst) = worst_outlet_velocity(&paired).unwrap();
        assert!(port <= 1 && (worst.frequency_hz - 40.0).abs() < f64::EPSILON);
    }

    #[test]
    fn regime_diagnostics_match_closed_forms() {
        let radius = 0.025;
        let area = PI * radius * radius;
        let medium = air();
        let c = medium.sound_speed_m_per_s;
        // Choose Q so v_rms = 5 m/s at 50 Hz.
        let flow = Complex64::new(5.0 * area, 0.0);
        let points = paired_outlet_velocities(&[50.0], &[vec![flow]], &[area], medium).unwrap();
        let point = points[0][0];
        assert!((point.average_velocity_rms_m_per_s - 5.0).abs() < 1e-12);
        assert!((point.average_velocity_peak_m_per_s - 5.0 * SQRT_2).abs() < 1e-12);
        assert!((point.mach_peak - 5.0 * SQRT_2 / c).abs() < 1e-15);
        assert!((point.cutoff_hz - 1.8412 * c / (TAU * radius)).abs() < 1e-9);
        assert!((point.ka - TAU * 50.0 * radius / c).abs() < 1e-15);
        assert!((point.plane_wave_margin - point.cutoff_hz / 50.0).abs() < 1e-12);
        let expected_displacement = 5.0 * SQRT_2 / (TAU * 50.0);
        assert!((point.displacement_peak_m - expected_displacement).abs() < 1e-15);
        assert!((point.displacement_over_radius - expected_displacement / radius).abs() < 1e-12);
        // At 50 Hz the 25 mm port is far below cutoff (margin ≈ 80).
        assert!(point.plane_wave_margin > 50.0);
    }

    #[test]
    fn voltage_scaling_and_input_refusals() {
        // +20 dB needs exactly 10× voltage; equal levels keep the voltage.
        assert!((voltage_for_target_spl_db(2.83, 86.0, 106.0).unwrap() - 28.3).abs() < 1e-12);
        assert!((voltage_for_target_spl_db(2.83, 96.0, 96.0).unwrap() - 2.83).abs() < 1e-15);
        assert!(voltage_for_target_spl_db(0.0, 86.0, 96.0).is_err());

        let area = PI * 0.025 * 0.025;
        assert!(
            paired_outlet_velocities(
                &[40.0],
                &[vec![Complex64::new(f64::NAN, 0.0)]],
                &[area],
                air()
            )
            .is_err()
        );
        assert!(
            paired_outlet_velocities(&[40.0], &[vec![Complex64::new(1e-3, 0.0)]], &[0.0], air())
                .is_err()
        );
        assert!(
            paired_outlet_velocities(
                &[40.0, 40.0],
                &[vec![Complex64::new(1e-3, 0.0); 2]],
                &[area],
                air()
            )
            .is_err()
        );
    }
}
