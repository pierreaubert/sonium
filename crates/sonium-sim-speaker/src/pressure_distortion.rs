//! Receiver-pressure harmonic distortion by per-harmonic propagation.
//!
//! Mechanical displacement THD ([`crate::distortion`]) is a different
//! observable from acoustic THD. This module closes that gap: each source
//! volume-velocity harmonic is propagated through its own acoustic transfer
//! evaluated at the harmonic frequency `k·f0`, all source contributions are
//! summed coherently at the receiver, and H2–H5/THD are computed from the
//! resulting receiver pressures.
//!
//! # Conventions
//!
//! All phasors are RMS with `exp(+i·ω·t)`, matching canonical speaker
//! results. Volume velocities are outward-positive RMS phasors in m³/s.
//! Transfers are receiver pressure per unit volume velocity in
//! Pa·s/m³, evaluated at each harmonic's own frequency. The caller owns
//! the acoustic model behind the transfers (baffled piston, BEM, resolved
//! guide); this module never invents one.
//!
//! # Bandwidth truncation
//!
//! A harmonic whose frequency exceeds the declared propagation/measurement
//! bandwidth, or whose inputs are absent, is reported as missing — never
//! as a zero trace. When any order up to the requested maximum is missing,
//! THD is a lower bound over the covered orders and `thd_complete` is
//! `false`. An H5 at a 20 kHz fundamental needs propagation to 100 kHz;
//! callers must declare that limit instead of extending the curve.

// Rust guideline compliant 2026-02-21

use std::f64::consts::{PI, SQRT_2};

fn complex(value: [f64; 2]) -> (f64, f64) {
    (value[0], value[1])
}

fn mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn magnitude(value: [f64; 2]) -> f64 {
    value[0].hypot(value[1])
}

fn finite_pair(value: [f64; 2]) -> bool {
    value[0].is_finite() && value[1].is_finite()
}

pub use sonium_speaker_contract::distortion_result::PressureDistortionPoint;

/// Propagates per-source volume-velocity harmonics to one receiver.
///
/// `source_volume_velocity_rms[source][order_index]` and
/// `transfer_pa_per_m3_per_s[source][order_index]` use `order_index 0` for
/// the fundamental. Every source must supply the same number of orders
/// (`max_order` entries, covering orders `1..=max_order`); use `None` for
/// an unavailable order instead of shortening the vector.
///
/// # Errors
/// Names the first invalid input: non-positive fundamental/bandwidth,
/// `max_order < 2`, empty or mismatched source lists, non-finite phasors,
/// a missing/zero fundamental, or a fundamental above the bandwidth.
pub fn receiver_pressure_distortion(
    fundamental_hz: f64,
    bandwidth_hz: f64,
    max_order: usize,
    source_volume_velocity_rms: &[Vec<Option<[f64; 2]>>],
    transfer_pa_per_m3_per_s: &[Vec<Option<[f64; 2]>>],
) -> Result<PressureDistortionPoint, String> {
    if !fundamental_hz.is_finite() || fundamental_hz <= 0.0 {
        return Err("fundamental_hz must be finite and positive".into());
    }
    if !bandwidth_hz.is_finite() || bandwidth_hz <= 0.0 {
        return Err("bandwidth_hz must be finite and positive".into());
    }
    if max_order < 2 {
        return Err("max_order must be at least 2".into());
    }
    if source_volume_velocity_rms.is_empty()
        || source_volume_velocity_rms.len() != transfer_pa_per_m3_per_s.len()
    {
        return Err("source and transfer lists must be non-empty and matched".into());
    }
    for (source, (flows, transfers)) in source_volume_velocity_rms
        .iter()
        .zip(transfer_pa_per_m3_per_s)
        .enumerate()
    {
        if flows.len() != max_order || transfers.len() != max_order {
            return Err(format!(
                "source {source} must supply {max_order} orders (1..={max_order})"
            ));
        }
        for value in flows.iter().chain(transfers).flatten() {
            if !finite_pair(*value) {
                return Err(format!("source {source} contains a non-finite phasor"));
            }
        }
    }
    if fundamental_hz > bandwidth_hz {
        return Err("fundamental exceeds the declared bandwidth".into());
    }

    let mut receiver: Vec<Option<[f64; 2]>> = Vec::with_capacity(max_order);
    for order_index in 0..max_order {
        let order = order_index + 1;
        let frequency = fundamental_hz * order as f64;
        if !frequency.is_finite() || frequency > bandwidth_hz {
            receiver.push(None);
            continue;
        }
        let mut sum = [0.0, 0.0];
        let mut complete = true;
        for (flows, transfers) in source_volume_velocity_rms
            .iter()
            .zip(transfer_pa_per_m3_per_s)
        {
            match (flows[order_index], transfers[order_index]) {
                (Some(flow), Some(transfer)) => {
                    let contribution = mul(flow, transfer);
                    sum[0] += contribution[0];
                    sum[1] += contribution[1];
                }
                _ => {
                    complete = false;
                    break;
                }
            }
        }
        if complete && finite_pair(sum) {
            receiver.push(Some(sum));
        } else if complete {
            return Err(format!("receiver pressure overflow at order {order}"));
        } else {
            receiver.push(None);
        }
    }

    let fundamental = receiver[0].ok_or("fundamental receiver pressure is unavailable")?;
    let fundamental_magnitude = magnitude(fundamental);
    if fundamental_magnitude <= 0.0 || !fundamental_magnitude.is_finite() {
        return Err("fundamental receiver pressure must be non-zero".into());
    }

    let harmonic_db: Vec<Option<f64>> = receiver
        .iter()
        .enumerate()
        .map(|(index, pressure)| {
            if index == 0 {
                Some(0.0)
            } else {
                pressure.and_then(|value| {
                    let ratio = magnitude(value) / fundamental_magnitude;
                    if ratio > 0.0 {
                        Some(20.0 * ratio.log10())
                    } else {
                        None
                    }
                })
            }
        })
        .collect();

    let mut covered_orders = Vec::new();
    let mut harmonic_power = 0.0;
    for (index, pressure) in receiver.iter().enumerate().skip(1) {
        if let Some(value) = pressure {
            covered_orders.push(index + 1);
            harmonic_power += value[0] * value[0] + value[1] * value[1];
        }
    }
    let thd_fraction = harmonic_power.sqrt() / fundamental_magnitude;
    if !thd_fraction.is_finite() {
        return Err("THD overflowed the finite range".into());
    }
    let thd_complete = covered_orders.len() == max_order - 1;

    let point = PressureDistortionPoint {
        schema_version: 1,
        method: PressureDistortionPoint::METHOD.to_owned(),
        fundamental_hz,
        bandwidth_hz,
        max_order,
        receiver_pressure_rms_pa: receiver,
        harmonic_db_re_fundamental: harmonic_db,
        thd_fraction,
        thd_percent: 100.0 * thd_fraction,
        thd_complete,
        covered_orders,
        assumptions: vec![
            "Transfers are caller-supplied per harmonic frequency; this reduction adds no acoustic model.".into(),
            "Orders above the declared bandwidth or without source inputs are missing, never zero traces; truncated THD is a lower bound.".into(),
        ],
    };
    point.validate()?;
    Ok(point)
}

/// Extracts complex RMS harmonic phasors from a real steady-state record.
///
/// Uses the same symmetric-Hann single-bin correlation and
/// `2/Σw` peak scaling as [`crate::distortion::dft_amplitude`], then
/// converts peak to RMS (`/√2`). The returned phasor `Q` satisfies
/// `q(t) = Re{√2·Q·exp(+i·ω·t)}` at each extracted order. Orders at or
/// above Nyquist return `None`.
///
/// # Errors
/// Rejects short/non-finite records, non-positive `dt`/fundamental, and
/// `max_order < 1`.
pub fn extract_rms_harmonic_phasors(
    signal: &[f64],
    dt_s: f64,
    fundamental_hz: f64,
    max_order: usize,
) -> Result<Vec<Option<[f64; 2]>>, String> {
    let n = signal.len();
    if n < 4 || signal.iter().any(|value| !value.is_finite()) {
        return Err("signal must contain at least four finite samples".into());
    }
    if !dt_s.is_finite() || dt_s <= 0.0 || !fundamental_hz.is_finite() || fundamental_hz <= 0.0 {
        return Err("dt_s and fundamental_hz must be finite and positive".into());
    }
    if max_order < 1 {
        return Err("max_order must be positive".into());
    }
    let nyquist = 0.5 / dt_s;
    let mut window_sum = 0.0;
    let weights: Vec<f64> = (0..n)
        .map(|k| {
            let w = 0.5 * (1.0 - (2.0 * PI * k as f64 / (n - 1) as f64).cos());
            window_sum += w;
            w
        })
        .collect();
    if window_sum <= f64::EPSILON {
        return Err("degenerate Hann window".into());
    }
    let scale = 2.0 / window_sum / SQRT_2;
    let mut phasors = Vec::with_capacity(max_order);
    for order in 1..=max_order {
        let frequency = fundamental_hz * order as f64;
        if !frequency.is_finite() || frequency >= nyquist {
            phasors.push(None);
            continue;
        }
        let omega = 2.0 * PI * frequency;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, (&sample, &weight)) in signal.iter().zip(&weights).enumerate() {
            let phase = omega * k as f64 * dt_s;
            let weighted = sample * weight;
            re += weighted * phase.cos();
            im += weighted * phase.sin();
        }
        // x = A·cos(ωt) → (re, im) ≈ (A·Σw/2, 0); x = A·sin(ωt) → (0, A·Σw/2).
        // The peak phasor is scale·(re − i·im) before the RMS conversion.
        let phasor = [re * scale, -im * scale];
        let _ = complex(phasor);
        if !finite_pair(phasor) {
            return Err(format!("non-finite phasor at order {order}"));
        }
        phasors.push(Some(phasor));
    }
    Ok(phasors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_source(
        flows: Vec<Option<[f64; 2]>>,
        transfers: Vec<Option<[f64; 2]>>,
    ) -> (Vec<Vec<Option<[f64; 2]>>>, Vec<Vec<Option<[f64; 2]>>>) {
        (vec![flows], vec![transfers])
    }

    #[test]
    fn coherent_two_source_sum_and_thd_match_hand_calculation() {
        // Source A: Q1=1, Q2=0.01i; source B: Q1=1, Q2=0. Unit transfers.
        // p1 = 2, p2 = 0.01i → THD = 0.01/2 = 0.5%.
        let flows = vec![
            vec![Some([1.0, 0.0]), Some([0.0, 0.01]), Some([0.0, 0.0])],
            vec![Some([1.0, 0.0]), Some([0.0, 0.0]), Some([0.0, 0.0])],
        ];
        let transfers = vec![vec![Some([1.0, 0.0]); 3], vec![Some([1.0, 0.0]); 3]];
        let point = receiver_pressure_distortion(100.0, 20_000.0, 3, &flows, &transfers).unwrap();
        assert_eq!(point.receiver_pressure_rms_pa[0], Some([2.0, 0.0]));
        assert_eq!(point.receiver_pressure_rms_pa[1], Some([0.0, 0.01]));
        assert!((point.thd_fraction - 0.005).abs() < 1e-15);
        assert!((point.thd_percent - 0.5).abs() < 1e-13);
        assert!(point.thd_complete);
        assert_eq!(point.covered_orders, vec![2, 3]);
        let h2_db = point.harmonic_db_re_fundamental[1].unwrap();
        assert!((h2_db - 20.0 * (0.005f64).log10()).abs() < 1e-12);
    }

    #[test]
    fn transfer_phase_rotates_harmonic_before_magnitude() {
        // Q2 = 0.02 (real) through transfer i → p2 = 0.02i; magnitude kept.
        let (flows, transfers) = single_source(
            vec![Some([1.0, 0.0]), Some([0.02, 0.0])],
            vec![Some([1.0, 0.0]), Some([0.0, 1.0])],
        );
        let point = receiver_pressure_distortion(50.0, 20_000.0, 2, &flows, &transfers).unwrap();
        assert_eq!(point.receiver_pressure_rms_pa[1], Some([0.0, 0.02]));
        assert!((point.thd_fraction - 0.02).abs() < 1e-15);
    }

    #[test]
    fn bandwidth_truncation_marks_thd_as_lower_bound_never_zero_trace() {
        // f0 = 6 kHz, bandwidth 20 kHz: orders 2 (12k), 3 (18k) covered;
        // orders 4 (24k), 5 (30k) must be missing.
        let (flows, transfers) = single_source(
            vec![
                Some([1.0, 0.0]),
                Some([0.01, 0.0]),
                Some([0.01, 0.0]),
                Some([0.01, 0.0]),
                Some([0.01, 0.0]),
            ],
            vec![Some([1.0, 0.0]); 5],
        );
        let point = receiver_pressure_distortion(6_000.0, 20_000.0, 5, &flows, &transfers).unwrap();
        assert!(point.receiver_pressure_rms_pa[1].is_some());
        assert!(point.receiver_pressure_rms_pa[2].is_some());
        assert_eq!(point.receiver_pressure_rms_pa[3], None);
        assert_eq!(point.receiver_pressure_rms_pa[4], None);
        assert!(!point.thd_complete);
        assert_eq!(point.covered_orders, vec![2, 3]);
        let expected = (2.0f64 * 0.01 * 0.01).sqrt();
        assert!((point.thd_fraction - expected).abs() < 1e-15);
    }

    #[test]
    fn missing_source_order_and_invalid_inputs_are_refused_or_flagged() {
        let (flows, transfers) = single_source(
            vec![Some([1.0, 0.0]), None, Some([0.001, 0.0])],
            vec![Some([1.0, 0.0]); 3],
        );
        let point = receiver_pressure_distortion(100.0, 20_000.0, 3, &flows, &transfers).unwrap();
        assert_eq!(point.receiver_pressure_rms_pa[1], None);
        assert!(!point.thd_complete);
        assert_eq!(point.covered_orders, vec![3]);

        let (flows, transfers) = single_source(
            vec![Some([0.0, 0.0]), Some([0.01, 0.0])],
            vec![Some([1.0, 0.0]); 2],
        );
        assert!(
            receiver_pressure_distortion(100.0, 20_000.0, 2, &flows, &transfers)
                .unwrap_err()
                .contains("non-zero")
        );
        let (flows, transfers) = single_source(
            vec![Some([1.0, 0.0]), Some([f64::NAN, 0.0])],
            vec![Some([1.0, 0.0]); 2],
        );
        assert!(
            receiver_pressure_distortion(100.0, 20_000.0, 2, &flows, &transfers)
                .unwrap_err()
                .contains("non-finite")
        );
        let (flows, transfers) = single_source(
            vec![Some([1.0, 0.0]), Some([0.01, 0.0])],
            vec![Some([1.0, 0.0]); 2],
        );
        assert!(
            receiver_pressure_distortion(25_000.0, 20_000.0, 2, &flows, &transfers)
                .unwrap_err()
                .contains("bandwidth")
        );
    }

    #[test]
    fn extracted_phasors_recover_known_rms_harmonics_and_phase() {
        // q(t) = √2·[1·cos(ωt) + 0.1·sin(2ωt)] → Q1_rms = 1, Q2_rms = −0.1i.
        let f0 = 100.0;
        let dt = 1.0 / 48_000.0;
        let n = 4_800; // exactly 10 fundamental periods
        let signal: Vec<f64> = (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                SQRT_2 * ((2.0 * PI * f0 * t).cos() + 0.1 * (2.0 * PI * 2.0 * f0 * t).sin())
            })
            .collect();
        let phasors = extract_rms_harmonic_phasors(&signal, dt, f0, 3).unwrap();
        let q1 = phasors[0].unwrap();
        let q2 = phasors[1].unwrap();
        let q3 = phasors[2].unwrap();
        assert!(
            (q1[0] - 1.0).abs() < 2e-3 && q1[1].abs() < 2e-3,
            "q1={q1:?}"
        );
        assert!(
            q2[0].abs() < 2e-3 && (q2[1] + 0.1).abs() < 2e-3,
            "q2={q2:?}"
        );
        assert!(magnitude(q3) < 2e-3, "q3={q3:?}");

        // Orders at/above Nyquist are missing, not zero.
        let high = extract_rms_harmonic_phasors(&signal, dt, 20_000.0, 2).unwrap();
        assert!(high[0].is_some());
        assert_eq!(high[1], None);
        assert!(extract_rms_harmonic_phasors(&[1.0, f64::NAN, 0.0, 0.0], dt, f0, 2).is_err());
    }

    #[test]
    fn end_to_end_velocity_record_through_piston_like_transfer() {
        // Baffled-piston far-field on-axis magnitude grows ∝ f for fixed Q
        // in the compact limit; use transfer_k = k (arbitrary units) to
        // prove each harmonic uses its own frequency's transfer.
        let f0 = 80.0;
        let dt = 1.0 / 48_000.0;
        let n = 6_000; // 10 periods at 80 Hz
        let signal: Vec<f64> = (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                SQRT_2 * ((2.0 * PI * f0 * t).cos() + 0.05 * (2.0 * PI * 3.0 * f0 * t).cos())
            })
            .collect();
        let flows = extract_rms_harmonic_phasors(&signal, dt, f0, 5).unwrap();
        let transfers: Vec<Option<[f64; 2]>> = (1..=5).map(|k| Some([k as f64, 0.0])).collect();
        let point = receiver_pressure_distortion(f0, 20_000.0, 5, &[flows], &[transfers]).unwrap();
        // p1 ≈ 1·1 = 1; p3 ≈ 0.05·3 = 0.15 → THD ≈ 15% (velocity THD 5%).
        assert!(
            (point.thd_fraction - 0.15).abs() < 0.01,
            "thd={}",
            point.thd_fraction
        );
        assert!(point.thd_complete);
    }
}
