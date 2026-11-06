//! Sampled complex-response phase and group-delay analysis.
//!
//! Inputs use RMS exp(+i omega t), matching canonical speaker results. A known
//! nominal flight time is removed before unwrapping to avoid aliasing that
//! known linear phase. Both retained and removed references are exported.
//! Dense sampling is necessary but cannot prove that unseen phase turns or
//! high-Q features are resolved; independent grid refinement is still required.

// Rust guideline compliant 2026-02-21

use sonium_speaker_contract::phase_result::{
    PhaseAnalysis, PhaseExclusion, PhaseSamplingPolicy, PhaseSegment,
};
use std::f64::consts::{PI, TAU};

fn wrap(phase: f64) -> f64 {
    (phase + PI).rem_euclid(TAU) - PI
}

/// Estimates phase and group delay without interpolating across invalid samples.
///
/// Uses three-point, second-order derivatives on the actual nonuniform
/// angular-frequency grid, including one-sided endpoint estimates. The nominal
/// reference delay is restored analytically, not numerically differentiated.
/// Each accepted segment has at least three samples; phase origins are local.
///
/// # Errors
/// Rejects invalid policy/reference delay, mismatched shapes, nonfinite
/// pressures, and nonpositive, repeated or unordered frequencies.
pub fn analyze_phase(
    frequencies_hz: &[f64],
    response: &[[f64; 2]],
    reference_delay_s: f64,
    reference_delay_definition: &str,
    policy: PhaseSamplingPolicy,
) -> Result<PhaseAnalysis, String> {
    let n = frequencies_hz.len();
    if n != response.len()
        || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|w| w[1] <= w[0])
        || frequencies_hz.iter().any(|f| !(1.0 / f).is_finite())
        || response.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("phase analysis needs matched finite responses and strictly increasing positive frequencies".into());
    }
    if reference_delay_definition.trim().is_empty()
        || !reference_delay_s.is_finite()
        || reference_delay_s < 0.0
        || !policy.maximum_step_octaves.is_finite()
        || policy.maximum_step_octaves <= 0.0
        || !policy.maximum_phase_step_radians.is_finite()
        || policy.maximum_phase_step_radians <= 0.0
        || policy.maximum_phase_step_radians >= PI
        || !policy.minimum_relative_magnitude.is_finite()
        || policy.minimum_relative_magnitude <= 0.0
        || policy.minimum_relative_magnitude >= 1.0
    {
        return Err("invalid phase sampling policy or nominal reference delay".into());
    }
    let magnitude: Vec<_> = response.iter().map(|p| p[0].hypot(p[1])).collect();
    if magnitude.iter().any(|v| !v.is_finite()) {
        return Err("phase response magnitude overflow".into());
    }
    let peak = magnitude.iter().copied().fold(0.0_f64, f64::max);
    let floor = peak * policy.minimum_relative_magnitude;
    let mut residual = Vec::with_capacity(n);
    for (&frequency, value) in frequencies_hz.iter().zip(response) {
        let flight_phase = TAU * frequency * reference_delay_s;
        if !flight_phase.is_finite() {
            return Err("phase reference delay overflows the frequency grid".into());
        }
        residual.push(wrap(value[1].atan2(value[0]) + flight_phase));
    }
    let mut result = PhaseAnalysis {
        schema_version: 1,
        method: "segmented_unwrap_nonuniform_three_point_v1".into(),
        sampling_policy: policy,
        reference_delay_s,
        reference_delay_definition: reference_delay_definition.into(),
        phase_radians: vec![None; n],
        reference_removed_phase_radians: vec![None; n],
        group_delay_s: vec![None; n],
        reference_removed_group_delay_s: vec![None; n],
        one_over_frequency_s: frequencies_hz.iter().map(|f| 1.0 / f).collect(),
        exclusions: magnitude.iter().map(|m| Some(if *m == 0.0 || *m < floor {
            PhaseExclusion::LowMagnitude
        } else { PhaseExclusion::InsufficientConnectedSamples })).collect(),
        segments: Vec::new(),
        excluded_frequency_edges: 0,
        excluded_phase_edges: 0,
        assumptions: vec![
            "Finite-difference estimates require frequency-grid refinement; sampling guards alone do not prove phase or high-Q feature resolution".into(),
            "Phase estimates are suppressed at zero or below the relative magnitude floor; excluded edges are never bridged".into(),
            "The nominal geometric flight time is removed before unwrapping; retained flight time is restored analytically".into(),
            "1/f is a comparison line, not a validated universal audibility threshold".into(),
        ],
    };
    let mut start = 0;
    while start < n {
        if result.exclusions[start] == Some(PhaseExclusion::LowMagnitude) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        let mut unwrapped = vec![residual[start]];
        while end < n && result.exclusions[end] != Some(PhaseExclusion::LowMagnitude) {
            let step_octaves = (frequencies_hz[end] / frequencies_hz[end - 1]).log2();
            let increment = wrap(residual[end] - residual[end - 1]);
            // Roundoff allowance admits a grid generated exactly at the limit.
            let frequency_gap = step_octaves > policy.maximum_step_octaves * (1.0 + 1e-12);
            let phase_gap = increment.abs() > policy.maximum_phase_step_radians;
            if frequency_gap {
                result.excluded_frequency_edges += 1;
            }
            if phase_gap {
                result.excluded_phase_edges += 1;
            }
            if frequency_gap || phase_gap {
                break;
            }
            unwrapped.push(unwrapped[unwrapped.len() - 1] + increment);
            end += 1;
        }
        if end - start >= 3 {
            for index in start..end {
                let local = index - start;
                let left = if index == start {
                    index
                } else if index + 1 == end {
                    index - 2
                } else {
                    index - 1
                };
                let h0 = TAU * (frequencies_hz[left + 1] - frequencies_hz[left]);
                let h1 = TAU * (frequencies_hz[left + 2] - frequencies_hz[left + 1]);
                let j = left - start;
                let slope0 = (unwrapped[j + 1] - unwrapped[j]) / h0;
                let slope1 = (unwrapped[j + 2] - unwrapped[j + 1]) / h1;
                let derivative = if index == start {
                    slope0 - h0 / (h0 + h1) * (slope1 - slope0)
                } else if index + 1 == end {
                    slope1 + h1 / (h0 + h1) * (slope1 - slope0)
                } else {
                    h1 / (h0 + h1) * slope0 + h0 / (h0 + h1) * slope1
                };
                let removed = -derivative;
                let phase = unwrapped[local] - TAU * frequencies_hz[index] * reference_delay_s;
                let retained = removed + reference_delay_s;
                if !removed.is_finite() || !retained.is_finite() || !phase.is_finite() {
                    return Err("phase derivative overflows the frequency grid".into());
                }
                result.phase_radians[index] = Some(phase);
                result.reference_removed_phase_radians[index] = Some(unwrapped[local]);
                result.reference_removed_group_delay_s[index] = Some(removed);
                result.group_delay_s[index] = Some(retained);
                result.exclusions[index] = None;
            }
            result.segments.push(PhaseSegment {
                start_index: start,
                end_index: end,
            });
        }
        start = end;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phasor(phase: f64) -> [f64; 2] {
        [phase.cos(), phase.sin()]
    }
    fn logarithmic(start: f64, end: f64, points: usize) -> Vec<f64> {
        (0..points)
            .map(|i| start * (end / start).powf(i as f64 / (points - 1) as f64))
            .collect()
    }

    #[test]
    fn known_flight_time_is_removed_before_unwrapping_large_phase_advances() {
        let frequencies = logarithmic(500.0, 20_000.0, 257);
        let flight = 1.0;
        let response: Vec<_> = frequencies
            .iter()
            .map(|f| phasor(-TAU * f * flight))
            .collect();
        let result = analyze_phase(
            &frequencies,
            &response,
            flight,
            "known delay",
            PhaseSamplingPolicy::default(),
        )
        .expect("phase");
        assert_eq!(
            result.segments,
            vec![PhaseSegment {
                start_index: 0,
                end_index: 257
            }]
        );
        for value in result.group_delay_s {
            assert!((value.expect("delay") - flight).abs() < 1e-12);
        }
        for value in result.reference_removed_group_delay_s {
            assert!(value.expect("removed").abs() < 1e-12);
        }
    }

    #[test]
    fn nonuniform_three_point_derivative_is_exact_for_quadratic_phase_including_endpoints() {
        let frequencies = [100.0, 100.3, 101.1, 102.2, 103.0];
        let (a, b, c, flight) = (1e-7, -0.005, 0.2, 0.007);
        let response: Vec<_> = frequencies
            .iter()
            .map(|f| {
                let omega = TAU * f;
                phasor(a * omega * omega + b * omega + c - omega * flight)
            })
            .collect();
        let result = analyze_phase(
            &frequencies,
            &response,
            flight,
            "reference plane",
            PhaseSamplingPolicy::default(),
        )
        .expect("quadratic phase");
        for (i, f) in frequencies.iter().enumerate() {
            let expected = -(2.0 * a * TAU * f + b);
            assert!(
                (result.reference_removed_group_delay_s[i].expect("derivative") - expected).abs()
                    < 1e-12
            );
            assert!((result.group_delay_s[i].expect("retained") - expected - flight).abs() < 1e-12);
        }
    }

    #[test]
    fn rc_group_delay_matches_analytic_transfer_on_a_log_frequency_grid() {
        let frequencies = logarithmic(30.0, 500.0, 193);
        let time = 0.003;
        let response: Vec<_> = frequencies
            .iter()
            .map(|f| {
                let wt = TAU * f * time;
                [1.0 / (1.0 + wt * wt), -wt / (1.0 + wt * wt)]
            })
            .collect();
        let result = analyze_phase(
            &frequencies,
            &response,
            0.0,
            "electrical transfer",
            PhaseSamplingPolicy::default(),
        )
        .expect("RC delay");
        assert_eq!(result.segments.len(), 1);
        for (i, f) in frequencies.iter().enumerate() {
            let expected = time / (1.0 + (TAU * f * time).powi(2));
            assert!((result.group_delay_s[i].expect("delay") - expected).abs() < 2e-6);
        }
    }

    #[test]
    fn nulls_and_phase_jumps_never_connect_unrelated_phase_branches() {
        let frequencies: Vec<_> = (0..9).map(|i| 100.0 + i as f64).collect();
        let mut response = vec![[1.0, 0.0]; 9];
        response[4] = [0.0, 0.0];
        let null = analyze_phase(
            &frequencies,
            &response,
            0.0,
            "axis",
            PhaseSamplingPolicy::default(),
        )
        .expect("null");
        assert_eq!(
            null.segments,
            vec![
                PhaseSegment {
                    start_index: 0,
                    end_index: 4
                },
                PhaseSegment {
                    start_index: 5,
                    end_index: 9
                }
            ]
        );
        assert_eq!(null.exclusions[4], Some(PhaseExclusion::LowMagnitude));
        assert_eq!(null.group_delay_s[4], None);
        for p in &mut response[4..] {
            *p = phasor(0.9 * PI);
        }
        let jump = analyze_phase(
            &frequencies,
            &response,
            0.0,
            "axis",
            PhaseSamplingPolicy::default(),
        )
        .expect("phase jump");
        assert_eq!(jump.excluded_phase_edges, 1);
        assert_eq!(
            jump.segments,
            vec![
                PhaseSegment {
                    start_index: 0,
                    end_index: 4
                },
                PhaseSegment {
                    start_index: 4,
                    end_index: 9
                }
            ]
        );
        assert!(
            jump.group_delay_s
                .iter()
                .all(|v| v.is_some_and(|v| v.abs() < 1e-12))
        );
    }

    #[test]
    fn coarse_frequency_grid_and_zero_response_do_not_fabricate_delay_values() {
        let frequencies = [30.0, 60.0, 120.0];
        let coarse = analyze_phase(
            &frequencies,
            &[[1.0, 0.0]; 3],
            0.0,
            "axis",
            PhaseSamplingPolicy::default(),
        )
        .expect("coarse grid");
        assert_eq!(coarse.excluded_frequency_edges, 2);
        assert!(coarse.segments.is_empty());
        assert!(coarse.group_delay_s.iter().all(Option::is_none));
        assert_eq!(
            coarse.one_over_frequency_s,
            vec![1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0]
        );
        let zero = analyze_phase(
            &[100.0, 101.0, 102.0],
            &[[0.0, 0.0]; 3],
            0.0,
            "axis",
            PhaseSamplingPolicy::default(),
        )
        .expect("zero response");
        assert!(
            zero.exclusions
                .iter()
                .all(|s| *s == Some(PhaseExclusion::LowMagnitude))
        );
        assert!(zero.group_delay_s.iter().all(Option::is_none));
    }

    #[test]
    fn positive_amplitude_scaling_and_reference_changes_preserve_total_delay() {
        let frequencies = logarithmic(30.0, 120.0, 97);
        let response: Vec<_> = frequencies
            .iter()
            .map(|f| phasor(-TAU * f * 0.01))
            .collect();
        let scaled: Vec<_> = response.iter().map(|p| p.map(|v| v * 7.0)).collect();
        let a = analyze_phase(
            &frequencies,
            &response,
            0.003,
            "first reference",
            PhaseSamplingPolicy::default(),
        )
        .expect("first");
        let b = analyze_phase(
            &frequencies,
            &scaled,
            0.006,
            "second reference",
            PhaseSamplingPolicy::default(),
        )
        .expect("second");
        for i in 0..frequencies.len() {
            assert!(
                (a.group_delay_s[i].expect("delay") - b.group_delay_s[i].expect("delay")).abs()
                    < 1e-12
            );
            assert!(
                (a.reference_removed_group_delay_s[i].expect("delay")
                    - b.reference_removed_group_delay_s[i].expect("delay")
                    - 0.003)
                    .abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn malformed_scientific_inputs_and_policies_are_rejected() {
        let policy = PhaseSamplingPolicy::default();
        for frequencies in [
            [100.0, 100.0, 101.0],
            [100.0, 99.0, 101.0],
            [0.0, 1.0, 2.0],
            [f64::NAN, 1.0, 2.0],
        ] {
            assert!(analyze_phase(&frequencies, &[[1.0, 0.0]; 3], 0.0, "axis", policy).is_err());
        }
        assert!(
            analyze_phase(
                &[100.0, 101.0, 102.0],
                &[[1.0, 0.0]; 2],
                0.0,
                "axis",
                policy
            )
            .is_err()
        );
        assert!(
            analyze_phase(
                &[100.0, 101.0, 102.0],
                &[[f64::INFINITY, 0.0]; 3],
                0.0,
                "axis",
                policy
            )
            .is_err()
        );
        assert!(analyze_phase(&[], &[], f64::NAN, "axis", policy).is_err());
        assert!(analyze_phase(&[], &[], 0.0, "", policy).is_err());
        assert!(
            analyze_phase(
                &[],
                &[],
                0.0,
                "axis",
                PhaseSamplingPolicy {
                    maximum_phase_step_radians: PI,
                    ..policy
                }
            )
            .is_err()
        );
    }
}
