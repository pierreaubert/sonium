//! Independent spatial frequency-sampling checks from original monolithic states.

// Rust guideline compliant 2026-10-09

use crate::{
    spatial_reference::{Motion, Report},
    studio_whole::Settings,
    whole_frequency::{distance, interpolate},
    whole_spatial::{Limits, summarize_points, validate_source},
};
use serde::{Deserialize, Serialize};

/// Original operating and consistency gates of one motion model on one grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub motion: Motion,
    pub operating: Limits,
    pub work_met: bool,
    pub radiation_met: bool,
}
/// Separate repeated/predicted pressure, terminal impedance and nodal peak comparisons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub motion: Motion,
    pub common_pressure_relative: f64,
    pub common_impedance_relative: Option<f64>,
    pub common_excursion_relative: f64,
    pub inserted_pressure_prediction_relative: f64,
    pub inserted_impedance_prediction_relative: Option<f64>,
    /// Empirical prediction of nodal peak amplitude, not complex nodal-field interpolation.
    pub inserted_excursion_prediction_relative: f64,
    pub peak_excursion_relative: f64,
    pub repeated_samples_met: bool,
    pub inserted_predictions_met: bool,
    pub peak_change_met: bool,
}
#[derive(Debug)]
pub(crate) struct Sample {
    pub(crate) frequency: f64,
    pub(crate) pressure: [f64; 2],
    pub(crate) impedance: Option<[f64; 2]>,
    pub(crate) excursion: f64,
}
pub(crate) fn samples(
    report: &Report,
    settings: &Settings,
    motion: Motion,
) -> Result<Vec<Sample>, String> {
    validate_source(report, settings)?;
    let points = report
        .points
        .iter()
        .filter(|p| p.motion == motion)
        .collect::<Vec<_>>();
    if points.len() != settings.frequencies_hz.len() || points.is_empty() {
        return Err("Spatial frequency observations differ from frozen grid".into());
    }
    points
        .iter()
        .zip(&settings.frequencies_hz)
        .map(|(p, f)| {
            if p.frequency_hz != *f {
                return Err("Spatial frequency differs".into());
            }
            let o = p
                .operating
                .as_ref()
                .ok_or("Original spatial operating fields missing")?;
            o.validate(settings.voltage_rms_v, p.current_rms_a, p.solid_dofs / 2)?;
            Ok(Sample {
                frequency: *f,
                pressure: p.far_field_pressure_rms_pa,
                impedance: o.impedance_ohm,
                excursion: o.peak_axial_excursion_m,
            })
        })
        .collect()
}
pub(crate) fn grids(report: &Report, settings: &Settings) -> Result<[Grid; 2], String> {
    let mut grids = Vec::new();
    for motion in settings.spatial_source.motions() {
        samples(report, settings, motion)?;
        let points = report
            .points
            .iter()
            .filter(|p| p.motion == motion)
            .collect::<Vec<_>>();
        grids.push(Grid {
            motion,
            operating: summarize_points(&points, settings)?,
            work_met: points.iter().all(|p| {
                p.electrical_input_w >= 0. && p.electrical_loss_w >= 0. && p.solid_loss_w >= 0.
            }),
            radiation_met: points.iter().all(|p| {
                p.radiation.within_tolerance
                    && p.radiation.angular_quadrature_within_tolerance
                    && p.radiation.signed_powers_nonnegative
            }),
        });
    }
    grids
        .try_into()
        .map_err(|_| "Two original spatial motion models required".into())
}
fn compare(
    a: &[Sample],
    b: &[Sample],
    motion: Motion,
    criterion: f64,
) -> Result<Comparison, String> {
    if a.len() < 2 || b.len() != 2 * a.len() - 1 {
        return Err("Spatial comparison needs nested grids".into());
    }
    let mut common = [0_f64; 2];
    let mut prediction = [0_f64; 2];
    let mut common_z = Some(0_f64);
    let mut prediction_z = Some(0_f64);
    for (i, actual) in b.iter().enumerate() {
        let (pressure, excursion, impedance) = if i % 2 == 0 {
            let expected = &a[i / 2];
            if expected.frequency != actual.frequency {
                return Err("Repeated spatial frequency differs".into());
            }
            (expected.pressure, expected.excursion, expected.impedance)
        } else {
            let left = &a[i / 2];
            let right = &a[i / 2 + 1];
            let weight = (actual.frequency - left.frequency) / (right.frequency - left.frequency);
            if !weight.is_finite() || !(0. ..=1.).contains(&weight) {
                return Err("Spatial inserted frequency is outside its bracket".into());
            }
            (
                interpolate(left.pressure, right.pressure, weight)?,
                interpolate([left.excursion, 0.], [right.excursion, 0.], weight)?[0],
                left.impedance
                    .zip(right.impedance)
                    .map(|(a, b)| interpolate(a, b, weight))
                    .transpose()?,
            )
        };
        let changes = [
            distance(actual.pressure, pressure),
            distance([actual.excursion, 0.], [excursion, 0.]),
        ];
        let z = actual.impedance.zip(impedance).map(|(a, b)| distance(a, b));
        let dest = if i % 2 == 0 {
            &mut common
        } else {
            &mut prediction
        };
        for q in 0..2 {
            dest[q] = dest[q].max(changes[q]);
        }
        let dest_z = if i % 2 == 0 {
            &mut common_z
        } else {
            &mut prediction_z
        };
        *dest_z = dest_z.zip(z).map(|(a, b)| a.max(b));
    }
    let peak_a = a.iter().map(|s| s.excursion).fold(0_f64, f64::max);
    let peak_b = b.iter().map(|s| s.excursion).fold(0_f64, f64::max);
    let peak = distance([peak_a, 0.], [peak_b, 0.]);
    Ok(Comparison {
        motion,
        common_pressure_relative: common[0],
        common_impedance_relative: common_z,
        common_excursion_relative: common[1],
        inserted_pressure_prediction_relative: prediction[0],
        inserted_impedance_prediction_relative: prediction_z,
        inserted_excursion_prediction_relative: prediction[1],
        peak_excursion_relative: peak,
        repeated_samples_met: common.iter().all(|v| *v <= criterion)
            && common_z.is_some_and(|v| v <= criterion),
        inserted_predictions_met: prediction.iter().all(|v| *v <= criterion)
            && prediction_z.is_some_and(|v| v <= criterion),
        peak_change_met: peak <= criterion,
    })
}
pub(crate) fn pairs(
    a: &Report,
    b: &Report,
    sa: &Settings,
    sb: &Settings,
    criterion: f64,
) -> Result<[Comparison; 2], String> {
    if sa.spatial_source != sb.spatial_source || a.source != b.source {
        return Err("Frequency comparison changes original structural degree/force/source".into());
    }
    let mut pairs = Vec::new();
    for motion in sa.spatial_source.motions() {
        pairs.push(compare(
            &samples(a, sa, motion)?,
            &samples(b, sb, motion)?,
            motion,
            criterion,
        )?);
    }
    pairs
        .try_into()
        .map_err(|_| "Two original spatial motion models required".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(frequency: f64, pressure: [f64; 2], z: Option<[f64; 2]>, excursion: f64) -> Sample {
        Sample {
            frequency,
            pressure,
            impedance: z,
            excursion,
        }
    }
    #[test]
    fn peak_amplitude_failure_does_not_hide_behind_exact_complex_predictions() {
        let a = [
            sample(100., [1., 0.], Some([3., 4.]), 0.001),
            sample(200., [-1., 0.], Some([6., -2.]), 0.001),
        ];
        let b = [
            sample(100., [1., 0.], Some([3., 4.]), 0.001),
            sample(150., [0., 0.], Some([4.5, 1.]), 0.002),
            sample(200., [-1., 0.], Some([6., -2.]), 0.001),
        ];
        let comparison = compare(&a, &b, Motion::DistributedP1, 0.01).unwrap();
        assert!(comparison.repeated_samples_met);
        assert_eq!(comparison.inserted_pressure_prediction_relative, 0.);
        assert_eq!(comparison.inserted_impedance_prediction_relative, Some(0.));
        assert_eq!(comparison.inserted_excursion_prediction_relative, 0.5);
        assert_eq!(comparison.peak_excursion_relative, 0.5);
        assert!(!comparison.inserted_predictions_met && !comparison.peak_change_met);
    }
    #[test]
    fn unavailable_impedance_stays_unassessed_without_erasing_other_observations() {
        let a = [
            sample(100., [1., 0.], None, 0.001),
            sample(200., [1., 0.], Some([6., 0.]), 0.001),
        ];
        let b = [
            sample(100., [1., 0.], None, 0.001),
            sample(150., [1., 0.], Some([6., 0.]), 0.001),
            sample(200., [1., 0.], Some([6., 0.]), 0.001),
        ];
        let comparison = compare(&a, &b, Motion::DistributedP1, 0.01).unwrap();
        assert_eq!(comparison.common_impedance_relative, None);
        assert_eq!(comparison.inserted_impedance_prediction_relative, None);
        assert_eq!(comparison.common_pressure_relative, 0.);
        assert!(comparison.peak_change_met);
        assert!(!comparison.repeated_samples_met && !comparison.inserted_predictions_met);
    }
    #[test]
    fn actual_frequency_weights_and_extreme_complex_values_remain_finite() {
        let a = [
            sample(1., [0., 0.], Some([0., 0.]), 0.),
            sample(2., [1e308, -1e308], Some([10., 0.]), 0.001),
        ];
        let b = [
            sample(1., [0., 0.], Some([0., 0.]), 0.),
            sample(1.4, [4e307, -4e307], Some([4., 0.]), 0.0004),
            sample(2., [1e308, -1e308], Some([10., 0.]), 0.001),
        ];
        let comparison = compare(&a, &b, Motion::DistributedP1, 0.01).unwrap();
        assert!(comparison.inserted_predictions_met && comparison.repeated_samples_met);
        assert!(comparison.inserted_pressure_prediction_relative < 1e-14);
    }
}
