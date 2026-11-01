//! Ingest Klippel NFS spinorama text exports as measured references.
//!
//! The exports consumed here are the wide tab-separated files published
//! with spinorama datasets (`SPL Horizontal.txt`, `SPL Vertical.txt`,
//! `CEA2034.txt`): a title line, a curve-label line, a units line, then
//! rows of repeated `(frequency, SPL)` column pairs, one pair per curve.
//! SPL values are magnitude-only decibels re 20 µPa at 1 m for a 2.83 V
//! RMS drive unless the caller states otherwise. No phase is present in
//! these exports, so [`measurement_set_from_planes`] produces
//! magnitude-only [`SpeakerObservation`] values and any held-out claim
//! built on them is a magnitude claim (see
//! [`crate::held_out_validation`]).
//!
//! Parsing fails closed: unknown angle labels, ragged rows, disagreeing
//! per-curve frequency columns, and resampling outside the measured
//! frequency range are all errors. Nothing is smoothed, extrapolated,
//! or rescaled.

// Rust guideline compliant 2026-02-21

use crate::measurement_reference::{
    SampleRole, SpeakerMeasurementSet, SpeakerObservable, SpeakerObservation,
};
use num_complex::Complex64;
use sonium_sim_speaker_modeling::IndependentMeasurementMetadata;

/// Reference pressure for sound pressure level in air: 20 µPa RMS.
///
/// This is the denominator of every SPL value in a Klippel export;
/// changing it would silently rescale every ingested measurement.
pub const REFERENCE_PRESSURE_PA: f64 = 20.0e-6;

/// Radiation plane of one spinorama measurement orbit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiationPlane {
    /// Orbit in the horizontal plane (rotation about the up axis).
    Horizontal,
    /// Orbit in the vertical plane (rotation about the right axis).
    Vertical,
}

impl RadiationPlane {
    /// Short stable tag used in observation identifiers.
    pub fn tag(self) -> &'static str {
        match self {
            RadiationPlane::Horizontal => "h",
            RadiationPlane::Vertical => "v",
        }
    }
}

/// One measured SPL orbit: magnitude curves on a signed angle grid.
#[derive(Debug, Clone, PartialEq)]
pub struct SplPlane {
    /// Strictly increasing frequency grid shared by every curve, in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Signed angle of each curve in degrees (`-170..=180`, 10° steps).
    pub angles_deg: Vec<i32>,
    /// SPL magnitudes in dB re 20 µPa, indexed `[angle][frequency]`.
    pub spl_db: Vec<Vec<f64>>,
}

impl SplPlane {
    /// Validate grid shape and finiteness of every sample.
    ///
    /// # Errors
    /// Returns an error when the grid is empty, non-increasing, ragged,
    /// or contains a non-finite frequency, angle, or SPL value.
    pub fn validate(&self) -> Result<(), String> {
        if self.frequencies_hz.len() < 2 {
            return Err("spinorama plane needs at least two frequencies".into());
        }
        if self
            .frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0)
            || self
                .frequencies_hz
                .windows(2)
                .any(|pair| pair[1] <= pair[0])
        {
            return Err("spinorama frequencies must be positive and strictly increasing".into());
        }
        if self.angles_deg.is_empty() || self.angles_deg.len() != self.spl_db.len() {
            return Err("spinorama angle and curve counts differ".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for (angle, curve) in self.angles_deg.iter().zip(&self.spl_db) {
            if !(-180..=180).contains(angle) || !seen.insert(*angle) {
                return Err(format!(
                    "spinorama angle {angle} is duplicated or out of range"
                ));
            }
            if curve.len() != self.frequencies_hz.len()
                || curve.iter().any(|value| !value.is_finite())
            {
                return Err(format!(
                    "spinorama curve at {angle} degrees is ragged or non-finite"
                ));
            }
        }
        Ok(())
    }

    /// Interpolate one angle curve at `target_hz` (log-frequency, linear dB).
    ///
    /// # Errors
    /// Returns an error when the angle is absent or the target lies
    /// outside the measured frequency range; extrapolation is refused.
    pub fn spl_db_at(&self, angle_deg: i32, target_hz: f64) -> Result<f64, String> {
        let index = self
            .angles_deg
            .iter()
            .position(|angle| *angle == angle_deg)
            .ok_or_else(|| format!("spinorama plane has no {angle_deg} degree curve"))?;
        interpolate_db(&self.frequencies_hz, &self.spl_db[index], target_hz)
    }
}

/// Aggregated CEA-2034 curves from a Klippel `CEA2034.txt` export.
#[derive(Debug, Clone, PartialEq)]
pub struct Cea2034Curves {
    /// Strictly increasing frequency grid shared by every curve, in Hz.
    pub frequencies_hz: Vec<f64>,
    /// On-axis SPL in dB re 20 µPa.
    pub on_axis_db: Vec<f64>,
    /// Listening-window SPL in dB re 20 µPa.
    pub listening_window_db: Vec<f64>,
    /// Early-reflections SPL in dB re 20 µPa.
    pub early_reflections_db: Vec<f64>,
    /// Sound-power SPL in dB re 20 µPa.
    pub sound_power_db: Vec<f64>,
    /// Sound-power directivity index in dB.
    pub sound_power_di_db: Vec<f64>,
    /// Early-reflections directivity index in dB.
    pub early_reflections_di_db: Vec<f64>,
}

/// Convert an SPL magnitude in dB re 20 µPa to RMS pascals.
pub fn spl_db_to_rms_pa(spl_db: f64) -> f64 {
    REFERENCE_PRESSURE_PA * 10.0_f64.powf(spl_db / 20.0)
}

/// Convert an RMS pressure magnitude in pascals to SPL in dB re 20 µPa.
///
/// # Panics
/// Does not panic; a zero or negative input yields negative infinity
/// or NaN, which callers validating samples reject downstream.
pub fn rms_pa_to_spl_db(pressure_pa: f64) -> f64 {
    20.0 * (pressure_pa / REFERENCE_PRESSURE_PA).log10()
}

/// Unit-sphere receiver position for one plane angle, in metres.
///
/// The frame is the speaker frame of [`crate::measurement_reference`]
/// (x = right, y = up, z = forward) with the origin at the acoustic
/// centre used for evaluation. Horizontal positions are
/// `[sin θ, 0, cos θ] · r`; vertical positions are `[0, sin θ, cos θ] · r`.
/// Prediction producers must use this exact function so that measured
/// and predicted positions compare equal bit for bit.
pub fn plane_position_m(plane: RadiationPlane, angle_deg: i32, radius_m: f64) -> [f64; 3] {
    let theta = (angle_deg as f64).to_radians();
    match plane {
        RadiationPlane::Horizontal => [radius_m * theta.sin(), 0.0, radius_m * theta.cos()],
        RadiationPlane::Vertical => [0.0, radius_m * theta.sin(), radius_m * theta.cos()],
    }
}

/// Stable identifier for one plane/frequency pressure observation.
///
/// Prediction producers must use this exact function so every measured
/// observation pairs with its prediction by identifier.
pub fn plane_observation_id(plane: RadiationPlane, angle_deg: i32, frequency_hz: f64) -> String {
    format!("{}:{angle_deg:+04}:{frequency_hz:.6}", plane.tag())
}

/// Parse one Klippel `SPL Horizontal.txt` / `SPL Vertical.txt` export.
///
/// # Errors
/// Returns an error for a missing title or label line, an angle label
/// that is not `On-Axis` or a signed degree value, a ragged or
/// non-numeric data row after the header block, per-curve frequency
/// columns that disagree, or a grid rejected by [`SplPlane::validate`].
pub fn parse_spl_plane(text: &str) -> Result<SplPlane, String> {
    let table = parse_wide_table(text)?;
    let mut angles_deg = Vec::with_capacity(table.labels.len());
    for label in &table.labels {
        angles_deg.push(parse_angle_label(label)?);
    }
    let plane = SplPlane {
        frequencies_hz: table.frequencies_hz,
        angles_deg,
        spl_db: table.curves,
    };
    plane.validate()?;
    Ok(plane)
}

/// Parse one Klippel `CEA2034.txt` export into its aggregated curves.
///
/// Curves are matched by their printed labels (`On Axis`,
/// `Listening Window`, `Early Reflections`, `Sound Power`,
/// `Sound Power DI`, `Early Reflections DI`); additional labels such as
/// `DI offset` are ignored.
///
/// # Errors
/// Returns an error when any required label is missing or the wide
/// table itself fails to parse (see [`parse_spl_plane`]).
pub fn parse_cea2034_curves(text: &str) -> Result<Cea2034Curves, String> {
    let table = parse_wide_table(text)?;
    let take = |label: &str| -> Result<Vec<f64>, String> {
        table
            .labels
            .iter()
            .position(|candidate| candidate == label)
            .map(|index| table.curves[index].clone())
            .ok_or_else(|| format!("CEA2034 export is missing the {label} curve"))
    };
    Ok(Cea2034Curves {
        on_axis_db: take("On Axis")?,
        listening_window_db: take("Listening Window")?,
        early_reflections_db: take("Early Reflections")?,
        sound_power_db: take("Sound Power")?,
        sound_power_di_db: take("Sound Power DI")?,
        early_reflections_di_db: take("Early Reflections DI")?,
        frequencies_hz: table.frequencies_hz,
    })
}

/// Build magnitude-only pressure observations from two measured planes.
///
/// Every requested frequency must lie inside both planes' measured
/// ranges; values between measured samples are log-frequency
/// interpolations of the dB magnitudes, recorded here as the only
/// transformation applied to the measured data. Angles present in both
/// planes (0° and 180°) yield two observations with distinct plane
/// tags, matching the two exports' independently measured values.
///
/// # Errors
/// Returns an error when a plane is invalid, the frequency grid is
/// empty or reaches outside a measured range, the drive voltage or
/// radius is not positive and finite, or the tolerances are invalid
/// (non-finite, negative, or summing to zero).
#[allow(clippy::too_many_arguments)]
pub fn measurement_set_from_planes(
    horizontal: &SplPlane,
    vertical: &SplPlane,
    geometry_id: &str,
    metadata: IndependentMeasurementMetadata,
    role: SampleRole,
    drive_voltage_rms_v: f64,
    radius_m: f64,
    frequencies_hz: &[f64],
    absolute_tolerance_pa: f64,
    relative_tolerance: f64,
) -> Result<SpeakerMeasurementSet, String> {
    horizontal.validate()?;
    vertical.validate()?;
    metadata.validate().map_err(|error| error.to_string())?;
    if geometry_id.trim().is_empty()
        || frequencies_hz.is_empty()
        || !drive_voltage_rms_v.is_finite()
        || drive_voltage_rms_v <= 0.0
        || !radius_m.is_finite()
        || radius_m <= 0.0
        || !absolute_tolerance_pa.is_finite()
        || absolute_tolerance_pa < 0.0
        || !relative_tolerance.is_finite()
        || relative_tolerance < 0.0
        || absolute_tolerance_pa + relative_tolerance <= 0.0
    {
        return Err("invalid spinorama measurement-set parameters".into());
    }
    let mut observations = Vec::new();
    for (plane_kind, plane) in [
        (RadiationPlane::Horizontal, horizontal),
        (RadiationPlane::Vertical, vertical),
    ] {
        for &angle_deg in &plane.angles_deg {
            let position_m = plane_position_m(plane_kind, angle_deg, radius_m);
            for &frequency_hz in frequencies_hz {
                let spl_db = plane.spl_db_at(angle_deg, frequency_hz)?;
                observations.push(SpeakerObservation {
                    id: plane_observation_id(plane_kind, angle_deg, frequency_hz),
                    role,
                    observable: SpeakerObservable::PressureRmsPa,
                    frequency_hz,
                    drive_voltage_rms_v,
                    position_m,
                    value: Complex64::new(spl_db_to_rms_pa(spl_db), 0.0),
                    absolute_tolerance: absolute_tolerance_pa,
                    relative_tolerance,
                });
            }
        }
    }
    Ok(SpeakerMeasurementSet {
        schema_version: 1,
        geometry_id: geometry_id.to_owned(),
        metadata,
        observations,
    })
}

struct WideTable {
    labels: Vec<String>,
    frequencies_hz: Vec<f64>,
    curves: Vec<Vec<f64>>,
}

/// Parse one numeric field of a Klippel export.
///
/// Frequencies at and above 1 kHz carry thousands separators
/// (`1,000.49`); plain `f64` parsing rejects them, and a parser that
/// skips unparseable rows silently loses every sample above ~1 kHz.
fn parse_klippel_number(field: &str) -> Result<f64, std::num::ParseFloatError> {
    field.trim().replace(',', "").parse::<f64>()
}

fn parse_wide_table(text: &str) -> Result<WideTable, String> {
    let mut lines = text.lines();
    lines
        .next()
        .ok_or_else(|| "spinorama export is missing its title line".to_string())?;
    let header = lines
        .next()
        .ok_or_else(|| "spinorama export is missing its label line".to_string())?;
    let labels: Vec<String> = header
        .split('\t')
        .map(|field| field.trim().trim_matches('"').to_owned())
        .filter(|field| !field.is_empty())
        .collect();
    if labels.is_empty() {
        return Err("spinorama export has no curve labels".into());
    }
    let mut frequencies_hz = Vec::new();
    let mut curves = vec![Vec::new(); labels.len()];
    let mut seen_data = false;
    for (line_index, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if parse_klippel_number(fields[0]).is_err() {
            // The units line sits between the labels and the data; any
            // other non-numeric row after data has started is damage.
            if seen_data {
                return Err(format!(
                    "spinorama data row {} does not start with a frequency",
                    line_index + 3
                ));
            }
            continue;
        }
        seen_data = true;
        if fields.len() < labels.len() * 2 {
            return Err(format!(
                "spinorama data row {} has {} fields, expected {}",
                line_index + 3,
                fields.len(),
                labels.len() * 2
            ));
        }
        let mut row_frequency = None;
        let mut row = Vec::with_capacity(labels.len());
        for curve in 0..labels.len() {
            let frequency = parse_klippel_number(fields[curve * 2]).map_err(|_| {
                format!("spinorama data row {} has a bad frequency", line_index + 3)
            })?;
            let value = parse_klippel_number(fields[curve * 2 + 1]).map_err(|_| {
                format!("spinorama data row {} has a bad SPL value", line_index + 3)
            })?;
            match row_frequency {
                None => row_frequency = Some(frequency),
                Some(expected) => {
                    if (frequency - expected).abs() > 1.0e-6 * expected.abs().max(1.0) {
                        return Err(format!(
                            "spinorama data row {} repeats a different frequency per curve",
                            line_index + 3
                        ));
                    }
                }
            }
            row.push(value);
        }
        frequencies_hz.push(row_frequency.expect("at least one curve per export"));
        for (curve, value) in curves.iter_mut().zip(row) {
            curve.push(value);
        }
    }
    if frequencies_hz.len() < 2 {
        return Err("spinorama export has fewer than two data rows".into());
    }
    Ok(WideTable {
        labels,
        frequencies_hz,
        curves,
    })
}

fn parse_angle_label(label: &str) -> Result<i32, String> {
    if label == "On-Axis" {
        return Ok(0);
    }
    let numeric = label.trim_end_matches('°');
    numeric
        .parse::<i32>()
        .map_err(|_| format!("spinorama angle label {label:?} is not a signed degree value"))
}

fn interpolate_db(frequencies_hz: &[f64], values: &[f64], target_hz: f64) -> Result<f64, String> {
    let first = frequencies_hz[0];
    let last = frequencies_hz[frequencies_hz.len() - 1];
    if !target_hz.is_finite() || target_hz < first || target_hz > last {
        return Err(format!(
            "frequency {target_hz} Hz is outside the measured {first}-{last} Hz range"
        ));
    }
    let upper = frequencies_hz.partition_point(|value| *value <= target_hz);
    if upper == 0 {
        return Ok(values[0]);
    }
    if upper >= frequencies_hz.len() {
        return Ok(values[values.len() - 1]);
    }
    let f0 = frequencies_hz[upper - 1];
    let f1 = frequencies_hz[upper];
    let weight = (target_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
    Ok(values[upper - 1] + (values[upper] - values[upper - 1]) * weight)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLANE_TEXT: &str = "\"SPL Horizontal\"\n\
        \"On-Axis\"\t\t\"10°\"\t\t\"-10°\"\t\t\"180°\"\n\
        \"Frequency / Hz\"\t\"Sound Pressure Level / dB\"\t\"Frequency / Hz\"\t\"dB\"\t\"Frequency / Hz\"\t\"dB\"\t\"Frequency / Hz\"\t\"dB\"\n\
        100\t80\t100\t79\t100\t81\t100\t60\n\
        200\t82\t200\t81\t200\t83\t200\t58\n\
        400\t84\t400\t80\t400\t85\t400\t55\n";

    fn metadata() -> IndependentMeasurementMetadata {
        IndependentMeasurementMetadata {
            dataset_id: "synthetic-test-only".into(),
            source: "unit test".into(),
            acquisition_method: "constructed values".into(),
        }
    }

    #[test]
    fn parses_wide_plane_and_interpolates_in_log_frequency() {
        let plane = parse_spl_plane(PLANE_TEXT).unwrap();
        assert_eq!(plane.angles_deg, vec![0, 10, -10, 180]);
        assert_eq!(plane.frequencies_hz, vec![100.0, 200.0, 400.0]);
        assert_eq!(plane.spl_db_at(0, 200.0).unwrap(), 82.0);
        // Geometric midpoint of 100-200 Hz is the dB midpoint.
        let mid = plane.spl_db_at(0, (100.0_f64 * 200.0).sqrt()).unwrap();
        assert!((mid - 81.0).abs() < 1.0e-9);
        assert!(plane.spl_db_at(0, 99.0).is_err());
        assert!(plane.spl_db_at(0, 401.0).is_err());
        assert!(plane.spl_db_at(20, 200.0).is_err());
    }

    #[test]
    fn ragged_and_mismatched_frequency_rows_fail_closed() {
        let ragged = PLANE_TEXT.replace("400\t84\t400\t80\t400\t85\t400\t55", "400\t84\t400\t80");
        assert!(parse_spl_plane(&ragged).is_err());
        let mismatched = PLANE_TEXT.replace("200\t82\t200\t81", "200\t82\t201\t81");
        assert!(parse_spl_plane(&mismatched).is_err());
        let bad_label = PLANE_TEXT.replace("\"180°\"", "\"rear\"");
        assert!(parse_spl_plane(&bad_label).is_err());
    }

    #[test]
    fn spl_conversion_round_trips_through_reference_pressure() {
        assert!((spl_db_to_rms_pa(0.0) - REFERENCE_PRESSURE_PA).abs() < 1.0e-18);
        assert!((rms_pa_to_spl_db(spl_db_to_rms_pa(94.0)) - 94.0).abs() < 1.0e-9);
        assert!((spl_db_to_rms_pa(94.0) - 1.002_374_467).abs() < 1.0e-6);
    }

    #[test]
    fn measurement_set_pairs_ids_positions_and_grid() {
        let plane = parse_spl_plane(PLANE_TEXT).unwrap();
        let set = measurement_set_from_planes(
            &plane,
            &plane,
            "fixture",
            metadata(),
            SampleRole::Validation,
            2.83,
            1.0,
            &[100.0, 400.0],
            0.0,
            0.1,
        )
        .unwrap();
        assert_eq!(set.observations.len(), 2 * 4 * 2);
        let on_axis = set
            .observations
            .iter()
            .find(|observation| observation.id == "h:+000:100.000000")
            .unwrap();
        assert_eq!(on_axis.position_m, [0.0, 0.0, 1.0]);
        assert!((on_axis.value.norm() - spl_db_to_rms_pa(80.0)).abs() < 1.0e-15);
        let up = plane_position_m(RadiationPlane::Vertical, 90, 1.0);
        assert!((up[1] - 1.0).abs() < 1.0e-15 && up[2].abs() < 1.0e-15);
        // A grid reaching past the measured range is refused.
        assert!(
            measurement_set_from_planes(
                &plane,
                &plane,
                "fixture",
                metadata(),
                SampleRole::Validation,
                2.83,
                1.0,
                &[100.0, 800.0],
                0.0,
                0.1,
            )
            .is_err()
        );
    }

    #[test]
    fn cea2034_curves_are_matched_by_label() {
        let text = "\"CEA2034\"\n\
            \"On Axis\"\t\t\"Listening Window\"\t\t\"Early Reflections\"\t\t\"Sound Power\"\t\t\"Sound Power DI\"\t\t\"Early Reflections DI\"\t\t\"DI offset\"\n\
            \"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\t\"Frequency [Hz]\"\t\"dB\"\n\
            100\t80\t100\t79\t100\t78\t100\t77\t100\t3\t100\t2\t100\t0\n\
            200\t81\t200\t80\t200\t79\t200\t78\t200\t3\t200\t2\t200\t0\n";
        let curves = parse_cea2034_curves(text).unwrap();
        assert_eq!(curves.on_axis_db, vec![80.0, 81.0]);
        assert_eq!(curves.sound_power_db, vec![77.0, 78.0]);
        assert!(parse_cea2034_curves(&text.replace("Sound Power DI", "SP DI")).is_err());
    }
}
