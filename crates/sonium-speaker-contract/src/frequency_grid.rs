//! Explicit frequency sampling shared by native studies and post-processing.

// Rust guideline compliant 2026-02-21

use crate::legacy::UiDrive;
use serde::{Deserialize, Serialize};

/// Sampling of a bounded positive-frequency sweep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrequencySpacing {
    /// Original constant-octave sampling, preserving legacy evaluation order.
    #[default]
    Logarithmic,
    /// Equal frequency increments, suitable for explicit Fourier-bin acquisition.
    Linear,
}

impl FrequencySpacing {
    /// Identifies the omitted legacy/default serialization value.
    pub fn is_logarithmic(&self) -> bool {
        *self == Self::Logarithmic
    }

    /// Builds the declared sweep without interpolating response data.
    ///
    /// # Errors
    /// Rejects invalid bounds, unbounded counts and nonfinite generated samples.
    pub fn frequencies(self, drive: &UiDrive) -> Result<Vec<f64>, String> {
        if !(2..=65536).contains(&drive.points)
            || !drive.start_hz.is_finite()
            || !drive.end_hz.is_finite()
            || drive.start_hz <= 0.
            || drive.end_hz <= drive.start_hz
        {
            return Err(
                "Frequency sweep requires finite positive bounds and 2..=65536 points".into(),
            );
        }
        let values: Vec<_> = (0..drive.points)
            .map(|i| {
                let fraction = i as f64 / (drive.points - 1) as f64;
                match self {
                    Self::Logarithmic => {
                        drive.start_hz * (drive.end_hz / drive.start_hz).powf(fraction)
                    }
                    Self::Linear => {
                        drive.start_hz
                            + i as f64
                                * ((drive.end_hz - drive.start_hz) / (drive.points - 1) as f64)
                    }
                }
            })
            .collect();
        if values.iter().any(|f| !f.is_finite()) || values.windows(2).any(|w| w[0] >= w[1]) {
            return Err("Frequency sweep cannot resolve finite increasing samples".into());
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_fft_bins_are_acquired_exactly_and_default_log_values_are_unchanged() {
        let drive = UiDrive {
            voltage_vrms: 1.,
            start_hz: 1.,
            end_hz: 120.,
            points: 120,
        };
        assert_eq!(
            FrequencySpacing::Linear.frequencies(&drive).unwrap(),
            (1..=120).map(|i| i as f64).collect::<Vec<_>>()
        );
        let log = FrequencySpacing::Logarithmic.frequencies(&drive).unwrap();
        for (i, f) in log.iter().enumerate() {
            assert_eq!(
                f.to_bits(),
                (drive.start_hz
                    * (drive.end_hz / drive.start_hz).powf(i as f64 / (drive.points - 1) as f64))
                .to_bits()
            );
        }
        let fine = UiDrive {
            start_hz: 0.5,
            points: 240,
            ..drive
        };
        assert_eq!(
            FrequencySpacing::Linear.frequencies(&fine).unwrap(),
            (1..=240).map(|i| i as f64 * 0.5).collect::<Vec<_>>()
        );
        for bad in [
            UiDrive { points: 1, ..drive },
            UiDrive {
                start_hz: 0.,
                ..drive
            },
            UiDrive {
                end_hz: f64::INFINITY,
                ..drive
            },
        ] {
            assert!(FrequencySpacing::Linear.frequencies(&bad).is_err());
        }
    }
}
