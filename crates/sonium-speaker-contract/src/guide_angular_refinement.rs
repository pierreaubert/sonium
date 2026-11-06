//! Annular far-field reconstruction and separate saved-velocity angular refinement.

// Rust guideline compliant 2026-10-09

use crate::{
    guide::GuideRun,
    guide_directivity::{GuideBeamwidth, GuideDirectivity},
};
use serde::{Deserialize, Serialize};

/// Numerical reconstruction agreement, not a physical or discretization error limit.
pub const RECONSTRUCTION_RELATIVE_TOLERANCE: f64 = 1e-8;

/// Borrowed planar annular P0 velocity source in a rigid infinite baffle.
#[derive(Debug)]
pub struct AnnularFarField<'a> {
    annuli: &'a [[f64; 2]],
    velocities: &'a [[f64; 2]],
    wave: f64,
    omega_rho: f64,
}

fn radial_weight(a: f64, b: f64, q: f64) -> f64 {
    let area = (b - a) * (b + a) / 2.;
    if q * b < 1e-3 {
        // J0 series through q^4; omitted relative terms are O((q*b)^6).
        let a2 = (q * a).powi(2);
        let b2 = (q * b).powi(2);
        return area * (1. - (a2 + b2) / 8. + (a2 * a2 + a2 * b2 + b2 * b2) / 192.);
    }
    if b - a < 1e-4 * b && q * (b - a) <= 1. {
        // Avoid subtracting nearly equal disk transforms for thin annuli.
        // Eight-point Gauss integrates the slowly varying radial integrand.
        let mid = a + (b - a) / 2.;
        let half = (b - a) / 2.;
        return half
            * [
                (0.1834346424956498, 0.362683783378362),
                (0.525532409916329, 0.3137066458778873),
                (0.7966664774136267, 0.2223810344533745),
                (0.9602898564975363, 0.1012285362903763),
            ]
            .into_iter()
            .map(|(x, w)| {
                let lo = mid - half * x;
                let hi = mid + half * x;
                w * (lo * libm::j0(q * lo) + hi * libm::j0(q * hi))
            })
            .sum::<f64>();
    }
    (b * libm::j1(q * b) - a * libm::j1(q * a)) / q
}

impl<'a> AnnularFarField<'a> {
    /// Validates a retained or manufactured complex RMS annular velocity source.
    ///
    /// # Errors
    /// Rejects invalid medium/frequency, nonfinite velocities, mismatched/empty
    /// arrays, more than 128 annuli, overlapping/nonpositive intervals and
    /// unrepresentable area or wave/pressure factors. Disjoint annuli are valid.
    pub fn new(
        frequency_hz: f64,
        density: f64,
        sound_speed: f64,
        annuli: &'a [[f64; 2]],
        velocities: &'a [[f64; 2]],
    ) -> Result<Self, String> {
        let wave = std::f64::consts::TAU * frequency_hz / sound_speed;
        let omega_rho = std::f64::consts::TAU * frequency_hz * density;
        if [frequency_hz, density, sound_speed, wave, omega_rho]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !(1..=128).contains(&annuli.len())
            || annuli.len() != velocities.len()
            || velocities.iter().flatten().any(|v| !v.is_finite())
            || annuli.iter().any(|p| {
                let area = (p[1] - p[0]) * (p[1] + p[0]) / 2.;
                p.iter().any(|v| !v.is_finite())
                    || p[0] < 0.
                    || p[1] <= p[0]
                    || !area.is_finite()
                    || area <= 0.
                    || !(wave * p[1]).is_finite()
            })
            || annuli.windows(2).any(|w| w[0][1] > w[1][0])
        {
            return Err("Annular far field requires a positive finite medium/frequency and 1..128 ordered nonoverlapping finite annuli with matching complex velocities".into());
        }
        Ok(Self {
            annuli,
            velocities,
            wave,
            omega_rho,
        })
    }

    /// Evaluates the outgoing exp(+iωt) range-factored coefficient in Pa m RMS.
    ///
    /// Uses `C(θ)=iρω ∑v_j ∫r J0(k r sinθ)dr`; no peak-amplitude half factor.
    /// The exact disk-difference integral uses J1, with small-argument series and
    /// a thin-annulus radial rule to avoid cancellation. Signed meridional
    /// angles −90..90° are symmetric; no backside or finite-range field is inferred.
    ///
    /// # Errors
    /// Rejects nonfinite/out-of-hemisphere angles or unrepresentable coefficients.
    pub fn coefficient(&self, angle_degrees: f64) -> Result<[f64; 2], String> {
        if !angle_degrees.is_finite() || !(-90. ..=90.).contains(&angle_degrees) {
            return Err(
                "Annular far angle must be within the forward signed meridional hemisphere".into(),
            );
        }
        let q = self.wave * angle_degrees.to_radians().sin().abs();
        let mut sum = [0.; 2];
        let mut correction = [0.; 2];
        for (&[a, b], v) in self.annuli.iter().zip(self.velocities) {
            let weight = radial_weight(a, b, q);
            for c in 0..2 {
                let y = v[c] * weight - correction[c];
                let total = sum[c] + y;
                correction[c] = (total - sum[c]) - y;
                sum[c] = total;
            }
        }
        let value = [-self.omega_rho * sum[1], self.omega_rho * sum[0]];
        if value.iter().any(|v| !v.is_finite()) {
            Err("Annular far coefficient is not representable".into())
        } else {
            Ok(value)
        }
    }
}

/// Consistency against original complex angular samples, independent of width refinement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedAngularReconstruction {
    pub frequency_hz: f64,
    pub relative_complex_l2_difference: f64,
    pub maximum_absolute_difference_pa_m_rms: f64,
    pub reconstruction_criterion_met: bool,
}

/// One angular grid evaluated from unchanged original P0 velocities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconstructedAngularLevel {
    pub angle_intervals: usize,
    /// Frequency by polar angle; original velocity fields are not re-solved.
    pub coefficients_pa_m_rms: Vec<Vec<[f64; 2]>>,
    pub directivity: GuideDirectivity,
}

/// Changes in sampled angular observables at one original solved frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AngularObservableChange {
    pub frequency_hz: f64,
    pub absolute_full_width_change_degrees: Option<f64>,
    pub width_availability_changed: bool,
    pub absolute_peak_angle_change_degrees: f64,
    pub absolute_peak_level_change_db: Option<f64>,
    pub sampled_region_count_changed: bool,
}

/// Original/doubled/quadrupled angular postprocessing, never a new physical solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideAngularRefinement {
    pub schema_version: u32,
    pub reconstruction_relative_tolerance: f64,
    pub saved_grid_reconstruction: Vec<SavedAngularReconstruction>,
    pub levels: Vec<ReconstructedAngularLevel>,
    pub successive_changes: [Vec<AngularObservableChange>; 2],
    pub scope: String,
}

fn width_state(width: &GuideBeamwidth) -> (u8, Option<f64>) {
    match width {
        GuideBeamwidth::Crossing { full_degrees, .. } => (0, Some(*full_degrees)),
        GuideBeamwidth::NoCrossingInHemisphere => (1, None),
        GuideBeamwidth::NoOnAxisReference => (2, None),
    }
}

impl GuideAngularRefinement {
    /// Reconstructs angular grids from a validated original annular radiation result.
    ///
    /// Saved-grid complex agreement is checked at 1e−8 relative L2, separately
    /// from width/topology changes. Agreement failures stay in the report and
    /// do not promote original mesh criteria. No angular accuracy threshold is
    /// assigned; pressure/velocity, frequency, quadrature and physical checks
    /// remain separate. Three levels are bounded to 720/1440/2880 intervals.
    ///
    /// # Errors
    /// Rejects invalid originals, absent/inconsistent saved far fields, invalid
    /// aperture/medium data and nonfinite reconstructed diagnostics.
    pub fn from_run(run: &GuideRun) -> Result<Self, String> {
        let original = GuideDirectivity::from_run(run)?;
        let intervals = original.polar_angles_degrees.len() - 1;
        let frequencies = run
            .result
            .points
            .iter()
            .map(|p| p.frequency_hz)
            .collect::<Vec<_>>();
        let fields = run
            .result
            .points
            .iter()
            .map(|p| {
                let d = p
                    .baffled_radiation
                    .as_ref()
                    .ok_or("Missing saved annular radiation")?;
                AnnularFarField::new(
                    p.frequency_hz,
                    run.result.study.air_density_kg_per_m3,
                    run.result.study.sound_speed_m_per_s,
                    &d.annuli_m,
                    &d.velocity_rms_m_per_s,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut levels = vec![];
        for multiplier in [1, 2, 4] {
            let n = intervals * multiplier;
            let angles = (0..=n)
                .map(|i| 90. * i as f64 / n as f64)
                .collect::<Vec<_>>();
            let coefficients = fields
                .iter()
                .map(|field| {
                    angles
                        .iter()
                        .map(|&a| field.coefficient(a))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let directivity = GuideDirectivity::from_samples(&frequencies, &angles, &coefficients)?;
            levels.push(ReconstructedAngularLevel {
                angle_intervals: n,
                coefficients_pa_m_rms: coefficients,
                directivity,
            });
        }
        let mut saved_grid_reconstruction = vec![];
        for (p, reconstructed) in run
            .result
            .points
            .iter()
            .zip(&levels[0].coefficients_pa_m_rms)
        {
            let saved = &p
                .baffled_radiation
                .as_ref()
                .ok_or("Missing saved coefficients")?
                .far_field_pressure_radius_product_pa_m;
            let mut norm_a = 0_f64;
            let mut norm_b = 0_f64;
            let mut norm_d = 0_f64;
            let mut maximum = 0_f64;
            for (a, b) in saved.iter().zip(reconstructed) {
                norm_a = norm_a.hypot(a[0]).hypot(a[1]);
                norm_b = norm_b.hypot(b[0]).hypot(b[1]);
                let diff = (a[0] - b[0]).hypot(a[1] - b[1]);
                norm_d = norm_d.hypot(diff);
                maximum = maximum.max(diff);
            }
            let denominator = norm_a.max(norm_b);
            let relative = if denominator == 0. {
                0.
            } else {
                norm_d / denominator
            };
            if !relative.is_finite() || !maximum.is_finite() {
                return Err("Saved-grid reconstruction comparison is not representable".into());
            }
            saved_grid_reconstruction.push(SavedAngularReconstruction {
                frequency_hz: p.frequency_hz,
                relative_complex_l2_difference: relative,
                maximum_absolute_difference_pa_m_rms: maximum,
                reconstruction_criterion_met: relative <= RECONSTRUCTION_RELATIVE_TOLERANCE,
            });
        }
        let mut successive_changes = [vec![], vec![]];
        for step in 0..2 {
            for (a, b) in levels[step]
                .directivity
                .points
                .iter()
                .zip(&levels[step + 1].directivity.points)
            {
                let (ka, wa) = width_state(&a.beamwidth);
                let (kb, wb) = width_state(&b.beamwidth);
                successive_changes[step].push(AngularObservableChange {
                    frequency_hz: a.frequency_hz,
                    absolute_full_width_change_degrees: wa.zip(wb).map(|(a, b)| (a - b).abs()),
                    width_availability_changed: ka != kb,
                    absolute_peak_angle_change_degrees: (a.peak_polar_angle_degrees
                        - b.peak_polar_angle_degrees)
                        .abs(),
                    absolute_peak_level_change_db: a
                        .peak_relative_db
                        .zip(b.peak_relative_db)
                        .map(|(a, b)| (a - b).abs()),
                    sampled_region_count_changed: a.additional_above_threshold_regions
                        != b.additional_above_threshold_regions,
                });
            }
        }
        Ok(Self{schema_version:1,reconstruction_relative_tolerance:RECONSTRUCTION_RELATIVE_TOLERANCE,saved_grid_reconstruction,levels,successive_changes,
            scope:"Portable i*rho*omega annular Rayleigh far-field reconstruction with libm Bessel functions from unchanged original complex P0 velocities. Original/doubled/quadrupled angular grids; no new frequency solve, pressure or velocity refinement. Numerical reproduction of saved coefficients is separate from angular width/peak/lobe sampling diagnostics. Missing widths stay unavailable, topology changes remain explicit. Original pressure/velocity criteria, frequency gaps, physical/source/dome/cabinet assumptions, angular error limits and hardware qualification remain unchanged.".into()})
    }
}
