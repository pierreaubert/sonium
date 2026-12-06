//! Typed contracts for physically coupled DIY loudspeaker optimization and verification studies.
//!
//! Owns portable plans, constraints, standard component-series snapping, and
//! auditable result envelopes for port-flare optimization, large-signal acoustic
//! distortion/compression, diaphragm breakup, coupled passive/active crossover
//! optimization, 2D-to-3D waveguide/phase-plug co-design, and cabinet bracing.

// Rust guideline compliant 2026-10-09

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::compression_result::CompressionCurve;
use crate::crossover_campaign::{ComponentProperty, CrossoverLimits};
use crate::distortion_result::PressureDistortionPoint;
use crate::document::{DocumentError, SpeakerProduct};
use crate::guide::GuideGeometry;

fn invalid(path: impl Into<String>, message: impl Into<String>) -> DocumentError {
    DocumentError {
        path: path.into(),
        message: message.into(),
    }
}

fn positive(path: &str, value: f64) -> Result<(), DocumentError> {
    if !value.is_finite() || value <= 0.0 {
        Err(invalid(path, "must be finite and positive"))
    } else {
        Ok(())
    }
}

fn nonnegative(path: &str, value: f64) -> Result<(), DocumentError> {
    if !value.is_finite() || value < 0.0 {
        Err(invalid(path, "must be finite and nonnegative"))
    } else {
        Ok(())
    }
}

fn strictly_increasing_hz(path: &str, frequencies_hz: &[f64]) -> Result<(), DocumentError> {
    if frequencies_hz.len() < 2
        || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || frequencies_hz.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid(
            path,
            "frequency grid must have at least 2 strictly increasing positive samples",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Port-Flare & Enclosure Alignment Optimization
// ---------------------------------------------------------------------------

/// Optimizer engine selection for tiered port-profile search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortOptimizerEngine {
    /// Automatic selection between cBO and Augmented-Lagrangian BOBYQA by budget.
    #[default]
    Auto,
    /// Derivative-free Augmented Lagrangian with BOBYQA inner solves.
    AlBobyqa,
    /// Augmented Lagrangian with CMA-ES inner solves for rugged flare spaces.
    AlCmaEs,
    /// Constrained Bayesian optimization for tight high-fidelity budgets.
    ConstrainedBayesOpt,
    /// Multi-objective NSGA-II Pareto front (distortion+noise vs airflow).
    Nsga2Pareto,
}

/// Plan for physically coupled flared-port profile and tuning optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortFlareOptimisationPlan {
    /// Driver exciting the vented chamber.
    pub driver_id: String,
    /// Vented chamber identity.
    pub chamber_id: String,
    /// Physical ports optimized in unison (single or paired ports).
    pub port_ids: Vec<String>,
    /// Number of axial spline control points (>= 4).
    pub n_control_points: usize,
    /// Minimum admissible throat radius as a fraction of straight-bore radius (0.4..=0.98).
    pub throat_min_radius_ratio: f64,
    /// Maximum mouth/inlet flare radius in meters (>= bore radius).
    pub flare_max_radius_m: f64,
    /// Optional port-length search range `[min_m, max_m]` to maintain tuning under flare changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_range_m: Option<[f64; 2]>,
    /// Target Helmholtz / 1D duct tuning frequency in Hz.
    pub target_tuning_hz: f64,
    /// Maximum allowed tuning deviation in Hz.
    pub tuning_tolerance_hz: f64,
    /// Minimum equal-voltage airflow ratio relative to straight tube (e.g. 0.95).
    pub min_airflow_ratio: f64,
    /// Maximum allowed port compression in dB at `high_drive_voltage_vrms`.
    pub max_compression_db: f64,
    /// High-level RMS drive voltage in volts used to evaluate chuffing/compression.
    pub high_drive_voltage_vrms: f64,
    /// Maximum Tier-0 (1D variable-area lossy duct) evaluations.
    pub max_tier0_evaluations: usize,
    /// Quota of survivors re-ranked at Tier-1 (axisymmetric viscothermal FEM).
    pub tier1_viscothermal_quota: usize,
    /// Optional Tier-2 (nonlinear coupled Navier-Stokes) finalist verification quota.
    #[serde(default)]
    pub tier2_nonlinear_quota: usize,
    /// Selected optimization engine.
    #[serde(default)]
    pub engine: PortOptimizerEngine,
}

impl PortFlareOptimisationPlan {
    /// Validates physical references, bounds, and evaluation budgets.
    ///
    /// # Errors
    /// Returns [`DocumentError`] naming the first invalid parameter or reference.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if !product.drivers.iter().any(|d| d.id == self.driver_id) {
            return Err(invalid("study.port_flare.driver_id", "unknown driver"));
        }
        if !product.chambers.iter().any(|c| c.id == self.chamber_id) {
            return Err(invalid("study.port_flare.chamber_id", "unknown chamber"));
        }
        if self.port_ids.is_empty() {
            return Err(invalid("study.port_flare.port_ids", "requires at least one port"));
        }
        let mut max_bore = 0.0_f64;
        for id in &self.port_ids {
            let port = product
                .ports
                .iter()
                .find(|p| p.id == *id)
                .ok_or_else(|| invalid("study.port_flare.port_ids", "unknown port"))?;
            if port.chamber_id != self.chamber_id {
                return Err(invalid(
                    "study.port_flare.port_ids",
                    "port does not belong to the selected chamber",
                ));
            }
            max_bore = max_bore.max(port.radius_m);
        }
        if !(4..=12).contains(&self.n_control_points) {
            return Err(invalid(
                "study.port_flare.n_control_points",
                "must be in 4..=12",
            ));
        }
        if !self.throat_min_radius_ratio.is_finite()
            || !(0.4..=0.98).contains(&self.throat_min_radius_ratio)
        {
            return Err(invalid(
                "study.port_flare.throat_min_radius_ratio",
                "must lie in 0.4..=0.98",
            ));
        }
        positive("study.port_flare.flare_max_radius_m", self.flare_max_radius_m)?;
        if self.flare_max_radius_m < max_bore {
            return Err(invalid(
                "study.port_flare.flare_max_radius_m",
                "must be at least the nominal port bore radius",
            ));
        }
        if let Some([min_l, max_l]) = self.length_range_m {
            positive("study.port_flare.length_range_m", min_l)?;
            if !max_l.is_finite() || max_l <= min_l {
                return Err(invalid(
                    "study.port_flare.length_range_m",
                    "upper length bound must exceed lower bound",
                ));
            }
        }
        positive("study.port_flare.target_tuning_hz", self.target_tuning_hz)?;
        positive("study.port_flare.tuning_tolerance_hz", self.tuning_tolerance_hz)?;
        if !self.min_airflow_ratio.is_finite() || !(0.5..=1.05).contains(&self.min_airflow_ratio) {
            return Err(invalid(
                "study.port_flare.min_airflow_ratio",
                "must lie in 0.5..=1.05",
            ));
        }
        positive("study.port_flare.max_compression_db", self.max_compression_db)?;
        positive(
            "study.port_flare.high_drive_voltage_vrms",
            self.high_drive_voltage_vrms,
        )?;
        if !(8..=2_000).contains(&self.max_tier0_evaluations) {
            return Err(invalid(
                "study.port_flare.max_tier0_evaluations",
                "must lie in 8..=2000",
            ));
        }
        if self.tier1_viscothermal_quota > 64 || self.tier2_nonlinear_quota > 16 {
            return Err(invalid(
                "study.port_flare.quotas",
                "tier1 <= 64 and tier2 <= 16",
            ));
        }
        Ok(())
    }
}

/// Summary of one evaluated port-profile candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortCandidateSummary {
    /// Evaluation index in campaign history.
    pub evaluation: usize,
    /// Highest physics tier that evaluated this candidate (`tier0`, `tier1`, `tier2`).
    pub evaluated_tier: String,
    /// Whether all enforced constraints passed.
    pub feasible: bool,
    /// Scalarized objective value (`J`, lower is better).
    pub objective: f64,
    /// Evaluated tuning frequency in Hz.
    pub tuning_hz: f64,
    /// Equal-voltage airflow ratio vs straight baseline.
    pub airflow_ratio: f64,
    /// Peak outlet air velocity in m/s at high drive.
    pub peak_outlet_velocity_m_per_s: f64,
    /// Throat turbulence noise trend metric relative to baseline (dB).
    pub noise_delta_db: f64,
    /// Candidate port length in meters.
    pub length_m: f64,
    /// Axial stations and radii `(x_m, r_m)` of the profile.
    pub profile_xm_rm: Vec<[f64; 2]>,
}

/// Completed result of a flared-port optimization campaign.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortFlareOptimisationResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Executed study identifier.
    pub study_id: String,
    /// Provenance and physics tiers executed.
    pub provenance: String,
    /// Circular-duct first higher-order modal cutoff in Hz for nominal bore.
    pub nominal_duct_cutoff_hz: f64,
    /// Number of paired/parallel ports driven in unison.
    pub port_count: usize,
    /// Straight-bore baseline metrics.
    pub baseline: PortCandidateSummary,
    /// Best feasible candidate (or baseline when no improvement passed gates).
    pub winner: PortCandidateSummary,
    /// Whether an improved feasible flare profile was accepted.
    pub improved: bool,
    /// Frequency axis (Hz) for outlet velocity comparison curves.
    pub frequencies_hz: Vec<f64>,
    /// Baseline outlet RMS air velocity vs frequency (m/s) at `high_drive_voltage_vrms`.
    pub baseline_outlet_velocity_m_per_s: Vec<f64>,
    /// Winner outlet RMS air velocity vs frequency (m/s) at `high_drive_voltage_vrms`.
    pub winner_outlet_velocity_m_per_s: Vec<f64>,
    /// Candidate evaluation trace for convergence plotting.
    pub history: Vec<PortCandidateSummary>,
}

// ---------------------------------------------------------------------------
// 2. Large-Signal Nonlinear, Thermal & Acoustic Distortion Verification
// ---------------------------------------------------------------------------

/// Nonlinear motor/suspension coefficients and voice-coil thermal network inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverNonlinearThermalSpec {
    /// Quadratic force-factor drop `BL(x) = BL_0 * (1 - bl_x2_per_m2 * x^2)` in `1/m^2`.
    pub bl_x2_per_m2: f64,
    /// Linear suspension asymmetry `K(x) = K_0 * (1 + kms_x1 * x + kms_x2 * x^2)` in `1/m`.
    pub kms_x1_per_m: f64,
    /// Quadratic suspension stiffening in `1/m^2`.
    pub kms_x2_per_m2: f64,
    /// Linear inductance slope vs displacement in `1/m`.
    pub le_x1_per_m: f64,
    /// Linear flux-modulation factor vs current in `1/A`.
    pub le_i1_per_a: f64,
    /// Voice-coil temperature coefficient of resistance in `1/K` (copper ~0.00393).
    pub alpha_per_k: f64,
    /// Thermal resistance from voice coil to magnet/pole in `K/W`.
    pub r_th_coil_to_pole_k_per_w: f64,
    /// Thermal resistance from magnet/pole to ambient air in `K/W`.
    pub r_th_pole_to_ambient_k_per_w: f64,
    /// Voice-coil thermal capacitance in `J/K`.
    pub c_th_coil_j_per_k: f64,
    /// Stimulus dwell duration in seconds per operating level.
    pub dwell_seconds: f64,
    /// Ambient reference temperature in degrees Celsius.
    pub ambient_c: f64,
}

impl Default for DriverNonlinearThermalSpec {
    fn default() -> Self {
        Self {
            bl_x2_per_m2: 14_000.0,
            kms_x1_per_m: 18.0,
            kms_x2_per_m2: 18_000.0,
            le_x1_per_m: 25.0,
            le_i1_per_a: 0.04,
            alpha_per_k: 0.003_93,
            r_th_coil_to_pole_k_per_w: 1.8,
            r_th_pole_to_ambient_k_per_w: 3.2,
            c_th_coil_j_per_k: 8.5,
            dwell_seconds: 15.0,
            ambient_c: 22.0,
        }
    }
}

/// Multi-level large-signal compression, port-flow, and acoustic H2-H5/THD study plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LargeSignalSystemPlan {
    /// Primary low-frequency driver evaluated for nonlinear excursion and heating.
    pub driver_id: String,
    /// Optional loaded passive-system study supplying multi-driver crossover drive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_study_id: Option<String>,
    /// Small-signal reference RMS voltage in volts (e.g. 76 dB SPL baseline).
    pub baseline_voltage_vrms: f64,
    /// Strictly increasing high-level RMS test voltages in volts (e.g. 86/96/102 dB).
    pub test_voltages_vrms: Vec<f64>,
    /// Fundamental frequency grid in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Propagation/acquisition upper bandwidth in Hz for harmonic orders.
    pub harmonic_bandwidth_hz: f64,
    /// Highest harmonic order propagated (`2..=5`).
    pub max_harmonic_order: usize,
    /// Physical receiver distance in meters on the baffle axis.
    pub observation_distance_m: f64,
    /// Nonlinear motor/suspension and thermal parameters.
    #[serde(default)]
    pub nonlinear_thermal: DriverNonlinearThermalSpec,
}

impl LargeSignalSystemPlan {
    /// Validates voltages, harmonic bandwidth, and product references.
    ///
    /// # Errors
    /// Returns [`DocumentError`] for invalid references or non-physical operating bounds.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if !product.drivers.iter().any(|d| d.id == self.driver_id) {
            return Err(invalid("study.large_signal.driver_id", "unknown driver"));
        }
        positive(
            "study.large_signal.baseline_voltage_vrms",
            self.baseline_voltage_vrms,
        )?;
        if self.test_voltages_vrms.is_empty() || self.test_voltages_vrms.len() > 8 {
            return Err(invalid(
                "study.large_signal.test_voltages_vrms",
                "requires 1..=8 test voltages",
            ));
        }
        for &v in &self.test_voltages_vrms {
            positive("study.large_signal.test_voltages_vrms", v)?;
            if v <= self.baseline_voltage_vrms {
                return Err(invalid(
                    "study.large_signal.test_voltages_vrms",
                    "test voltages must exceed baseline_voltage_vrms",
                ));
            }
        }
        strictly_increasing_hz("study.large_signal.frequencies_hz", &self.frequencies_hz)?;
        if self.frequencies_hz.len() > 128 {
            return Err(invalid(
                "study.large_signal.frequencies_hz",
                "supports at most 128 fundamental frequencies",
            ));
        }
        positive(
            "study.large_signal.harmonic_bandwidth_hz",
            self.harmonic_bandwidth_hz,
        )?;
        if self.harmonic_bandwidth_hz < *self.frequencies_hz.last().unwrap_or(&0.0) {
            return Err(invalid(
                "study.large_signal.harmonic_bandwidth_hz",
                "bandwidth must cover the fundamental sweep",
            ));
        }
        if !(2..=5).contains(&self.max_harmonic_order) {
            return Err(invalid(
                "study.large_signal.max_harmonic_order",
                "must lie in 2..=5",
            ));
        }
        positive(
            "study.large_signal.observation_distance_m",
            self.observation_distance_m,
        )?;
        nonnegative(
            "study.large_signal.bl_x2_per_m2",
            self.nonlinear_thermal.bl_x2_per_m2,
        )?;
        nonnegative(
            "study.large_signal.kms_x2_per_m2",
            self.nonlinear_thermal.kms_x2_per_m2,
        )?;
        positive(
            "study.large_signal.r_th_coil_to_pole_k_per_w",
            self.nonlinear_thermal.r_th_coil_to_pole_k_per_w,
        )?;
        positive(
            "study.large_signal.r_th_pole_to_ambient_k_per_w",
            self.nonlinear_thermal.r_th_pole_to_ambient_k_per_w,
        )?;
        positive(
            "study.large_signal.c_th_coil_j_per_k",
            self.nonlinear_thermal.c_th_coil_j_per_k,
        )?;
        positive(
            "study.large_signal.dwell_seconds",
            self.nonlinear_thermal.dwell_seconds,
        )?;
        Ok(())
    }
}

/// Operating-level summary for one test voltage in `LargeSignalSystemResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LargeSignalLevelRun {
    /// Applied RMS source voltage in volts.
    pub voltage_vrms: f64,
    /// Predicted voice-coil temperature in degrees Celsius at end of dwell.
    pub coil_temperature_c: f64,
    /// Thermal DC resistance multiplier `Re(T) / Re(T_amb)`.
    pub resistance_multiplier: f64,
    /// Compression curve against the small-signal baseline.
    pub compression: CompressionCurve,
    /// Per-frequency peak cone excursion in millimeters.
    pub peak_excursion_mm: Vec<f64>,
    /// Per-frequency port outlet peak air velocity in m/s (empty for sealed).
    pub port_peak_velocity_m_per_s: Vec<f64>,
    /// Propagated receiver-pressure harmonic distortion (H2..=H_max and THD).
    pub acoustic_distortion: Vec<PressureDistortionPoint>,
}

/// Completed multi-level large-signal compression and acoustic THD result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LargeSignalSystemResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Study identifier.
    pub study_id: String,
    /// Provenance and physical model description.
    pub provenance: String,
    /// Driver linear `Xmax` in millimeters for threshold comparison.
    pub driver_xmax_mm: f64,
    /// Fundamental frequency axis in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Small-signal baseline fundamental SPL at receiver (dB re 20 uPa).
    pub baseline_spl_db: Vec<f64>,
    /// Per-voltage nonlinear + thermal + acoustic distortion runs.
    pub levels: Vec<LargeSignalLevelRun>,
}

// ---------------------------------------------------------------------------
// 3. Diaphragm Breakup & Viscoelastic Shell Study (Advanced Transducer Tab)
// ---------------------------------------------------------------------------

/// Axisymmetric viscoelastic cone/dome breakup study and thickness optimization plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BreakupStudyPlan {
    /// Associated product driver identity.
    pub driver_id: String,
    /// Material identifier in `sonium-materials` (e.g. `cone_paper`, `titanium`, `aluminium`).
    pub material_id: String,
    /// Voice-coil / neck inner radius in meters.
    pub inner_radius_m: f64,
    /// Effective cone/dome outer radius in meters.
    pub outer_radius_m: f64,
    /// Axial cone/dome rise (depth) in meters (`0.0` for flat piston reference).
    pub cone_depth_m: f64,
    /// Nominal shell thickness in meters.
    pub thickness_m: f64,
    /// Surround radial width in meters.
    pub surround_width_m: f64,
    /// Intended upper acoustic crossover frequency in Hz for breakup-margin gating.
    pub target_crossover_hz: f64,
    /// Frequency sweep grid in Hz covering passband through breakup region.
    pub frequencies_hz: Vec<f64>,
    /// Optional `[min_m, max_m]` shell thickness search bounds to maximize breakup margin/sensitivity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimize_thickness_range_m: Option<[f64; 2]>,
}

impl BreakupStudyPlan {
    /// Validates diaphragm dimensions, material ID, and crossover bounds.
    ///
    /// # Errors
    /// Returns [`DocumentError`] for non-physical cone dimensions or invalid grids.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if !product.drivers.iter().any(|d| d.id == self.driver_id) {
            return Err(invalid("study.breakup.driver_id", "unknown driver"));
        }
        if self.material_id.trim().is_empty() {
            return Err(invalid(
                "study.breakup.material_id",
                "material_id must not be blank",
            ));
        }
        positive("study.breakup.inner_radius_m", self.inner_radius_m)?;
        positive("study.breakup.outer_radius_m", self.outer_radius_m)?;
        if self.outer_radius_m <= self.inner_radius_m {
            return Err(invalid(
                "study.breakup.outer_radius_m",
                "outer_radius_m must exceed inner_radius_m",
            ));
        }
        nonnegative("study.breakup.cone_depth_m", self.cone_depth_m)?;
        positive("study.breakup.thickness_m", self.thickness_m)?;
        positive("study.breakup.surround_width_m", self.surround_width_m)?;
        positive(
            "study.breakup.target_crossover_hz",
            self.target_crossover_hz,
        )?;
        strictly_increasing_hz("study.breakup.frequencies_hz", &self.frequencies_hz)?;
        if let Some([min_t, max_t]) = self.optimize_thickness_range_m {
            positive("study.breakup.optimize_thickness_range_m", min_t)?;
            if !max_t.is_finite() || max_t <= min_t {
                return Err(invalid(
                    "study.breakup.optimize_thickness_range_m",
                    "upper thickness bound must exceed lower bound",
                ));
            }
        }
        Ok(())
    }
}

/// Extracted structural mode from diaphragm breakup analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiaphragmModeSummary {
    /// Mode index (1-based).
    pub mode_index: usize,
    /// Undamped natural frequency in Hz.
    pub undamped_frequency_hz: f64,
    /// Damped peak frequency in Hz accounting for viscoelastic loss factor.
    pub damped_peak_hz: f64,
    /// Generalized modal mass in kg.
    pub effective_mass_kg: f64,
    /// Modal damping ratio.
    pub damping_ratio: f64,
    /// Acoustic radiation participation factor.
    pub participation: f64,
}

/// Completed diaphragm breakup modal + damped harmonic sweep result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BreakupStudyResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Study identifier.
    pub study_id: String,
    /// Provenance including `sonium-materials` properties and shell element count.
    pub provenance: String,
    /// Resolved material identifier.
    pub material_id: String,
    /// Evaluated (or optimized) thickness in meters.
    pub thickness_m: f64,
    /// Diaphragm moving mass contribution in grams.
    pub cone_mass_g: f64,
    /// First damped breakup peak frequency in Hz.
    pub first_damped_breakup_hz: f64,
    /// Ratio `first_damped_breakup_hz / target_crossover_hz`.
    pub breakup_margin_ratio: f64,
    /// Whether `breakup_margin_ratio >= 2.0` (safe passband margin).
    pub passes_crossover_margin: bool,
    /// Extracted axisymmetric flexural modes.
    pub modes: Vec<DiaphragmModeSummary>,
    /// Frequency sweep axis in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Normalized radiated on-axis SPL response (dB) showing rigid-piston vs breakup peak/dip.
    pub radiated_spl_db: Vec<f64>,
    /// Rigid-piston reference SPL (dB) on the same axis.
    pub piston_reference_spl_db: Vec<f64>,
}

// ---------------------------------------------------------------------------
// 4. Coupled Passive / Active Crossover & CTA-2034 Spinorama Optimization
// ---------------------------------------------------------------------------

/// Acoustic impedance loading coupled into the crossover circuit solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcousticLoadCoupling {
    /// Full exterior BEM self/mutual aperture radiation impedance + chamber/port load.
    #[default]
    MultiportBemAndEnclosure,
    /// Fast analytical baffled-piston self-radiation + lumped chamber/port load.
    LumpedSelfAndEnclosure,
}

/// Standard IEC 60063 component value series for post-optimization snapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandardSeries {
    /// Keep continuous optimizer values without snapping.
    Exact,
    /// Snap to nearest IEC E12 series value (10% decade steps) and re-evaluate.
    E12,
    /// Snap to nearest IEC E24 series value (5% decade steps) and re-evaluate.
    #[default]
    E24,
}

impl StandardSeries {
    /// Snaps a positive physical value to the selected IEC standard decade series.
    #[must_use]
    pub fn snap(self, value: f64) -> f64 {
        if !value.is_finite() || value <= 0.0 || matches!(self, Self::Exact) {
            return value;
        }
        const E12_MANTISSAS: [f64; 12] = [
            1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2,
        ];
        const E24_MANTISSAS: [f64; 24] = [
            1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7,
            5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
        ];
        let table: &[f64] = match self {
            Self::Exact => unreachable!("handled above"),
            Self::E12 => &E12_MANTISSAS,
            Self::E24 => &E24_MANTISSAS,
        };
        let exponent = value.log10().floor();
        let decade = 10.0_f64.powf(exponent);
        let mut best = table[0] * decade;
        let mut best_ratio_err = (value / best).ln().abs();
        for scale in [decade * 0.1, decade, decade * 10.0] {
            for &m in table {
                let candidate = m * scale;
                let err = (value / candidate).ln().abs();
                if err < best_ratio_err {
                    best_ratio_err = err;
                    best = candidate;
                }
            }
        }
        best
    }
}

/// Bounded continuous variable for one passive RLC component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousComponentVariable {
    /// Identified component in `PassiveCircuit`.
    pub component_id: String,
    /// Tuned electrical property (`resistance_ohm`, `inductance_h`, `capacitance_f`).
    pub property: ComponentProperty,
    /// Positive lower search bound in SI units.
    pub min_value: f64,
    /// Positive upper search bound in SI units.
    pub max_value: f64,
    /// Symmetric manufacturing tolerance fraction (e.g. `0.05` for ±5%) checked on finalist.
    pub relative_tolerance: f64,
}

/// Active filter alignment family for DSP crossover mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveFilterFamily {
    /// First-order Butterworth (6 dB/oct).
    Butterworth1,
    /// Linkwitz-Riley second-order (12 dB/oct).
    LinkwitzRiley2,
    /// Linkwitz-Riley fourth-order (24 dB/oct).
    #[default]
    LinkwitzRiley4,
}

/// Active DSP crossover branch optimized when operating in active mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActiveWaySpec {
    /// Target product driver identity.
    pub driver_id: String,
    /// Optional high-pass corner bounds `[min_hz, max_hz]` (`None` for lowest woofer way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highpass_hz_bounds: Option<[f64; 2]>,
    /// Optional low-pass corner bounds `[min_hz, max_hz]` (`None` for tweeter way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowpass_hz_bounds: Option<[f64; 2]>,
    /// Filter alignment family.
    #[serde(default)]
    pub family: ActiveFilterFamily,
    /// Gain trim bounds in dB `[min_db, max_db]`.
    pub gain_db_bounds: [f64; 2],
    /// Electronic delay bounds in milliseconds `[0.0, max_ms]`.
    pub delay_ms_bounds: [f64; 2],
    /// Polarity inversion.
    #[serde(default)]
    pub invert_polarity: bool,
}

/// Crossover search mode (loaded passive RLC network vs active DSP multi-way).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CrossoverSearchMode {
    /// Optimize passive RLC component values with optional E12/E24 snapping.
    PassiveRlc {
        /// Bounded continuous component variables (`1..=12`).
        variables: Vec<ContinuousComponentVariable>,
        /// IEC series snapping applied to the continuous winner before verification.
        #[serde(default)]
        standard_series: StandardSeries,
    },
    /// Optimize active multi-way DSP filter corners, gains, and time-alignment delays.
    ActiveDsp {
        /// One active branch specification per product driver.
        ways: Vec<ActiveWaySpec>,
    },
}

/// Coupled multi-way crossover & CTA-2034 Spinorama optimization plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoupledCrossoverOptimisationPlan {
    /// Referenced canonical `PassiveRadiation` study supplying geometry and receiver grid.
    pub radiation_study_id: String,
    /// Acoustic radiation/enclosure impedance coupling used during search.
    #[serde(default)]
    pub acoustic_coupling: AcousticLoadCoupling,
    /// Passive RLC or Active DSP search configuration.
    pub search_mode: CrossoverSearchMode,
    /// Weight on On-Axis SPL flatness RMS error.
    pub on_axis_weight: f64,
    /// Weight on CTA-2034 Listening Window flatness RMS error.
    pub listening_window_weight: f64,
    /// Weight on Predicted In-Room Response (PIR) smoothness/slope error.
    pub pir_weight: f64,
    /// Weight on Sound-Power Directivity Index (DI) smoothness across crossovers.
    pub di_smoothness_weight: f64,
    /// Desired PIR tilt in dB/octave (typically `-0.8` to `-1.2` dB/oct for neutral speakers).
    pub target_pir_slope_db_per_oct: f64,
    /// Passband `[start_hz, end_hz]` over which Spinorama flatness/slope is scored.
    pub target_band_hz: [f64; 2],
    /// Hard electrical/mechanical constraints (`|Z|_min`, phase, excursion, Mach, ratings).
    pub limits: CrossoverLimits,
    /// Maximum optimizer evaluations.
    pub max_evaluations: usize,
}

impl CoupledCrossoverOptimisationPlan {
    /// Validates crossover optimization bounds, weights, and product references.
    ///
    /// # Errors
    /// Returns [`DocumentError`] when variables, limits, or study references are invalid.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if self.radiation_study_id.trim().is_empty() {
            return Err(invalid(
                "study.coupled_crossover.radiation_study_id",
                "must reference a radiation study",
            ));
        }
        for (name, w) in [
            ("on_axis_weight", self.on_axis_weight),
            ("listening_window_weight", self.listening_window_weight),
            ("pir_weight", self.pir_weight),
            ("di_smoothness_weight", self.di_smoothness_weight),
        ] {
            nonnegative(&format!("study.coupled_crossover.{name}"), w)?;
        }
        if self.on_axis_weight
            + self.listening_window_weight
            + self.pir_weight
            + self.di_smoothness_weight
            <= 0.0
        {
            return Err(invalid(
                "study.coupled_crossover.weights",
                "at least one Spinorama objective weight must be positive",
            ));
        }
        if !self.target_pir_slope_db_per_oct.is_finite()
            || !(-4.0..=1.0).contains(&self.target_pir_slope_db_per_oct)
        {
            return Err(invalid(
                "study.coupled_crossover.target_pir_slope_db_per_oct",
                "must lie in -4.0..=1.0 dB/oct",
            ));
        }
        positive(
            "study.coupled_crossover.target_band_hz",
            self.target_band_hz[0],
        )?;
        if !self.target_band_hz[1].is_finite() || self.target_band_hz[1] <= self.target_band_hz[0] {
            return Err(invalid(
                "study.coupled_crossover.target_band_hz",
                "end frequency must exceed start frequency",
            ));
        }
        positive(
            "study.coupled_crossover.minimum_impedance_ohm",
            self.limits.minimum_impedance_ohm,
        )?;
        if !(8..=2_000).contains(&self.max_evaluations) {
            return Err(invalid(
                "study.coupled_crossover.max_evaluations",
                "must lie in 8..=2000",
            ));
        }
        match &self.search_mode {
            CrossoverSearchMode::PassiveRlc { variables, .. } => {
                let circuit = product.passive_circuit.as_ref().ok_or_else(|| {
                    invalid(
                        "study.coupled_crossover.passive_circuit",
                        "passive RLC optimization requires product.passive_circuit",
                    )
                })?;
                if variables.is_empty() || variables.len() > 12 {
                    return Err(invalid(
                        "study.coupled_crossover.variables",
                        "supports 1..=12 component variables",
                    ));
                }
                for var in variables {
                    positive("study.coupled_crossover.min_value", var.min_value)?;
                    if !var.max_value.is_finite() || var.max_value <= var.min_value {
                        return Err(invalid(
                            "study.coupled_crossover.max_value",
                            "max_value must exceed min_value",
                        ));
                    }
                    if !var.relative_tolerance.is_finite()
                        || !(0.0..=0.25).contains(&var.relative_tolerance)
                    {
                        return Err(invalid(
                            "study.coupled_crossover.relative_tolerance",
                            "must lie in 0.0..=0.25",
                        ));
                    }
                    let probe = crate::crossover_campaign::ComponentVariable {
                        component_id: var.component_id.clone(),
                        property: var.property,
                        values: vec![var.min_value],
                        relative_tolerance: var.relative_tolerance,
                    };
                    crate::crossover_campaign::component_value(circuit, &probe)
                        .map_err(|e| invalid("study.coupled_crossover.variables", e))?;
                }
            }
            CrossoverSearchMode::ActiveDsp { ways } => {
                if ways.len() != product.drivers.len() {
                    return Err(invalid(
                        "study.coupled_crossover.ways",
                        "active DSP requires one way per product driver",
                    ));
                }
                for way in ways {
                    if !product.drivers.iter().any(|d| d.id == way.driver_id) {
                        return Err(invalid(
                            "study.coupled_crossover.ways.driver_id",
                            "unknown driver",
                        ));
                    }
                    if way.gain_db_bounds[1] < way.gain_db_bounds[0]
                        || way.delay_ms_bounds[0] < 0.0
                        || way.delay_ms_bounds[1] < way.delay_ms_bounds[0]
                    {
                        return Err(invalid(
                            "study.coupled_crossover.ways.bounds",
                            "invalid gain or delay bounds",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Spinorama + electrical summary of baseline or finalist crossover network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossoverSpinoramaSnapshot {
    /// Weighted Spinorama objective score (dB, lower is better).
    pub objective_db: f64,
    /// Worst tolerance-corner objective score (dB).
    pub worst_corner_objective_db: f64,
    /// Minimum terminal impedance magnitude `|Z_in|` in ohms across the band.
    pub min_impedance_ohm: f64,
    /// Frequency (Hz) where minimum `|Z_in|` occurs.
    pub min_impedance_frequency_hz: f64,
    /// Maximum absolute impedance phase in degrees.
    pub max_abs_phase_deg: f64,
    /// Peak low-frequency group delay in milliseconds.
    pub max_lf_group_delay_ms: f64,
    /// Optional Olive CTA-2034 preference score when grid spans full band.
    pub preference_score: Option<f64>,
    /// On-axis SPL curve (dB re 20 uPa at reported distance).
    pub on_axis_db: Vec<f64>,
    /// Listening-window SPL curve (dB).
    pub listening_window_db: Vec<f64>,
    /// Early-reflections SPL curve (dB).
    pub early_reflections_db: Vec<f64>,
    /// Sound-power SPL curve (dB).
    pub sound_power_db: Vec<f64>,
    /// Predicted in-room response (PIR) SPL curve (dB).
    pub estimated_in_room_db: Vec<f64>,
    /// Sound-power directivity index (DI) in dB.
    pub sound_power_di_db: Vec<f64>,
    /// Terminal impedance magnitude curve (ohms).
    pub impedance_magnitude_ohm: Vec<f64>,
    /// Terminal impedance phase curve (degrees).
    pub impedance_phase_deg: Vec<f64>,
    /// Excess-phase group delay curve (ms).
    pub group_delay_ms: Vec<Option<f64>>,
    /// Per-driver peak excursion maxima (mm).
    pub peak_excursion_mm: BTreeMap<String, f64>,
}

/// Completed result of a coupled passive or active crossover optimization run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledCrossoverOptimisationResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Executed study identifier.
    pub study_id: String,
    /// Provenance (coupling operator, optimizer, snapping, independent BEM replay check).
    pub provenance: String,
    /// Solved frequency grid in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Baseline performance snapshot.
    pub baseline: CrossoverSpinoramaSnapshot,
    /// Finalist performance snapshot (re-verified by independent full BEM solve).
    pub finalist: CrossoverSpinoramaSnapshot,
    /// Whether finalist passed all hard electrical/excursion/Mach limits and improved baseline.
    pub accepted: bool,
    /// Optimized component values (`component_id -> SI value`) or active DSP parameters.
    pub optimized_parameters: BTreeMap<String, f64>,
    /// Updated passive circuit ready to apply to the project (when in `PassiveRlc` mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimized_circuit: Option<crate::circuit::PassiveCircuit>,
    /// Maximum relative pressure discrepancy between fast multiport solve and full BEM replay.
    pub independent_bem_replay_max_rel_err: f64,
    /// Best-so-far objective value trace over evaluations.
    pub convergence_history_db: Vec<f64>,
}

// ---------------------------------------------------------------------------
// 5. Waveguide, Phase Plug & Baffle Directivity Optimization (2D -> 3D BEM)
// ---------------------------------------------------------------------------

/// Two-stage waveguide/phase-plug + 3D cabinet baffle directivity optimization plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveguideBaffleOptimisationPlan {
    /// Waveguide-loaded driver identity (tweeter or midrange).
    pub driver_id: String,
    /// Baseline axisymmetric waveguide + optional phase-plug geometry.
    pub baseline_guide: GuideGeometry,
    /// Mouth radius search bounds `[min_m, max_m]`.
    pub mouth_radius_bounds_m: [f64; 2],
    /// Axial waveguide depth search bounds `[min_m, max_m]`.
    pub depth_bounds_m: [f64; 2],
    /// Mid-profile flare control knot fraction bounds `[min, max]` in `(0.15..=0.85)`.
    pub flare_midpoint_bounds: [f64; 2],
    /// Optional phase-plug central-cone mouth radius bounds `[min_m, max_m]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_plug_radius_bounds_m: Option<[f64; 2]>,
    /// Optional vertical baffle offset search bounds `[min_y_m, max_y_m]` in Stage-2 3D BEM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_y_bounds_m: Option<[f64; 2]>,
    /// Target full `-6 dB` horizontal coverage angle in degrees (e.g. `110.0`).
    pub target_beamwidth_deg: f64,
    /// Allowed beamwidth deviation band in degrees before heavy penalty.
    pub beamwidth_tolerance_deg: f64,
    /// Fixed RMS terminal drive voltage in volts for Stage-1 coupled driver+guide solves.
    pub terminal_voltage_vrms: f64,
    /// Stage-1 2D P2 axisymmetric frequency grid in Hz (e.g. 1.5 kHz .. 20 kHz).
    pub stage1_frequencies_hz: Vec<f64>,
    /// Maximum Stage-1 2D P2 FEM evaluations.
    pub max_stage1_evaluations: usize,
    /// Stage-2 3D full-cabinet BEM verification frequencies in Hz.
    pub stage2_cabinet_frequencies_hz: Vec<f64>,
}

impl WaveguideBaffleOptimisationPlan {
    /// Validates guide/phase-plug bounds, fixed-voltage drive, and 2D/3D grids.
    ///
    /// # Errors
    /// Returns [`DocumentError`] for invalid geometric clearances or grids.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if !product.drivers.iter().any(|d| d.id == self.driver_id) {
            return Err(invalid(
                "study.waveguide_optimisation.driver_id",
                "unknown driver",
            ));
        }
        if product.cabinet.is_none() {
            return Err(invalid(
                "study.waveguide_optimisation.cabinet",
                "3D Stage-2 verification requires product.cabinet",
            ));
        }
        for (name, bounds) in [
            ("mouth_radius_bounds_m", self.mouth_radius_bounds_m),
            ("depth_bounds_m", self.depth_bounds_m),
        ] {
            positive(&format!("study.waveguide_optimisation.{name}"), bounds[0])?;
            if !bounds[1].is_finite() || bounds[1] <= bounds[0] {
                return Err(invalid(
                    format!("study.waveguide_optimisation.{name}"),
                    "upper bound must exceed lower bound",
                ));
            }
        }
        if !(0.1..=0.9).contains(&self.flare_midpoint_bounds[0])
            || !(0.1..=0.9).contains(&self.flare_midpoint_bounds[1])
            || self.flare_midpoint_bounds[1] <= self.flare_midpoint_bounds[0]
        {
            return Err(invalid(
                "study.waveguide_optimisation.flare_midpoint_bounds",
                "must be ordered within 0.1..=0.9",
            ));
        }
        if !(40.0..=180.0).contains(&self.target_beamwidth_deg) {
            return Err(invalid(
                "study.waveguide_optimisation.target_beamwidth_deg",
                "must lie in 40..=180 degrees",
            ));
        }
        positive(
            "study.waveguide_optimisation.beamwidth_tolerance_deg",
            self.beamwidth_tolerance_deg,
        )?;
        positive(
            "study.waveguide_optimisation.terminal_voltage_vrms",
            self.terminal_voltage_vrms,
        )?;
        strictly_increasing_hz(
            "study.waveguide_optimisation.stage1_frequencies_hz",
            &self.stage1_frequencies_hz,
        )?;
        strictly_increasing_hz(
            "study.waveguide_optimisation.stage2_cabinet_frequencies_hz",
            &self.stage2_cabinet_frequencies_hz,
        )?;
        if !(3..=200).contains(&self.max_stage1_evaluations) {
            return Err(invalid(
                "study.waveguide_optimisation.max_stage1_evaluations",
                "must lie in 3..=200",
            ));
        }
        Ok(())
    }
}

/// Completed two-stage waveguide/phase-plug + 3D cabinet verification result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveguideBaffleOptimisationResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Executed study identifier.
    pub study_id: String,
    /// Provenance (2D P2 fixed-voltage search + 3D cabinet BEM verification + refinement check).
    pub provenance: String,
    /// Baseline waveguide geometry.
    pub baseline_guide: GuideGeometry,
    /// Optimized waveguide geometry.
    pub winner_guide: GuideGeometry,
    /// Stage-1 2D frequency axis (Hz).
    pub stage1_frequencies_hz: Vec<f64>,
    /// Baseline `-6 dB` full beamwidth vs frequency (deg).
    pub baseline_beamwidth_deg: Vec<Option<f64>>,
    /// Winner `-6 dB` full beamwidth vs frequency (deg).
    pub winner_beamwidth_deg: Vec<Option<f64>>,
    /// Baseline fixed-voltage on-axis SPL (dB).
    pub baseline_on_axis_db: Vec<f64>,
    /// Winner fixed-voltage on-axis SPL (dB).
    pub winner_on_axis_db: Vec<f64>,
    /// Baseline RMS beamwidth error against target (deg).
    pub baseline_beamwidth_rms_err_deg: f64,
    /// Winner RMS beamwidth error against target (deg).
    pub winner_beamwidth_rms_err_deg: f64,
    /// Stage-2 3D cabinet BEM verification frequencies (Hz).
    pub stage2_frequencies_hz: Vec<f64>,
    /// Stage-2 3D cabinet on-axis SPL (dB).
    pub stage2_cabinet_on_axis_db: Vec<f64>,
    /// Stage-2 3D cabinet horizontal `-6 dB` beamwidth (deg).
    pub stage2_cabinet_beamwidth_deg: Vec<Option<f64>>,
    /// Maximum 3D mesh-refinement difference at `0 deg` on-axis (dB).
    pub mesh_gate_on_axis_diff_db: f64,
    /// Maximum 3D mesh-refinement difference at `60 deg` off-axis (dB).
    pub mesh_gate_60deg_diff_db: f64,
    /// Whether both on-axis and 60-deg off-axis mesh gates passed (`<= 0.5 dB`).
    pub mesh_gate_passed: bool,
    /// Objective convergence trace across Stage-1 evaluations.
    pub convergence_history: Vec<f64>,
}

// ---------------------------------------------------------------------------
// 6. Cabinet Structural Bracing & Porous Standing-Wave Optimization
// ---------------------------------------------------------------------------

/// Coupled cabinet structural bracing + porous-damped interior standing-wave plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CabinetBracingOptimisationPlan {
    /// Exciting woofer identity.
    pub driver_id: String,
    /// Main cabinet chamber identity.
    pub chamber_id: String,
    /// Panel material identifier in `sonium-materials` (e.g. `mdf`, `birch_plywood`).
    pub wall_material_id: String,
    /// Baseline wall thickness in meters (e.g. `0.018` for 18 mm MDF).
    pub baseline_wall_thickness_m: f64,
    /// Candidate wall thickness options in meters.
    pub candidate_wall_thicknesses_m: Vec<f64>,
    /// Candidate internal window-brace counts (`0..=4`).
    pub candidate_brace_counts: Vec<usize>,
    /// Perforated window-brace open-area ratio bounds `[min_open, max_open]` in `(0.2..=0.85)`.
    pub brace_open_area_bounds: [f64; 2],
    /// Fibrous/foam absorptive lining thickness in meters (0.0 for unlined test).
    pub lining_thickness_m: f64,
    /// Absorptive lining flow resistivity in `Pa*s/m^2` (e.g. `8000.0` for polyester/fiberglass).
    pub lining_flow_resistivity_pa_s_per_m2: f64,
    /// Uniform linear frequency spacing `[step_hz, max_hz]` for vibroacoustic + CSD waterfall.
    pub linear_grid_step_and_max_hz: [f64; 2],
    /// Applied RMS terminal voltage in volts.
    pub voltage_vrms: f64,
    /// Maximum allowed internal net volume loss fraction due to braces/walls (e.g. `0.12`).
    pub max_volume_loss_fraction: f64,
}

impl CabinetBracingOptimisationPlan {
    /// Validates panel materials, brace candidates, porous lining, and CSD frequency grid.
    ///
    /// # Errors
    /// Returns [`DocumentError`] for invalid dimensions or material/driver references.
    pub fn validate(&self, product: &SpeakerProduct) -> Result<(), DocumentError> {
        if !product.drivers.iter().any(|d| d.id == self.driver_id) {
            return Err(invalid("study.cabinet_bracing.driver_id", "unknown driver"));
        }
        if !product.chambers.iter().any(|c| c.id == self.chamber_id) {
            return Err(invalid(
                "study.cabinet_bracing.chamber_id",
                "unknown chamber",
            ));
        }
        if product.cabinet.is_none() {
            return Err(invalid(
                "study.cabinet_bracing.cabinet",
                "requires product.cabinet dimensions",
            ));
        }
        if self.wall_material_id.trim().is_empty() {
            return Err(invalid(
                "study.cabinet_bracing.wall_material_id",
                "must not be blank",
            ));
        }
        positive(
            "study.cabinet_bracing.baseline_wall_thickness_m",
            self.baseline_wall_thickness_m,
        )?;
        if self.candidate_wall_thicknesses_m.is_empty()
            || self
                .candidate_wall_thicknesses_m
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.006 || *t > 0.060)
        {
            return Err(invalid(
                "study.cabinet_bracing.candidate_wall_thicknesses_m",
                "wall thickness candidates must lie in 6..=60 mm",
            ));
        }
        if self.candidate_brace_counts.is_empty()
            || self.candidate_brace_counts.iter().any(|&c| c > 6)
        {
            return Err(invalid(
                "study.cabinet_bracing.candidate_brace_counts",
                "brace counts must lie in 0..=6",
            ));
        }
        if !(0.15..=0.90).contains(&self.brace_open_area_bounds[0])
            || !(0.15..=0.90).contains(&self.brace_open_area_bounds[1])
            || self.brace_open_area_bounds[1] < self.brace_open_area_bounds[0]
        {
            return Err(invalid(
                "study.cabinet_bracing.brace_open_area_bounds",
                "open-area ratio bounds must lie in 0.15..=0.90",
            ));
        }
        nonnegative(
            "study.cabinet_bracing.lining_thickness_m",
            self.lining_thickness_m,
        )?;
        positive(
            "study.cabinet_bracing.lining_flow_resistivity_pa_s_per_m2",
            self.lining_flow_resistivity_pa_s_per_m2,
        )?;
        let [df, fmax] = self.linear_grid_step_and_max_hz;
        positive("study.cabinet_bracing.df_hz", df)?;
        if !fmax.is_finite() || fmax < 2.0 * df || (fmax / df) > 512.0 {
            return Err(invalid(
                "study.cabinet_bracing.linear_grid_step_and_max_hz",
                "requires 2..=512 uniform linear frequency bins",
            ));
        }
        positive("study.cabinet_bracing.voltage_vrms", self.voltage_vrms)?;
        if !self.max_volume_loss_fraction.is_finite()
            || !(0.01..=0.35).contains(&self.max_volume_loss_fraction)
        {
            return Err(invalid(
                "study.cabinet_bracing.max_volume_loss_fraction",
                "must lie in 0.01..=0.35",
            ));
        }
        Ok(())
    }
}

/// Vibroacoustic + internal standing-wave summary of one cabinet configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CabinetBracingSnapshot {
    /// Wall thickness in meters.
    pub wall_thickness_m: f64,
    /// Internal window-brace count.
    pub brace_count: usize,
    /// Perforated brace open-area ratio.
    pub brace_open_area_ratio: f64,
    /// Fundamental panel structural resonance frequency in Hz.
    pub first_panel_mode_hz: f64,
    /// Fundamental internal axial standing-wave frequency in Hz.
    pub first_cavity_mode_hz: f64,
    /// Peak rear-panel acceleration level (dB re `1e-6 m/s^2`).
    pub peak_panel_accel_db: f64,
    /// Net internal air volume loss fraction relative to unbraced baseline.
    pub volume_loss_fraction: f64,
    /// Estimated cabinet wood mass in kilograms.
    pub cabinet_mass_kg: f64,
    /// Rear-panel probe acceleration spectrum (dB re `1e-6 m/s^2`).
    pub panel_acceleration_db: Vec<f64>,
    /// Internal standing-wave pressure magnitude at driver rear cone (dB re 20 uPa).
    pub internal_pressure_db: Vec<f64>,
    /// Terminal impedance magnitude including standing-wave & panel feedback (ohms).
    pub impedance_magnitude_ohm: Vec<f64>,
    /// Cumulative spectral decay (CSD) slices: `(tail_delay_ms, spl_db_curve)`.
    pub csd_slices: Vec<(f64, Vec<f64>)>,
}

/// Completed cabinet bracing and internal standing-wave optimization result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CabinetBracingOptimisationResult {
    /// Result schema version.
    pub schema_version: u32,
    /// Executed study identifier.
    pub study_id: String,
    /// Provenance (coupled panel/brace modal stiffness + porous-lined cavity + CSD).
    pub provenance: String,
    /// Uniform linear frequency grid in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Unbraced/baseline cabinet snapshot.
    pub baseline: CabinetBracingSnapshot,
    /// Best feasible braced/lined cabinet snapshot.
    pub winner: CabinetBracingSnapshot,
    /// Upward shift in fundamental panel mode (`winner - baseline`, Hz).
    pub panel_mode_shift_hz: f64,
    /// Peak rear-panel vibration reduction (`baseline - winner`, dB).
    pub peak_vibration_reduction_db: f64,
}
