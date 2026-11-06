//! Typed RMS passive-system results shared by workers and presentation clients.

// Rust guideline compliant 2026-02-21

use crate::circuit::SwitchSetting;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One frequency of a full exterior acoustic impedance map.
///
/// Pressure and volume flow use RMS exp(+i omega t). Each row gives the
/// aperture-average pressure, in pascals, from all outward volume flows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExteriorAcousticLoadPoint {
    /// Frequency in hertz, matching the network grid exactly.
    pub frequency_hz: f64,
    /// Source-by-source complex pressure/volume-flow impedance in Pa s/m^3.
    pub impedance_pa_s_per_m3: Vec<Vec<[f64; 2]>>,
}

/// Identified exterior loads replacing all independent piston termination loads.
///
/// This is a load handoff, not proof of BEM or measured-speaker qualification.
/// It retains mutual terms and the exact inner port corrections used when the
/// exterior model already includes outer-mouth radiation mass and resistance.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExteriorAcousticLoadSweep {
    /// Exterior air density in kilograms per cubic meter, matching the network.
    pub air_density_kg_per_m3: f64,
    /// Exterior sound speed in meters per second, matching the network.
    pub sound_speed_m_per_s: f64,
    /// Exact product order: all drivers followed by every physical port.
    pub source_ids: Vec<String>,
    /// Explicit internal termination corrections in meters, keyed by port ID.
    /// Every port must appear; no outer correction is guessed or added.
    pub port_internal_end_correction_m: BTreeMap<String, f64>,
    /// Full matrices on the exact selected-study frequency grid.
    pub points: Vec<ExteriorAcousticLoadPoint>,
}

/// One frequency of a lossless, resolved rear-fluid impedance map.
///
/// RMS exp(+i omega t), with positive volume flow into the fluid.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorAcousticLoadPoint {
    /// Exact network frequency in hertz.
    pub frequency_hz: f64,
    /// Finite reference-effort representation, when impedance is unavailable at a pole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_mobility: Option<InteriorReferenceMobility>,
    /// Raw pressure/inward-volume-flow matrix, in Pa s/m³.
    pub impedance_pa_s_per_m3: Vec<Vec<[f64; 2]>>,
    /// Raw volume-average pressure per unit inward flow, in global source order.
    pub chamber_mean_pressure_per_flow: BTreeMap<String, Vec<[f64; 2]>>,
}

/// Finite cavity response to reference pressure effort, with outward flow.
///
/// `Q = G h`, `P = R Q - h`. Reference resistance R is canceled algebraically
/// when closing the physical network; it is not additional physical damping.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorReferenceMobility {
    /// Positive diagonal reference resistance, in Pa s/m³.
    pub resistance_pa_s_per_m3: Vec<f64>,
    /// Outward volume flow per reference pressure effort, in m³/(Pa s).
    pub outward_mobility_m3_per_pa_s: Vec<Vec<[f64; 2]>>,
    /// Volume-average pressure per reference pressure effort, in global source order.
    pub chamber_mean_pressure_per_effort: BTreeMap<String, Vec<[f64; 2]>>,
}

impl InteriorReferenceMobility {
    /// Check dimensions, reciprocity and the lossless reference energy identity.
    ///
    /// The dimensionless H = sqrt(R) G sqrt(R) must satisfy
    /// H + H† = 2 H†H. No clipping, projection or matrix repair occurs.
    ///
    /// # Errors
    /// Rejects malformed/nonfinite data, nonpositive references, disconnected
    /// chamber coupling, or reciprocity/energy defects above 1e-8.
    pub fn validate(&self, chambers: &[String]) -> Result<f64, String> {
        use num_complex::Complex64;
        let n = chambers.len();
        if !(1..=64).contains(&n)
            || self.resistance_pa_s_per_m3.len() != n
            || self
                .resistance_pa_s_per_m3
                .iter()
                .any(|r| !r.is_finite() || *r <= 0.)
            || self.outward_mobility_m3_per_pa_s.len() != n
            || self
                .outward_mobility_m3_per_pa_s
                .iter()
                .any(|row| row.len() != n || row.iter().flatten().any(|v| !v.is_finite()))
            || self
                .chamber_mean_pressure_per_effort
                .values()
                .any(|row| row.len() != n || row.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("invalid reference mobility dimensions, values or resistance".into());
        }
        let h: Vec<Vec<_>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let z = self.outward_mobility_m3_per_pa_s[i][j];
                        Complex64::new(z[0], z[1])
                            * self.resistance_pa_s_per_m3[i].sqrt()
                            * self.resistance_pa_s_per_m3[j].sqrt()
                    })
                    .collect()
            })
            .collect();
        if h.iter().flatten().any(|v| !v.is_finite()) {
            return Err("reference mobility normalization overflow".into());
        }
        let mut error = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                // S = I - 2H has unit power-wave scale even when G = 0.
                if 2.0 * (h[i][j] - h[j][i]).norm() > 1e-8
                    || (chambers[i] != chambers[j] && h[i][j] != Complex64::default())
                {
                    return Err(
                        "reference mobility is not reciprocal or couples disconnected chambers"
                            .into(),
                    );
                }
                let product: Complex64 = (0..n).map(|k| h[k][i].conj() * h[k][j]).sum();
                error = error.max((h[i][j] + h[j][i].conj() - 2.0 * product).norm());
            }
        }
        if !error.is_finite() || error > 1e-8 {
            return Err(format!(
                "reference mobility lossless energy identity failed: {error}"
            ));
        }
        Ok(error)
    }
}

/// Lossless rear-fluid loads replacing all chamber compliance and port inertance.
///
/// Every complete physical bore must be included through the outer mouth.
/// Interface pressure and prescribed flow are work conjugate. This handoff
/// retains the unsymmetrized maps; it does not certify acoustic convergence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorAcousticLoadSweep {
    /// SHA-256 of the exact serialized canonical product, including geometry.
    pub product_sha256: String,
    /// Air density, matching the network, in kg/m³.
    pub air_density_kg_per_m3: f64,
    /// Sound speed, matching the network, in m/s.
    pub sound_speed_m_per_s: f64,
    /// All drivers then all ports, in canonical product order.
    pub source_ids: Vec<String>,
    /// Rear fluid chamber for each source in the same order.
    pub source_chamber_ids: Vec<String>,
    /// Actual modeled patch areas, in square meters, in the same order.
    pub interface_areas_m2: Vec<f64>,
    /// Exact prepared mesh fingerprints, keyed by chamber ID.
    pub chamber_geometry_fingerprints: BTreeMap<String, String>,
    /// Actual tetrahedral fluid volumes, including bore air, in m³.
    pub chamber_fluid_volumes_m3: BTreeMap<String, f64>,
    /// Raw matrices and volume-average pressure tests on the exact network grid.
    pub points: Vec<InteriorAcousticLoadPoint>,
}

/// Hash the exact canonical product for an acoustic-load handoff.
///
/// Study switches and frequency grids are validated separately. Product
/// geometry, materials, drivers, ports and circuit are included in this hash.
///
/// # Errors
/// Returns a serialization error for an invalid product representation.
pub fn passive_product_sha256(product: &crate::document::SpeakerProduct) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(product).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// One driver's loaded electrical and mechanical response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveDriverPoint {
    /// Physical driver identity.
    pub driver_id: String,
    /// Complex RMS terminal voltage, in volts.
    pub terminal_voltage_rms_v: [f64; 2],
    /// Complex RMS current entering its positive terminal, in amperes.
    pub current_rms_a: [f64; 2],
    /// Complex outward RMS diaphragm velocity, in meters per second.
    pub velocity_rms_m_per_s: [f64; 2],
    /// Peak one-way excursion in meters.
    pub peak_excursion_m: f64,
}

/// One physical port's volume flow and outlet-average velocity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassivePortPoint {
    /// Physical port identity.
    pub port_id: String,
    /// Complex RMS volume flow outward from the chamber, in cubic meters/second.
    pub volume_flow_rms_m3_per_s: [f64; 2],
    /// Complex RMS outlet-average particle velocity, in meters per second.
    pub outlet_mean_velocity_rms_m_per_s: [f64; 2],
    /// Actual modeled mouth area when resolved interior geometry is supplied.
    /// Otherwise velocity uses the nominal circular area in the product.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlet_area_m2: Option<f64>,
    /// Peak Mach number of the outlet-average velocity, not a local maximum.
    pub outlet_mean_peak_mach: f64,
}

/// Voltage, current and dissipation for one connected physical component.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveComponentPoint {
    /// Stable component identity.
    pub component_id: String,
    /// Complex RMS voltage across oriented terminals, in volts.
    pub voltage_rms_v: [f64; 2],
    /// Complex RMS current entering the positive terminal, in amperes.
    pub current_rms_a: [f64; 2],
    /// Average dissipated power, in watts.
    pub dissipation_w: f64,
}

/// Average-power closure for the entire passive system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassivePowerLedger {
    /// Amplifier power delivered to the network, in watts.
    pub source_w: f64,
    /// Crossover resistance and parasitic loss, in watts.
    pub circuit_loss_w: f64,
    /// Voice-coil copper loss, in watts.
    pub coil_loss_w: f64,
    /// Mechanical damping loss, in watts.
    pub suspension_loss_w: f64,
    /// Driver-aperture outward acoustic work, in watts.
    /// With a mutual load this signed group contribution can be negative;
    /// passivity applies to the sum over every driver and port.
    pub driver_radiation_w: f64,
    /// Port-aperture outward acoustic work, in watts.
    /// Signed when a full mutual exterior load is used.
    pub port_radiation_w: f64,
    /// Signed work into a supplied lossless interior, including raw roundoff.
    /// No clipping or artificial damping is applied.
    #[serde(default)]
    pub interior_boundary_work_w: f64,
    /// Signed source minus all modeled sinks, in watts.
    pub closure_error_w: f64,
}

/// One frequency of a loaded passive network solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveSystemPoint {
    /// Frequency, in hertz.
    pub frequency_hz: f64,
    /// Whether known geometry passes conservative cavity/duct limits.
    ///
    /// None means cavity dimensions are unknown. False samples are network
    /// estimates requiring resolved qualification, not validated acoustics.
    pub within_conservative_lumped_geometry_bounds: Option<bool>,
    /// Whole-network terminal impedance, in ohms.
    pub impedance_ohm: [f64; 2],
    /// Complex RMS amplifier current, in amperes.
    pub source_current_rms_a: [f64; 2],
    /// Per-driver electrical and mechanical results in product order.
    pub drivers: Vec<PassiveDriverPoint>,
    /// Per-port flow results in product order.
    pub ports: Vec<PassivePortPoint>,
    /// RMS chamber pressure in pascals, keyed by chamber identity.
    /// Uniform in the lumped model; actual volume average with a resolved load.
    pub chamber_pressure_rms_pa: BTreeMap<String, [f64; 2]>,
    /// Average exterior aperture pressures when a full exterior load is used.
    /// Keys cover every driver and port; values are RMS exp(+i omega t) pascals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exterior_pressure_rms_pa: Option<BTreeMap<String, [f64; 2]>>,
    /// Actual rear aperture-average pressures with a resolved interior load.
    /// Keys cover all drivers and ports; positive pressure acts into the fluid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interior_pressure_rms_pa: Option<BTreeMap<String, [f64; 2]>>,
    /// Per-component voltage, current and average dissipation.
    pub components: Vec<PassiveComponentPoint>,
    /// Independently reconstructed node-current residual.
    pub circuit_kcl_relative_residual: f64,
    /// Reconstructed electrical/mechanical equation residual.
    pub coupling_relative_residual: f64,
    /// Physical average-power closure.
    pub power: PassivePowerLedger,
}

/// A bounded linear system sweep with explicit approximation provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveSystemSweep {
    /// Result schema version.
    pub schema_version: u32,
    /// Exact model used, independent of UI study titles.
    pub model: String,
    /// Explicit operating switches.
    pub switch_states: Vec<SwitchSetting>,
    /// Air density used in kilograms per cubic meter.
    pub air_density_kg_per_m3: f64,
    /// Sound speed used in meters per second.
    pub sound_speed_m_per_s: f64,
    /// Physical mechanisms omitted by this tier.
    pub assumptions: Vec<String>,
    /// Full exterior load used instead of independent piston loads, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exterior_load: Option<ExteriorAcousticLoadSweep>,
    /// Complete resolved rear-fluid load replacing lumped chambers and necks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interior_load: Option<InteriorAcousticLoadSweep>,
    /// Accepted sweep points.
    pub points: Vec<PassiveSystemPoint>,
}
