//! Two voice coils coupled reciprocally to one rigid moving assembly.
//!
//! RMS phasors use `exp(+j omega t)`. Each coil has its own electrical reference:
//! `u = (R + j omega L) i + j omega M i_other + BL v`, and the mechanical
//! equation is `Z_m v = BL_1 i_1 + BL_2 i_2`. Signed gap field and winding
//! orientation determine BL; terminal wiring is a separate choice. Mutual
//! inductance is signed in these same coil references and must be supplied
//! independently, rather than inferred from winding direction.
//!
//! This is a reduced linear model, not a two-gap magnetostatic field solution.
//! Temperatures are prescribed; no cooling, thermal transient, eddy-current,
//! displacement-dependent BL, distributed breakup, or spider geometry is solved.
//! The external load is mechanical force/velocity, not pressure/volume flow.

// Rust guideline compliant 2026-10-09
use crate::MovingSystemSpec;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Orientation relative to a coil's documented positive reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    /// Follow the reference direction.
    Forward,
    /// Reverse the reference direction.
    Reversed,
}

impl Polarity {
    fn sign(self) -> f64 {
        match self {
            Self::Forward => 1.0,
            Self::Reversed => -1.0,
        }
    }
}

/// One coil with prescribed uniform field and temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coil {
    /// DC resistance at 20 degrees Celsius, in ohms.
    pub resistance_20c_ohm: f64,
    /// Linear resistance temperature coefficient, in inverse kelvin.
    pub resistance_temperature_coefficient_per_k: f64,
    /// Prescribed winding temperature, in degrees Celsius.
    pub temperature_c: f64,
    /// Self inductance, in henries, excluding motional impedance.
    pub inductance_h: f64,
    /// Total active conductor length, in meters, including all active turns.
    pub active_wire_length_m: f64,
    /// Signed field in teslas; positive field and forward winding produce positive force.
    pub gap_flux_density_t: f64,
    /// Winding orientation relative to positive current and axial force.
    pub winding: Polarity,
}

impl Coil {
    /// Compute signed reciprocal force factor, in tesla meters.
    ///
    /// # Errors
    /// Rejects invalid coil parameters or nonfinite derived values.
    pub fn force_factor_tm(&self) -> Result<f64, DualCoilError> {
        self.validate()?;
        finite(self.gap_flux_density_t * self.active_wire_length_m * self.winding.sign())
    }

    /// Compute resistance at the prescribed temperature.
    ///
    /// # Errors
    /// Rejects invalid coil parameters or nonpositive derived resistance.
    pub fn resistance_ohm(&self) -> Result<f64, DualCoilError> {
        self.validate()?;
        self.resistance_unchecked()
    }

    fn resistance_unchecked(&self) -> Result<f64, DualCoilError> {
        // The reference temperature matches resistance_20c_ohm's definition.
        positive(
            self.resistance_20c_ohm
                * (1.0
                    + self.resistance_temperature_coefficient_per_k * (self.temperature_c - 20.0)),
        )
    }

    fn validate(&self) -> Result<(), DualCoilError> {
        positive(self.resistance_20c_ohm)?;
        nonnegative(self.resistance_temperature_coefficient_per_k)?;
        finite(self.temperature_c)?;
        if self.temperature_c < -273.15 {
            return Err(DualCoilError::InvalidParameters);
        }
        nonnegative(self.inductance_h)?;
        positive(self.active_wire_length_m)?;
        finite(self.gap_flux_density_t)?;
        self.resistance_unchecked()?;
        Ok(())
    }
}

/// Terminal connection, keeping coil two's wiring explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Connection {
    /// `i_2 = polarity * i_1`; terminal voltage is `u_1 + polarity * u_2`.
    Series(Polarity),
    /// `u_2 = polarity * u_1`; terminal current is `i_1 + polarity * i_2`.
    Parallel(Polarity),
}

/// Two coils attached to the same lumped mechanical coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DualCoilAssembly {
    /// Two independently parameterized windings.
    pub coils: [Coil; 2],
    /// Signed mutual inductance in the individual coil references, in henries.
    pub mutual_inductance_h: f64,
    /// Shared mass, damping, stiffness and optional one-way excursion limit.
    pub moving_system: MovingSystemSpec,
}

/// Solved RMS electrical and mechanical state, including dissipated powers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    /// Excitation frequency, in hertz.
    pub frequency_hz: f64,
    /// Applied terminal voltage, in volts RMS.
    pub terminal_voltage_v: Complex64,
    /// Current entering the positive source terminal, in amperes RMS.
    pub terminal_current_a: Complex64,
    /// Individual coil-reference voltages, in volts RMS.
    pub coil_voltage_v: [Complex64; 2],
    /// Individual coil-reference currents, in amperes RMS.
    pub coil_current_a: [Complex64; 2],
    /// Signed reciprocal force factors, in tesla meters.
    pub force_factor_tm: [f64; 2],
    /// Individual coil forces, in newtons RMS.
    pub coil_force_n: [Complex64; 2],
    /// Shared axial velocity, in meters per second RMS.
    pub velocity_m_per_s: Complex64,
    /// Shared axial displacement, in meters RMS.
    pub displacement_m: Complex64,
    /// Per-coil Joule heating, in watts.
    pub coil_joule_power_w: [f64; 2],
    /// Input real power, in watts.
    pub input_real_power_w: f64,
    /// Internal mechanical dissipation, in watts.
    pub mechanical_dissipation_w: f64,
    /// Real power delivered to the supplied external mechanical load, in watts.
    pub external_load_power_w: f64,
    /// Input minus all dissipated/delivered powers, in watts.
    pub power_balance_residual_w: f64,
}

/// Invalid, nonpassive, singular, or numerically unrepresentable assembly data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DualCoilError {
    /// Parameters violate finite-value or physical-domain requirements.
    #[error("dual-coil parameters must be finite and physical")]
    InvalidParameters,
    /// The inductance matrix has negative stored-energy directions.
    #[error("dual-coil inductance matrix must be positive semidefinite")]
    NonpassiveInductance,
    /// A load supplies real energy rather than absorbing it.
    #[error("dual-coil external load must be finite and passive")]
    NonpassiveLoad,
    /// A solve cannot produce a finite, power-balanced state.
    #[error("dual-coil solve is singular, nonfinite, or fails power balance")]
    InvalidSolution,
}

impl DualCoilAssembly {
    /// Validate coils, stored magnetic energy and the shared mechanical system.
    ///
    /// # Errors
    /// Rejects nonphysical parameters or a nonpassive inductance matrix.
    pub fn validate(&self) -> Result<(), DualCoilError> {
        for coil in &self.coils {
            coil.force_factor_tm()?;
        }
        finite(self.mutual_inductance_h)?;
        let limit = self.coils[0].inductance_h.sqrt() * self.coils[1].inductance_h.sqrt();
        if self.mutual_inductance_h.abs() > limit {
            return Err(DualCoilError::NonpassiveInductance);
        }
        self.moving_system
            .validate()
            .map_err(|_| DualCoilError::InvalidParameters)
    }

    /// Solve a fixed-temperature linear response for the chosen terminal connection.
    ///
    /// The external mechanical impedance includes any radiation and enclosure load.
    /// It must exclude the shared moving system, which is added here. No acoustic
    /// model or sound-pressure normalization is silently selected.
    ///
    /// # Errors
    /// Rejects invalid inputs, active loads, singular/nonfinite states and failed power closure.
    pub fn solve(
        &self,
        frequency_hz: f64,
        terminal_voltage_v: Complex64,
        external_mechanical_impedance: Complex64,
        connection: Connection,
    ) -> Result<Response, DualCoilError> {
        self.validate()?;
        positive(frequency_hz)?;
        finite_complex(terminal_voltage_v)?;
        if finite_complex(external_mechanical_impedance).is_err()
            || external_mechanical_impedance.re < 0.0
        {
            return Err(DualCoilError::NonpassiveLoad);
        }
        let omega = finite(std::f64::consts::TAU * frequency_hz)?;
        let b = [
            self.coils[0].force_factor_tm()?,
            self.coils[1].force_factor_tm()?,
        ];
        let r = [
            self.coils[0].resistance_ohm()?,
            self.coils[1].resistance_ohm()?,
        ];
        let z = [
            Complex64::new(r[0], omega * self.coils[0].inductance_h),
            Complex64::new(r[1], omega * self.coils[1].inductance_h),
        ];
        let mutual = Complex64::new(0.0, omega * self.mutual_inductance_h);
        let mechanical = self
            .moving_system
            .try_mechanical_impedance(frequency_hz)
            .map_err(|_| DualCoilError::InvalidParameters)?
            + external_mechanical_impedance;
        let (currents, velocity, terminal_current) = match connection {
            Connection::Series(polarity) => {
                let s = polarity.sign();
                let electrical = z[0] + z[1] + 2.0 * s * mutual;
                let bl = b[0] + s * b[1];
                let denominator = electrical * mechanical + bl * bl;
                let current = terminal_voltage_v * mechanical / denominator;
                let velocity = terminal_voltage_v * bl / denominator;
                ([current, s * current], velocity, current)
            }
            Connection::Parallel(polarity) => {
                let s = polarity.sign();
                let determinant = z[0] * z[1] - mutual * mutual;
                let drive = [
                    (z[1] - s * mutual) / determinant,
                    (s * z[0] - mutual) / determinant,
                ];
                let feedback = [
                    (z[1] * b[0] - mutual * b[1]) / determinant,
                    (z[0] * b[1] - mutual * b[0]) / determinant,
                ];
                let velocity = terminal_voltage_v * (b[0] * drive[0] + b[1] * drive[1])
                    / (mechanical + b[0] * feedback[0] + b[1] * feedback[1]);
                let currents = [
                    drive[0] * terminal_voltage_v - feedback[0] * velocity,
                    drive[1] * terminal_voltage_v - feedback[1] * velocity,
                ];
                (currents, velocity, currents[0] + s * currents[1])
            }
        };
        let voltages = [
            z[0] * currents[0] + mutual * currents[1] + b[0] * velocity,
            z[1] * currents[1] + mutual * currents[0] + b[1] * velocity,
        ];
        let displacement = velocity / Complex64::new(0.0, omega);
        let forces = [b[0] * currents[0], b[1] * currents[1]];
        for value in [
            currents[0],
            currents[1],
            velocity,
            terminal_current,
            voltages[0],
            voltages[1],
            displacement,
            forces[0],
            forces[1],
        ] {
            finite_complex(value).map_err(|_| DualCoilError::InvalidSolution)?;
        }
        let joule = [r[0] * currents[0].norm_sqr(), r[1] * currents[1].norm_sqr()];
        let input = (terminal_voltage_v * terminal_current.conj()).re;
        let internal = self.moving_system.mechanical_resistance_kg_per_s * velocity.norm_sqr();
        let load = external_mechanical_impedance.re * velocity.norm_sqr();
        let output = joule[0] + joule[1] + internal + load;
        let residual = input - output;
        // Relative roundoff gate for this tiny f64 system, with no absolute power floor.
        const POWER_RELATIVE_TOLERANCE: f64 = 1.0e-10;
        for value in [joule[0], joule[1], input, internal, load, output, residual] {
            finite(value).map_err(|_| DualCoilError::InvalidSolution)?;
        }
        if residual.abs() > POWER_RELATIVE_TOLERANCE * input.abs().max(output.abs()) {
            return Err(DualCoilError::InvalidSolution);
        }
        Ok(Response {
            frequency_hz,
            terminal_voltage_v,
            terminal_current_a: terminal_current,
            coil_voltage_v: voltages,
            coil_current_a: currents,
            force_factor_tm: b,
            coil_force_n: forces,
            velocity_m_per_s: velocity,
            displacement_m: displacement,
            coil_joule_power_w: joule,
            input_real_power_w: input,
            mechanical_dissipation_w: internal,
            external_load_power_w: load,
            power_balance_residual_w: residual,
        })
    }
}

fn finite(value: f64) -> Result<f64, DualCoilError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DualCoilError::InvalidParameters)
    }
}

fn positive(value: f64) -> Result<f64, DualCoilError> {
    finite(value)?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err(DualCoilError::InvalidParameters)
    }
}

fn nonnegative(value: f64) -> Result<f64, DualCoilError> {
    finite(value)?;
    if value >= 0.0 {
        Ok(value)
    } else {
        Err(DualCoilError::InvalidParameters)
    }
}

fn finite_complex(value: Complex64) -> Result<(), DualCoilError> {
    finite(value.re)?;
    finite(value.im)?;
    Ok(())
}
