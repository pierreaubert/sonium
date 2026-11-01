//! Semiconductor carrier transport coefficients.

pub const BOLTZMANN: f64 = 1.380_649e-23;
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;
pub const VACUUM_PERMITTIVITY: f64 = 8.8541878128e-12;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarrierKind {
    Electron,
    Hole,
}

impl CarrierKind {
    pub fn charge_sign(self) -> f64 {
        match self {
            Self::Electron => -1.0,
            Self::Hole => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierMaterial {
    pub mobility: f64,
    pub lifetime: f64,
    pub temperature: f64,
    pub kind: CarrierKind,
}

impl CarrierMaterial {
    pub fn diffusivity(&self) -> f64 {
        self.mobility * BOLTZMANN * self.temperature / ELEMENTARY_CHARGE
    }

    pub fn drift_coefficient(&self) -> f64 {
        self.kind.charge_sign() * self.mobility
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DopingProfile {
    pub donors: f64,
    pub acceptors: f64,
}

impl DopingProfile {
    pub fn net_charge_density(&self) -> f64 {
        ELEMENTARY_CHARGE * (self.donors - self.acceptors)
    }

    pub fn majority_carrier_density(&self) -> f64 {
        self.donors.max(self.acceptors)
    }
}

pub fn thermal_voltage(temperature: f64) -> f64 {
    BOLTZMANN * temperature / ELEMENTARY_CHARGE
}

pub fn bernoulli_function(psi: f64) -> f64 {
    if psi.abs() < 1.0e-8 {
        1.0 - 0.5 * psi + psi * psi / 12.0
    } else {
        // exp_m1, not exp-1: the latter cancels ~10 digits for
        // |psi| ~ 1e-6, which finite-difference checks (and
        // Newton Jacobians near flat potential) see directly.
        psi / psi.exp_m1()
    }
}

/// Derivative `B'(x)` of the Bernoulli function
/// [`bernoulli_function`], for Scharfetter-Gummel Jacobians.
///
/// Uses `B'/B = 1/x - 1/(1 - e^-x)` away from the origin
/// (stable at both infinities: `B' -> 0` for `x -> +inf`,
/// `B' -> -1` for `x -> -inf`) and the Taylor series
/// `-1/2 + x/6 - x^3/180 + x^5/5040` near it, where the
/// quotient form cancels.
pub fn bernoulli_derivative(psi: f64) -> f64 {
    if psi.abs() < 0.01 {
        let x2 = psi * psi;
        -0.5 + psi / 6.0 - psi * x2 / 180.0 + psi * x2 * x2 / 5040.0
    } else {
        bernoulli_function(psi) * (1.0 / psi - 1.0 / (1.0 - (-psi).exp()))
    }
}

pub fn scharfetter_gummel_flux(
    diffusivity: f64,
    left_density: f64,
    right_density: f64,
    potential_drop_over_vt: f64,
    edge_length: f64,
) -> f64 {
    diffusivity / edge_length
        * (left_density * bernoulli_function(potential_drop_over_vt)
            - right_density * bernoulli_function(-potential_drop_over_vt))
}

pub fn pn_junction_built_in_potential(
    acceptor_density: f64,
    donor_density: f64,
    intrinsic_density: f64,
    temperature: f64,
) -> f64 {
    thermal_voltage(temperature)
        * (acceptor_density * donor_density / (intrinsic_density * intrinsic_density)).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bernoulli_derivative_matches_finite_differences() {
        for &x in &[
            -300.0f64, -100.0, -10.0, -1.0, -0.05, -0.001, 0.0, 0.001, 0.05, 1.0, 10.0, 100.0,
            300.0,
        ] {
            let h = 1.0e-6 * (1.0 + x.abs());
            let fd = (bernoulli_function(x + h) - bernoulli_function(x - h)) / (2.0 * h);
            let analytic = bernoulli_derivative(x);
            assert!(
                (analytic - fd).abs() <= 1.0e-6 * (1.0 + fd.abs()),
                "x={x}: analytic {analytic:e} vs finite difference {fd:e}"
            );
        }
        // Limiting values: B'(0) = -1/2, B' -> -1 as x -> -inf,
        // B' -> 0- as x -> +inf, and B' < 0 everywhere.
        assert!((bernoulli_derivative(0.0) + 0.5).abs() < 1.0e-15);
        assert!((bernoulli_derivative(-300.0) + 1.0).abs() < 1.0e-12);
        assert!(bernoulli_derivative(300.0).abs() < 1.0e-120);
        for &x in &[-50.0, -2.0, 0.3, 7.0] {
            assert!(bernoulli_derivative(x) < 0.0, "B'({x}) must be negative");
        }
    }
}
