//! Microperforated-panel (MPP) transfer impedance and absorber models.
//!
//! A microperforated panel is a sheet with sub-millimetre holes
//! (diameter `d`, thickness `t`, open-area fraction `σ`) whose holes are
//! narrow enough that the viscous boundary layer fills them: the panel
//! then presents a purely acoustic resistance plus a small mass
//! reactance, with no fibrous material involved. Backed by an air
//! cavity of depth `D` against a rigid wall it forms the MPP absorber
//! of Maa (1975, 1998) — a Helmholtz-type resonance between the hole
//! inertance and the cavity stiffness, damped by the hole resistance.
//!
//! # Models
//!
//! - [`MicroperforatedPanel::transfer_impedance`]: Maa's closed-form
//!   approximation (resistance/mass coefficients `k_r`, `k_m` as
//!   functions of the perforate constant `x = (d/2)·√(ωρ₀/η)`),
//!   including the `0.85·d` end correction and the face viscous
//!   resistance. Maa rates the approximation for `1 ≲ x ≲ 10`.
//! - [`MicroperforatedPanel::transfer_impedance_crandall`]: the exact
//!   Crandall/Stinson circular-tube impedance of one hole (via
//!   [`EquivalentFluid`]) plus inertial end corrections with the Fok
//!   hole-interaction factor ([`fok_interaction_factor`]). This is the
//!   independent reference the Maa formula is validated against; Maa's
//!   face resistance makes its `R` systematically ~10–20 % higher.
//!
//! [`MicroperforatedAbsorber`] couples the panel to its backing cavity
//! (empty, or filled with a [`PorousMaterialModel`] layer) and gives
//! surface impedance, normal-incidence absorption, and the Robin
//! coefficient for the Helmholtz assembler, so an MPP absorber can be
//! used directly as an FEM boundary condition. The panel is treated as
//! rigid and motionless and the excitation as linear (low SPL); panel
//! vibration and high-SPL (nonlinear) hole resistance are out of scope.
//!
//! All impedances use the crate `e^{−jωt}` convention: passive
//! resistance `Re(Z) > 0`, mass reactance `Im(Z) < 0`, cavity stiffness
//! reactance `Im(Z) > 0` below the quarter-wave frequency.
//!
//! # References
//!
//! - Maa, D.-Y. (1998), "Potential of microperforated panel absorber",
//!   J. Acoust. Soc. Am. 104(5), 2861–2866.
//! - Maa, D.-Y. (1987), "Microperforated-panel wideband absorbers",
//!   Noise Control Eng. J. 29(3), 77–84.
//! - Crandall, I. B. (1926), "Theory of Vibrating Systems and Sound"
//!   (exact oscillatory pipe impedance; see
//!   [`EquivalentFluid`](super::EquivalentFluid)).
//! - Ingard, U. (1953) end corrections; Fok interaction function as
//!   fitted in Rschevkin / Ingard for circular perforations.

use num_complex::Complex64;
use std::f64::consts::PI;

use super::impedance::{
    PorousMaterialModel, impedance_to_robin_coefficient, surface_impedance_rigid_backed,
};
use super::viscothermal::{CrossSection, EquivalentFluid, FluidProperties};

/// Physical parameters of a microperforated panel with circular holes.
#[derive(Debug, Clone)]
pub struct MicroperforatedPanel {
    /// Hole diameter `d` \[m\] (microperforations: typically 0.1–1 mm).
    pub hole_diameter: f64,
    /// Panel thickness `t` \[m\].
    pub thickness: f64,
    /// Perforation ratio `σ`: open area per unit panel area (0 < σ < 1,
    /// typically 0.005–0.03 for MPP absorbers).
    pub perforation_ratio: f64,
    /// Acoustic medium in the holes.
    pub fluid: FluidProperties,
}

impl MicroperforatedPanel {
    /// Create a panel from hole diameter, thickness, and perforation ratio.
    ///
    /// # Panics
    ///
    /// Panics if any parameter is non-positive or `perforation_ratio >= 1`.
    pub fn new(
        hole_diameter: f64,
        thickness: f64,
        perforation_ratio: f64,
        fluid: FluidProperties,
    ) -> Self {
        assert!(hole_diameter > 0.0, "hole diameter must be positive");
        assert!(thickness > 0.0, "panel thickness must be positive");
        assert!(
            perforation_ratio > 0.0 && perforation_ratio < 1.0,
            "perforation ratio must lie in (0, 1), got {perforation_ratio}"
        );
        Self {
            hole_diameter,
            thickness,
            perforation_ratio,
            fluid,
        }
    }

    /// Create a panel from a square hole lattice of centre pitch `pitch`.
    ///
    /// The perforation ratio is `σ = (π/4)·(d/pitch)²`.
    pub fn from_square_pitch(
        hole_diameter: f64,
        thickness: f64,
        pitch: f64,
        fluid: FluidProperties,
    ) -> Self {
        let ratio = std::f64::consts::FRAC_PI_4 * (hole_diameter / pitch).powi(2);
        Self::new(hole_diameter, thickness, ratio, fluid)
    }

    /// Perforate constant `x = (d/2)·√(ωρ₀/η)` at frequency `f` \[Hz\].
    ///
    /// Ratio of hole radius to viscous boundary-layer scale: `x ≪ 1` is
    /// the Poiseuille (fully viscous) regime, `x ≫ 1` the thin-layer
    /// regime. Maa's closed form targets `1 ≲ x ≲ 10`.
    pub fn perforate_constant(&self, f: f64) -> f64 {
        assert!(f > 0.0, "frequency must be positive, got {f}");
        let omega = 2.0 * PI * f;
        0.5 * self.hole_diameter
            * (omega * self.fluid.density / self.fluid.dynamic_viscosity).sqrt()
    }

    /// Maa transfer impedance `Z_t = R − jωM` \[Pa·s/m\] at `f` \[Hz\].
    ///
    /// Specific impedance relating the pressure drop across the panel to
    /// the area-averaged normal velocity through it:
    ///
    /// ```text
    /// R  = (32ηt/(σd²))·k_r,  k_r = √(1 + x²/32) + (√2/32)·x·d/t
    /// ωM = ω·(ρ₀t/σ)·k_m,    k_m = 1 + (9 + x²/2)^(−1/2) + 0.85·d/t
    /// ```
    ///
    /// The `0.85·d/t` term is the (two-sided) hole end correction; the
    /// `(√2/32)·x·d/t` term is the viscous surface resistance of the
    /// panel faces. Converted here from Maa's `e^{+jωt}` statement to
    /// the crate `e^{−jωt}` convention (reactance sign flipped).
    pub fn transfer_impedance(&self, f: f64) -> Complex64 {
        let omega = 2.0 * PI * f;
        let x = self.perforate_constant(f);
        let (d, t, sigma) = (self.hole_diameter, self.thickness, self.perforation_ratio);
        let eta = self.fluid.dynamic_viscosity;
        let k_r = (1.0 + x * x / 32.0).sqrt() + (2.0_f64.sqrt() / 32.0) * x * d / t;
        let k_m = 1.0 + (9.0 + x * x / 2.0).sqrt().recip() + 0.85 * d / t;
        let resistance = 32.0 * eta * t / (sigma * d * d) * k_r;
        let omega_m = omega * self.fluid.density * t / sigma * k_m;
        Complex64::new(resistance, -omega_m)
    }

    /// Exact (Crandall) transfer impedance \[Pa·s/m\] at `f` \[Hz\].
    ///
    /// One hole is a circular tube of radius `d/2` and length `t` whose
    /// impedance follows from the Stinson equivalent density,
    /// `Z_hole = −jωρ_eff(ω)·t`, plus the inertial end correction
    /// `0.85·d` reduced by the Fok hole-interaction factor
    /// ([`fok_interaction_factor`]); division by `σ` converts hole
    /// velocity to panel-averaged velocity. Unlike Maa's formula this
    /// omits the viscous face resistance, so its `Re(Z)` sits below
    /// Maa's by that (small, `√ω`-growing) amount.
    pub fn transfer_impedance_crandall(&self, f: f64) -> Complex64 {
        assert!(f > 0.0, "frequency must be positive, got {f}");
        let omega = 2.0 * PI * f;
        let fluid_eq = EquivalentFluid::new(
            self.fluid.clone(),
            CrossSection::Circular {
                radius: 0.5 * self.hole_diameter,
            },
        );
        let rho_eff = fluid_eq.effective_density(omega);
        let minus_j_omega = Complex64::new(0.0, -omega);
        let end_length = 0.85 * self.hole_diameter * fok_interaction_factor(self.perforation_ratio);
        let z_hole = minus_j_omega
            * (rho_eff * self.thickness + Complex64::new(self.fluid.density * end_length, 0.0));
        z_hole / self.perforation_ratio
    }

    /// Maa transfer impedance normalized by `ρ₀c₀` (dimensionless).
    pub fn normalized_transfer_impedance(&self, f: f64) -> Complex64 {
        self.transfer_impedance(f) / (self.fluid.density * self.fluid.speed_of_sound)
    }
}

/// Fok hole-interaction factor for the end correction of circular holes.
///
/// Neighbouring holes partially shield each other's radiation mass, so
/// the isolated-hole end correction is reduced by approximately
/// `ψ(σ) = 1 − 1.47·√σ + 0.47·σ^{3/2}` (polynomial fit to the Fok
/// function; `ψ → 1` as `σ → 0`).
pub fn fok_interaction_factor(perforation_ratio: f64) -> f64 {
    let sqrt_sigma = perforation_ratio.sqrt();
    1.0 - 1.47 * sqrt_sigma + 0.47 * sqrt_sigma.powi(3)
}

/// Microperforated panel backed by a rigid-walled cavity.
#[derive(Debug, Clone)]
pub struct MicroperforatedAbsorber {
    /// The perforated face sheet.
    pub panel: MicroperforatedPanel,
    /// Depth `D` of the backing cavity \[m\].
    pub cavity_depth: f64,
}

impl MicroperforatedAbsorber {
    /// Surface impedance with an empty air cavity \[Pa·s/m\] at `f` \[Hz\].
    ///
    /// `Z_s = Z_MPP + j·ρ₀c₀·cot(k₀D)` under the crate `e^{−jωt}`
    /// convention (cavity stiffness reactance positive-imaginary below
    /// the quarter-wave frequency `c₀/(4D)`).
    pub fn surface_impedance(&self, f: f64) -> Complex64 {
        assert!(f > 0.0, "frequency must be positive, got {f}");
        let rho_c = self.panel.fluid.density * self.panel.fluid.speed_of_sound;
        let k0 = 2.0 * PI * f / self.panel.fluid.speed_of_sound;
        let cavity = Complex64::new(0.0, rho_c / (k0 * self.cavity_depth).tan());
        self.panel.transfer_impedance(f) + cavity
    }

    /// Surface impedance with the cavity filled by a porous layer.
    ///
    /// The fill is modelled as a rigid-backed layer of thickness
    /// [`cavity_depth`](Self::cavity_depth) via
    /// [`surface_impedance_rigid_backed`]; this is the standard
    /// perforate–porous coupling used in trim design (the porous fill
    /// broadens and raises the absorption band).
    pub fn surface_impedance_porous_backed<M: PorousMaterialModel>(
        &self,
        fill: &M,
        f: f64,
    ) -> Complex64 {
        let rho = self.panel.fluid.density;
        let c = self.panel.fluid.speed_of_sound;
        let cavity = surface_impedance_rigid_backed(fill, f, self.cavity_depth, rho, c);
        self.panel.transfer_impedance(f) + cavity
    }

    /// Normal-incidence absorption coefficient (empty cavity) at `f` \[Hz\].
    pub fn absorption_coefficient(&self, f: f64) -> f64 {
        absorption_from_surface_impedance(
            self.surface_impedance(f),
            self.panel.fluid.density * self.panel.fluid.speed_of_sound,
        )
    }

    /// Normal-incidence absorption coefficient (porous-filled cavity).
    pub fn absorption_coefficient_porous_backed<M: PorousMaterialModel>(
        &self,
        fill: &M,
        f: f64,
    ) -> f64 {
        absorption_from_surface_impedance(
            self.surface_impedance_porous_backed(fill, f),
            self.panel.fluid.density * self.panel.fluid.speed_of_sound,
        )
    }

    /// Robin BC coefficient `α` for the Helmholtz assembler at `f` \[Hz\].
    ///
    /// Uses the same convention as
    /// [`impedance_to_robin_coefficient`]: the assembled system is
    /// `A = K − k²M + α·B` on the absorber face.
    pub fn robin_coefficient(&self, f: f64) -> Complex64 {
        let rho = self.panel.fluid.density;
        let c = self.panel.fluid.speed_of_sound;
        impedance_to_robin_coefficient(self.surface_impedance(f), 2.0 * PI * f / c, rho, c)
    }

    /// Locate the first absorption peak in `[f_min, f_max]`.
    ///
    /// Returns `(f_peak, α_peak)`. A logarithmic scan (1200 samples)
    /// brackets the highest local maximum whose following minimum drops
    /// by at least 5 % of the peak value; the bracket is then refined
    /// by golden-section search. Returns `None` if the scan finds no
    /// interior peak.
    pub fn first_absorption_peak(&self, f_min: f64, f_max: f64) -> Option<(f64, f64)> {
        assert!(f_min > 0.0 && f_max > f_min, "invalid search band");
        let n = 1200usize;
        let log_span = (f_max / f_min).ln();
        let freq = |i: usize| f_min * (log_span * i as f64 / (n - 1) as f64).exp();
        let mut alphas: Vec<f64> = (0..n)
            .map(|i| self.absorption_coefficient(freq(i)))
            .collect();
        // First local max followed by a genuine dip.
        let mut peak_idx = None;
        for i in 1..n - 1 {
            if alphas[i] >= alphas[i - 1] && alphas[i] >= alphas[i + 1] && alphas[i] > 0.05 {
                let dip = alphas[i + 1..].iter().copied().fold(f64::MAX, f64::min);
                if dip < 0.95 * alphas[i] {
                    peak_idx = Some(i);
                    break;
                }
            }
        }
        let i = peak_idx?;
        alphas.clear();
        let (mut lo, mut hi) = (freq(i - 1), freq(i + 1));
        let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
        let (mut x1, mut x2) = (hi - inv_phi * (hi - lo), lo + inv_phi * (hi - lo));
        let (mut a1, mut a2) = (
            self.absorption_coefficient(x1),
            self.absorption_coefficient(x2),
        );
        for _ in 0..60 {
            if a1 < a2 {
                lo = x1;
                (x1, a1) = (x2, a2);
                x2 = lo + inv_phi * (hi - lo);
                a2 = self.absorption_coefficient(x2);
            } else {
                hi = x2;
                (x2, a2) = (x1, a1);
                x1 = hi - inv_phi * (hi - lo);
                a1 = self.absorption_coefficient(x1);
            }
        }
        let f_peak = 0.5 * (lo + hi);
        Some((f_peak, self.absorption_coefficient(f_peak)))
    }
}

/// Normal-incidence absorption `α = 1 − |(z−1)/(z+1)|²` for `z = Z_s/(ρ₀c₀)`.
fn absorption_from_surface_impedance(z_s: Complex64, rho_c: f64) -> f64 {
    let z = z_s / rho_c;
    let r = (z - 1.0) / (z + 1.0);
    1.0 - r.norm_sqr()
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::acoustics::pressure::impedance::JohnsonChampouxAllard;

    fn air() -> FluidProperties {
        FluidProperties::air_20c()
    }

    fn specimen_panel(hole_diameter: f64) -> MicroperforatedPanel {
        // Maa / Sakagami-family specimen: pitch b = 3.5 mm, t = 0.4 mm.
        MicroperforatedPanel::from_square_pitch(hole_diameter, 0.4e-3, 3.5e-3, air())
    }

    #[test]
    fn test_maa_dc_resistance_is_poiseuille() {
        let panel = specimen_panel(0.4e-3);
        let z = panel.transfer_impedance(2.0);
        let poiseuille = 32.0 * panel.fluid.dynamic_viscosity * panel.thickness
            / (panel.perforation_ratio * panel.hole_diameter.powi(2));
        let rel = (z.re - poiseuille).abs() / poiseuille;
        assert!(rel < 0.02, "R(2 Hz) = {}, Poiseuille {poiseuille}", z.re);
        assert!(z.re > 0.0 && z.im < 0.0, "passivity/mass signs: {z}");
    }

    #[test]
    fn test_maa_vs_crandall_exact_tube() {
        // Independent-path validation: Maa's closed form against the
        // exact Crandall/Stinson tube impedance (+ inertial ends).
        // Probe values (scipy Bessel): R ratio 1.05–1.20 (Maa adds the
        // viscous face resistance), ωM ratio 0.97–1.00 — hence the
        // asymmetric bands below.
        let panel = MicroperforatedPanel::new(0.4e-3, 0.4e-3, 0.01, air());
        for f in [250.0, 1000.0, 4000.0] {
            let maa = panel.transfer_impedance(f);
            let crandall = panel.transfer_impedance_crandall(f);
            let r_ratio = maa.re / crandall.re;
            let m_ratio = maa.im / crandall.im;
            assert!(
                (1.0..=1.30).contains(&r_ratio),
                "f={f}: R maa={} crandall={} ratio={r_ratio:.3}",
                maa.re,
                crandall.re
            );
            assert!(
                (0.92..=1.06).contains(&m_ratio),
                "f={f}: ωM maa={} crandall={} ratio={m_ratio:.3}",
                maa.im,
                crandall.im
            );
            // Perforate constant must sit in Maa's rated band here.
            let x = panel.perforate_constant(f);
            assert!((1.0..=12.0).contains(&x), "x={x} at f={f}");
        }
    }

    #[test]
    fn test_published_specimen_absorption_peaks() {
        // Specimen family of Maa (1987) Fig. 5, reproduced in Sakagami
        // et al. (ICSV14): pitch 3.5 mm, t = 0.4 mm, cavity D = 50 mm,
        // hole diameter as parameter. Published absorption curves show
        // the d = 0.4 mm design peaking near α ≈ 0.9 below ~1 kHz with
        // smaller/larger holes peaking lower. Bands are set wide
        // (±20 % frequency, ±0.15 α) for figure-reading uncertainty;
        // the sharp quantitative gate is the Crandall cross-check above.
        let absorber = |d: f64| MicroperforatedAbsorber {
            panel: specimen_panel(d),
            cavity_depth: 50e-3,
        };
        let (f04, a04) = absorber(0.4e-3)
            .first_absorption_peak(100.0, 2000.0)
            .expect("d=0.4 mm peak");
        assert!(
            (620.0..=980.0).contains(&f04),
            "d=0.4 mm peak at {f04:.0} Hz"
        );
        assert!((0.72..=1.0).contains(&a04), "d=0.4 mm α_peak = {a04:.3}");

        let (_, a02) = absorber(0.2e-3)
            .first_absorption_peak(100.0, 2000.0)
            .expect("d=0.2 mm peak");
        let (_, a06) = absorber(0.6e-3)
            .first_absorption_peak(100.0, 2000.0)
            .expect("d=0.6 mm peak");
        assert!(
            a02 < a04 && a06 < a04,
            "ordering: {a02:.3}, {a04:.3}, {a06:.3}"
        );
        assert!(
            a02 < 0.65 && a06 < 0.60,
            "off-design peaks: {a02:.3}, {a06:.3}"
        );
    }

    #[test]
    fn test_absorption_passivity_across_band() {
        let absorber = MicroperforatedAbsorber {
            panel: specimen_panel(0.4e-3),
            cavity_depth: 50e-3,
        };
        for f in [50.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] {
            let alpha = absorber.absorption_coefficient(f);
            assert!(
                (0.0..=1.0).contains(&alpha),
                "α({f}) = {alpha} outside [0,1]"
            );
            let z_t = absorber.panel.transfer_impedance(f);
            assert!(z_t.re > 0.0, "Re(Z_t) = {} at {f}", z_t.re);
            let alpha_c = absorber.panel.transfer_impedance_crandall(f);
            assert!(alpha_c.re > 0.0, "Re(Z_crandall) = {} at {f}", alpha_c.re);
        }
        // DC limit: cavity stiffness → rigid wall, absorption → 0.
        assert!(absorber.absorption_coefficient(20.0) < 0.02);
    }

    #[test]
    fn test_porous_filled_cavity_broadens_absorption() {
        let absorber = MicroperforatedAbsorber {
            panel: specimen_panel(0.4e-3),
            cavity_depth: 50e-3,
        };
        let fill = JohnsonChampouxAllard::new(20_000.0, 0.98, 1.0, 8.7e-5, 8.7e-5);
        // Independent TMM probe: at 400 Hz the fill raises α from
        // ≈0.28 (empty) to ≈0.75; keep a decisive margin.
        let empty = absorber.absorption_coefficient(400.0);
        let filled = absorber.absorption_coefficient_porous_backed(&fill, 400.0);
        assert!(
            filled > empty + 0.25,
            "400 Hz: empty {empty:.3}, filled {filled:.3}"
        );
        for f in [125.0, 500.0, 2000.0] {
            let a = absorber.absorption_coefficient_porous_backed(&fill, f);
            assert!((0.0..=1.0).contains(&a), "filled α({f}) = {a}");
        }
    }

    #[test]
    fn test_robin_coefficient_matches_surface_impedance() {
        let absorber = MicroperforatedAbsorber {
            panel: specimen_panel(0.4e-3),
            cavity_depth: 50e-3,
        };
        let f = 800.0;
        let alpha = absorber.robin_coefficient(f);
        // Recover Z_s from α = −jkρc/Z_s and compare with the model.
        let rho = absorber.panel.fluid.density;
        let c = absorber.panel.fluid.speed_of_sound;
        let k = 2.0 * PI * f / c;
        let z_recovered = Complex64::new(0.0, -k * rho * c) / alpha;
        let z_model = absorber.surface_impedance(f);
        let rel = (z_recovered - z_model).norm() / z_model.norm();
        assert!(rel < 1e-12, "Robin round-trip rel err {rel:.2e}");
    }

    #[test]
    fn test_fok_factor_limits() {
        assert!((fok_interaction_factor(0.0) - 1.0).abs() < 1e-15);
        let psi_1pct = fok_interaction_factor(0.01);
        assert!(
            (0.80..0.90).contains(&psi_1pct),
            "ψ(1%) = {psi_1pct:.3}, expected ≈0.85"
        );
    }
}
