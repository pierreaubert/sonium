//! Acoustic Biot poroelasticity: material model, rigid/limp reductions, dispersion.
//!
//! This module starts the volume poroelastic capability for air-saturated
//! absorbers (foams, felts, fibrous blankets) on top of the JCA/JCAL
//! equivalent-fluid laws in [`super::impedance`]. What is implemented:
//!
//! - **Data model** ([`BiotAcousticMaterial`]): JCA or JCAL pore-fluid
//!   parameters, frame bulk density `ρ₁`, drained frame moduli
//!   (`K_b`, `N`) with structural loss factor, and a [`FrameModel`].
//! - **Rigid-frame reduction**: the frame is motionless; propagation is
//!   the JCA/JCAL equivalent fluid (`ρ_eq`, `K_eq`) in the volume.
//! - **Limp-frame reduction** (Panneton–Atalla): the frame has mass but
//!   no stiffness, giving the corrected density
//!   `ρ_limp = (m·ρ_eq − ρ₀²)/(ρ_eq + m − 2ρ₀)`, `m = ρ₁ + φρ₀`
//!   (Bécot & Jaouen's form, algebraically identical). This is the
//!   right model for light fibrous materials whose frame is dragged by
//!   the pore air, and it is what the volume FEM path solves first.
//! - **Volume FEM coefficients**: both reductions are equivalent fluids,
//!   so [`BiotAcousticMaterial::prebaked_coefficients`] feeds the
//!   existing [`PrebakedAssembler<2>`](crate::assembly::PrebakedAssembler)
//!   exactly like the viscothermal model (`A = (1/ρ_eq)K − (ω²/K_eq)M`
//!   per frequency, no re-assembly across a sweep).
//! - **Biot coefficient layer + dispersion**
//!   ([`BiotAcousticMaterial::biot_coefficients`],
//!   [`compressional_wavenumbers`](BiotAcousticMaterial::compressional_wavenumbers),
//!   [`shear_wavenumber`](BiotAcousticMaterial::shear_wavenumber)):
//!   the `P, Q, R, N` and dynamic-density coefficients of the full
//!   u–p/u–u Biot system (rigid-grain simplification `K_s → ∞`,
//!   standard for air-saturated acoustical materials), and the three
//!   bulk waves they imply. In the zero-stiffness limit the surviving
//!   compressional root reproduces the limp equivalent-fluid
//!   wavenumber exactly, which the tests pin.
//! - **SEA-consumable damping outputs** ([`DampingReport`]): viscous
//!   and thermal dissipation coefficients, attenuation, and a
//!   rigid-backed-layer damping loss factor — the quantities a future
//!   statistical-energy (SEA/TPA) layer consumes per subsystem.
//!
//! - **Mixed displacement–pressure (u–p) FEM for an elastic frame**
//!   ([`assemble_biot_up_system`]): the Atalla/Bécot–Jaouen system
//!   `∇·σ^s(u) + ω²ρ̃u + γ̃∇p = 0`,
//!   `∇·(∇p/ρ_eq) + (ω²/K_eq)p − ω²γ̃∇·u = 0` with
//!   `ρ̃ = ρ₁ + φρ₀ − ρ₀²/ρ_eq` and `γ̃ = ρ₀/ρ_eq − 1`, assembled as a
//!   checked `MixedSystem` over (`VectorH1Space`, `H1Space`). Setting
//!   the drained moduli to zero recovers limp dynamics; stiff frames
//!   recover the rigid reduction. Boundary/interface conditions are
//!   the caller's (Dirichlet/traction via the usual machinery): the
//!   natural frame traction of the weak form is `σ^s·n + γ̃p·n`, so an
//!   air-exposed face with imposed pore pressure `p` takes the load
//!   `(σ^s·n + γ̃p·n)` with `σ^s·n = −p_air·n + (1−φ)p·n`.
//!
//! - **Anisotropic frame moduli + multilayer trim**
//!   ([`FrameElasticity`], [`assemble_biot_up_multilayer`]):
//!   isotropic/orthotropic/general-Voigt drained stiffness in the
//!   frame block, and monolithic marker-routed layer stacks with
//!   corrective interface facets enforcing physical total-traction
//!   and volume-flux continuity across layers.
//!
//! - **Non-porous trim layers + higher-order facets**
//!   ([`assemble_biot_trim_stack`]): air gaps and impervious elastic
//!   panels as stack layers (unsupported field DOFs pinned by the
//!   driver), microperforated sheets as transfer-impedance interfaces
//!   with duplicated pressure DOFs, and facet corrections integrated
//!   by tabulation quadrature at any degree pairing (P2/P1
//!   Taylor–Hood included).
//!
//! Measured-data validation: equivalent-fluid and elastic-frame
//! absorption are checked against held-out thicknesses of the open
//! FOAM-02 impedance-tube dataset (Zenodo 15407780) in
//! `test_foam02_*` below; see `crates/sonium-qa/goldens/foam02/`.
//!
//! # References
//!
//! - Biot, M. A. (1956), "Theory of propagation of elastic waves in a
//!   fluid-saturated porous solid", J. Acoust. Soc. Am. 28(2).
//! - Allard, J.-F. & Atalla, N. (2009), "Propagation of Sound in
//!   Porous Media" (2e), Ch. 5–7 (JCA/JCAL, limp model, Biot FEM).
//! - Panneton, R. & Atalla, N. (1997), limp-frame equivalent density;
//!   Bécot, F.-X. & Jaouen, L. (2013), "An alternative Biot's
//!   formulation…", J. Acoust. Soc. Am. 134(6) (equivalent form used
//!   for the algebraic cross-check).

use num_complex::Complex64;
use std::f64::consts::PI;

use crate::assembly::{MixedSystem, TripletMatrix, assemble_mixed_full_checked};
use crate::basis::PolynomialDegree;
use crate::forms::{BilinearForm, LocalMatrix};
use crate::mesh::{ElementType, Mesh};
use crate::spaces::{BasisTabulation, FunctionSpace, H1Space, SpaceValidationError, VectorH1Space};
use std::collections::HashMap;

use super::impedance::{JohnsonChampouxAllard, JohnsonChampouxAllardLafarge};
use super::viscothermal::FluidProperties;

/// Which equivalent-fluid pore law supplies `ρ_eq(ω)` and `K_eq(ω)`.
#[derive(Debug, Clone, Copy)]
pub enum PorousFluidModel {
    /// Five-parameter Johnson–Champoux–Allard.
    Jca(JohnsonChampouxAllard),
    /// Six-parameter Johnson–Champoux–Allard–Lafarge (adds `k′₀`).
    Jcal(JohnsonChampouxAllardLafarge),
}

impl PorousFluidModel {
    /// Open porosity `φ` of the material.
    pub fn porosity(&self) -> f64 {
        match self {
            Self::Jca(m) => m.porosity,
            Self::Jcal(m) => m.base.porosity,
        }
    }

    /// Rigid-frame complex effective density \[kg/m³\].
    pub fn rigid_effective_density(&self, f: f64, rho0: f64) -> Complex64 {
        match self {
            Self::Jca(m) => m.effective_density(f, rho0),
            Self::Jcal(m) => m.effective_density(f, rho0),
        }
    }

    /// Complex effective bulk modulus \[Pa\] (frame-model independent).
    pub fn effective_bulk_modulus(&self, f: f64, rho0: f64, c0: f64) -> Complex64 {
        match self {
            Self::Jca(m) => m.effective_bulk_modulus(f, rho0, c0),
            Self::Jcal(m) => m.effective_bulk_modulus(f, rho0, c0),
        }
    }
}

/// Frame behaviour assumed by the equivalent-fluid reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameModel {
    /// Motionless skeleton (heavy or bonded frame): plain JCA/JCAL fluid.
    Rigid,
    /// Mass-only skeleton (light fibrous frame dragged by the pore air):
    /// Panneton–Atalla limp density with the same bulk modulus.
    Limp,
}

/// Drained frame elasticity of a poroelastic material.
///
/// All variants produce a Voigt stiffness matrix in the order
/// `[xx, yy, zz, γyz, γxz, γxy]` used by the frame block of the
/// (u,p) system. Fibrous/foam frames are typically transversely
/// isotropic at best (felts are much softer through-thickness), so
/// isotropic drained moduli are the exception, not the rule.
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "configuration value copied rarely; the general Voigt matrix is plain data by design"
)]
pub enum FrameElasticity {
    /// Isotropic drained frame: bulk modulus `K_b` and shear `N` \[Pa\].
    Isotropic {
        /// Drained bulk modulus `K_b` \[Pa\].
        bulk: f64,
        /// Drained shear modulus `N` \[Pa\].
        shear: f64,
    },
    /// Orthotropic drained frame from engineering constants.
    ///
    /// `young` is `(E_x, E_y, E_z)` \[Pa\]; `poisson` is
    /// `(ν_xy, ν_yz, ν_zx)` with `ν_ij` the transverse strain in `j`
    /// per unit axial strain in `i` under uniaxial stress in `i`;
    /// `shear` is `(G_yz, G_xz, G_xy)` \[Pa\] matching the Voigt shear
    /// order above.
    Orthotropic {
        /// Young's moduli `(E_x, E_y, E_z)` \[Pa\].
        young: [f64; 3],
        /// Poisson ratios `(ν_xy, ν_yz, ν_zx)`.
        poisson: [f64; 3],
        /// Shear moduli `(G_yz, G_xz, G_xy)` \[Pa\].
        shear: [f64; 3],
    },
    /// General (possibly anisotropic) Voigt stiffness \[Pa\], row-major.
    ///
    /// Must be symmetric; index order `[xx, yy, zz, γyz, γxz, γxy]`.
    Voigt([[f64; 6]; 6]),
}

impl FrameElasticity {
    /// Isotropic drained frame from bulk and shear moduli `[Pa]`.
    pub fn isotropic(bulk: f64, shear: f64) -> Self {
        Self::Isotropic { bulk, shear }
    }

    /// Voigt stiffness matrix `[xx, yy, zz, γyz, γxz, γxy]` \[Pa\].
    ///
    /// # Panics
    ///
    /// Panics if an orthotropic parameterization is unstable
    /// (non-positive Young's/shear modulus or singular compliance).
    pub fn voigt_matrix(&self) -> [[f64; 6]; 6] {
        match *self {
            Self::Isotropic { bulk, shear } => {
                let lambda = bulk - 2.0 * shear / 3.0;
                let d = lambda + 2.0 * shear;
                [
                    [d, lambda, lambda, 0.0, 0.0, 0.0],
                    [lambda, d, lambda, 0.0, 0.0, 0.0],
                    [lambda, lambda, d, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, shear, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, shear, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, shear],
                ]
            }
            Self::Orthotropic {
                young,
                poisson,
                shear,
            } => orthotropic_voigt(young, poisson, shear),
            Self::Voigt(c) => c,
        }
    }

    /// Voigt-average bulk modulus `(Σ normal block)/9` \[Pa\].
    ///
    /// This is the scalar `K_b` entering the Biot `P/Q/R`
    /// coefficients and dispersion, which are isotropic constructs;
    /// for anisotropic frames they are orientation averages (the
    /// (u,p) FEM uses the full Voigt matrix).
    pub fn bulk_modulus(&self) -> f64 {
        match *self {
            Self::Isotropic { bulk, .. } => bulk,
            _ => {
                let c = self.voigt_matrix();
                (c[0][0] + c[1][1] + c[2][2] + 2.0 * (c[0][1] + c[0][2] + c[1][2])) / 9.0
            }
        }
    }

    /// Mean shear modulus `(G_yz + G_xz + G_xy)/3` \[Pa\] (dispersion scalar).
    pub fn shear_modulus(&self) -> f64 {
        match *self {
            Self::Isotropic { shear, .. } => shear,
            _ => {
                let c = self.voigt_matrix();
                (c[3][3] + c[4][4] + c[5][5]) / 3.0
            }
        }
    }

    /// Longitudinal (constrained) modulus `C[axis][axis]` \[Pa\], axis 0/1/2.
    pub fn longitudinal_modulus(&self, axis: usize) -> f64 {
        self.voigt_matrix()[axis][axis]
    }

    /// Whether every drained modulus vanishes (limp dynamics in (u,p)).
    pub fn is_zero(&self) -> bool {
        self.voigt_matrix().iter().flatten().all(|&v| v == 0.0)
    }
}

/// Orthotropic Voigt stiffness from engineering constants (compliance inverse).
fn orthotropic_voigt(young: [f64; 3], poisson: [f64; 3], shear: [f64; 3]) -> [[f64; 6]; 6] {
    let (ex, ey, ez) = (young[0], young[1], young[2]);
    let (nuxy, nuyz, nuzx) = (poisson[0], poisson[1], poisson[2]);
    assert!(
        ex > 0.0 && ey > 0.0 && ez > 0.0 && shear.iter().all(|&g| g > 0.0),
        "orthotropic moduli must be positive"
    );
    // Compliance normal block: S12 = −νxy/Ex, S23 = −νyz/Ey, S13 = −νzx/Ez.
    let s = [
        [1.0 / ex, -nuxy / ex, -nuzx / ez],
        [-nuxy / ex, 1.0 / ey, -nuyz / ey],
        [-nuzx / ez, -nuyz / ey, 1.0 / ez],
    ];
    let det = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
        - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
        + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
    assert!(
        det > 0.0,
        "orthotropic compliance must be positive definite (det = {det})"
    );
    let inv = [
        [
            (s[1][1] * s[2][2] - s[1][2] * s[2][1]) / det,
            (s[0][2] * s[2][1] - s[0][1] * s[2][2]) / det,
            (s[0][1] * s[1][2] - s[0][2] * s[1][1]) / det,
        ],
        [
            (s[1][2] * s[2][0] - s[1][0] * s[2][2]) / det,
            (s[0][0] * s[2][2] - s[0][2] * s[2][0]) / det,
            (s[0][2] * s[1][0] - s[0][0] * s[1][2]) / det,
        ],
        [
            (s[1][0] * s[2][1] - s[1][1] * s[2][0]) / det,
            (s[0][1] * s[2][0] - s[0][0] * s[2][1]) / det,
            (s[0][0] * s[1][1] - s[0][1] * s[1][0]) / det,
        ],
    ];
    let mut c = [[0.0; 6]; 6];
    for (i, row) in c.iter_mut().enumerate().take(3) {
        row[..3].copy_from_slice(&inv[i]);
    }
    c[3][3] = shear[0];
    c[4][4] = shear[1];
    c[5][5] = shear[2];
    c
}

/// Air-saturated poroelastic (Biot) material for volume acoustics.
#[derive(Debug, Clone)]
pub struct BiotAcousticMaterial {
    /// Pore-fluid equivalent-fluid law (JCA or JCAL parameters).
    pub fluid_model: PorousFluidModel,
    /// Rigid or limp frame reduction used by the volume solve path.
    pub frame: FrameModel,
    /// Frame bulk density `ρ₁` \[kg/m³\]: mass of the solid phase per
    /// unit total volume, in vacuo (e.g. ~10–60 for glass wool).
    pub frame_bulk_density: f64,
    /// Drained frame elasticity (dispersion/coefficients and the
    /// (u,p) solve; the rigid/limp reductions do not use it).
    pub frame_elasticity: FrameElasticity,
    /// Frame structural loss factor `η_s` (complex-modulus damping).
    pub frame_loss_factor: f64,
    /// Saturating fluid (air) properties.
    pub fluid: FluidProperties,
}

impl BiotAcousticMaterial {
    /// Create a material, checking the frame parameters are physical.
    ///
    /// # Panics
    ///
    /// Panics if `frame_bulk_density` or the loss factor is negative,
    /// or if an isotropic drained modulus is negative.
    pub fn new(
        fluid_model: PorousFluidModel,
        frame: FrameModel,
        frame_bulk_density: f64,
        frame_elasticity: FrameElasticity,
        frame_loss_factor: f64,
        fluid: FluidProperties,
    ) -> Self {
        assert!(
            frame_bulk_density >= 0.0,
            "frame bulk density must be non-negative"
        );
        if let FrameElasticity::Isotropic { bulk, shear } = frame_elasticity {
            assert!(
                bulk >= 0.0 && shear >= 0.0,
                "drained moduli must be non-negative"
            );
        }
        assert!(frame_loss_factor >= 0.0, "loss factor must be non-negative");
        Self {
            fluid_model,
            frame,
            frame_bulk_density,
            frame_elasticity,
            frame_loss_factor,
            fluid,
        }
    }

    /// Convenience constructor with an isotropic drained frame.
    pub fn isotropic(
        fluid_model: PorousFluidModel,
        frame: FrameModel,
        frame_bulk_density: f64,
        drained_bulk_modulus: f64,
        drained_shear_modulus: f64,
        frame_loss_factor: f64,
        fluid: FluidProperties,
    ) -> Self {
        Self::new(
            fluid_model,
            frame,
            frame_bulk_density,
            FrameElasticity::isotropic(drained_bulk_modulus, drained_shear_modulus),
            frame_loss_factor,
            fluid,
        )
    }

    /// Open porosity `φ`.
    pub fn porosity(&self) -> f64 {
        self.fluid_model.porosity()
    }

    /// Rigid-frame effective density `ρ_eq(f)` \[kg/m³\].
    pub fn rigid_effective_density(&self, f: f64) -> Complex64 {
        self.fluid_model
            .rigid_effective_density(f, self.fluid.density)
    }

    /// Effective bulk modulus `K_eq(f)` \[Pa\] (same for rigid and limp).
    pub fn effective_bulk_modulus(&self, f: f64) -> Complex64 {
        self.fluid_model
            .effective_bulk_modulus(f, self.fluid.density, self.fluid.speed_of_sound)
    }

    /// Effective density under the selected [`FrameModel`] \[kg/m³\].
    ///
    /// Limp (Panneton–Atalla): with `m = ρ₁ + φρ₀` and `R = ρ_eq`,
    /// `ρ_limp = (m·R − ρ₀²)/(R + m − 2ρ₀)`. The heavy-frame limit
    /// `ρ₁ → ∞` returns the rigid density; a massless frame gives the
    /// strongest inertial coupling correction.
    pub fn effective_density(&self, f: f64) -> Complex64 {
        let rigid = self.rigid_effective_density(f);
        match self.frame {
            FrameModel::Rigid => rigid,
            FrameModel::Limp => {
                let rho0 = self.fluid.density;
                let m = self.frame_bulk_density + self.porosity() * rho0;
                (m * rigid - rho0 * rho0) / (rigid + (m - 2.0 * rho0))
            }
        }
    }

    /// Complex wavenumber `k_c = ω√(ρ_eq/K_eq)` \[1/m\] (`Im > 0`: attenuation).
    pub fn complex_wavenumber(&self, f: f64) -> Complex64 {
        let omega = 2.0 * PI * f;
        omega * (self.effective_density(f) / self.effective_bulk_modulus(f)).sqrt()
    }

    /// Characteristic impedance `Z_c = √(ρ_eq·K_eq)` \[Pa·s/m\].
    pub fn characteristic_impedance(&self, f: f64) -> Complex64 {
        (self.effective_density(f) * self.effective_bulk_modulus(f)).sqrt()
    }

    /// Coefficients `[1/ρ_eq, −ω²/K_eq]` for the volume Helmholtz system.
    ///
    /// Drop-in counterpart of
    /// [`EquivalentFluid::prebaked_coefficients`](super::EquivalentFluid::prebaked_coefficients):
    /// assemble once per frequency with
    /// [`PrebakedAssembler::assemble_complex`](crate::assembly::PrebakedAssembler::assemble_complex).
    pub fn prebaked_coefficients(&self, omega: f64) -> [Complex64; 2] {
        let f = omega / (2.0 * PI);
        let inv_rho = Complex64::new(1.0, 0.0) / self.effective_density(f);
        let omega_sq_over_k = Complex64::new(omega * omega, 0.0) / self.effective_bulk_modulus(f);
        [inv_rho, -omega_sq_over_k]
    }

    /// Surface impedance of a rigid-backed layer \[Pa·s/m\] (transfer matrix).
    ///
    /// `Z_s = j·Z_c·cot(k_c·L)` in the crate `e^{−jωt}` convention —
    /// the analytic reference for the impedance-tube FEM validation.
    pub fn surface_impedance_rigid_backed(&self, f: f64, thickness: f64) -> Complex64 {
        let z_c = self.characteristic_impedance(f);
        let k_c = self.complex_wavenumber(f);
        let j = Complex64::new(0.0, 1.0);
        j * z_c * complex_cot(k_c * thickness)
    }

    /// Normal-incidence absorption of a rigid-backed layer.
    pub fn absorption_coefficient(&self, f: f64, thickness: f64) -> f64 {
        let rho_c = self.fluid.density * self.fluid.speed_of_sound;
        let z = self.surface_impedance_rigid_backed(f, thickness) / rho_c;
        1.0 - ((z - 1.0) / (z + 1.0)).norm_sqr()
    }

    // -- Biot coefficient layer ------------------------------------------

    /// Dynamic tortuosity `α̃(ω) = φ·ρ_eq,rigid/ρ₀` (Johnson).
    pub fn dynamic_tortuosity(&self, f: f64) -> Complex64 {
        self.porosity() * self.rigid_effective_density(f) / self.fluid.density
    }

    /// Coefficients of the Biot u–u system at frequency `f` \[Hz\].
    ///
    /// Rigid-grain simplification (`K_s → ∞`): with intrinsic fluid
    /// bulk modulus `K_f = φ·K_eq`,
    /// `P = (1−φ)²K_f/φ + K_b* + 4N*/3`, `Q = (1−φ)K_f`, `R = φK_f`,
    /// where `*` applies the frame loss factor, `K* = K(1 − jη_s)`
    /// (passive under `e^{−jωt}`). Dynamic densities follow Johnson:
    /// `ρ₂₂ = φρ₀α̃`, `ρ₁₂ = −φρ₀(α̃−1)`, `ρ₁₁ = ρ₁ + φρ₀(α̃−1)`, so
    /// that `ρ₁₁ + 2ρ₁₂ + ρ₂₂ = ρ₁ + φρ₀` (total bulk density).
    pub fn biot_coefficients(&self, f: f64) -> BiotCoefficients {
        let phi = self.porosity();
        let rho0 = self.fluid.density;
        let k_f = phi * self.effective_bulk_modulus(f);
        let loss = Complex64::new(1.0, -self.frame_loss_factor);
        let k_b = loss * self.frame_elasticity.bulk_modulus();
        let n_shear = loss * self.frame_elasticity.shear_modulus();
        let alpha = self.dynamic_tortuosity(f);
        let alpha_m1 = alpha - 1.0;
        BiotCoefficients {
            p: (1.0 - phi).powi(2) * k_f / phi + k_b + 4.0 * n_shear / 3.0,
            q: (1.0 - phi) * k_f,
            r: phi * k_f,
            n_shear,
            rho11: self.frame_bulk_density + phi * rho0 * alpha_m1,
            rho12: -phi * rho0 * alpha_m1,
            rho22: phi * rho0 * alpha,
            dynamic_tortuosity: alpha,
        }
    }

    /// The two Biot compressional wavenumbers `[k_fast, k_slow]` \[1/m\].
    ///
    /// Roots of `(PR−Q²)k⁴ − ω²(Pρ₂₂ + Rρ₁₁ − 2Qρ₁₂)k² +
    /// ω⁴(ρ₁₁ρ₂₂ − ρ₁₂²) = 0`, each mapped to the passive branch
    /// (`Im(k) ≥ 0`) and sorted by phase speed (fast wave first). With
    /// zero drained stiffness (`K_b = N = 0`), `PR − Q² = 0` and the
    /// finite root is returned in both slots — it equals the limp
    /// equivalent-fluid wavenumber.
    pub fn compressional_wavenumbers(&self, f: f64) -> [Complex64; 2] {
        let c = self.biot_coefficients(f);
        let omega = 2.0 * PI * f;
        let a = c.p * c.r - c.q * c.q;
        let b = -omega * omega * (c.p * c.rho22 + c.r * c.rho11 - 2.0 * c.q * c.rho12);
        let d = omega.powi(4) * (c.rho11 * c.rho22 - c.rho12 * c.rho12);
        // Degenerate (limp) limit: PR − Q² = 0 exactly when the drained
        // stiffness vanishes, and evaluating it cancels two O(PR)
        // products, so detect it relatively (1e-12 of |PR|). Near-limp
        // frames fall in the same branch, which is their physical limit.
        let k2 = if a.norm() <= 1e-12 * (c.p * c.r).norm() {
            let single = -d / b;
            [single, single]
        } else {
            let disc = (b * b - 4.0 * a * d).sqrt();
            [(-b - disc) / (2.0 * a), (-b + disc) / (2.0 * a)]
        };
        let mut ks = [passive_sqrt(k2[0]), passive_sqrt(k2[1])];
        // Fast wave = smaller |Re(k)| (higher phase speed) first.
        if ks[0].re.abs() > ks[1].re.abs() {
            ks.swap(0, 1);
        }
        ks
    }

    /// Biot shear wavenumber `k_s` \[1/m\] (passive branch).
    ///
    /// `k_s² = ω²·(ρ₁₁ρ₂₂ − ρ₁₂²)/(N·ρ₂₂)`; returns `0` if the frame
    /// has no shear stiffness (`N = 0`: no shear wave in the limp limit).
    pub fn shear_wavenumber(&self, f: f64) -> Complex64 {
        if self.frame_elasticity.shear_modulus() == 0.0 {
            return Complex64::new(0.0, 0.0);
        }
        let c = self.biot_coefficients(f);
        let omega = 2.0 * PI * f;
        let k2 = omega * omega * (c.rho11 * c.rho22 - c.rho12 * c.rho12) / (c.n_shear * c.rho22);
        passive_sqrt(k2)
    }

    // -- Mixed (u,p) elastic-frame coefficients --------------------------

    /// Coefficients of the mixed displacement–pressure (u–p) system.
    ///
    /// Derived by eliminating the fluid displacement from the Biot
    /// u–u system (see [`biot_coefficients`](Self::biot_coefficients)):
    /// with `R = ρ_eq` the rigid-frame density,
    /// `ρ̃ = ρ₁ + φρ₀ − ρ₀²/R` (frame-equation density) and
    /// `γ̃ = ρ₀/R − 1` (coupling factor). Eliminating `u` in the
    /// zero-stiffness case returns `1/ρ_limp = 1/R + γ̃²/ρ̃`, the
    /// Panneton–Atalla limp density used by
    /// [`effective_density`](Self::effective_density) — the two paths
    /// are pinned together by tests.
    pub fn up_coefficients(&self, f: f64) -> BiotUpCoefficients {
        let rho0 = self.fluid.density;
        let rho_eq = self.rigid_effective_density(f);
        let loss = Complex64::new(1.0, -self.frame_loss_factor);
        let real_voigt = self.frame_elasticity.voigt_matrix();
        let mut frame_voigt = [[Complex64::new(0.0, 0.0); 6]; 6];
        for (row, out) in real_voigt.iter().zip(frame_voigt.iter_mut()) {
            for (value, slot) in row.iter().zip(out.iter_mut()) {
                *slot = loss * value;
            }
        }
        BiotUpCoefficients {
            rho_tilde: self.frame_bulk_density + self.porosity() * rho0 - rho0 * rho0 / rho_eq,
            gamma_tilde: rho0 / rho_eq - 1.0,
            rho_eq,
            k_eq: self.effective_bulk_modulus(f),
            frame_voigt,
        }
    }

    // -- Damping / SEA outputs -------------------------------------------

    /// Viscous/thermal dissipation coefficients at angular frequency `ω`.
    ///
    /// The time-averaged dissipated power density of the equivalent
    /// fluid is `D = viscous·|v|² + thermal·|p|²` for peak phasors
    /// (`v` = macroscopic particle velocity):
    /// `viscous = (ω/2)·Im(ρ_eq)`, `thermal = (ω/2)·Im(1/K_eq)`
    /// (both positive for a passive material under `e^{−jωt}`).
    pub fn dissipation_coefficients(&self, omega: f64) -> DissipationCoefficients {
        let f = omega / (2.0 * PI);
        DissipationCoefficients {
            viscous: 0.5 * omega * self.effective_density(f).im,
            thermal: 0.5 * omega * (1.0 / self.effective_bulk_modulus(f)).im,
        }
    }

    /// Damping summary consumed by SEA/TPA-style energy bookkeeping.
    ///
    /// If `layer_thickness` is given, `layer_loss_factor` reports
    /// `η = P_diss/(ω·E_stored)` of a rigid-backed layer under its
    /// exact standing-wave field, with stored-energy density
    /// `(1/4)|p|²/Re(K_eq) + (1/4)Re(ρ_eq)|v|²` (lossless-equivalent
    /// convention, the usual SEA practice for equivalent fluids).
    pub fn damping_report(&self, f: f64, layer_thickness: Option<f64>) -> DampingReport {
        let omega = 2.0 * PI * f;
        let k_c = self.complex_wavenumber(f);
        let diss = self.dissipation_coefficients(omega);
        DampingReport {
            frequency_hz: f,
            attenuation_np_per_m: k_c.im,
            phase_speed_m_per_s: omega / k_c.re,
            viscous_dissipation_coeff: diss.viscous,
            thermal_dissipation_coeff: diss.thermal,
            absorption: layer_thickness.map(|l| self.absorption_coefficient(f, l)),
            layer_loss_factor: layer_thickness.map(|l| self.layer_loss_factor(f, l)),
        }
    }

    /// Damping loss factor of a rigid-backed layer (see [`Self::damping_report`]).
    fn layer_loss_factor(&self, f: f64, thickness: f64) -> f64 {
        let omega = 2.0 * PI * f;
        let k_c = self.complex_wavenumber(f);
        let rho_eq = self.effective_density(f);
        let k_eq = self.effective_bulk_modulus(f);
        let diss = self.dissipation_coefficients(omega);
        // Standing-wave field with unit surface pressure:
        // p(x) = cos(k_c(L−x))/cos(k_c L), x from the exposed face.
        let denom = complex_cos(k_c * thickness);
        let field = |x: f64| -> (f64, f64) {
            let p = complex_cos(k_c * (thickness - x)) / denom;
            // |v|² from v = −(∇p)/(−jωρ_eq): magnitude only is needed.
            let dp_dx = k_c * complex_sin(k_c * (thickness - x)) / denom;
            let v2 = dp_dx.norm_sqr() / (omega * omega * rho_eq.norm_sqr());
            (p.norm_sqr(), v2)
        };
        // Simpson integration over the layer (200 panels).
        let n = 200usize;
        let h = thickness / n as f64;
        let (mut p_int, mut v_int) = (0.0, 0.0);
        for i in 0..=n {
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let (p2, v2) = field(i as f64 * h);
            p_int += w * p2;
            v_int += w * v2;
        }
        p_int *= h / 3.0;
        v_int *= h / 3.0;
        let p_diss = diss.viscous * v_int + diss.thermal * p_int;
        let e_stored = 0.25 * (p_int / k_eq.re + rho_eq.re * v_int);
        if e_stored <= 0.0 {
            return 0.0;
        }
        p_diss / (omega * e_stored)
    }
}

/// Coefficients of the Biot u–u system (see [`BiotAcousticMaterial::biot_coefficients`]).
#[derive(Debug, Clone, Copy)]
pub struct BiotCoefficients {
    /// Compressional modulus `P` \[Pa\] (complex via `K_f(ω)` and frame loss).
    pub p: Complex64,
    /// Coupling modulus `Q` \[Pa\].
    pub q: Complex64,
    /// Fluid modulus `R = φ·K_f` \[Pa\].
    pub r: Complex64,
    /// Frame shear modulus `N*` \[Pa\] (loss factor applied).
    pub n_shear: Complex64,
    /// Dynamic densities `ρ₁₁, ρ₁₂, ρ₂₂` \[kg/m³\].
    pub rho11: Complex64,
    /// Dynamic coupling density `ρ₁₂` \[kg/m³\] (negative real trend).
    pub rho12: Complex64,
    /// Dynamic fluid density `ρ₂₂` \[kg/m³\].
    pub rho22: Complex64,
    /// Dynamic tortuosity `α̃(ω)` behind the densities.
    pub dynamic_tortuosity: Complex64,
}

/// Split dissipation coefficients (see [`BiotAcousticMaterial::dissipation_coefficients`]).
#[derive(Debug, Clone, Copy)]
pub struct DissipationCoefficients {
    /// Multiply by `|v|²` (macroscopic velocity, peak phasor) → W/m³.
    pub viscous: f64,
    /// Multiply by `|p|²` (peak phasor) → W/m³.
    pub thermal: f64,
}

/// SEA-consumable damping summary at one frequency.
#[derive(Debug, Clone, Copy)]
pub struct DampingReport {
    /// Frequency \[Hz\].
    pub frequency_hz: f64,
    /// Attenuation constant `Im(k_c)` \[Np/m\].
    pub attenuation_np_per_m: f64,
    /// Phase speed `ω/Re(k_c)` \[m/s\].
    pub phase_speed_m_per_s: f64,
    /// Viscous dissipation coefficient (×|v|² → W/m³).
    pub viscous_dissipation_coeff: f64,
    /// Thermal dissipation coefficient (×|p|² → W/m³).
    pub thermal_dissipation_coeff: f64,
    /// Rigid-backed layer absorption, if a thickness was supplied.
    pub absorption: Option<f64>,
    /// Rigid-backed layer damping loss factor `η`, if supplied.
    pub layer_loss_factor: Option<f64>,
}

/// Coefficients of the mixed (u,p) Biot system at one frequency.
#[derive(Debug, Clone, Copy)]
pub struct BiotUpCoefficients {
    /// Frame-equation density `ρ̃ = ρ₁ + φρ₀ − ρ₀²/ρ_eq` \[kg/m³\].
    pub rho_tilde: Complex64,
    /// Coupling factor `γ̃ = ρ₀/ρ_eq − 1` (dimensionless, complex).
    pub gamma_tilde: Complex64,
    /// Rigid-frame effective density `ρ_eq` \[kg/m³\].
    pub rho_eq: Complex64,
    /// Effective bulk modulus `K_eq` \[Pa\].
    pub k_eq: Complex64,
    /// Drained frame Voigt stiffness with loss factor applied \[Pa\].
    ///
    /// Index order `[xx, yy, zz, γyz, γxz, γxy]` (see [`FrameElasticity`]).
    pub frame_voigt: [[Complex64; 6]; 6],
}

// ---------------------------------------------------------------------------
// Mixed (u,p) elastic-frame FEM
// ---------------------------------------------------------------------------

/// Assemble the frequency-domain Biot (u,p) mixed system at `omega`.
///
/// Unknowns are frame displacement `u` ([`VectorH1Space`]) and pore
/// pressure `p` ([`H1Space`]); the returned [`MixedSystem`] has the
/// displacement space first. The weak form is
///
/// ```text
/// ∫ ε(v):C*:ε(u) − ω²ρ̃∫v·u + γ̃∫(∇·v)p = ∮v·t̄
/// ∫ (1/ρ_eq)∇q·∇p − (ω²/K_eq)∫qp + ω²γ̃∫q(∇·u) = ∮q·(1/ρ_eq)∂p/∂n
/// ```
///
/// with `t̄ = σ^s·n + γ̃p·n` the natural frame traction (see module
/// docs for the air-exposed-face load). Two-dimensional assembly is
/// plane strain. Taylor–Hood pairing (P2 displacement / P1 pressure)
/// is recommended for near-incompressible frames; equal-order P1/P1
/// is serviceable for the compressible pore fluids handled here.
///
/// The material's [`FrameModel`] does not affect this system: the
/// drained moduli are used as given (`0` reproduces limp dynamics).
/// Assembly is checked (typed error on singular elements at any mesh
/// scale, per the A3 contract).
///
/// # Errors
///
/// Returns [`SpaceValidationError`] if a space does not fit the mesh
/// or an element Jacobian is singular.
pub fn assemble_biot_up_system(
    material: &BiotAcousticMaterial,
    mesh: &Mesh,
    displacement_degree: PolynomialDegree,
    pressure_degree: PolynomialDegree,
    omega: f64,
) -> Result<MixedSystem<Complex64>, SpaceValidationError> {
    let f = omega / (2.0 * PI);
    let c = material.up_coefficients(f);
    let dim = mesh.dimension;
    let u_space = VectorH1Space::new(displacement_degree, dim);
    let p_space = H1Space::new(pressure_degree);
    let quad = crate::quadrature::required_order_for_stiffness(
        displacement_degree.degree().max(pressure_degree.degree()),
    );
    let frame_form = FrameDynamicForm {
        voigt: c.frame_voigt,
        mass_coeff: -omega * omega * c.rho_tilde,
    };
    let coupling_up = DivergenceTestCouplingForm {
        coeff: c.gamma_tilde,
    };
    let coupling_pu = DivergenceTrialCouplingForm {
        coeff: omega * omega * c.gamma_tilde,
    };
    let fluid_form = EquivalentFluidHelmholtzForm {
        stiffness_coeff: 1.0 / c.rho_eq,
        mass_coeff: -omega * omega / c.k_eq,
    };
    assemble_mixed_full_checked(
        &frame_form,
        &coupling_up,
        &coupling_pu,
        &fluid_form,
        &u_space,
        &p_space,
        mesh,
        quad,
    )
}

/// Failure modes of the multilayer trim assembly drivers.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BiotMultilayerError {
    /// A function space does not fit the mesh or a Jacobian is singular.
    #[error("space validation failed: {0}")]
    Space(String),
    /// An element's cell marker has no layer material registered.
    #[error("element {element_index} has unmapped layer marker {marker}")]
    MissingLayer {
        /// Index of the offending element.
        element_index: usize,
        /// Its cell marker.
        marker: i32,
    },
    /// Interface facets are implemented for simplex (tri/tet) meshes.
    #[error("element {element_index} has unsupported type {element_type:?} for trim interfaces")]
    UnsupportedElement {
        /// Index of the offending element.
        element_index: usize,
        /// Its element type.
        element_type: ElementType,
    },
    /// An MPP interface was declared against a non-fluid-carrying layer.
    #[error("MPP interface between markers {marker_a} and {marker_b} needs fluid-carrying layers")]
    UnsupportedMppPair {
        /// First marker of the declared pair.
        marker_a: i32,
        /// Second marker of the declared pair.
        marker_b: i32,
    },
}

impl From<SpaceValidationError> for BiotMultilayerError {
    fn from(error: SpaceValidationError) -> Self {
        Self::Space(error.to_string())
    }
}

/// One layer of a trim stack (see [`assemble_biot_trim_stack`]).
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "configuration value built once per stack; variants stay plain data"
)]
pub enum TrimLayer<'a> {
    /// Air-saturated poroelastic layer (full Biot (u,p) behaviour).
    Poroelastic(&'a BiotAcousticMaterial),
    /// Air gap: pure acoustic fluid, no frame.
    ///
    /// Frame-displacement DOFs supported only by air elements are
    /// pinned by the driver; interface frame DOFs belong to the
    /// neighbouring frame.
    Air(FluidProperties),
    /// Impervious elastic panel: frame only, no pore fluid.
    ///
    /// Pressure DOFs supported only by panel elements are pinned by
    /// the driver.
    Panel {
        /// Panel material density \[kg/m³\].
        density: f64,
        /// Panel (drained, in-vacuo) elasticity.
        elasticity: FrameElasticity,
        /// Structural loss factor.
        loss_factor: f64,
    },
}

/// Microperforated sheet declared on the interface between two layer markers.
///
/// The sheet is massless and bonded to any adjacent frame (its in-plane
/// motion follows the frame displacement DOFs); acoustically it is the
/// transfer impedance of [`MicroperforatedPanel`] between duplicated
/// pressure DOFs on the two sides.
#[derive(Debug, Clone, Copy)]
pub struct MppInterface<'a> {
    /// Marker on the front (`p` kept) side of the sheet.
    pub marker_a: i32,
    /// Marker on the back (duplicated-`p`) side of the sheet.
    pub marker_b: i32,
    /// The microperforated panel (Maa transfer impedance is used).
    pub panel: &'a super::microperforated::MicroperforatedPanel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Poro,
    Air,
    Panel,
}

/// Per-layer interface data: coupling factor and porosity seen by facet terms.
#[derive(Debug, Clone, Copy)]
struct LayerSide {
    kind: LayerKind,
    gamma: Complex64,
    phi: f64,
}

/// Assemble a monolithic multilayer trim stack at `omega`.
///
/// Layers are selected per element by cell marker from `layers`; all
/// layers share the conforming displacement/pressure DOFs except at
/// declared [`MppInterface`] facets, where pressure DOFs on the
/// `marker_b` side are duplicated and coupled through the sheet
/// transfer impedance. Displacement/pressure spaces may be any
/// degree pairing (P2/P1 Taylor–Hood included) on triangle/tetrahedron
/// meshes; two-dimensional frame assembly is plane strain.
///
/// Physical interface conditions are enforced by corrective facet
/// integrals (the (u,p) weak form's natural quantities are not the
/// physical total traction / volume flux when `γ̃` jumps): per facet
/// side `s` with outward normal `n_s`, the frame row receives
/// `F_s·∫(v·n_s)p` and the fluid row `L_s·∫q(u·n_s)` with
///
/// | side `s` | neighbour | `F_s` | `L_s` |
/// |---|---|---|---|
/// | poroelastic | poroelastic/panel | `−(γ̃+1−φ)` | `−ω²γ̃` / `−ω²(1+γ̃)` (panel) |
/// | poroelastic | air | `(φ−γ̃)` | `−ω²γ̃` |
/// | panel | air | `+1` | — |
/// | air | panel | — | `−ω²` |
///
/// Displacement DOFs supported only by air elements and pressure
/// DOFs supported only by panel elements are pinned (identity rows).
///
/// # Errors
///
/// Returns [`BiotMultilayerError`] for unmapped markers, unsupported
/// element types or MPP pairings, or space-validation failures.
#[expect(
    clippy::too_many_lines,
    reason = "single assembly driver: layer resolution, volume blocks, pinning, facets"
)]
pub fn assemble_biot_trim_stack(
    layers: &[(i32, TrimLayer<'_>)],
    mpp_interfaces: &[MppInterface<'_>],
    mesh: &Mesh,
    displacement_degree: PolynomialDegree,
    pressure_degree: PolynomialDegree,
    omega: f64,
) -> Result<MixedSystem<Complex64>, BiotMultilayerError> {
    let f = omega / (2.0 * PI);
    let dim = mesh.dimension;
    let u_space = VectorH1Space::new(displacement_degree, dim);
    let p_space = H1Space::new(pressure_degree);
    u_space.validate(mesh)?;
    p_space.validate(mesh)?;
    crate::assembly::generic::validate_element_jacobians(&u_space, mesh)?;
    crate::assembly::generic::validate_element_jacobians(&p_space, mesh)?;
    for (element_index, element) in mesh.elements.iter().enumerate() {
        if !matches!(
            element.element_type,
            ElementType::Triangle | ElementType::Tetrahedron
        ) {
            return Err(BiotMultilayerError::UnsupportedElement {
                element_index,
                element_type: element.element_type,
            });
        }
    }

    // Resolve layers: side data + per-element forms.
    let mut side_of: HashMap<i32, LayerSide> = HashMap::new();
    let mut poro_coeffs: HashMap<i32, BiotUpCoefficients> = HashMap::new();
    for (marker, layer) in layers {
        let side = match layer {
            TrimLayer::Poroelastic(material) => {
                let c = material.up_coefficients(f);
                poro_coeffs.insert(*marker, c);
                LayerSide {
                    kind: LayerKind::Poro,
                    gamma: c.gamma_tilde,
                    phi: material.porosity(),
                }
            }
            TrimLayer::Air(_) => LayerSide {
                kind: LayerKind::Air,
                gamma: Complex64::new(0.0, 0.0),
                phi: 1.0,
            },
            TrimLayer::Panel { .. } => LayerSide {
                kind: LayerKind::Panel,
                gamma: Complex64::new(0.0, 0.0),
                phi: 0.0,
            },
        };
        side_of.insert(*marker, side);
    }
    for mpp in mpp_interfaces {
        let fluid_carrying = |marker: i32| {
            matches!(
                side_of.get(&marker).map(|s| s.kind),
                Some(LayerKind::Poro | LayerKind::Air)
            )
        };
        if !fluid_carrying(mpp.marker_a) || !fluid_carrying(mpp.marker_b) {
            return Err(BiotMultilayerError::UnsupportedMppPair {
                marker_a: mpp.marker_a,
                marker_b: mpp.marker_b,
            });
        }
    }

    let layer_of =
        |element_index: usize| -> Result<(&TrimLayer<'_>, LayerSide), BiotMultilayerError> {
            let marker = mesh.elements[element_index].marker;
            layers
                .iter()
                .find(|(m, _)| *m == marker)
                .map(|(_, layer)| (layer, side_of[&marker]))
                .ok_or(BiotMultilayerError::MissingLayer {
                    element_index,
                    marker,
                })
        };

    // Interface facets (also drive MPP pressure-DOF duplication).
    let facets = interface_facets(mesh, &side_of);
    let dup_map = mpp_duplicated_dofs(&facets, mpp_interfaces, &p_space, mesh);
    let n_p_base = p_space.num_global_dofs(mesh);
    let n_p = n_p_base + dup_map.len();
    let n_u = u_space.num_global_dofs(mesh);
    let p_dofs_of = |element_index: usize| -> Vec<usize> {
        let marker = mesh.elements[element_index].marker;
        p_space
            .local_to_global(mesh, element_index)
            .into_iter()
            .map(|dof| dup_map.get(&(dof, marker)).copied().unwrap_or(dof))
            .collect()
    };

    // Per-element forms by layer kind.
    let n_elements = mesh.num_elements();
    let mut frame_forms: Vec<Option<FrameDynamicForm>> = Vec::with_capacity(n_elements);
    let mut coupling_up_forms: Vec<Option<DivergenceTestCouplingForm>> =
        Vec::with_capacity(n_elements);
    let mut coupling_pu_forms: Vec<Option<DivergenceTrialCouplingForm>> =
        Vec::with_capacity(n_elements);
    let mut fluid_forms: Vec<Option<EquivalentFluidHelmholtzForm>> = Vec::with_capacity(n_elements);
    for element_index in 0..n_elements {
        let (layer, _side) = layer_of(element_index)?;
        let (frame, cup, cpu, fluid) = match layer {
            TrimLayer::Poroelastic(_) => {
                let c = poro_coeffs[&mesh.elements[element_index].marker];
                (
                    Some(FrameDynamicForm {
                        voigt: c.frame_voigt,
                        mass_coeff: -omega * omega * c.rho_tilde,
                    }),
                    Some(DivergenceTestCouplingForm {
                        coeff: c.gamma_tilde,
                    }),
                    Some(DivergenceTrialCouplingForm {
                        coeff: omega * omega * c.gamma_tilde,
                    }),
                    Some(EquivalentFluidHelmholtzForm {
                        stiffness_coeff: 1.0 / c.rho_eq,
                        mass_coeff: -omega * omega / c.k_eq,
                    }),
                )
            }
            TrimLayer::Air(fluid) => (
                None,
                None,
                None,
                Some(EquivalentFluidHelmholtzForm {
                    stiffness_coeff: Complex64::new(1.0 / fluid.density, 0.0),
                    mass_coeff: Complex64::new(-omega * omega / fluid.bulk_modulus(), 0.0),
                }),
            ),
            TrimLayer::Panel {
                density,
                elasticity,
                loss_factor,
            } => {
                let loss = Complex64::new(1.0, -loss_factor);
                let real_voigt = elasticity.voigt_matrix();
                let mut voigt = [[Complex64::new(0.0, 0.0); 6]; 6];
                for (row, out) in real_voigt.iter().zip(voigt.iter_mut()) {
                    for (value, slot) in row.iter().zip(out.iter_mut()) {
                        *slot = loss * value;
                    }
                }
                (
                    Some(FrameDynamicForm {
                        voigt,
                        mass_coeff: Complex64::new(-omega * omega * density, 0.0),
                    }),
                    None,
                    None,
                    None,
                )
            }
        };
        frame_forms.push(frame);
        coupling_up_forms.push(cup);
        coupling_pu_forms.push(cpu);
        fluid_forms.push(fluid);
    }

    let quad = crate::quadrature::required_order_for_stiffness(
        displacement_degree.degree().max(pressure_degree.degree()),
    );
    let mut touched_u = vec![false; n_u];
    let mut touched_p = vec![false; n_p];
    let identity = |space_dofs: Vec<usize>| space_dofs;
    let mut block_00 = assemble_block_custom(
        &frame_forms,
        &u_space,
        &u_space,
        mesh,
        quad,
        &|e| identity(u_space.local_to_global(mesh, e)),
        &|e| identity(u_space.local_to_global(mesh, e)),
        n_u,
        n_u,
        Some(&mut touched_u),
        None,
    );
    let mut block_01 = assemble_block_custom(
        &coupling_up_forms,
        &u_space,
        &p_space,
        mesh,
        quad,
        &|e| identity(u_space.local_to_global(mesh, e)),
        &p_dofs_of,
        n_u,
        n_p,
        None,
        None,
    );
    let mut block_10 = assemble_block_custom(
        &coupling_pu_forms,
        &p_space,
        &u_space,
        mesh,
        quad,
        &p_dofs_of,
        &|e| identity(u_space.local_to_global(mesh, e)),
        n_p,
        n_u,
        None,
        None,
    );
    let mut block_11 = assemble_block_custom(
        &fluid_forms,
        &p_space,
        &p_space,
        mesh,
        quad,
        &p_dofs_of,
        &p_dofs_of,
        n_p,
        n_p,
        Some(&mut touched_p),
        None,
    );

    // Pin DOFs with no volume support (air-only u, panel-only p).
    for (dof, touched) in touched_u.iter().enumerate() {
        if !touched {
            block_00.push(dof, dof, Complex64::new(1.0, 0.0));
        }
    }
    for (dof, touched) in touched_p.iter().enumerate() {
        if !touched {
            block_11.push(dof, dof, Complex64::new(1.0, 0.0));
        }
    }

    add_trim_facet_terms(
        &facets,
        mpp_interfaces,
        mesh,
        &u_space,
        &p_space,
        &p_dofs_of,
        &side_of,
        omega,
        f,
        &mut block_01,
        &mut block_10,
        &mut block_11,
    );

    Ok(MixedSystem {
        block_00,
        block_01,
        block_10,
        block_11,
        n_dofs_0: n_u,
        n_dofs_1: n_p,
    })
}

/// Assemble one mixed block from optional per-element forms and custom DOF maps.
#[expect(
    clippy::too_many_arguments,
    reason = "internal assembly helper mirroring the mixed-assembly signature"
)]
fn assemble_block_custom<F, S0, S1>(
    forms: &[Option<F>],
    test_space: &S0,
    trial_space: &S1,
    mesh: &Mesh,
    quad_order: usize,
    test_dofs_of: &impl Fn(usize) -> Vec<usize>,
    trial_dofs_of: &impl Fn(usize) -> Vec<usize>,
    n_test: usize,
    n_trial: usize,
    mut touched_test: Option<&mut Vec<bool>>,
    mut touched_trial: Option<&mut Vec<bool>>,
) -> TripletMatrix<Complex64>
where
    F: BilinearForm<Complex64>,
    S0: FunctionSpace,
    S1: FunctionSpace,
{
    let mut global = TripletMatrix::new(n_test, n_trial);
    for (element_index, form) in forms.iter().enumerate() {
        let Some(form) = form else { continue };
        let test_dofs = test_dofs_of(element_index);
        let trial_dofs = trial_dofs_of(element_index);
        if let Some(touched) = touched_test.as_deref_mut() {
            for &dof in &test_dofs {
                touched[dof] = true;
            }
        }
        if let Some(touched) = touched_trial.as_deref_mut() {
            for &dof in &trial_dofs {
                touched[dof] = true;
            }
        }
        let element = &mesh.elements[element_index];
        let quadrature = crate::quadrature::QuadratureRule::new(element.element_type, quad_order);
        let mut local = LocalMatrix::zeros(test_dofs.len().max(trial_dofs.len()));
        for point in quadrature.iter() {
            let test_tab =
                test_space.tabulate(mesh, element_index, point.xi(), point.eta(), point.zeta());
            let trial_tab =
                trial_space.tabulate(mesh, element_index, point.xi(), point.eta(), point.zeta());
            form.integrate_point(&test_tab, &trial_tab, point.weight, &mut local);
        }
        for (local_row, &global_row) in test_dofs.iter().enumerate() {
            for (local_col, &global_col) in trial_dofs.iter().enumerate() {
                global.push(global_row, global_col, local.get(local_row, local_col));
            }
        }
    }
    global
}
/// One side of an interface facet.
#[derive(Debug, Clone)]
struct FacetSideInfo {
    element: usize,
    marker: i32,
    /// Local vertex index in `element` per canonical (sorted) facet node.
    local_vertices: Vec<usize>,
}

/// A facet shared by two elements of different registered markers.
#[derive(Debug, Clone)]
struct InterfaceFacet {
    /// Facet vertex node ids, sorted (canonical order for quadrature weights).
    nodes: Vec<usize>,
    sides: [FacetSideInfo; 2],
    /// Facet length (2-D) or area (3-D).
    measure: f64,
    /// Unit normal outward from side 0.
    normal0: [f64; 3],
}

/// Facet node tuples of a simplex element (local vertex indices).
fn simplex_facets(element_type: ElementType) -> &'static [&'static [usize]] {
    match element_type {
        ElementType::Triangle => &[&[0, 1], &[1, 2], &[2, 0]],
        ElementType::Tetrahedron => &[&[0, 1, 2], &[0, 1, 3], &[0, 2, 3], &[1, 2, 3]],
        _ => &[],
    }
}

/// Reference-simplex vertex coordinates by spatial dimension.
fn reference_vertices(spatial_dim: usize) -> [[f64; 3]; 4] {
    match spatial_dim {
        2 => [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        _ => [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    }
}

/// Barycentric quadrature on a facet simplex (weights sum to 1).
fn facet_quadrature(n_vertices: usize) -> Vec<(Vec<f64>, f64)> {
    match n_vertices {
        // 3-point Gauss–Legendre on a segment (exact to degree 5).
        2 => {
            let r = (3.0_f64 / 5.0).sqrt() / 2.0;
            [0.5 - r, 0.5 + r]
                .into_iter()
                .map(|t| (vec![1.0 - t, t], 5.0 / 18.0))
                .chain([(vec![0.5, 0.5], 8.0 / 18.0)])
                .collect()
        }
        // 4-point Dunavant rule on a triangle (exact to degree 3).
        _ => vec![
            (vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], -27.0 / 48.0),
            (vec![0.6, 0.2, 0.2], 25.0 / 48.0),
            (vec![0.2, 0.6, 0.2], 25.0 / 48.0),
            (vec![0.2, 0.2, 0.6], 25.0 / 48.0),
        ],
    }
}

/// Build the list of facets shared by two differently-marked registered layers.
fn interface_facets(mesh: &Mesh, side_of: &HashMap<i32, LayerSide>) -> Vec<InterfaceFacet> {
    let point = |node: usize| -> [f64; 3] {
        let p = &mesh.nodes[node];
        [p.x, p.y, p.z]
    };
    let centroid = |element_index: usize| -> [f64; 3] {
        let vertices = mesh.elements[element_index].vertices();
        let mut c = [0.0; 3];
        for &v in vertices {
            let p = point(v);
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        let n = vertices.len() as f64;
        [c[0] / n, c[1] / n, c[2] / n]
    };
    let mut facet_map: HashMap<Vec<usize>, Vec<(usize, Vec<usize>)>> = HashMap::new();
    for (element_index, element) in mesh.elements.iter().enumerate() {
        let vertices = element.vertices();
        for facet in simplex_facets(element.element_type) {
            let key: Vec<usize> = {
                let mut nodes: Vec<usize> = facet.iter().map(|&v| vertices[v]).collect();
                nodes.sort_unstable();
                nodes
            };
            facet_map
                .entry(key)
                .or_default()
                .push((element_index, facet.to_vec()));
        }
    }
    let mut facets = Vec::new();
    for (nodes, incidences) in facet_map {
        if incidences.len() != 2 {
            continue;
        }
        let sides: Vec<FacetSideInfo> = incidences
            .iter()
            .map(|(element, local)| {
                let vertices = mesh.elements[*element].vertices();
                // Local vertex index per canonical (sorted) node.
                let local_vertices = nodes
                    .iter()
                    .map(|node| {
                        local
                            .iter()
                            .copied()
                            .find(|&lv| vertices[lv] == *node)
                            .expect("facet node belongs to element")
                    })
                    .collect();
                FacetSideInfo {
                    element: *element,
                    marker: mesh.elements[*element].marker,
                    local_vertices,
                }
            })
            .collect();
        if sides[0].marker == sides[1].marker
            || !side_of.contains_key(&sides[0].marker)
            || !side_of.contains_key(&sides[1].marker)
        {
            continue;
        }
        let (normal_raw, measure) = match nodes.len() {
            2 => {
                let (p1, p2) = (point(nodes[0]), point(nodes[1]));
                let t = [p2[0] - p1[0], p2[1] - p1[1], 0.0];
                let len = (t[0] * t[0] + t[1] * t[1]).sqrt();
                ([t[1] / len, -t[0] / len, 0.0], len)
            }
            _ => {
                let (p1, p2, p3) = (point(nodes[0]), point(nodes[1]), point(nodes[2]));
                let a = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
                let b = [p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]];
                let n = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let twice = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                ([n[0] / twice, n[1] / twice, n[2] / twice], 0.5 * twice)
            }
        };
        // Orient outward from side 0.
        let mut facet_center = [0.0; 3];
        for &node in &nodes {
            let p = point(node);
            facet_center[0] += p[0];
            facet_center[1] += p[1];
            facet_center[2] += p[2];
        }
        let inv = 1.0 / nodes.len() as f64;
        facet_center = [
            facet_center[0] * inv,
            facet_center[1] * inv,
            facet_center[2] * inv,
        ];
        let c0 = centroid(sides[0].element);
        let dot = normal_raw[0] * (facet_center[0] - c0[0])
            + normal_raw[1] * (facet_center[1] - c0[1])
            + normal_raw[2] * (facet_center[2] - c0[2]);
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        facets.push(InterfaceFacet {
            nodes,
            sides: [sides[0].clone(), sides[1].clone()],
            measure,
            normal0: [
                sign * normal_raw[0],
                sign * normal_raw[1],
                sign * normal_raw[2],
            ],
        });
    }
    facets
}

/// Whether a physical point lies on a simplex facet (convex-hull test).
fn point_on_facet(mesh: &Mesh, facet_nodes: &[usize], point: [f64; 3]) -> bool {
    let coord = |node: usize| -> [f64; 3] {
        let p = &mesh.nodes[node];
        [p.x, p.y, p.z]
    };
    let tol = 1e-9;
    match facet_nodes.len() {
        2 => {
            let (a, b) = (coord(facet_nodes[0]), coord(facet_nodes[1]));
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ap = [point[0] - a[0], point[1] - a[1], point[2] - a[2]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if len2 == 0.0 {
                return false;
            }
            let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2;
            let residual = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
            let scale = len2.sqrt().max(1.0);
            (-tol..=1.0 + tol).contains(&t)
                && (residual[0] * residual[0]
                    + residual[1] * residual[1]
                    + residual[2] * residual[2])
                    .sqrt()
                    < 1e-7 * scale
        }
        _ => {
            let (a, b, c) = (
                coord(facet_nodes[0]),
                coord(facet_nodes[1]),
                coord(facet_nodes[2]),
            );
            // Solve point = a + u(b-a) + v(c-a) via Gram system; check plane + hull.
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let w = [point[0] - a[0], point[1] - a[1], point[2] - a[2]];
            let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
            let (uu, uv, vv) = (dot(u, u), dot(u, v), dot(v, v));
            let det = uu * vv - uv * uv;
            if det <= 0.0 {
                return false;
            }
            let su = (dot(w, u) * vv - dot(w, v) * uv) / det;
            let sv = (dot(w, v) * uu - dot(w, u) * uv) / det;
            let residual = [
                w[0] - su * u[0] - sv * v[0],
                w[1] - su * u[1] - sv * v[1],
                w[2] - su * u[2] - sv * v[2],
            ];
            let scale = uu.sqrt().max(1.0);
            su >= -tol
                && sv >= -tol
                && su + sv <= 1.0 + tol
                && dot(residual, residual).sqrt() < 1e-7 * scale
        }
    }
}

/// Pressure DOFs duplicated on the `marker_b` side of MPP interfaces.
///
/// Keyed by (base pressure DOF, element marker); values are fresh DOF
/// indices appended after the base pressure space.
fn mpp_duplicated_dofs(
    facets: &[InterfaceFacet],
    mpp_interfaces: &[MppInterface<'_>],
    p_space: &H1Space,
    mesh: &Mesh,
) -> HashMap<(usize, i32), usize> {
    let mut dup: HashMap<(usize, i32), usize> = HashMap::new();
    if mpp_interfaces.is_empty() {
        return dup;
    }
    let coords = p_space.dof_coordinates(mesh).unwrap_or_default();
    let n_base = p_space.num_global_dofs(mesh);
    for facet in facets {
        let markers = [facet.sides[0].marker, facet.sides[1].marker];
        for mpp in mpp_interfaces {
            let pair = [mpp.marker_a, mpp.marker_b];
            if markers != pair && markers != [pair[1], pair[0]] {
                continue;
            }
            for side in &facet.sides {
                if side.marker != mpp.marker_b {
                    continue;
                }
                for base_dof in p_space.local_to_global(mesh, side.element) {
                    let Some(coord) = coords.get(base_dof).copied() else {
                        continue;
                    };
                    if point_on_facet(mesh, &facet.nodes, coord) {
                        let next = n_base + dup.len();
                        dup.entry((base_dof, mpp.marker_b)).or_insert(next);
                    }
                }
            }
        }
    }
    dup
}

/// Reference coordinates of a facet quadrature point for one side element.
fn facet_reference_coords(
    side: &FacetSideInfo,
    barycentric: &[f64],
    spatial_dim: usize,
) -> [f64; 3] {
    let refs = reference_vertices(spatial_dim);
    let mut xi = [0.0; 3];
    for (weight, &local_vertex) in barycentric.iter().zip(&side.local_vertices) {
        let r = refs[local_vertex];
        xi[0] += weight * r[0];
        xi[1] += weight * r[1];
        xi[2] += weight * r[2];
    }
    xi
}

/// Add physical interface-condition facet terms to the coupling/fluid blocks.
#[expect(
    clippy::too_many_arguments,
    reason = "internal facet helper carrying spaces, blocks, and layer data"
)]
fn add_trim_facet_terms(
    facets: &[InterfaceFacet],
    mpp_interfaces: &[MppInterface<'_>],
    mesh: &Mesh,
    u_space: &VectorH1Space,
    p_space: &H1Space,
    p_dofs_of: &impl Fn(usize) -> Vec<usize>,
    side_of: &HashMap<i32, LayerSide>,
    omega: f64,
    frequency_hz: f64,
    block_01: &mut TripletMatrix<Complex64>,
    block_10: &mut TripletMatrix<Complex64>,
    block_11: &mut TripletMatrix<Complex64>,
) {
    let dim = mesh.dimension;
    let j = Complex64::new(0.0, 1.0);
    for facet in facets {
        let markers = [facet.sides[0].marker, facet.sides[1].marker];
        let mpp = mpp_interfaces
            .iter()
            .find(|m| [m.marker_a, m.marker_b] == markers || [m.marker_b, m.marker_a] == markers);
        let sides_data: [LayerSide; 2] = [side_of[&markers[0]], side_of[&markers[1]]];
        // Outward normals per side (side 0 stores normal0; side 1 is opposite).
        let normals: [[f64; 3]; 2] = [
            facet.normal0,
            [-facet.normal0[0], -facet.normal0[1], -facet.normal0[2]],
        ];
        // Facet integrals per side: A_s[a_u][b_p] and P_{s,o}[a_p][b_p].
        let quad = facet_quadrature(facet.nodes.len());
        let u_dofs: [Vec<usize>; 2] = [
            u_space.local_to_global(mesh, facet.sides[0].element),
            u_space.local_to_global(mesh, facet.sides[1].element),
        ];
        let p_dofs: [Vec<usize>; 2] = [
            p_dofs_of(facet.sides[0].element),
            p_dofs_of(facet.sides[1].element),
        ];
        // a_mat[s]: (u local) x (p local of same side); a_cross[s]: (u local) x (p local other)
        let mut a_mat: [Vec<Vec<f64>>; 2] = [
            vec![vec![0.0; p_dofs[0].len()]; u_dofs[0].len()],
            vec![vec![0.0; p_dofs[1].len()]; u_dofs[1].len()],
        ];
        let mut a_cross: [Vec<Vec<f64>>; 2] = [
            vec![vec![0.0; p_dofs[1].len()]; u_dofs[0].len()],
            vec![vec![0.0; p_dofs[0].len()]; u_dofs[1].len()],
        ];
        let mut p_mat: [[Vec<Vec<f64>>; 2]; 2] = [
            [
                vec![vec![0.0; p_dofs[0].len()]; p_dofs[0].len()],
                vec![vec![0.0; p_dofs[1].len()]; p_dofs[0].len()],
            ],
            [
                vec![vec![0.0; p_dofs[0].len()]; p_dofs[1].len()],
                vec![vec![0.0; p_dofs[1].len()]; p_dofs[1].len()],
            ],
        ];
        for (barycentric, weight) in &quad {
            let w = weight * facet.measure;
            // Tabulate both sides at the same physical point.
            let mut u_tabs = Vec::with_capacity(2);
            let mut p_tabs = Vec::with_capacity(2);
            for side in &facet.sides {
                let xi = facet_reference_coords(side, barycentric, dim);
                u_tabs.push(u_space.tabulate(mesh, side.element, xi[0], xi[1], xi[2]));
                p_tabs.push(p_space.tabulate(mesh, side.element, xi[0], xi[1], xi[2]));
            }
            for s in 0..2 {
                let normal = &normals[s];
                for (a, row) in a_mat[s].iter_mut().enumerate() {
                    let v_dot_n: f64 = (0..dim)
                        .map(|c| u_tabs[s].vector_value(a, c) * normal[c])
                        .sum();
                    for (b, entry) in row.iter_mut().enumerate() {
                        *entry += w * v_dot_n * p_tabs[s].value(b);
                    }
                    for (b, entry) in a_cross[s][a].iter_mut().enumerate() {
                        *entry += w * v_dot_n * p_tabs[1 - s].value(b);
                    }
                }
                for (o, mat_o) in p_mat[s].iter_mut().enumerate() {
                    for (a, row) in mat_o.iter_mut().enumerate() {
                        for (b, entry) in row.iter_mut().enumerate() {
                            *entry += w * p_tabs[s].value(a) * p_tabs[o].value(b);
                        }
                    }
                }
            }
        }

        if let Some(mpp) = mpp {
            // MPP sheet: transfer-impedance pressure jump + sealed-flow
            // and bonded-frame conditions per side.
            let z_t = mpp.panel.transfer_impedance(frequency_hz);
            let coupling = j * omega / z_t;
            for s in 0..2 {
                let side = sides_data[s];
                let fluid_u = -omega * omega * (1.0 + side.gamma);
                for (a, &p_row) in p_dofs[s].iter().enumerate() {
                    for (b, &u_col) in u_dofs[s].iter().enumerate() {
                        block_10.push(p_row, u_col, fluid_u * a_mat[s][b][a]);
                    }
                    for o in 0..2 {
                        let sign = if o == s { -coupling } else { coupling };
                        for (b, &p_col) in p_dofs[o].iter().enumerate() {
                            block_11.push(p_row, p_col, sign * p_mat[s][o][a][b]);
                        }
                    }
                }
                if side.kind == LayerKind::Poro {
                    let frame_self = -(side.gamma + (1.0 - side.phi));
                    for (a, &u_row) in u_dofs[s].iter().enumerate() {
                        for (b, &p_col) in p_dofs[s].iter().enumerate() {
                            block_01.push(u_row, p_col, frame_self * a_mat[s][a][b]);
                        }
                        for (b, &p_col) in p_dofs[1 - s].iter().enumerate() {
                            block_01.push(u_row, p_col, Complex64::new(a_cross[s][a][b], 0.0));
                        }
                    }
                }
            }
            continue;
        }

        // Ordinary (non-MPP) interface corrections per side.
        for s in 0..2 {
            let side = sides_data[s];
            let other = sides_data[1 - s];
            let frame_factor: Option<Complex64> = match (side.kind, other.kind) {
                (LayerKind::Poro, LayerKind::Air) => {
                    Some(Complex64::new(side.phi, 0.0) - side.gamma)
                }
                (LayerKind::Poro, _) => Some(-(side.gamma + (1.0 - side.phi))),
                (LayerKind::Panel, LayerKind::Air) => Some(Complex64::new(1.0, 0.0)),
                _ => None,
            };
            let fluid_factor: Option<Complex64> = match side.kind {
                LayerKind::Panel => None,
                _ if other.kind == LayerKind::Panel => Some(-omega * omega * (1.0 + side.gamma)),
                _ => Some(-omega * omega * side.gamma),
            };
            if let Some(factor) = frame_factor {
                for (a, &u_row) in u_dofs[s].iter().enumerate() {
                    for (b, &p_col) in p_dofs[s].iter().enumerate() {
                        block_01.push(u_row, p_col, factor * a_mat[s][a][b]);
                    }
                }
            }
            if let Some(factor) = fluid_factor
                && factor.norm() > 0.0
            {
                for (a, &p_row) in p_dofs[s].iter().enumerate() {
                    for (b, &u_col) in u_dofs[s].iter().enumerate() {
                        block_10.push(p_row, u_col, factor * a_mat[s][b][a]);
                    }
                }
            }
        }
    }
}

/// Assemble a monolithic stack of poroelastic layers only.
///
/// Convenience wrapper over [`assemble_biot_trim_stack`] with every
/// layer a [`TrimLayer::Poroelastic`] and no MPP interfaces.
///
/// # Errors
///
/// Returns [`BiotMultilayerError`] for unmapped markers, unsupported
/// element types, or space-validation failures.
pub fn assemble_biot_up_multilayer(
    layers: &[(i32, &BiotAcousticMaterial)],
    mesh: &Mesh,
    displacement_degree: PolynomialDegree,
    pressure_degree: PolynomialDegree,
    omega: f64,
) -> Result<MixedSystem<Complex64>, BiotMultilayerError> {
    let trim: Vec<(i32, TrimLayer<'_>)> = layers
        .iter()
        .map(|(marker, material)| (*marker, TrimLayer::Poroelastic(material)))
        .collect();
    assemble_biot_trim_stack(
        &trim,
        &[],
        mesh,
        displacement_degree,
        pressure_degree,
        omega,
    )
}

/// Frame block: complex drained elasticity (full Voigt) plus `mass_coeff·∫v·u`.
#[derive(Debug, Clone, Copy)]
struct FrameDynamicForm {
    voigt: [[Complex64; 6]; 6],
    mass_coeff: Complex64,
}

impl BilinearForm<Complex64> for FrameDynamicForm {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        local_matrix: &mut LocalMatrix<Complex64>,
    ) {
        let dim = test.spatial_dim;
        let w = weight * test.det_j;
        for a in 0..test.n_dofs {
            for b in 0..trial.n_dofs {
                let k = match dim {
                    // Plane strain: Voigt rows/cols [xx, yy, γxy] = [0, 1, 5].
                    2 => {
                        let ba = strain_col_2d(test, a);
                        let bb = strain_col_2d(trial, b);
                        let idx = [0usize, 1, 5];
                        let mut sum = Complex64::new(0.0, 0.0);
                        for (p, &ip) in idx.iter().enumerate() {
                            for (q, &iq) in idx.iter().enumerate() {
                                sum += self.voigt[ip][iq] * ba[p] * bb[q];
                            }
                        }
                        sum
                    }
                    3 => {
                        let ba = strain_col_3d(test, a);
                        let bb = strain_col_3d(trial, b);
                        let mut sum = Complex64::new(0.0, 0.0);
                        for (p, row) in self.voigt.iter().enumerate() {
                            for (q, &c) in row.iter().enumerate() {
                                sum += c * ba[p] * bb[q];
                            }
                        }
                        sum
                    }
                    _ => Complex64::new(0.0, 0.0),
                };
                let mass: f64 = (0..dim)
                    .map(|comp| test.values[a * dim + comp] * trial.values[b * dim + comp])
                    .sum();
                local_matrix.add(a, b, (k + self.mass_coeff * mass) * w);
            }
        }
    }
}

/// Voigt strain column `[εxx, εyy, γxy]` for one 2-D vector DOF.
fn strain_col_2d(tab: &BasisTabulation, dof: usize) -> [f64; 3] {
    match dof % 2 {
        0 => [tab.grad(dof, 0), 0.0, tab.grad(dof, 1)],
        _ => [0.0, tab.grad(dof, 1), tab.grad(dof, 0)],
    }
}

/// Voigt strain column `[εxx, εyy, εzz, γyz, γxz, γxy]` for one 3-D vector DOF.
fn strain_col_3d(tab: &BasisTabulation, dof: usize) -> [f64; 6] {
    let g = [tab.grad(dof, 0), tab.grad(dof, 1), tab.grad(dof, 2)];
    match dof % 3 {
        0 => [g[0], 0.0, 0.0, 0.0, g[2], g[1]],
        1 => [0.0, g[1], 0.0, g[2], 0.0, g[0]],
        _ => [0.0, 0.0, g[2], g[1], g[0], 0.0],
    }
}

/// Coupling block (test = vector `v`, trial = scalar `p`): `coeff·∫(∇·v)p`.
#[derive(Debug, Clone, Copy)]
struct DivergenceTestCouplingForm {
    coeff: Complex64,
}

impl BilinearForm<Complex64> for DivergenceTestCouplingForm {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        local_matrix: &mut LocalMatrix<Complex64>,
    ) {
        let dim = test.spatial_dim;
        let w = weight * test.det_j;
        for a in 0..test.n_dofs {
            let div_a = test.grad(a, a % dim);
            for b in 0..trial.n_dofs {
                local_matrix.add(a, b, self.coeff * div_a * trial.value(b) * w);
            }
        }
    }
}

/// Coupling block (test = scalar `q`, trial = vector `u`): `coeff·∫q(∇·u)`.
#[derive(Debug, Clone, Copy)]
struct DivergenceTrialCouplingForm {
    coeff: Complex64,
}

impl BilinearForm<Complex64> for DivergenceTrialCouplingForm {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        local_matrix: &mut LocalMatrix<Complex64>,
    ) {
        let dim = trial.spatial_dim;
        let w = weight * test.det_j;
        for a in 0..test.n_dofs {
            for b in 0..trial.n_dofs {
                let div_b = trial.grad(b, b % dim);
                local_matrix.add(a, b, self.coeff * test.value(a) * div_b * w);
            }
        }
    }
}

/// Equivalent-fluid Helmholtz block: `a∫∇q·∇p + b∫qp`.
#[derive(Debug, Clone, Copy)]
struct EquivalentFluidHelmholtzForm {
    stiffness_coeff: Complex64,
    mass_coeff: Complex64,
}

impl BilinearForm<Complex64> for EquivalentFluidHelmholtzForm {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        local_matrix: &mut LocalMatrix<Complex64>,
    ) {
        let w = weight * test.det_j;
        for i in 0..test.n_dofs {
            for j in 0..trial.n_dofs {
                let mut grad_dot = 0.0;
                for d in 0..test.spatial_dim {
                    grad_dot += test.grad(i, d) * trial.grad(j, d);
                }
                let val = self.stiffness_coeff * grad_dot * w
                    + self.mass_coeff * test.value(i) * trial.value(j) * w;
                local_matrix.add(i, j, val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Square root mapped to the passive branch (`Im ≥ 0`).
fn passive_sqrt(z: Complex64) -> Complex64 {
    let r = z.sqrt();
    if r.im < 0.0 { -r } else { r }
}

/// Complex cotangent with overflow protection (mirrors `impedance`).
fn complex_cot(z: Complex64) -> Complex64 {
    let j = Complex64::new(0.0, 1.0);
    let two_jz = 2.0 * j * z;
    if two_jz.re > 350.0 {
        return j;
    }
    if two_jz.re < -350.0 {
        return -j;
    }
    let e = two_jz.exp();
    j * (e + 1.0) / (e - 1.0)
}

fn complex_cos(z: Complex64) -> Complex64 {
    let jz = Complex64::new(0.0, 1.0) * z;
    0.5 * (jz.exp() + (-jz).exp())
}

fn complex_sin(z: Complex64) -> Complex64 {
    let jz = Complex64::new(0.0, 1.0) * z;
    (jz.exp() - (-jz).exp()) / Complex64::new(0.0, 2.0)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn air() -> FluidProperties {
        FluidProperties::air_20c()
    }

    /// Light fibrous material of the design probe (glass-wool class):
    /// σ = 10 kPa·s/m², φ = 0.98, α∞ = 1, Λ = 80 µm, Λ′ = 160 µm.
    fn fibrous(frame: FrameModel, frame_bulk_density: f64) -> BiotAcousticMaterial {
        BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jca(JohnsonChampouxAllard::new(
                10_000.0, 0.98, 1.0, 80e-6, 160e-6,
            )),
            frame,
            frame_bulk_density,
            0.0,
            0.0,
            0.0,
            air(),
        )
    }

    #[test]
    fn test_limp_absorption_matches_independent_tmm_probe() {
        // Independent oracle: the same material evaluated with a
        // from-scratch Python (numpy) JCA + Panneton–Atalla limp +
        // transfer-matrix implementation during development.
        // 50 mm rigid-backed layer, ρ₁ = 10 kg/m³.
        let limp = fibrous(FrameModel::Limp, 10.0);
        let rigid = fibrous(FrameModel::Rigid, 10.0);
        let cases = [
            (125.0, 0.058, 0.036),
            (250.0, 0.199, 0.173),
            (500.0, 0.522, 0.515),
            (1000.0, 0.893, 0.889),
            (2000.0, 0.969, 0.953),
            (4000.0, 0.984, 0.981),
        ];
        for (f, a_rigid, a_limp) in cases {
            let got_r = rigid.absorption_coefficient(f, 0.05);
            let got_l = limp.absorption_coefficient(f, 0.05);
            assert!(
                (got_r - a_rigid).abs() < 0.02,
                "rigid α({f}) = {got_r:.3}, probe {a_rigid}"
            );
            assert!(
                (got_l - a_limp).abs() < 0.02,
                "limp α({f}) = {got_l:.3}, probe {a_limp}"
            );
        }
    }

    #[test]
    fn test_limp_heavy_frame_recovers_rigid() {
        let heavy = fibrous(FrameModel::Limp, 1.0e7);
        for f in [100.0, 1000.0, 8000.0] {
            let rho_limp = heavy.effective_density(f);
            let rho_rigid = heavy.rigid_effective_density(f);
            let rel = (rho_limp - rho_rigid).norm() / rho_rigid.norm();
            assert!(rel < 1e-4, "f={f}: heavy-limp vs rigid rel = {rel:.2e}");
        }
    }

    #[test]
    fn test_limp_density_between_fluid_and_rigid_trends() {
        // Limp correction is an inertial coupling: at audio frequencies
        // |ρ_limp| must stay finite, passive (Im ρ > 0 under e^{−jωt}
        // is required for positive viscous dissipation), and the
        // wavenumber attenuating.
        let limp = fibrous(FrameModel::Limp, 10.0);
        for f in [50.0, 200.0, 1000.0, 5000.0] {
            let rho = limp.effective_density(f);
            assert!(rho.is_finite() && rho.im > 0.0, "f={f}: ρ_limp = {rho}");
            let k_c = limp.complex_wavenumber(f);
            assert!(k_c.im > 0.0 && k_c.re > 0.0, "f={f}: k_c = {k_c}");
            let z_c = limp.characteristic_impedance(f);
            assert!(z_c.re > 0.0, "f={f}: Z_c = {z_c}");
        }
    }

    #[test]
    fn test_biot_coefficients_mass_conservation_and_limp_identity() {
        // Two structural identities of the coefficient layer:
        // (1) ρ₁₁ + 2ρ₁₂ + ρ₂₂ = ρ₁ + φρ₀ (total bulk density);
        // (2) with K_b = N = 0 the finite Biot compressional root is
        //     exactly the limp equivalent-fluid wavenumber
        //     (Panneton–Atalla limp = zero-frame-stress elimination).
        let mat = fibrous(FrameModel::Limp, 10.0);
        for f in [100.0, 500.0, 2000.0] {
            let c = mat.biot_coefficients(f);
            let total = c.rho11 + 2.0 * c.rho12 + c.rho22;
            let expected = 10.0 + 0.98 * air().density;
            assert!(
                (total - expected).norm() < 1e-9,
                "f={f}: density sum {total}, expected {expected}"
            );
            let [k_fast, k_slow] = mat.compressional_wavenumbers(f);
            let k_limp = mat.complex_wavenumber(f);
            let rel = (k_slow - k_limp).norm() / k_limp.norm();
            assert!(
                rel < 1e-9,
                "f={f}: Biot limp root {k_slow} vs limp fluid {k_limp}, rel={rel:.2e}"
            );
            assert_eq!(k_fast, k_slow, "degenerate limp root duplicated");
            assert_eq!(mat.shear_wavenumber(f), Complex64::new(0.0, 0.0));
        }
    }

    #[test]
    fn test_elastic_frame_dispersion_three_waves() {
        // Soft foam-like frame: K_b and N of order 10⁵ Pa. Expect two
        // distinct passive compressional waves and a shear wave whose
        // high-frequency speed approaches √(N/ρ_shear,∞).
        let mut mat = fibrous(FrameModel::Rigid, 30.0);
        mat.frame_elasticity = FrameElasticity::isotropic(120_000.0, 40_000.0);
        mat.frame_loss_factor = 0.1;
        for f in [200.0, 1000.0, 4000.0] {
            let [k_fast, k_slow] = mat.compressional_wavenumbers(f);
            assert!(
                k_fast.im >= 0.0 && k_slow.im > 0.0,
                "f={f}: passive branches {k_fast}, {k_slow}"
            );
            assert!(
                k_fast.re.abs() < k_slow.re.abs(),
                "f={f}: fast {k_fast} must lead slow {k_slow}"
            );
            let rel = (k_fast - k_slow).norm() / k_slow.norm();
            assert!(rel > 0.1, "f={f}: waves must be distinct, rel={rel:.3}");
            let k_s = mat.shear_wavenumber(f);
            assert!(k_s.re > 0.0 && k_s.im >= 0.0, "f={f}: shear {k_s}");
        }
    }

    #[test]
    fn test_dissipation_coefficients_positive_and_report_consistent() {
        let mat = fibrous(FrameModel::Limp, 10.0);
        for f in [100.0, 500.0, 2000.0, 8000.0] {
            let report = mat.damping_report(f, Some(0.05));
            assert!(
                report.viscous_dissipation_coeff > 0.0,
                "f={f}: viscous coeff {}",
                report.viscous_dissipation_coeff
            );
            assert!(
                report.thermal_dissipation_coeff > 0.0,
                "f={f}: thermal coeff {}",
                report.thermal_dissipation_coeff
            );
            assert!(report.attenuation_np_per_m > 0.0);
            assert!(
                report.phase_speed_m_per_s > 0.0
                    && report.phase_speed_m_per_s < air().speed_of_sound,
                "f={f}: phase speed {}",
                report.phase_speed_m_per_s
            );
            let eta = report.layer_loss_factor.expect("loss factor present");
            assert!(
                (0.0..2.0).contains(&eta),
                "f={f}: layer loss factor {eta} implausible"
            );
            let alpha = report.absorption.expect("absorption present");
            assert!((0.0..=1.0).contains(&alpha), "f={f}: α={alpha}");
        }
    }

    #[test]
    fn test_jcal_volume_path_matches_jca_at_cylindrical_k0p() {
        let jca = JohnsonChampouxAllard::new(10_000.0, 0.98, 1.0, 80e-6, 160e-6);
        let via_jca = BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jca(jca),
            FrameModel::Limp,
            10.0,
            0.0,
            0.0,
            0.0,
            air(),
        );
        let via_jcal = BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jcal(JohnsonChampouxAllardLafarge::cylindrical_pores(jca)),
            FrameModel::Limp,
            10.0,
            0.0,
            0.0,
            0.0,
            air(),
        );
        for f in [100.0, 1000.0, 5000.0] {
            let a = via_jca.absorption_coefficient(f, 0.05);
            let b = via_jcal.absorption_coefficient(f, 0.05);
            assert!((a - b).abs() < 1e-12, "f={f}: JCA α={a}, JCAL α={b}");
        }
    }

    /// Dense Gaussian elimination with partial pivoting (test sizes only).
    fn dense_solve(mut a: Vec<Vec<Complex64>>, mut b: Vec<Complex64>) -> Vec<Complex64> {
        let n = b.len();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| a[i][col].norm().partial_cmp(&a[j][col].norm()).unwrap())
                .expect("nonempty");
            a.swap(col, pivot);
            b.swap(col, pivot);
            let diag = a[col][col];
            assert!(diag.norm() > 0.0, "singular test system");
            let pivot_row = a[col].clone();
            let pivot_b = b[col];
            for row in (col + 1)..n {
                let factor = a[row][col] / diag;
                if factor.norm() == 0.0 {
                    continue;
                }
                for k in col..n {
                    a[row][k] -= factor * pivot_row[k];
                }
                b[row] -= factor * pivot_b;
            }
        }
        let mut x = vec![Complex64::new(0.0, 0.0); n];
        for i in (0..n).rev() {
            let mut sum = b[i];
            for k in (i + 1)..n {
                sum -= a[i][k] * x[k];
            }
            x[i] = sum / a[i][i];
        }
        x
    }

    #[test]
    fn test_volume_fem_impedance_tube_matches_tmm_field() {
        // Impedance-tube validation of the volume FEM path: a limp
        // fibrous layer in a duct, unit pressure imposed on the exposed
        // face, rigid backing (natural Neumann) at x = L. The exact
        // plane-wave field is p(x) = cos(k_c(L−x))/cos(k_c·L) with the
        // limp wavenumber; the FEM centreline must reproduce it.
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;
        use crate::physics::acoustics::pressure::build_acoustics_assembler;
        use std::collections::HashMap;

        let mat = fibrous(FrameModel::Limp, 10.0);
        let length = 0.05_f64;
        let width = 0.01_f64;
        let segments = 24usize;
        let mut mesh = unit_square_triangles(segments);
        for node in &mut mesh.nodes {
            node.x *= length;
            node.y *= width;
        }
        let assembler = build_acoustics_assembler(&mesh, PolynomialDegree::P1);
        let n = mesh.num_nodes();

        for f in [500.0, 1500.0] {
            let omega = 2.0 * PI * f;
            let coeffs = mat.prebaked_coefficients(omega);
            let csr = assembler.assemble_complex(&coeffs, &HashMap::new());
            // CSR -> dense test system with p = 1 on the x = 0 face.
            let mut a = vec![vec![Complex64::new(0.0, 0.0); n]; n];
            for (i, row) in a.iter_mut().enumerate().take(csr.num_rows) {
                for (j, v) in csr.row_entries(i) {
                    row[j] += v;
                }
            }
            let mut b = vec![Complex64::new(0.0, 0.0); n];
            for (i, node) in mesh.nodes.iter().enumerate() {
                if node.x.abs() < 1e-12 {
                    for entry in &mut a[i] {
                        *entry = Complex64::new(0.0, 0.0);
                    }
                    a[i][i] = Complex64::new(1.0, 0.0);
                    b[i] = Complex64::new(1.0, 0.0);
                }
            }
            let p_fem = dense_solve(a, b);
            let k_c = mat.complex_wavenumber(f);
            let denom = complex_cos(k_c * length);
            let (mut num, mut den) = (0.0, 0.0);
            for (i, node) in mesh.nodes.iter().enumerate() {
                if (node.y - 0.5 * width).abs() > 1e-9 {
                    continue;
                }
                let exact = complex_cos(k_c * (length - node.x)) / denom;
                num += (p_fem[i] - exact).norm_sqr();
                den += exact.norm_sqr();
            }
            let rel_l2 = (num / den).sqrt();
            assert!(
                rel_l2 < 0.03,
                "f={f}: FEM vs TMM centreline rel L2 = {rel_l2:.4}"
            );
        }
    }

    // -- Mixed (u,p) elastic-frame FEM ------------------------------------

    /// Elastic foam of the design probe: ρ₁ = 30 kg/m³, K_b = 120 kPa,
    /// N = 40 kPa, η_s = 0.1 on the fibrous JCA base.
    fn elastic_foam() -> BiotAcousticMaterial {
        BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jca(JohnsonChampouxAllard::new(
                10_000.0, 0.98, 1.0, 80e-6, 160e-6,
            )),
            FrameModel::Rigid,
            30.0,
            120_000.0,
            40_000.0,
            0.1,
            air(),
        )
    }

    #[test]
    fn test_up_coefficients_reproduce_limp_density() {
        // Eliminating u from the (u,p) system at zero frame stiffness
        // gives 1/ρ_limp = 1/ρ_eq + γ̃²/ρ̃ exactly (Bécot–Jaouen);
        // this pins up_coefficients to the validated limp path.
        let mat = fibrous(FrameModel::Limp, 10.0);
        for f in [100.0, 700.0, 3000.0] {
            let c = mat.up_coefficients(f);
            let rho_limp_from_up =
                1.0 / (1.0 / c.rho_eq + c.gamma_tilde * c.gamma_tilde / c.rho_tilde);
            let rho_limp = mat.effective_density(f);
            let rel = (rho_limp_from_up - rho_limp).norm() / rho_limp.norm();
            assert!(rel < 1e-12, "f={f}: (u,p)-elimination rel err {rel:.2e}");
        }
    }

    /// Analytic Biot layer oracle (independent of the FEM assembly):
    /// fast/slow plane-wave superposition in a layer bonded and sealed
    /// at x = L (u = U = 0), with p = 1 and total σ_xx = −1 imposed at
    /// x = 0. Returns the surface impedance Z_s = 1/v_face. Verified
    /// against rigid-frame TMM during development (rel. err < 2e-5 at
    /// K_b = N = 1e10).
    fn biot_layer_oracle_zs(mat: &BiotAcousticMaterial, f: f64, length: f64) -> Complex64 {
        biot_layer_oracle_zs_p(mat, f, length, None)
    }

    /// Oracle with an explicit longitudinal Biot modulus `P` override
    /// (anisotropic frames: `P_x = (1−φ)²K_f/φ + C₁₁*` along x).
    fn biot_layer_oracle_zs_p(
        mat: &BiotAcousticMaterial,
        f: f64,
        length: f64,
        p_override: Option<Complex64>,
    ) -> Complex64 {
        let omega = 2.0 * PI * f;
        let mut c = mat.biot_coefficients(f);
        let ks = match p_override {
            Some(p) => {
                c.p = p;
                // Roots of the same quadratic with the overridden P.
                let a = c.p * c.r - c.q * c.q;
                let b = -omega * omega * (c.p * c.rho22 + c.r * c.rho11 - 2.0 * c.q * c.rho12);
                let d = omega.powi(4) * (c.rho11 * c.rho22 - c.rho12 * c.rho12);
                let disc = (b * b - 4.0 * a * d).sqrt();
                [
                    passive_sqrt((-b - disc) / (2.0 * a)),
                    passive_sqrt((-b + disc) / (2.0 * a)),
                ]
            }
            None => mat.compressional_wavenumbers(f),
        };
        let phi = mat.porosity();
        let j = Complex64::new(0.0, 1.0);
        let mut m = vec![vec![Complex64::new(0.0, 0.0); 4]; 4];
        let mut rhs = vec![Complex64::new(0.0, 0.0); 4];
        let mut mus = [Complex64::new(0.0, 0.0); 2];
        for (i, k) in ks.iter().enumerate() {
            let k2 = k * k;
            let mu = -(c.q * k2 - omega * omega * c.rho12) / (c.r * k2 - omega * omega * c.rho22);
            mus[i] = mu;
            let (ep, em) = ((j * k * length).exp(), (-j * k * length).exp());
            m[0][2 * i] = ep;
            m[0][2 * i + 1] = em;
            m[1][2 * i] = mu * ep;
            m[1][2 * i + 1] = mu * em;
            m[2][2 * i] = -j * k * (c.q + mu * c.r) / phi;
            m[2][2 * i + 1] = j * k * (c.q + mu * c.r) / phi;
            m[3][2 * i] = j * k * (c.p + mu * c.q);
            m[3][2 * i + 1] = -j * k * (c.p + mu * c.q);
        }
        rhs[2] = Complex64::new(1.0, 0.0);
        rhs[3] = Complex64::new(-1.0, 0.0);
        let x = dense_solve(m, rhs);
        let u0: Complex64 = (0..2).map(|i| x[2 * i] + x[2 * i + 1]).sum();
        let big_u0: Complex64 = (0..2).map(|i| mus[i] * (x[2 * i] + x[2 * i + 1])).sum();
        let v_face = -j * omega * ((1.0 - phi) * u0 + phi * big_u0);
        1.0 / v_face
    }

    /// Solve the (u,p) impedance tube by dense elimination in-test.
    ///
    /// Bonded frame (u = 0) at x = L, side rollers (u_y = 0), pore
    /// pressure p = 1 and the physical exposed-face traction
    /// t̄_x = φ − γ̃ (see module docs) at x = 0. Returns
    /// (centreline pressures, face centreline u_x, ∂p/∂x at the face).
    fn solve_up_tube(
        mat: &BiotAcousticMaterial,
        f: f64,
    ) -> (Vec<(f64, Complex64)>, Complex64, Complex64) {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;

        let length = 0.05_f64;
        let width = 0.01_f64;
        let segments = 16usize;
        let mut mesh = unit_square_triangles(segments);
        for node in &mut mesh.nodes {
            node.x *= length;
            node.y *= width;
        }
        let omega = 2.0 * PI * f;
        let mixed = assemble_biot_up_system(
            mat,
            &mesh,
            PolynomialDegree::P1,
            PolynomialDegree::P1,
            omega,
        )
        .expect("checked (u,p) assembly");
        let n_u = mixed.n_dofs_0;
        let n_total = n_u + mixed.n_dofs_1;
        let mono = mixed.to_monolithic();
        let mut a = vec![vec![Complex64::new(0.0, 0.0); n_total]; n_total];
        for k in 0..mono.nnz() {
            a[mono.rows[k]][mono.cols[k]] += mono.values[k];
        }
        let mut b = vec![Complex64::new(0.0, 0.0); n_total];
        let u_dof = |node: usize, comp: usize| node * 2 + comp;
        let p_dof = |node: usize| n_u + node;
        let set_dirichlet =
            |a: &mut Vec<Vec<Complex64>>, b: &mut Vec<Complex64>, dof: usize, val: Complex64| {
                for entry in &mut a[dof] {
                    *entry = Complex64::new(0.0, 0.0);
                }
                a[dof][dof] = Complex64::new(1.0, 0.0);
                b[dof] = val;
            };
        // Exposed-face traction load t̄_x = φ − γ̃ on x = 0 u_x DOFs,
        // distributed by tributary edge length.
        let gamma = mat.up_coefficients(f).gamma_tilde;
        let traction_x = mat.porosity() - gamma;
        let mut face_nodes: Vec<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.x.abs() < 1e-12)
            .map(|(i, _)| i)
            .collect();
        face_nodes.sort_by(|&i, &j| mesh.nodes[i].y.partial_cmp(&mesh.nodes[j].y).unwrap());
        for (idx, &node) in face_nodes.iter().enumerate() {
            let y_prev = if idx == 0 {
                mesh.nodes[node].y
            } else {
                0.5 * (mesh.nodes[face_nodes[idx - 1]].y + mesh.nodes[node].y)
            };
            let y_next = if idx + 1 == face_nodes.len() {
                mesh.nodes[node].y
            } else {
                0.5 * (mesh.nodes[node].y + mesh.nodes[face_nodes[idx + 1]].y)
            };
            b[u_dof(node, 0)] += traction_x * (y_next - y_prev);
        }
        for (node, pos) in mesh.nodes.iter().enumerate() {
            if (pos.x - length).abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, u_dof(node, 0), Complex64::new(0.0, 0.0));
                set_dirichlet(&mut a, &mut b, u_dof(node, 1), Complex64::new(0.0, 0.0));
            }
            if pos.y.abs() < 1e-12 || (pos.y - width).abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, u_dof(node, 1), Complex64::new(0.0, 0.0));
            }
            if pos.x.abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, p_dof(node), Complex64::new(1.0, 0.0));
            }
        }
        let x = dense_solve(a, b);
        let mut centreline: Vec<(f64, Complex64)> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| (node.y - 0.5 * width).abs() < 1e-9)
            .map(|(i, node)| (node.x, x[p_dof(i)]))
            .collect();
        centreline.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let face_node = mesh
            .nodes
            .iter()
            .position(|node| node.x.abs() < 1e-12 && (node.y - 0.5 * width).abs() < 1e-9)
            .expect("centreline face node");
        let u_face = x[u_dof(face_node, 0)];
        let dp_dx = (centreline[1].1 - centreline[0].1) / (centreline[1].0 - centreline[0].0);
        (centreline, u_face, dp_dx)
    }

    #[test]
    fn test_up_fem_surface_impedance_matches_biot_oracle() {
        let mat = elastic_foam();
        let length = 0.05;
        for f in [400.0, 1200.0] {
            let omega = 2.0 * PI * f;
            let (_, u_face, dp_dx) = solve_up_tube(&mat, f);
            let c = mat.biot_coefficients(f);
            let phi = mat.porosity();
            // Fluid displacement at the face from the Biot momentum
            // relation U = φ∇p/(ω²ρ₂₂) − (ρ₁₂/ρ₂₂)u.
            let big_u_face = phi * dp_dx / (omega * omega * c.rho22) - (c.rho12 / c.rho22) * u_face;
            let v_face = -Complex64::new(0.0, omega) * ((1.0 - phi) * u_face + phi * big_u_face);
            let z_fem = 1.0 / v_face;
            let z_oracle = biot_layer_oracle_zs(&mat, f, length);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: FEM Z_s = {z_fem}, Biot oracle {z_oracle}, rel={rel:.3}"
            );
            assert!(z_fem.re > 0.0, "f={f}: passive Z_s required, got {z_fem}");
        }
    }

    #[test]
    fn test_up_assembly_3d_smoke() {
        // Exercises the 3-D Voigt path of the frame block: checked
        // assembly on a tetrahedron mesh must produce finite blocks
        // of the expected sizes.
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_cube_tetrahedra;

        let mat = elastic_foam();
        let mesh = unit_cube_tetrahedra(2);
        let mixed = assemble_biot_up_system(
            &mat,
            &mesh,
            PolynomialDegree::P1,
            PolynomialDegree::P1,
            2.0 * PI * 500.0,
        )
        .expect("3-D (u,p) assembly");
        assert_eq!(mixed.n_dofs_0, 3 * mesh.num_nodes());
        assert_eq!(mixed.n_dofs_1, mesh.num_nodes());
        for block in [
            &mixed.block_00,
            &mixed.block_01,
            &mixed.block_10,
            &mixed.block_11,
        ] {
            assert!(block.nnz() > 0);
            assert!(
                block.values.iter().all(|v| v.is_finite()),
                "non-finite entry in (u,p) block"
            );
        }
    }

    #[test]
    fn test_up_fem_rigid_limit_matches_equivalent_fluid_field() {
        // Stiff frame (K_b = N = 1e9 Pa): the (u,p) pressure field
        // must collapse onto the rigid equivalent-fluid standing wave.
        let mut mat = elastic_foam();
        mat.frame_elasticity = FrameElasticity::isotropic(1.0e9, 1.0e9);
        let f = 500.0;
        let length = 0.05;
        let (centreline, u_face, _) = solve_up_tube(&mat, f);
        assert!(
            u_face.norm() < 1e-7,
            "rigid-limit frame motion should vanish: u_face = {u_face}"
        );
        let rigid = fibrous(FrameModel::Rigid, 30.0);
        let k_c = rigid.complex_wavenumber(f);
        let denom = complex_cos(k_c * length);
        let (mut num, mut den) = (0.0, 0.0);
        for (x_pos, p) in &centreline {
            let exact = complex_cos(k_c * (length - x_pos)) / denom;
            num += (p - exact).norm_sqr();
            den += exact.norm_sqr();
        }
        let rel_l2 = (num / den).sqrt();
        assert!(
            rel_l2 < 0.03,
            "(u,p) rigid limit vs equivalent-fluid field rel L2 = {rel_l2:.4}"
        );
    }

    // -- Anisotropic frame moduli -------------------------------------------

    #[test]
    fn test_orthotropic_voigt_reduces_to_isotropic() {
        let (k_b, n_shear) = (120_000.0, 40_000.0);
        let iso = FrameElasticity::isotropic(k_b, n_shear);
        let young = 9.0 * k_b * n_shear / (3.0 * k_b + n_shear);
        let nu = (3.0 * k_b - 2.0 * n_shear) / (2.0 * (3.0 * k_b + n_shear));
        let ortho = FrameElasticity::Orthotropic {
            young: [young; 3],
            poisson: [nu; 3],
            shear: [n_shear; 3],
        };
        let (c_iso, c_ortho) = (iso.voigt_matrix(), ortho.voigt_matrix());
        for i in 0..6 {
            for j in 0..6 {
                let rel = (c_ortho[i][j] - c_iso[i][j]).abs() / (1.0 + c_iso[i][j].abs());
                assert!(
                    rel < 1e-9,
                    "C[{i}][{j}]: {} vs {}",
                    c_ortho[i][j],
                    c_iso[i][j]
                );
            }
        }
        assert!((ortho.bulk_modulus() - k_b).abs() / k_b < 1e-12);
        assert!((ortho.shear_modulus() - n_shear).abs() / n_shear < 1e-12);
        // General Voigt input round-trips.
        let general = FrameElasticity::Voigt(c_iso);
        assert_eq!(general.voigt_matrix(), c_iso);
        assert!(FrameElasticity::isotropic(0.0, 0.0).is_zero());
        assert!(!iso.is_zero());
    }

    #[test]
    fn test_anisotropic_up_fem_matches_oracle() {
        // Transversely isotropic felt: stiff through-thickness (x,
        // the propagation direction), softer in-plane. The (u,p) FEM
        // must reproduce the analytic Biot layer impedance with the
        // longitudinal modulus P_x = (1−φ)²K_f/φ + C₁₁*.
        let mut mat = elastic_foam();
        mat.frame_elasticity = FrameElasticity::Orthotropic {
            young: [400_000.0, 80_000.0, 80_000.0],
            poisson: [0.1, 0.1, 0.1],
            shear: [30_000.0, 30_000.0, 30_000.0],
        };
        let length = 0.05;
        for f in [400.0, 1200.0] {
            let omega = 2.0 * PI * f;
            let (_, u_face, dp_dx) = solve_up_tube(&mat, f);
            let c = mat.biot_coefficients(f);
            let phi = mat.porosity();
            let big_u_face = phi * dp_dx / (omega * omega * c.rho22) - (c.rho12 / c.rho22) * u_face;
            let v_face = -Complex64::new(0.0, omega) * ((1.0 - phi) * u_face + phi * big_u_face);
            let z_fem = 1.0 / v_face;
            // P_x from the (u,p) coefficients' Voigt matrix.
            let up = mat.up_coefficients(f);
            let k_f = phi * mat.effective_bulk_modulus(f);
            let p_x = (1.0 - phi).powi(2) * k_f / phi + up.frame_voigt[0][0];
            let z_oracle = biot_layer_oracle_zs_p(&mat, f, length, Some(p_x));
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: anisotropic FEM Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
        }
    }

    // -- Monolithic multilayer trim ----------------------------------------

    /// Two-layer analytic Biot oracle: fast/slow waves per layer,
    /// continuity of (u, U, p, σ) at the interface, bonded/sealed back.
    fn biot_two_layer_oracle_zs(
        mats: [&BiotAcousticMaterial; 2],
        f: f64,
        thicknesses: [f64; 2],
    ) -> Complex64 {
        let omega = 2.0 * PI * f;
        let phi = mats[0].porosity();
        let j = Complex64::new(0.0, 1.0);
        // Wave basis per layer: rows (u, U, p, σ) for [A+, B−] per wave.
        let layer_rows = |mat: &BiotAcousticMaterial, dx: f64| -> [[Complex64; 4]; 4] {
            let c = mat.biot_coefficients(f);
            let ks = mat.compressional_wavenumbers(f);
            let mut rows = [[Complex64::new(0.0, 0.0); 4]; 4];
            for (i, k) in ks.iter().enumerate() {
                let k2 = k * k;
                let mu =
                    -(c.q * k2 - omega * omega * c.rho12) / (c.r * k2 - omega * omega * c.rho22);
                let (ep, em) = ((j * k * dx).exp(), (-j * k * dx).exp());
                rows[0][2 * i] = ep;
                rows[0][2 * i + 1] = em;
                rows[1][2 * i] = mu * ep;
                rows[1][2 * i + 1] = mu * em;
                rows[2][2 * i] = -j * k * (c.q + mu * c.r) / phi * ep;
                rows[2][2 * i + 1] = j * k * (c.q + mu * c.r) / phi * em;
                rows[3][2 * i] = j * k * (c.p + mu * c.q) * ep;
                rows[3][2 * i + 1] = -j * k * (c.p + mu * c.q) * em;
            }
            rows
        };
        let mut m = vec![vec![Complex64::new(0.0, 0.0); 8]; 8];
        let mut rhs = vec![Complex64::new(0.0, 0.0); 8];
        let face = layer_rows(mats[0], 0.0);
        m[0][..4].copy_from_slice(&face[2]);
        rhs[0] = Complex64::new(1.0, 0.0);
        m[1][..4].copy_from_slice(&face[3]);
        rhs[1] = Complex64::new(-1.0, 0.0);
        let left = layer_rows(mats[0], thicknesses[0]);
        let right = layer_rows(mats[1], 0.0);
        for r in 0..4 {
            m[2 + r][..4].copy_from_slice(&left[r]);
            for cidx in 0..4 {
                m[2 + r][4 + cidx] = -right[r][cidx];
            }
        }
        let back = layer_rows(mats[1], thicknesses[1]);
        m[6][4..].copy_from_slice(&back[0]);
        m[7][4..].copy_from_slice(&back[1]);
        let x = dense_solve(m, rhs);
        let u0: Complex64 = face[0].iter().zip(&x[..4]).map(|(a, b)| a * b).sum();
        let big_u0: Complex64 = face[1].iter().zip(&x[..4]).map(|(a, b)| a * b).sum();
        let v_face = -j * omega * ((1.0 - phi) * u0 + phi * big_u0);
        1.0 / v_face
    }

    /// Solve a two-layer (u,p) tube marked at `interface_x`; returns Z_s.
    fn solve_multilayer_tube_zs(
        mats: [&BiotAcousticMaterial; 2],
        f: f64,
        interface_x: f64,
    ) -> Complex64 {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;

        let length = 0.05_f64;
        let width = 0.01_f64;
        let segments = 20usize;
        let mut mesh = unit_square_triangles(segments);
        for node in &mut mesh.nodes {
            node.x *= length;
            node.y *= width;
        }
        for element in &mut mesh.elements {
            let cx: f64 = element
                .vertices()
                .iter()
                .map(|&v| mesh.nodes[v].x)
                .sum::<f64>()
                / element.vertices().len() as f64;
            element.marker = if cx < interface_x { 1 } else { 2 };
        }
        let omega = 2.0 * PI * f;
        let mixed = assemble_biot_up_multilayer(
            &[(1, mats[0]), (2, mats[1])],
            &mesh,
            PolynomialDegree::P1,
            PolynomialDegree::P1,
            omega,
        )
        .expect("multilayer assembly");
        let n_u = mixed.n_dofs_0;
        let n_total = n_u + mixed.n_dofs_1;
        let mono = mixed.to_monolithic();
        let mut a = vec![vec![Complex64::new(0.0, 0.0); n_total]; n_total];
        for k in 0..mono.nnz() {
            a[mono.rows[k]][mono.cols[k]] += mono.values[k];
        }
        let mut b = vec![Complex64::new(0.0, 0.0); n_total];
        let u_dof = |node: usize, comp: usize| node * 2 + comp;
        let p_dof = |node: usize| n_u + node;
        // Face load from layer 1 (exposed) coefficients.
        let traction_x = mats[0].porosity() - mats[0].up_coefficients(f).gamma_tilde;
        let mut face_nodes: Vec<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.x.abs() < 1e-12)
            .map(|(i, _)| i)
            .collect();
        face_nodes.sort_by(|&i, &j| mesh.nodes[i].y.partial_cmp(&mesh.nodes[j].y).unwrap());
        for (idx, &node) in face_nodes.iter().enumerate() {
            let y_prev = if idx == 0 {
                mesh.nodes[node].y
            } else {
                0.5 * (mesh.nodes[face_nodes[idx - 1]].y + mesh.nodes[node].y)
            };
            let y_next = if idx + 1 == face_nodes.len() {
                mesh.nodes[node].y
            } else {
                0.5 * (mesh.nodes[node].y + mesh.nodes[face_nodes[idx + 1]].y)
            };
            b[u_dof(node, 0)] += traction_x * (y_next - y_prev);
        }
        let set_dirichlet =
            |a: &mut Vec<Vec<Complex64>>, b: &mut Vec<Complex64>, dof: usize, val: Complex64| {
                for entry in &mut a[dof] {
                    *entry = Complex64::new(0.0, 0.0);
                }
                a[dof][dof] = Complex64::new(1.0, 0.0);
                b[dof] = val;
            };
        for (node, pos) in mesh.nodes.iter().enumerate() {
            if (pos.x - length).abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, u_dof(node, 0), Complex64::new(0.0, 0.0));
                set_dirichlet(&mut a, &mut b, u_dof(node, 1), Complex64::new(0.0, 0.0));
            }
            if pos.y.abs() < 1e-12 || (pos.y - width).abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, u_dof(node, 1), Complex64::new(0.0, 0.0));
            }
            if pos.x.abs() < 1e-12 {
                set_dirichlet(&mut a, &mut b, p_dof(node), Complex64::new(1.0, 0.0));
            }
        }
        let x = dense_solve(a, b);
        let centreline: Vec<(f64, Complex64)> = {
            let mut rows: Vec<(f64, Complex64)> = mesh
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| (node.y - 0.5 * width).abs() < 1e-9)
                .map(|(i, node)| (node.x, x[p_dof(i)]))
                .collect();
            rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            rows
        };
        let face_node = mesh
            .nodes
            .iter()
            .position(|node| node.x.abs() < 1e-12 && (node.y - 0.5 * width).abs() < 1e-9)
            .expect("centreline face node");
        let u_face = x[u_dof(face_node, 0)];
        let dp_dx = (centreline[1].1 - centreline[0].1) / (centreline[1].0 - centreline[0].0);
        let c = mats[0].biot_coefficients(f);
        let phi = mats[0].porosity();
        let big_u_face = phi * dp_dx / (omega * omega * c.rho22) - (c.rho12 / c.rho22) * u_face;
        let v_face = -Complex64::new(0.0, omega) * ((1.0 - phi) * u_face + phi * big_u_face);
        1.0 / v_face
    }

    fn stiff_foam() -> BiotAcousticMaterial {
        BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jca(JohnsonChampouxAllard::new(
                30_000.0, 0.98, 1.0, 60e-6, 120e-6,
            )),
            FrameModel::Rigid,
            60.0,
            300_000.0,
            120_000.0,
            0.15,
            air(),
        )
    }

    #[test]
    fn test_multilayer_up_fem_matches_two_layer_oracle() {
        let soft = elastic_foam();
        let stiff = stiff_foam();
        for f in [300.0, 700.0, 1500.0] {
            let z_fem = solve_multilayer_tube_zs([&soft, &stiff], f, 0.03);
            let z_oracle = biot_two_layer_oracle_zs([&soft, &stiff], f, [0.03, 0.02]);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: multilayer FEM Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
            assert!(z_fem.re > 0.0, "f={f}: passive Z_s required, got {z_fem}");
        }
    }

    #[test]
    fn test_multilayer_identical_layers_match_single_layer() {
        // Interface corrections must cancel for identical materials:
        // two 25 mm halves reproduce the single-layer impedance.
        let mat = elastic_foam();
        let f = 700.0;
        let z_two = solve_multilayer_tube_zs([&mat, &mat], f, 0.025);
        let z_one = biot_layer_oracle_zs(&mat, f, 0.05);
        let rel = (z_two - z_one).norm() / z_one.norm();
        assert!(
            rel < 0.08,
            "identical-layer stack Z_s = {z_two} vs single-layer oracle {z_one}, rel={rel:.3}"
        );
    }

    /// Wave-basis rows (u, U, p, σ) of one poroelastic layer at `dx`.
    fn poro_wave_rows(mat: &BiotAcousticMaterial, f: f64, dx: f64) -> [[Complex64; 4]; 4] {
        let omega = 2.0 * PI * f;
        let c = mat.biot_coefficients(f);
        let phi = mat.porosity();
        let j = Complex64::new(0.0, 1.0);
        let mut rows = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (i, k) in mat.compressional_wavenumbers(f).iter().enumerate() {
            let k2 = k * k;
            let mu = -(c.q * k2 - omega * omega * c.rho12) / (c.r * k2 - omega * omega * c.rho22);
            let (ep, em) = ((j * k * dx).exp(), (-j * k * dx).exp());
            rows[0][2 * i] = ep;
            rows[0][2 * i + 1] = em;
            rows[1][2 * i] = mu * ep;
            rows[1][2 * i + 1] = mu * em;
            rows[2][2 * i] = -j * k * (c.q + mu * c.r) / phi * ep;
            rows[2][2 * i + 1] = j * k * (c.q + mu * c.r) / phi * em;
            rows[3][2 * i] = j * k * (c.p + mu * c.q) * ep;
            rows[3][2 * i + 1] = -j * k * (c.p + mu * c.q) * em;
        }
        rows
    }

    fn face_impedance_from_rows(
        mat: &BiotAcousticMaterial,
        f: f64,
        face: &[[Complex64; 4]; 4],
        amps: &[Complex64],
    ) -> Complex64 {
        let omega = 2.0 * PI * f;
        let phi = mat.porosity();
        let u0: Complex64 = face[0].iter().zip(amps).map(|(a, b)| a * b).sum();
        let big_u0: Complex64 = face[1].iter().zip(amps).map(|(a, b)| a * b).sum();
        1.0 / (-Complex64::new(0.0, omega) * ((1.0 - phi) * u0 + phi * big_u0))
    }

    /// Oracle: poroelastic layer backed by an air cavity + rigid wall.
    fn oracle_poro_air_zs(mat: &BiotAcousticMaterial, f: f64, l1: f64, depth: f64) -> Complex64 {
        let omega = 2.0 * PI * f;
        let phi = mat.porosity();
        let rho_c = mat.fluid.density * mat.fluid.speed_of_sound;
        let z_cav = Complex64::new(
            0.0,
            rho_c / (omega * depth / mat.fluid.speed_of_sound).tan(),
        );
        let face = poro_wave_rows(mat, f, 0.0);
        let back = poro_wave_rows(mat, f, l1);
        let mut m = vec![vec![Complex64::new(0.0, 0.0); 4]; 4];
        let mut rhs = vec![Complex64::new(0.0, 0.0); 4];
        m[0].copy_from_slice(&face[2]);
        rhs[0] = Complex64::new(1.0, 0.0);
        m[1].copy_from_slice(&face[3]);
        rhs[1] = Complex64::new(-1.0, 0.0);
        for k in 0..4 {
            let v_tot = -Complex64::new(0.0, omega) * ((1.0 - phi) * back[0][k] + phi * back[1][k]);
            m[2][k] = back[2][k] - z_cav * v_tot;
            m[3][k] = back[3][k] + back[2][k];
        }
        let amps = dense_solve(m, rhs);
        face_impedance_from_rows(mat, f, &face, &amps)
    }

    /// Oracle: poroelastic layer bonded to an elastic rod fixed at its back.
    fn oracle_poro_panel_zs(
        mat: &BiotAcousticMaterial,
        f: f64,
        l1: f64,
        panel_thickness: f64,
        panel_longitudinal: Complex64,
        panel_density: f64,
    ) -> Complex64 {
        let omega = 2.0 * PI * f;
        let k_e = omega * (panel_density / panel_longitudinal).sqrt();
        let k_rod = -panel_longitudinal * k_e / (k_e * panel_thickness).tan();
        let face = poro_wave_rows(mat, f, 0.0);
        let back = poro_wave_rows(mat, f, l1);
        let mut m = vec![vec![Complex64::new(0.0, 0.0); 4]; 4];
        let mut rhs = vec![Complex64::new(0.0, 0.0); 4];
        m[0].copy_from_slice(&face[2]);
        rhs[0] = Complex64::new(1.0, 0.0);
        m[1].copy_from_slice(&face[3]);
        rhs[1] = Complex64::new(-1.0, 0.0);
        for k in 0..4 {
            m[2][k] = back[1][k] - back[0][k]; // sealed: U = u
            m[3][k] = back[3][k] - k_rod * back[0][k];
        }
        let amps = dense_solve(m, rhs);
        face_impedance_from_rows(mat, f, &face, &amps)
    }

    /// Oracle: poroelastic layer, MPP sheet, air cavity, rigid wall.
    fn oracle_poro_mpp_air_zs(
        mat: &BiotAcousticMaterial,
        panel: &crate::physics::acoustics::pressure::microperforated::MicroperforatedPanel,
        f: f64,
        l1: f64,
        depth: f64,
    ) -> Complex64 {
        let omega = 2.0 * PI * f;
        let phi = mat.porosity();
        let rho_c = mat.fluid.density * mat.fluid.speed_of_sound;
        let z_cav = Complex64::new(
            0.0,
            rho_c / (omega * depth / mat.fluid.speed_of_sound).tan(),
        );
        let z_t = panel.transfer_impedance(f);
        let face = poro_wave_rows(mat, f, 0.0);
        let back = poro_wave_rows(mat, f, l1);
        let mut m = vec![vec![Complex64::new(0.0, 0.0); 4]; 4];
        let mut rhs = vec![Complex64::new(0.0, 0.0); 4];
        m[0].copy_from_slice(&face[2]);
        rhs[0] = Complex64::new(1.0, 0.0);
        m[1].copy_from_slice(&face[3]);
        rhs[1] = Complex64::new(-1.0, 0.0);
        for k in 0..4 {
            let v_tot = -Complex64::new(0.0, omega) * ((1.0 - phi) * back[0][k] + phi * back[1][k]);
            let v_rel = -Complex64::new(0.0, omega) * phi * (back[1][k] - back[0][k]);
            m[2][k] = back[2][k] - z_t * v_rel - z_cav * v_tot;
            m[3][k] = back[3][k] + z_cav * v_tot;
        }
        let amps = dense_solve(m, rhs);
        face_impedance_from_rows(mat, f, &face, &amps)
    }

    /// Generic trim-stack tube solve (any degree pairing) returning Z_s.
    ///
    /// Mesh markers are assigned by the x-intervals in `spans`
    /// (marker, x_end); BCs mirror `solve_up_tube`: bonded back,
    /// side rollers, face p = 1 with the physical traction of the
    /// exposed (first) layer.
    fn solve_trim_tube_zs(
        layers: &[(i32, TrimLayer<'_>)],
        mpp: &[MppInterface<'_>],
        spans: &[(i32, f64)],
        f: f64,
        u_degree: PolynomialDegree,
        p_degree: PolynomialDegree,
        segments: usize,
    ) -> Complex64 {
        use crate::mesh::unit_square_triangles;
        use crate::spaces::{FunctionSpace, H1Space, VectorH1Space};

        let length = 0.05_f64;
        let width = 0.01_f64;
        let mut mesh = unit_square_triangles(segments);
        for node in &mut mesh.nodes {
            node.x *= length;
            node.y *= width;
        }
        for element in &mut mesh.elements {
            let cx: f64 = element
                .vertices()
                .iter()
                .map(|&v| mesh.nodes[v].x)
                .sum::<f64>()
                / element.vertices().len() as f64;
            element.marker = spans
                .iter()
                .find(|(_, x_end)| cx <= *x_end + 1e-12)
                .map(|(marker, _)| *marker)
                .expect("span covers element");
        }
        let omega = 2.0 * PI * f;
        let mixed = assemble_biot_trim_stack(layers, mpp, &mesh, u_degree, p_degree, omega)
            .expect("trim stack assembly");
        let u_space = VectorH1Space::new(u_degree, 2);
        let p_space = H1Space::new(p_degree);
        let u_coords = u_space.dof_coordinates(&mesh).expect("u dof coords");
        let p_coords = p_space.dof_coordinates(&mesh).expect("p dof coords");
        let n_u = mixed.n_dofs_0;
        let n_total = n_u + mixed.n_dofs_1;
        let mono = mixed.to_monolithic();
        let mut a = vec![vec![Complex64::new(0.0, 0.0); n_total]; n_total];
        for k in 0..mono.nnz() {
            a[mono.rows[k]][mono.cols[k]] += mono.values[k];
        }
        let mut b = vec![Complex64::new(0.0, 0.0); n_total];
        // Face traction from the exposed layer (span order = x order).
        let exposed = layers
            .iter()
            .find(|(m, _)| *m == spans[0].0)
            .map(|(_, l)| l)
            .expect("exposed layer");
        let (phi_face, gamma_face, face_mat) = match exposed {
            TrimLayer::Poroelastic(mat) => (
                mat.porosity(),
                mat.up_coefficients(f).gamma_tilde,
                Some(*mat),
            ),
            _ => (1.0, Complex64::new(0.0, 0.0), None),
        };
        let traction_x = phi_face - gamma_face;
        let mut face_u: Vec<usize> = (0..n_u)
            .filter(|&dof| u_coords[dof][0].abs() < 1e-9 && dof % 2 == 0)
            .collect();
        face_u.sort_by(|&i, &j| u_coords[i][1].partial_cmp(&u_coords[j][1]).unwrap());
        for (idx, &dof) in face_u.iter().enumerate() {
            let y = u_coords[dof][1];
            let y_prev = if idx == 0 {
                y
            } else {
                0.5 * (u_coords[face_u[idx - 1]][1] + y)
            };
            let y_next = if idx + 1 == face_u.len() {
                y
            } else {
                0.5 * (y + u_coords[face_u[idx + 1]][1])
            };
            b[dof] += traction_x * (y_next - y_prev);
        }
        let mut dirichlet: Vec<(usize, Complex64)> = Vec::new();
        for (dof, coord) in u_coords.iter().enumerate().take(n_u) {
            let (x, y) = (coord[0], coord[1]);
            if (x - length).abs() < 1e-9
                || (dof % 2 == 1 && (y.abs() < 1e-9 || (y - width).abs() < 1e-9))
            {
                dirichlet.push((dof, Complex64::new(0.0, 0.0)));
            }
        }
        for (dof, coord) in p_coords.iter().enumerate() {
            if coord[0].abs() < 1e-9 {
                dirichlet.push((n_u + dof, Complex64::new(1.0, 0.0)));
            }
        }
        for (dof, val) in dirichlet {
            for entry in &mut a[dof] {
                *entry = Complex64::new(0.0, 0.0);
            }
            a[dof][dof] = Complex64::new(1.0, 0.0);
            b[dof] = val;
        }
        let x = dense_solve(a, b);
        // Centreline extraction in the exposed layer.
        let mut centreline: Vec<(f64, Complex64)> = p_coords
            .iter()
            .enumerate()
            .filter(|(_, c)| (c[1] - 0.5 * width).abs() < 1e-9)
            .map(|(dof, c)| (c[0], x[n_u + dof]))
            .collect();
        centreline.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        centreline.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-12);
        let u_face = (0..n_u)
            .find(|&dof| {
                dof % 2 == 0
                    && u_coords[dof][0].abs() < 1e-9
                    && (u_coords[dof][1] - 0.5 * width).abs() < 1e-9
            })
            .map(|dof| x[dof])
            .expect("face centreline u dof");
        let dp_dx = (centreline[1].1 - centreline[0].1) / (centreline[1].0 - centreline[0].0);
        let mat = face_mat.expect("exposed layer is poroelastic in these tests");
        let c = mat.biot_coefficients(f);
        let phi = mat.porosity();
        let big_u_face = phi * dp_dx / (omega * omega * c.rho22) - (c.rho12 / c.rho22) * u_face;
        let v_face = -Complex64::new(0.0, omega) * ((1.0 - phi) * u_face + phi * big_u_face);
        1.0 / v_face
    }

    #[test]
    fn test_multilayer_p2p1_matches_two_layer_oracle() {
        let soft = elastic_foam();
        let stiff = stiff_foam();
        let layers = [
            (1, TrimLayer::Poroelastic(&soft)),
            (2, TrimLayer::Poroelastic(&stiff)),
        ];
        for f in [700.0, 1500.0] {
            let z_fem = solve_trim_tube_zs(
                &layers,
                &[],
                &[(1, 0.03), (2, 0.05)],
                f,
                PolynomialDegree::P2,
                PolynomialDegree::P1,
                10,
            );
            let z_oracle = biot_two_layer_oracle_zs([&soft, &stiff], f, [0.03, 0.02]);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: P2/P1 multilayer Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
        }
    }

    #[test]
    fn test_trim_poro_air_gap_matches_oracle() {
        let mat = elastic_foam();
        let layers = [
            (1, TrimLayer::Poroelastic(&mat)),
            (2, TrimLayer::Air(FluidProperties::air_20c())),
        ];
        for f in [300.0, 700.0, 1500.0] {
            let z_fem = solve_trim_tube_zs(
                &layers,
                &[],
                &[(1, 0.03), (2, 0.05)],
                f,
                PolynomialDegree::P1,
                PolynomialDegree::P1,
                20,
            );
            let z_oracle = oracle_poro_air_zs(&mat, f, 0.03, 0.02);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: poro|air FEM Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
            assert!(z_fem.re > 0.0, "f={f}: passive Z_s required, got {z_fem}");
        }
    }

    #[test]
    fn test_trim_poro_panel_matches_oracle() {
        let mat = elastic_foam();
        let panel_elasticity = FrameElasticity::isotropic(1.4e9, 0.8e9);
        let layers = [
            (1, TrimLayer::Poroelastic(&mat)),
            (
                2,
                TrimLayer::Panel {
                    density: 2700.0,
                    elasticity: panel_elasticity,
                    loss_factor: 0.01,
                },
            ),
        ];
        let longitudinal = Complex64::new(panel_elasticity.longitudinal_modulus(0), 0.0)
            * Complex64::new(1.0, -0.01);
        for f in [300.0, 700.0, 1500.0] {
            let z_fem = solve_trim_tube_zs(
                &layers,
                &[],
                &[(1, 0.04), (2, 0.05)],
                f,
                PolynomialDegree::P1,
                PolynomialDegree::P1,
                20,
            );
            let z_oracle = oracle_poro_panel_zs(&mat, f, 0.04, 0.01, longitudinal, 2700.0);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: poro|panel FEM Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
        }
    }

    #[test]
    fn test_trim_poro_mpp_air_matches_oracle() {
        let mat = elastic_foam();
        let panel = crate::physics::acoustics::pressure::microperforated::MicroperforatedPanel::from_square_pitch(
            0.4e-3,
            0.4e-3,
            3.5e-3,
            FluidProperties::air_20c(),
        );
        let layers = [
            (1, TrimLayer::Poroelastic(&mat)),
            (2, TrimLayer::Air(FluidProperties::air_20c())),
        ];
        let mpp = [MppInterface {
            marker_a: 1,
            marker_b: 2,
            panel: &panel,
        }];
        for f in [300.0, 700.0, 1500.0] {
            let z_fem = solve_trim_tube_zs(
                &layers,
                &mpp,
                &[(1, 0.03), (2, 0.05)],
                f,
                PolynomialDegree::P1,
                PolynomialDegree::P1,
                20,
            );
            let z_oracle = oracle_poro_mpp_air_zs(&mat, &panel, f, 0.03, 0.02);
            let rel = (z_fem - z_oracle).norm() / z_oracle.norm();
            assert!(
                rel < 0.08,
                "f={f}: poro|MPP|air FEM Z_s = {z_fem}, oracle {z_oracle}, rel={rel:.3}"
            );
            assert!(z_fem.re > 0.0, "f={f}: passive Z_s required, got {z_fem}");
        }
    }

    #[test]
    fn test_trim_stack_3d_assembly_smoke() {
        // Exercises tetrahedron facet quadrature, MPP pressure-DOF
        // duplication in 3-D, and air/panel DOF pinning at assembly level.
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_cube_tetrahedra;

        let mat = elastic_foam();
        let panel = crate::physics::acoustics::pressure::microperforated::MicroperforatedPanel::from_square_pitch(
            0.4e-3,
            0.4e-3,
            3.5e-3,
            FluidProperties::air_20c(),
        );
        let mut mesh = unit_cube_tetrahedra(2);
        for element in &mut mesh.elements {
            let cx: f64 = element
                .vertices()
                .iter()
                .map(|&v| mesh.nodes[v].x)
                .sum::<f64>()
                / element.vertices().len() as f64;
            element.marker = if cx < 0.5 { 1 } else { 2 };
        }
        let layers = [
            (1, TrimLayer::Poroelastic(&mat)),
            (2, TrimLayer::Air(FluidProperties::air_20c())),
        ];
        let mpp = [MppInterface {
            marker_a: 1,
            marker_b: 2,
            panel: &panel,
        }];
        let mixed = assemble_biot_trim_stack(
            &layers,
            &mpp,
            &mesh,
            PolynomialDegree::P2,
            PolynomialDegree::P1,
            2.0 * PI * 500.0,
        )
        .expect("3-D trim assembly with MPP sheet");
        // Duplication appended pressure DOFs beyond the base space.
        assert!(mixed.n_dofs_1 > mesh.num_nodes(), "MPP duplication missing");
        for block in [
            &mixed.block_00,
            &mixed.block_01,
            &mixed.block_10,
            &mixed.block_11,
        ] {
            assert!(block.nnz() > 0);
            assert!(block.values.iter().all(|v| v.is_finite()));
        }
    }

    // -- Measured-data validation: FOAM-02 (Zenodo 15407780, CC BY 4.0) ---

    /// Mean measured absorption from the FOAM-02 fixture subset.
    ///
    /// Regenerated by `crates/sonium-qa/goldens/foam02/extract_and_fit.py`
    /// (100 mm diameter specimens, means over 36 measurements per group).
    fn foam02_golden() -> Vec<(String, u32, f64, f64)> {
        const CSV: &str = include_str!("../../../../tests/fixtures/foam02_mean_alpha.csv");
        CSV.lines()
            .skip(1)
            .filter(|line| !line.is_empty())
            .map(|line| {
                let fields: Vec<&str> = line.split(',').collect();
                (
                    fields[0].to_string(),
                    fields[1].parse().expect("thickness"),
                    fields[2].parse().expect("frequency"),
                    fields[3].parse().expect("alpha mean"),
                )
            })
            .collect()
    }

    fn foam02_material(
        sigma: f64,
        phi: f64,
        tortuosity: f64,
        lambda: f64,
        lambda_p: f64,
        k0p: f64,
        frame: FrameModel,
        rho1: f64,
    ) -> BiotAcousticMaterial {
        BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jcal(JohnsonChampouxAllardLafarge::new(
                sigma, phi, tortuosity, lambda, lambda_p, k0p,
            )),
            frame,
            rho1,
            0.0,
            0.0,
            0.0,
            air(),
        )
    }

    fn foam02_rms(
        golden: &[(String, u32, f64, f64)],
        mat: &BiotAcousticMaterial,
        material: &str,
        thickness_mm: u32,
    ) -> f64 {
        let (mut sum, mut count) = (0.0, 0usize);
        for (name, thickness, f, alpha_meas) in golden {
            if name == material && *thickness == thickness_mm {
                let pred = mat.absorption_coefficient(*f, f64::from(thickness_mm) / 1000.0);
                sum += (pred - alpha_meas).powi(2);
                count += 1;
            }
        }
        assert!(count > 0, "no golden rows for {material}/{thickness_mm} mm");
        (sum / count as f64).sqrt()
    }

    #[test]
    fn test_foam02_equivalent_fluid_heldout_absorption() {
        // Parameters fitted externally (see the goldens script) on the
        // 30/40/50 mm mean curves; 60 mm is held out. Tolerances carry
        // margin over the fitted Python RMS (PET 0.025, Basotect 0.056)
        // and are a few times the measurement spread (std ~0.01-0.08).
        let golden = foam02_golden();
        let cases: [(&str, BiotAcousticMaterial, f64); 4] = [
            (
                "PintaPET",
                foam02_material(
                    8703.6,
                    0.9990,
                    1.0,
                    9.9468e-5,
                    3.2597e-4,
                    2.6538e-9,
                    FrameModel::Rigid,
                    0.0,
                ),
                0.045,
            ),
            (
                "PintaPET",
                foam02_material(
                    8266.5,
                    0.9990,
                    1.0,
                    9.4918e-5,
                    3.3214e-4,
                    2.7552e-9,
                    FrameModel::Limp,
                    60.0,
                ),
                0.045,
            ),
            (
                "Basotect",
                foam02_material(
                    8522.0,
                    0.9990,
                    1.0,
                    7.4747e-5,
                    1.7166e-4,
                    7.3860e-9,
                    FrameModel::Rigid,
                    0.0,
                ),
                0.075,
            ),
            (
                "Basotect",
                foam02_material(
                    8054.9,
                    0.9990,
                    1.0,
                    6.1604e-5,
                    2.3408e-4,
                    7.3728e-9,
                    FrameModel::Limp,
                    9.0,
                ),
                0.085,
            ),
        ];
        for (material, mat, held_tol) in &cases {
            let held = foam02_rms(&golden, mat, material, 60);
            assert!(
                held <= *held_tol,
                "{material} {mat:?} frame: held-out 60 mm RMS {held:.4} > {held_tol}"
            );
            for thickness in [30, 40, 50] {
                let train = foam02_rms(&golden, mat, material, thickness);
                assert!(
                    train <= 0.075,
                    "{material}: train {thickness} mm RMS {train:.4} implausibly large"
                );
            }
        }
    }

    #[test]
    fn test_foam02_elastic_fem_heldout_absorption() {
        // Elastic Biot (u,p) FEM against held-out Basotect 50 mm means.
        // Parameters fitted externally on the 40 mm curve only
        // (rho1 = 9 fixed; EL = 205 kPa, eta = 0.394); isotropic frame
        // from EL with Langlois' melamine nu = 0.15.
        let nu = 0.15;
        let e_long = 2.051e5;
        let young = e_long * (1.0 + nu) * (1.0 - 2.0 * nu) / (1.0 - nu);
        let bulk = young / (3.0 * (1.0 - 2.0 * nu));
        let shear = young / (2.0 * (1.0 + nu));
        let mat = BiotAcousticMaterial::isotropic(
            PorousFluidModel::Jcal(JohnsonChampouxAllardLafarge::new(
                17802.7, 0.9990, 2.1554, 4.0e-4, 4.1773e-4, 4.3580e-9,
            )),
            FrameModel::Rigid,
            9.0,
            bulk,
            shear,
            0.3943,
            air(),
        );
        let golden = foam02_golden();
        let rho_c = mat.fluid.density * mat.fluid.speed_of_sound;
        for f in [300.0, 500.0, 800.0, 1200.0] {
            let omega = 2.0 * PI * f;
            let (_, u_face, dp_dx) = solve_up_tube(&mat, f);
            let c = mat.biot_coefficients(f);
            let phi = mat.porosity();
            let big_u_face = phi * dp_dx / (omega * omega * c.rho22) - (c.rho12 / c.rho22) * u_face;
            let v_face = -Complex64::new(0.0, omega) * ((1.0 - phi) * u_face + phi * big_u_face);
            let z = (1.0 / v_face) / rho_c;
            let alpha_fem = 1.0 - ((z - 1.0) / (z + 1.0)).norm_sqr();
            let alpha_meas = golden
                .iter()
                .find(|(name, t, freq, _)| name == "Basotect" && *t == 50 && *freq == f)
                .map(|(_, _, _, a)| *a)
                .expect("golden row");
            assert!(
                (alpha_fem - alpha_meas).abs() <= 0.10,
                "f={f}: elastic FEM alpha {alpha_fem:.3} vs FOAM-02 measured {alpha_meas:.3}"
            );
        }
    }

    #[test]
    fn test_multilayer_missing_marker_is_typed_error() {
        use crate::basis::PolynomialDegree;
        use crate::mesh::unit_square_triangles;

        let mat = elastic_foam();
        let mesh = unit_square_triangles(2); // all markers 0, unregistered
        let err = assemble_biot_up_multilayer(
            &[(1, &mat)],
            &mesh,
            PolynomialDegree::P1,
            PolynomialDegree::P1,
            2.0 * PI * 500.0,
        )
        .err()
        .expect("unmapped marker must fail closed");
        assert!(
            matches!(err, BiotMultilayerError::MissingLayer { marker: 0, .. }),
            "got {err:?}"
        );
    }
}
