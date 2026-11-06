//! Cylindrical coordinate metric for the resolved speaker's exterior PML.
//!
//! Under complex radial/axial stretching the axisymmetric weak form contains
//! `r_tilde*s_z/s_r`, `r_tilde*s_r/s_z`, and `r_tilde*s_r*s_z`. The azimuthal
//! volume factor is the stretched radius, not the original real radius. All
//! phasors use `exp(+i omega t)` and outgoing stretches have negative imaginary
//! parts. This model-level constitutive form reuses the native FEM assembler.

// Rust guideline compliant 2026-10-09

use crate::resolved_acoustics::{ResolvedAcousticConfig, ResolvedSpeakerAcousticError};
use num_complex::Complex64;
use sonium_fem::assembly::{PrebakedAssembler, assemble_bilinear};
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::forms::{BilinearForm, LocalMatrix};
use sonium_fem::mesh::Mesh;
use sonium_fem::physics::acoustics::pressure::resolved::axisymmetric_robin_triplet;
use sonium_fem::spaces::{BasisTabulation, H1Space};
use std::f64::consts::TAU;

#[derive(Debug, Clone)]
struct Coordinates {
    radial_start: f64,
    radial_thickness: f64,
    upper_start: f64,
    upper_thickness: f64,
    lower_start: f64,
    lower_thickness: f64,
    sigma: f64,
}

impl Coordinates {
    fn from_config(c: &ResolvedAcousticConfig) -> Self {
        Self {
            radial_start: c.radial_pml_start_m,
            radial_thickness: c.radial_pml_thickness_m,
            upper_start: c.upper_pml_start_m,
            upper_thickness: c.upper_pml_thickness_m,
            lower_start: c.lower_pml_start_m,
            lower_thickness: c.lower_pml_thickness_m,
            sigma: c.pml_sigma_max,
        }
    }

    fn coefficients(&self, radius: f64, axial: f64) -> [Complex64; 3] {
        // Quadratic stretch and its cubic primitive match the existing sweep
        // attenuation calibration. Coordinates are inside the configured mesh.
        let radial_fraction = ((radius - self.radial_start) / self.radial_thickness).clamp(0., 1.);
        let axial_fraction = if axial > self.upper_start {
            ((axial - self.upper_start) / self.upper_thickness).clamp(0., 1.)
        } else {
            ((self.lower_start - axial) / self.lower_thickness).clamp(0., 1.)
        };
        let sr = Complex64::new(1., -self.sigma * radial_fraction.powi(2));
        let sz = Complex64::new(1., -self.sigma * axial_fraction.powi(2));
        let stretched_radius = Complex64::new(
            radius,
            -self.sigma * self.radial_thickness * radial_fraction.powi(3) / 3.,
        );
        [
            stretched_radius * sz / sr,
            stretched_radius * sr / sz,
            stretched_radius * sr * sz,
        ]
    }
}

/// Native Helmholtz weak form with the complete cylindrical PML metric.
///
/// Use a meridional mesh with nonnegative radius contained in the configured
/// PML extents. The resolved model builder enforces this geometry.
#[derive(Debug, Clone)]
pub struct AxisymmetricRadiationPmlForm {
    coordinates: Coordinates,
    wavenumber: Complex64,
}

impl AxisymmetricRadiationPmlForm {
    /// Construct a validated finite-enclosure PML form.
    ///
    /// # Errors
    /// Rejects invalid native geometry/medium controls and nonfinite or
    /// nonpositive-real wavenumbers. Complex mass shifts remain supported.
    pub fn new(
        config: &ResolvedAcousticConfig,
        wavenumber: Complex64,
    ) -> Result<Self, ResolvedSpeakerAcousticError> {
        config.validate()?;
        if !wavenumber.re.is_finite() || wavenumber.re <= 0. || !wavenumber.im.is_finite() {
            return Err(ResolvedSpeakerAcousticError::InvalidFrequency);
        }
        Ok(Self {
            coordinates: Coordinates::from_config(config),
            wavenumber,
        })
    }
}

impl BilinearForm<Complex64> for AxisymmetricRadiationPmlForm {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        matrix: &mut LocalMatrix<Complex64>,
    ) {
        let [rr, zz, mass] = self
            .coordinates
            .coefficients(test.physical_coords[0], test.physical_coords[1]);
        let measure = TAU * test.det_j * weight;
        for i in 0..test.n_dofs {
            for j in 0..trial.n_dofs {
                let value = rr * test.grad(i, 0) * trial.grad(j, 0)
                    + zz * test.grad(i, 1) * trial.grad(j, 1)
                    - self.wavenumber * self.wavenumber * mass * test.value(i) * trial.value(j);
                matrix.add(i, j, value * measure);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Part {
    StiffnessReal,
    StiffnessImaginary,
    MassReal,
    MassImaginary,
}

struct Component {
    coordinates: Coordinates,
    part: Part,
}

impl BilinearForm<f64> for Component {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        matrix: &mut LocalMatrix<f64>,
    ) {
        let [rr, zz, mass] = self
            .coordinates
            .coefficients(test.physical_coords[0], test.physical_coords[1]);
        let measure = TAU * test.det_j * weight;
        for i in 0..test.n_dofs {
            for j in 0..trial.n_dofs {
                let stiffness = rr * test.grad(i, 0) * trial.grad(j, 0)
                    + zz * test.grad(i, 1) * trial.grad(j, 1);
                let inertia = mass * test.value(i) * trial.value(j);
                let value = match self.part {
                    Part::StiffnessReal => stiffness.re,
                    Part::StiffnessImaginary => stiffness.im,
                    Part::MassReal => inertia.re,
                    Part::MassImaginary => inertia.im,
                };
                matrix.add(i, j, value * measure);
            }
        }
    }
}

pub(crate) fn build_assembler(
    mesh: &Mesh,
    config: &ResolvedAcousticConfig,
    robin_markers: &[i32],
) -> PrebakedAssembler<4> {
    let space = H1Space::new(PolynomialDegree::P1);
    let coordinates = Coordinates::from_config(config);
    let parts = [
        Part::StiffnessReal,
        Part::StiffnessImaginary,
        Part::MassReal,
        Part::MassImaginary,
    ];
    // Fourth-order physical quadrature retains the prior assembler setting.
    let components = parts.map(|part| {
        assemble_bilinear(
            &Component {
                coordinates: coordinates.clone(),
                part,
            },
            &space,
            &space,
            mesh,
            4,
        )
    });
    let boundaries = robin_markers
        .iter()
        .map(|marker| (*marker as usize, axisymmetric_robin_triplet(mesh, *marker)))
        .collect::<Vec<_>>();
    PrebakedAssembler::from_triplets(components, &boundaries)
}
