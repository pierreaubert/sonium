//! Explicit structural interpolation and consistent motor forcing for resolved coupling.
//!
//! Both degrees use the same continuum materials, mass densities, uniform marked
//! coil force density and integration rule. The legacy P1 model is unchanged;
//! this source supplies an independent degree comparison without its lumped
//! nodal motor-force approximation or compact acoustic operators.

// Rust guideline compliant 2026-10-09

use super::{Error, trace::Trace};
use crate::axisymmetric_linear::{
    AxisymmetricLinearConfig, AxisymmetricLinearModel, COIL_WINDING, MOVING_ASSEMBLY_MARKERS,
    STRUCTURAL_ACOUSTIC_INTERFACE, STRUCTURAL_REAR_SURFACE, SolidRegionStiffness,
    moving_assembly_material,
};
use num_complex::Complex64;
use sonium_fem::{
    assembly::{TripletMatrix, assemble_bilinear_where, assemble_linear_where},
    basis::PolynomialDegree,
    forms::{LinearForm, LocalVector},
    mesh::{ElementType, Mesh},
    physics::{
        acoustics::electroacoustics::{CoupledSystem, ElectricalSubsystem, HarmonicCoupledPoint},
        solid::axisymmetric::{AxisymmetricElasticityForm, AxisymmetricVectorMassForm},
    },
    spaces::{BasisTabulation, FunctionSpace, VectorH1Space},
};
use std::f64::consts::PI;

/// Owned P1/P2 operators with immutable original model inputs and DOF coordinates.
#[derive(Debug)]
pub struct Source<'a> {
    config: &'a AxisymmetricLinearConfig,
    mesh: &'a Mesh,
    moduli: &'a [SolidRegionStiffness],
    degree: PolynomialDegree,
    coordinates: Vec<[f64; 3]>,
    constraints: Vec<usize>,
    regions: Vec<(i32, TripletMatrix<f64>)>,
    mass: TripletMatrix<f64>,
    motor: TripletMatrix<f64>,
    resistance: TripletMatrix<f64>,
    inductance: TripletMatrix<f64>,
}
struct CoilForce;
impl LinearForm<f64> for CoilForce {
    fn integrate_point(&self, test: &BasisTabulation, weight: f64, vector: &mut LocalVector<f64>) {
        let measure = 2. * PI * test.physical_coords[0] * test.det_j * weight;
        for i in 0..test.n_dofs {
            vector.add(i, test.vector_value(i, 1) * measure);
        }
    }
}
impl<'a> Source<'a> {
    /// Assemble a consistently integrated structural source on the original geometry.
    ///
    /// P1 and P2 use order-five quadrature and the same full-2πr uniform coil
    /// force density, normalized to the original solved bias BL. This preserves
    /// the intended continuum drive, not the old equal-per-cell nodal lumping.
    /// Every interpolation DOF, including P2 edges, retains its original H1 ID.
    ///
    /// # Errors
    /// Rejects unsupported degrees/geometry, invalid materials or coil/circuit
    /// layout, and interpolation dimensions above the existing direct budget.
    pub fn new(
        model: &'a AxisymmetricLinearModel,
        degree: PolynomialDegree,
    ) -> Result<Self, Error> {
        model.config.validate()?;
        if !matches!(degree, PolynomialDegree::P1 | PolynomialDegree::P2)
            || model.structural_mesh.elements.iter().any(|e| {
                e.element_type != ElementType::Triangle
                    || e.nodes.len() != 3
                    || !MOVING_ASSEMBLY_MARKERS.contains(&e.marker)
            })
        {
            return Err(Error::Model);
        }
        let mesh = &model.structural_mesh;
        let space = VectorH1Space::new(degree, 2);
        space.validate(mesh).map_err(|_| Error::Model)?;
        let n = space.num_global_dofs(mesh);
        if n + 1 > crate::resolved_acoustics::DIRECT_FALLBACK_MAX_NODES {
            return Err(Error::Budget);
        }
        let all_coordinates = space.dof_coordinates(mesh).ok_or(Error::Model)?;
        let coordinates = all_coordinates
            .iter()
            .step_by(2)
            .copied()
            .collect::<Vec<_>>();
        if coordinates.len() * 2 != n {
            return Err(Error::Model);
        }
        let tolerance = model.config.diaphragm_radius_m * 1e-10;
        let constraints = all_coordinates
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                ((p[0] - model.config.diaphragm_radius_m).abs() <= tolerance
                    || (i % 2 == 0 && p[0].abs() <= tolerance))
                    .then_some(i)
            })
            .collect();
        let mut regions = Vec::new();
        let mut mass = TripletMatrix::new(n, n);
        // Same degree-five rule in both spaces; quadratic r*N_i*N_j is degree five.
        const QUADRATURE: usize = 5;
        for marker in MOVING_ASSEMBLY_MARKERS {
            let material = moving_assembly_material(marker).ok_or(Error::Model)?;
            let stiffness = assemble_bilinear_where(
                &AxisymmetricElasticityForm::new(material),
                &space,
                &space,
                mesh,
                QUADRATURE,
                |_, e| e.marker == marker,
            );
            regions.push((marker, stiffness));
            let density =
                crate::axisymmetric_linear::moving_assembly_density(marker).ok_or(Error::Model)?;
            let local = assemble_bilinear_where(
                &AxisymmetricVectorMassForm::new(density),
                &space,
                &space,
                mesh,
                QUADRATURE,
                |_, e| e.marker == marker,
            );
            for k in 0..local.nnz() {
                mass.push(local.rows[k], local.cols[k], local.values[k]);
            }
        }
        let weights = assemble_linear_where(&CoilForce, &space, mesh, QUADRATURE, |_, e| {
            e.marker == COIL_WINDING
        });
        let volume: f64 = weights.iter().skip(1).step_by(2).sum();
        let bl = model.magnetic_bias.distributed_bl_tm;
        if !volume.is_finite() || volume <= 0. || !bl.is_finite() || bl <= 0. {
            return Err(Error::Model);
        }
        let mut motor = TripletMatrix::new(1, n);
        // Consistent quadratic weights may be signed. Never clip physical basis integrals.
        for (i, &w) in weights.iter().enumerate() {
            if w != 0. {
                motor.push(0, i, bl * w / volume);
            }
        }
        let circuit = model
            .coupled_system
            .electrical
            .as_ref()
            .ok_or(Error::Model)?;
        if circuit.n_dofs != 1 {
            return Err(Error::Model);
        }
        Ok(Self {
            config: &model.config,
            mesh,
            moduli: &model.solid_regions,
            degree,
            coordinates,
            constraints,
            regions,
            mass,
            motor,
            resistance: circuit.resistance.clone(),
            inductance: circuit.inductance.clone(),
        })
    }
    /// Original straight-sided meridional geometry and material markers.
    pub fn mesh(&self) -> &Mesh {
        self.mesh
    }
    /// Executed structural displacement degree.
    pub fn degree(&self) -> PolynomialDegree {
        self.degree
    }
    /// All scalar interpolation coordinates in actual original H1 order.
    pub fn coordinates(&self) -> &[[f64; 3]] {
        &self.coordinates
    }
    /// Original radial/axial zero constraints, including all applicable edge DOFs.
    pub fn constraints(&self) -> &[usize] {
        &self.constraints
    }
    /// Consistent full-2πr structural mass operator.
    pub fn mass(&self) -> &TripletMatrix<f64> {
        &self.mass
    }
    /// Per-marker elastic stiffness before frequency-dependent modulus factors.
    pub fn regions(&self) -> &[(i32, TripletMatrix<f64>)] {
        &self.regions
    }
    /// Reciprocal motor row in original interleaved displacement coordinates.
    pub fn motor(&self) -> &TripletMatrix<f64> {
        &self.motor
    }
    pub(crate) fn config(&self) -> &AxisymmetricLinearConfig {
        self.config
    }
    pub(crate) fn faces(&self) -> Result<(Trace, Trace), Error> {
        let make = |marker| {
            if self.degree == PolynomialDegree::P2 {
                Trace::quadratic(self.mesh, marker)
            } else {
                Trace::from_mesh(self.mesh, marker)
            }
        };
        Ok((
            make(STRUCTURAL_ACOUSTIC_INTERFACE)?,
            make(STRUCTURAL_REAR_SURFACE)?,
        ))
    }
    pub(crate) fn block(&self, frequency_hz: f64) -> Result<TripletMatrix<Complex64>, Error> {
        if !frequency_hz.is_finite() || frequency_hz <= 0. {
            return Err(Error::Drive);
        }
        let n = 2 * self.coordinates.len();
        let omega = 2. * PI * frequency_hz;
        let mut stiffness = TripletMatrix::new(n, n);
        let mut damping = TripletMatrix::new(n, n);
        for (marker, matrix) in &self.regions {
            let factor = if self.moduli.is_empty() {
                Complex64::new(
                    1.,
                    self.config.structural_loss_factor * frequency_hz
                        / self.config.damping_reference_hz,
                )
            } else {
                let region = self
                    .moduli
                    .iter()
                    .find(|r| r.marker == *marker)
                    .ok_or(Error::Model)?;
                region
                    .modulus
                    .stiffness_factor(frequency_hz, region.reference_modulus_pa)
                    .map_err(|error| Error::Solid(crate::axisymmetric_linear::AxisymmetricLinearError::InvalidRegionModulus(format!("marker {marker}: {error}"))))?
            };
            for k in 0..matrix.nnz() {
                stiffness.push(matrix.rows[k], matrix.cols[k], factor.re * matrix.values[k]);
                damping.push(
                    matrix.rows[k],
                    matrix.cols[k],
                    factor.im * matrix.values[k] / omega,
                );
            }
        }
        // Reuse the existing reciprocal harmonic assembler with zero compact fluid DOFs.
        let system = CoupledSystem {
            n_fluid: 0,
            n_solid: n,
            fluid_stiffness: TripletMatrix::new(0, 0),
            fluid_mass: TripletMatrix::new(0, 0),
            fluid_damping: TripletMatrix::new(0, 0),
            solid_stiffness: stiffness,
            solid_mass: self.mass.clone(),
            solid_damping: damping,
            coupling: TripletMatrix::new(0, n),
            interface_load: None,
            electrical: Some(ElectricalSubsystem {
                n_dofs: 1,
                resistance: self.resistance.clone(),
                inductance: self.inductance.clone(),
                coupling: self.motor.clone(),
            }),
        };
        system
            .assemble_harmonic(HarmonicCoupledPoint {
                omega_rad_per_s: omega,
                sound_speed_m_per_s: self.config.sound_speed_m_per_s,
                fluid_density_kg_per_m3: self.config.fluid_density_kg_per_m3,
            })
            .map_err(|e| Error::Solid(e.into()))
    }
}
