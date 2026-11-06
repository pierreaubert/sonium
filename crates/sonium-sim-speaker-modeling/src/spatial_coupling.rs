//! Two-face, work-conjugate spatial reference coupling without compact-fluid duplication.
//!
//! With RMS `exp(+i omega t)` phasors, `q = (Bf-Bb) v` is the integrated
//! inward acoustic drive. The original resolved equation is `A p = i omega rho q`.
//! Structural equilibrium adds the opposing load `(Bf-Bb)^T p`. Substituting
//! `v=i omega u` gives fluid/solid blocks `rho omega^2 B` and `B^T`.
//! Front and rear P1 faces map independently by exact common-refinement integrals.
//! The compact pressure equations and their coupling are removed completely.

// Rust guideline compliant 2026-10-09

pub mod source;
pub mod trace;
use crate::{
    axisymmetric_linear::{
        AxisymmetricLinearError, AxisymmetricLinearModel, STRUCTURAL_ACOUSTIC_INTERFACE,
        STRUCTURAL_REAR_SURFACE,
    },
    resolved_acoustics::{
        ACOUSTIC_PML, CAVITY_WALL, DIRECT_FALLBACK_MAX_NODES, FRONT_DIAPHRAGM, PHYSICAL_EXTERIOR,
        PORT_WALL, REAR_DIAPHRAGM, ResolvedAcousticModel, ResolvedSpeakerAcousticError,
        robin_loss_power,
    },
    resolved_radiation::{ExteriorRadiationTrace, RadiationTraceError},
};
use num_complex::Complex64;
use sonium_fem::{
    assembly::TripletMatrix,
    physics::acoustics::pressure::{
        resolved::axisymmetric_interface_reaction_power, thermal_wall_admittance,
    },
};
use sonium_solvers::{
    CsrMatrix,
    direct::{SparseLuError, SparseLuFactorization},
};
use std::{collections::BTreeSet, f64::consts::PI};
use trace::{Mortar, Trace};

/// Reference coupling failures preserve the unchanged direct-factorization guards.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid spatial trace: {0}")]
    Trace(&'static str),
    #[error("Invalid spatial frequency, drive or field dimensions")]
    Drive,
    #[error("Spatial reference requires matching media and one electrical DOF")]
    Model,
    #[error("Spatial reference exceeds the existing direct node budget")]
    Budget,
    #[error("Spatial system has invalid or zero scaling diagonals")]
    Scaling,
    #[error("Spatial original-equation block residual {0:e} exceeds 1e-10")]
    Residual(f64),
    #[error(transparent)]
    Acoustic(#[from] ResolvedSpeakerAcousticError),
    #[error(transparent)]
    Solid(#[from] AxisymmetricLinearError),
    #[error(transparent)]
    Sparse(#[from] SparseLuError),
    #[error(transparent)]
    Radiation(#[from] RadiationTraceError),
    #[error("Native radiation reaction failed: {0}")]
    Reaction(String),
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn apply(a: &CsrMatrix<Complex64>, x: &[Complex64]) -> Vec<Complex64> {
    (0..a.num_rows)
        .map(|r| {
            (a.row_ptrs[r]..a.row_ptrs[r + 1])
                .map(|k| a.values[k] * x[a.col_indices[k]])
                .sum()
        })
        .collect()
}
pub(crate) fn defect(
    a: &CsrMatrix<Complex64>,
    x: &[Complex64],
    rhs: &[Complex64],
) -> Vec<Complex64> {
    (0..a.num_rows)
        .map(|r| {
            // Accumulate b-Ax, including product roundoff, before rounding the
            // defect. A small backward error can hide loss of active power in
            // nearly rigid structural modes.
            let mut re = PowerSum::default();
            let mut im = PowerSum::default();
            re.add(rhs[r].re);
            im.add(rhs[r].im);
            for k in a.row_ptrs[r]..a.row_ptrs[r + 1] {
                let coefficient = a.values[k];
                let value = x[a.col_indices[k]];
                re.product(-coefficient.re, value.re, 1.);
                re.product(coefficient.im, value.im, 1.);
                im.product(-coefficient.re, value.im, 1.);
                im.product(-coefficient.im, value.re, 1.);
            }
            Complex64::new(re.hi + re.lo, im.hi + im.lo)
        })
        .collect()
}
fn norm(x: &[Complex64]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

#[derive(Debug, Default)]
struct PowerSum {
    hi: f64,
    lo: f64,
}
impl PowerSum {
    fn add(&mut self, value: f64) {
        let sum = self.hi + value;
        let virtual_value = sum - self.hi;
        let error = (self.hi - (sum - virtual_value)) + (value - virtual_value);
        let tail = self.lo + error;
        self.hi = sum + tail;
        let virtual_tail = self.hi - sum;
        self.lo = (sum - (self.hi - virtual_tail)) + (tail - virtual_tail);
    }
    fn product(&mut self, a: f64, b: f64, c: f64) {
        // Recover multiplication roundoff before any cancellation. The resulting
        // four terms represent the original triple product to extended precision.
        let ab = a * b;
        let error = a.mul_add(b, -ab);
        let main = ab * c;
        let main_error = ab.mul_add(c, -main);
        let tail = error * c;
        let tail_error = error.mul_add(c, -tail);
        for part in [main, main_error, tail, tail_error] {
            self.add(part);
        }
    }
}

fn solid_dissipation(a: &CsrMatrix<Complex64>, u: &[Complex64], offset: usize, omega: f64) -> f64 {
    // Re(v^H S u) = omega Im(u^H S u), v=i omega u. Both reactive
    // stiffness and nearly rigid motion cause severe cancellation. Compensate
    // every triple product and its sum, using the exact archived CSR block.
    // No reciprocity, positivity, clipping or residual-dependent repair is assumed.
    let mut sum = PowerSum::default();
    for r in 0..u.len() {
        let row = offset + r;
        for k in a.row_ptrs[row]..a.row_ptrs[row + 1] {
            let column = a.col_indices[k];
            if !(offset..offset + u.len()).contains(&column) {
                continue;
            }
            let v = u[column - offset];
            let coefficient = a.values[k];
            sum.product(u[r].re, v.re, coefficient.im);
            sum.product(u[r].im, v.im, coefficient.im);
            sum.product(u[r].re, v.im, coefficient.re);
            sum.product(-u[r].im, v.re, coefficient.re);
        }
    }
    omega.mul_add(sum.hi, omega * sum.lo)
}

/// Reference motion choice; no model supplies a discretization-error bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    DistributedP1,
    /// Quadratic structural interpolation with exact original P2 surface traces.
    DistributedP2,
    FaceAverage,
}

/// RMS pressure-times-conjugate-velocity work; its real part is active power in watts.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Work {
    pub structural_complex_w: [f64; 2],
    pub acoustic_complex_w: [f64; 2],
    pub complex_difference_w: f64,
}

/// Original-equation diagnostic over each coupled block, with no aggregate-only gate.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Residuals {
    pub fluid: f64,
    pub solid: f64,
    pub electrical: f64,
}
impl Residuals {
    fn worst(&self) -> f64 {
        if [self.fluid, self.solid, self.electrical]
            .iter()
            .any(|v| !v.is_finite())
        {
            f64::INFINITY
        } else {
            self.fluid.max(self.solid).max(self.electrical)
        }
    }
}

/// Captured coupled equations and original mesh-node interface maps.
#[derive(Debug)]
pub struct System {
    frequency_hz: f64,
    voltage_rms_v: Complex64,
    motion: Motion,
    matrix: CsrMatrix<Complex64>,
    rhs: Vec<Complex64>,
    fluid_dofs: usize,
    solid_dofs: usize,
    front: Mortar,
    rear: Mortar,
    acoustic: CsrMatrix<Complex64>,
    density: f64,
    acoustic_mesh_fingerprint: String,
    acoustic_config_identity: String,
}
/// Actual monolithic reference fields; no compact-domain pressure is synthesized.
#[derive(Debug)]
pub struct Solution {
    pub pressure_rms_pa: Vec<Complex64>,
    pub displacement_rz_m: Vec<[Complex64; 2]>,
    pub velocity_rz_m_per_s: Vec<[Complex64; 2]>,
    pub current_rms_a: Complex64,
    pub opposing_force_z_n: Vec<Complex64>,
    pub interface_work: Work,
    pub residuals: Residuals,
    pub electrical_input_power_w: f64,
    pub electrical_loss_w: f64,
    pub solid_loss_w: f64,
    pub acoustic_input_power_w: f64,
    pub power_residual_w: f64,
    pub refinement_steps: usize,
}
impl System {
    /// Frequency used to assemble the original equations.
    pub fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }
    /// RMS voltage used to assemble the original equations.
    pub fn voltage_rms_v(&self) -> Complex64 {
        self.voltage_rms_v
    }
    /// Spatial or face-mean model used in both coupling directions.
    pub fn motion(&self) -> Motion {
        self.motion
    }
    /// Original coupled CSR matrix, before solver scaling.
    pub fn matrix(&self) -> &CsrMatrix<Complex64> {
        &self.matrix
    }
    /// Original coupled right-hand side.
    pub fn rhs(&self) -> &[Complex64] {
        &self.rhs
    }
    /// Acoustic block size in the original equations.
    pub fn fluid_dofs(&self) -> usize {
        self.fluid_dofs
    }
    /// Structural block size in the original equations.
    pub fn solid_dofs(&self) -> usize {
        self.solid_dofs
    }
    /// Front face coupling in original scalar interpolation order.
    pub fn front(&self) -> &Mortar {
        &self.front
    }
    /// Rear face coupling in original scalar interpolation order.
    pub fn rear(&self) -> &Mortar {
        &self.rear
    }
    /// Assemble original acoustic and solid/circuit blocks with a dual spatial interface.
    ///
    /// The source's compact acoustic rows/columns are discarded. Diaphragm face
    /// axial offsets are retained as metadata and matched only in radial position.
    /// A front/rear face-average comparison uses the same transpose construction.
    ///
    /// # Errors
    /// Rejects invalid drives, unmatched media, unsupported traces/electrical
    /// layouts and systems above the existing direct-solve node budget.
    pub fn assemble(
        solid: &AxisymmetricLinearModel,
        fluid: &ResolvedAcousticModel,
        frequency_hz: f64,
        voltage_rms_v: Complex64,
        motion: Motion,
    ) -> Result<Self, Error> {
        if !frequency_hz.is_finite() || frequency_hz <= 0. || !finite(voltage_rms_v) {
            return Err(Error::Drive);
        }
        if motion == Motion::DistributedP2 {
            return Err(Error::Model);
        }
        if solid.config.fluid_density_kg_per_m3 != fluid.config.fluid.density
            || solid.config.sound_speed_m_per_s != fluid.config.fluid.speed_of_sound
        {
            return Err(Error::Model);
        }
        let front = Mortar::new(
            Trace::from_mesh(&solid.structural_mesh, STRUCTURAL_ACOUSTIC_INTERFACE)?,
            Trace::from_mesh(&fluid.mesh, FRONT_DIAPHRAGM)?,
        )?;
        let rear = Mortar::new(
            Trace::from_mesh(&solid.structural_mesh, STRUCTURAL_REAR_SURFACE)?,
            Trace::from_mesh(&fluid.mesh, REAR_DIAPHRAGM)?,
        )?;
        let (front, rear) = if motion == Motion::FaceAverage {
            (front.face_average(), rear.face_average())
        } else {
            (front, rear)
        };
        let (solid_electric, constraints) = solid.resolved_solid_electric_block(frequency_hz)?;
        let ns = solid.coupled_system.n_solid;
        if ns != 2 * solid.structural_mesh.num_nodes() {
            return Err(Error::Model);
        }
        Self::from_parts(
            fluid,
            frequency_hz,
            voltage_rms_v,
            motion,
            solid_electric,
            constraints,
            (front, rear),
        )
    }

    /// Assemble a consistent P1/P2 source with reciprocal high-order interface transfer.
    ///
    /// The source owns its original interpolation coordinates and operators.
    /// `DistributedP1` requires P1 and `DistributedP2` requires P2; face-average
    /// comparison retains the same actual source degree in both directions.
    ///
    /// # Errors
    /// Rejects wrong degree labels, invalid drives/media and existing solve-budget
    /// violations. No compact acoustic operator or scalar projection is added.
    pub fn assemble_source(
        solid: &source::Source<'_>,
        fluid: &ResolvedAcousticModel,
        frequency_hz: f64,
        voltage_rms_v: Complex64,
        motion: Motion,
    ) -> Result<Self, Error> {
        if !frequency_hz.is_finite() || frequency_hz <= 0. || !finite(voltage_rms_v) {
            return Err(Error::Drive);
        }
        if solid.config().fluid_density_kg_per_m3 != fluid.config.fluid.density
            || solid.config().sound_speed_m_per_s != fluid.config.fluid.speed_of_sound
            || (motion == Motion::DistributedP1 && solid.degree().degree() != 1)
            || (motion == Motion::DistributedP2 && solid.degree().degree() != 2)
        {
            return Err(Error::Model);
        }
        let (front, rear) = solid.faces()?;
        let front = Mortar::new(front, Trace::from_mesh(&fluid.mesh, FRONT_DIAPHRAGM)?)?;
        let rear = Mortar::new(rear, Trace::from_mesh(&fluid.mesh, REAR_DIAPHRAGM)?)?;
        let faces = if motion == Motion::FaceAverage {
            (front.face_average(), rear.face_average())
        } else {
            (front, rear)
        };
        Self::from_parts(
            fluid,
            frequency_hz,
            voltage_rms_v,
            motion,
            solid.block(frequency_hz)?,
            solid.constraints().to_vec(),
            faces,
        )
    }

    fn from_parts(
        fluid: &ResolvedAcousticModel,
        frequency_hz: f64,
        voltage_rms_v: Complex64,
        motion: Motion,
        solid_electric: TripletMatrix<Complex64>,
        constraints: Vec<usize>,
        faces: (Mortar, Mortar),
    ) -> Result<Self, Error> {
        let (front, rear) = faces;
        let acoustic = fluid
            .assemble_frequency_system(frequency_hz, Complex64::default())?
            .matrix;
        let nf = acoustic.num_rows;
        let ns = 2 * front.source().mesh_node_count();
        let n = nf + solid_electric.num_rows;
        if solid_electric.num_rows != ns + 1 || rear.source().mesh_node_count() != ns / 2 {
            return Err(Error::Model);
        }
        if n > DIRECT_FALLBACK_MAX_NODES {
            return Err(Error::Budget);
        }
        let omega = 2. * PI * frequency_hz;
        let density = fluid.config.fluid.density;
        let mut matrix = TripletMatrix::new(n, n);
        for row in 0..nf {
            for k in acoustic.row_ptrs[row]..acoustic.row_ptrs[row + 1] {
                matrix.push(row, acoustic.col_indices[k], acoustic.values[k]);
            }
        }
        for k in 0..solid_electric.nnz() {
            matrix.push(
                nf + solid_electric.rows[k],
                nf + solid_electric.cols[k],
                solid_electric.values[k],
            );
        }
        for (map, sign) in [(&front, 1.), (&rear, -1.)] {
            for &(i, j, w) in &map.entries {
                matrix.push(
                    i,
                    nf + 2 * j + 1,
                    Complex64::new(density * omega * omega * sign * w, 0.),
                );
                matrix.push(nf + 2 * j + 1, i, Complex64::new(sign * w, 0.));
            }
        }
        let fixed = constraints
            .into_iter()
            .map(|i| nf + i)
            .collect::<BTreeSet<_>>();
        let mut filtered = TripletMatrix::new(n, n);
        for k in 0..matrix.nnz() {
            if !fixed.contains(&matrix.rows[k]) && !fixed.contains(&matrix.cols[k]) {
                filtered.push(matrix.rows[k], matrix.cols[k], matrix.values[k]);
            }
        }
        for i in fixed {
            filtered.push(i, i, Complex64::new(1., 0.));
        }
        let mut rhs = vec![Complex64::default(); n];
        rhs[nf + ns] = voltage_rms_v;
        Ok(Self {
            frequency_hz,
            voltage_rms_v,
            motion,
            matrix: filtered.to_csr(),
            rhs,
            fluid_dofs: nf,
            solid_dofs: ns,
            front,
            rear,
            acoustic,
            density,
            acoustic_mesh_fingerprint: fluid.mesh_fingerprint(),
            acoustic_config_identity: format!("{:?}", fluid.config),
        })
    }
    fn residuals(&self, x: &[Complex64]) -> Residuals {
        let value = defect(&self.matrix, x, &self.rhs);
        let n = self.matrix.num_rows;
        let block = |lo: usize, hi: usize| {
            let error = norm(&(lo..hi).map(|i| value[i]).collect::<Vec<_>>());
            let scale = (lo..hi)
                .map(|r| {
                    let activity = (self.matrix.row_ptrs[r]..self.matrix.row_ptrs[r + 1])
                        .map(|k| (self.matrix.values[k] * x[self.matrix.col_indices[k]]).norm())
                        .sum::<f64>()
                        + self.rhs[r].norm();
                    activity * activity
                })
                .sum::<f64>()
                .sqrt();
            if scale == 0. {
                if error == 0. { 0. } else { f64::INFINITY }
            } else {
                error / scale
            }
        };
        Residuals {
            fluid: block(0, self.fluid_dofs),
            solid: block(self.fluid_dofs, self.fluid_dofs + self.solid_dofs),
            electrical: block(self.fluid_dofs + self.solid_dofs, n),
        }
    }
    /// Solve a bounded monolithic reference using unchanged strict sparse LU.
    ///
    /// Fluid rows are divided by `rho omega²` and the circuit row multiplied
    /// by `i/omega`, followed by positive diagonal congruence. These invertible
    /// operations change units/scaling only. Up to four direct defect corrections
    /// must meet original-equation residuals separately in all three blocks.
    ///
    /// # Errors
    /// Preserves strict pivot/factorization refusal; rejects nonfinite scales or
    /// fields and any original block residual exceeding `1e-10`.
    pub fn solve(&self) -> Result<Solution, Error> {
        let n = self.matrix.num_rows;
        let omega = 2. * PI * self.frequency_hz;
        let rows = (0..n)
            .map(|i| {
                if i < self.fluid_dofs {
                    Complex64::new(1. / (self.density * omega * omega), 0.)
                } else if i == n - 1 {
                    Complex64::new(0., 1. / omega)
                } else {
                    Complex64::new(1., 0.)
                }
            })
            .collect::<Vec<_>>();
        let mut scaled = self.matrix.clone();
        let mut diagonal = vec![0.; n];
        for r in 0..n {
            let d = (scaled.row_ptrs[r]..scaled.row_ptrs[r + 1])
                .find(|&k| scaled.col_indices[k] == r)
                .map(|k| (scaled.values[k] * rows[r]).norm())
                .unwrap_or(0.);
            diagonal[r] = d.sqrt().recip();
            if !diagonal[r].is_finite() || diagonal[r] <= 0. {
                return Err(Error::Scaling);
            }
        }
        for r in 0..n {
            for k in scaled.row_ptrs[r]..scaled.row_ptrs[r + 1] {
                scaled.values[k] *= rows[r] * diagonal[r] * diagonal[scaled.col_indices[k]];
            }
        }
        if scaled.values.iter().any(|x| !finite(*x)) {
            return Err(Error::Scaling);
        }
        let factor = SparseLuFactorization::factorize(&scaled)?;
        let recover = |rhs: &[Complex64]| -> Result<Vec<Complex64>, Error> {
            let b = rhs
                .iter()
                .enumerate()
                .map(|(i, b)| *b * rows[i] * diagonal[i])
                .collect::<Vec<_>>();
            let mut x = factor.solve(&b)?;
            for (v, d) in x.iter_mut().zip(&diagonal) {
                *v *= d;
            }
            Ok(x)
        };
        let mut x = recover(&self.rhs)?;
        let mut steps = 0;
        // Always refine: the backward-error gate alone is insensitive to
        // cancellation in stiff, nearly rigid modes. Keep the existing four-step
        // budget and stop when the correction is at double-precision scale.
        while steps < 4 {
            let residual = defect(&self.matrix, &x, &self.rhs);
            let correction = recover(&residual)?;
            let negligible = norm(&correction) <= 8. * f64::EPSILON * norm(&x);
            for (v, d) in x.iter_mut().zip(correction) {
                *v += d;
            }
            steps += 1;
            if negligible {
                break;
            }
        }
        if x.iter().any(|v| !finite(*v)) {
            return Err(Error::Drive);
        }
        let residuals = self.residuals(&x);
        if residuals.worst() > 1e-10 {
            return Err(Error::Residual(residuals.worst()));
        }
        let nf = self.fluid_dofs;
        let ns = self.solid_dofs;
        let pressure = x[..nf].to_vec();
        let displacements = x[nf..nf + ns].to_vec();
        let velocities = displacements
            .iter()
            .map(|u| Complex64::new(0., omega) * u)
            .collect::<Vec<_>>();
        let axial = velocities
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| v[1])
            .collect::<Vec<_>>();
        let front_q = self.front.velocity_load(&axial)?;
        let rear_q = self.rear.velocity_load(&axial)?;
        let front_force = self.front.opposing_force(&pressure)?;
        let rear_force = self.rear.opposing_force(&pressure)?;
        let force = front_force
            .iter()
            .zip(&rear_force)
            .map(|(a, b)| *a - *b)
            .collect::<Vec<_>>();
        let structural_work: Complex64 = force.iter().zip(&axial).map(|(f, v)| *f * v.conj()).sum();
        let acoustic_work: Complex64 = pressure
            .iter()
            .zip(front_q.iter().zip(&rear_q))
            .map(|(p, (a, b))| *p * (*a - *b).conj())
            .sum();
        let current = x[n - 1];
        let input = (self.voltage_rms_v * current.conj()).re;
        let electrical_loss = (self.matrix.values
            [self.matrix.row_ptrs[n - 1]..self.matrix.row_ptrs[n]]
            .iter()
            .zip(&self.matrix.col_indices[self.matrix.row_ptrs[n - 1]..self.matrix.row_ptrs[n]])
            .filter(|(_, c)| **c == n - 1)
            .map(|(a, _)| *a)
            .sum::<Complex64>()
            * current.norm_sqr())
        .re;
        // Use exactly the constrained, duplicate-summed CSR operator that was
        // solved and archived, rather than a separately rounded copy of S.
        let solid_loss = solid_dissipation(&self.matrix, &displacements, nf, omega);
        Ok(Solution {
            pressure_rms_pa: pressure,
            displacement_rz_m: displacements.as_chunks::<2>().0.to_vec(),
            velocity_rz_m_per_s: velocities.as_chunks::<2>().0.to_vec(),
            current_rms_a: current,
            opposing_force_z_n: force,
            interface_work: Work {
                structural_complex_w: [structural_work.re, structural_work.im],
                acoustic_complex_w: [acoustic_work.re, acoustic_work.im],
                complex_difference_w: (structural_work - acoustic_work).norm(),
            },
            residuals,
            electrical_input_power_w: input,
            electrical_loss_w: electrical_loss,
            solid_loss_w: solid_loss,
            acoustic_input_power_w: structural_work.re,
            power_residual_w: input - electrical_loss - solid_loss - structural_work.re,
            refinement_steps: steps,
        })
    }
}

/// Independently reported resolved power and outgoing radiation observations.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Acoustics {
    pub weak_input_power_w: f64,
    pub port_loss_w: f64,
    pub cavity_loss_w: f64,
    pub reaction_power_w: f64,
    pub sphere_power_32_w: f64,
    pub sphere_power_64_w: f64,
    pub normal_work_w: f64,
    pub far_field_pressure_rms_pa: [f64; 2],
    pub power_residual_w: f64,
}
impl System {
    /// Evaluate original resolved powers from actual coupled pressure and spatial work.
    ///
    /// Signed losses/reaction/work are retained; no failure is clipped or promoted.
    ///
    /// # Errors
    /// Rejects incompatible/nonfinite fields or original radiation evaluation failures.
    pub fn acoustics(
        &self,
        model: &ResolvedAcousticModel,
        solution: &Solution,
    ) -> Result<Acoustics, Error> {
        let p = &solution.pressure_rms_pa;
        if model.mesh_fingerprint() != self.acoustic_mesh_fingerprint
            || format!("{:?}", model.config) != self.acoustic_config_identity
        {
            return Err(Error::Model);
        }
        if p.len() != self.fluid_dofs
            || model.mesh.num_nodes() != self.fluid_dofs
            || p.iter().any(|v| !finite(*v))
        {
            return Err(Error::Drive);
        }
        let omega = 2. * PI * self.frequency_hz;
        let k = omega / model.config.fluid.speed_of_sound;
        let rho = model.config.fluid.density;
        let applied = apply(&self.acoustic, p);
        let weak_input = p
            .iter()
            .zip(applied)
            .map(|(p, a)| p.conj() * a)
            .sum::<Complex64>()
            .im
            / (omega * rho);
        let port_alpha = thermal_wall_admittance(&model.config.fluid, omega).conj();
        let port_loss = robin_loss_power(&model.mesh, p, PORT_WALL, port_alpha, omega, rho);
        let cavity_loss = model
            .config
            .cavity_wall_specific_impedance_pa_s_per_m
            .map_or(0., |z| {
                robin_loss_power(
                    &model.mesh,
                    p,
                    CAVITY_WALL,
                    Complex64::new(0., omega * rho) / z,
                    omega,
                    rho,
                )
            });
        let reaction = axisymmetric_interface_reaction_power(
            &model.mesh,
            PHYSICAL_EXTERIOR,
            ACOUSTIC_PML,
            p,
            omega,
            rho,
            model.config.fluid.speed_of_sound,
        )
        .map_err(|e| Error::Reaction(e.to_string()))?;
        let trace = ExteriorRadiationTrace::build_variational(
            &model.mesh,
            p,
            k,
            PHYSICAL_EXTERIOR,
            ACOUSTIC_PML,
        )?;
        let radius = 10_f64.max(20. / k);
        let sphere = |samples| {
            trace
                .far_field_sphere_power_w(
                    k,
                    rho,
                    model.config.fluid.speed_of_sound,
                    radius,
                    samples,
                    48,
                )
                .map_err(Error::from)
        };
        let angle = model.config.far_field_angle_degrees.to_radians();
        let distance = model.config.far_field_distance_m;
        let far = trace.pressure_at(k, [distance * angle.sin(), 0., distance * angle.cos()], 48)?;
        Ok(Acoustics {
            weak_input_power_w: weak_input,
            port_loss_w: port_loss,
            cavity_loss_w: cavity_loss,
            reaction_power_w: reaction,
            sphere_power_32_w: sphere(32)?,
            sphere_power_64_w: sphere(64)?,
            normal_work_w: trace.normal_work_w(omega, rho)?,
            far_field_pressure_rms_pa: [far.re, far.im],
            power_residual_w: solution.acoustic_input_power_w - port_loss - cavity_loss - reaction,
        })
    }
}

#[cfg(test)]
mod dissipation_tests {
    use super::*;

    #[test]
    fn small_loss_survives_large_reactive_stiffness() {
        let mut matrix = TripletMatrix::new(2, 2);
        matrix.push(0, 0, Complex64::new(1e16, 0.002));
        matrix.push(1, 1, Complex64::new(3e16, 0.003));
        matrix.push(0, 1, Complex64::new(2e16, 0.0001));
        matrix.push(1, 0, Complex64::new(2e16, 0.0001));
        let a = matrix.to_csr();
        let u = [Complex64::new(0.3, 0.7), Complex64::new(-1.2, 0.2)];
        let omega = 7.;
        let expected = omega
            * (0.002 * u[0].norm_sqr()
                + 0.003 * u[1].norm_sqr()
                + 0.0002 * (u[0].conj() * u[1]).re);
        assert!((solid_dissipation(&a, &u, 0, omega) - expected).abs() < 1e-15);
        let naive: f64 = apply(&a, &u)
            .iter()
            .zip(u)
            .map(|(f, u)| (Complex64::new(0., omega) * u).conj() * f)
            .sum::<Complex64>()
            .re;
        assert!((naive - expected).abs() > 0.1 * expected.abs());
    }

    #[test]
    fn asymmetric_entries_and_missing_transposes_keep_their_actual_work() {
        // The third coordinate is a circuit unknown, excluded from solid loss.
        let mut matrix = TripletMatrix::new(3, 3);
        matrix.push(0, 0, Complex64::new(3., 2.));
        matrix.push(1, 1, Complex64::new(7., 5.));
        matrix.push(0, 1, Complex64::new(4., 6.));
        matrix.push(1, 0, Complex64::new(1., 8.));
        matrix.push(0, 2, Complex64::new(1e20, 1e20));
        let u = [Complex64::new(0.3, 0.7), Complex64::new(-1.2, 0.2)];
        let z = u[0].conj() * u[1];
        let expected = 2. * u[0].norm_sqr() + 5. * u[1].norm_sqr() + 14. * z.re + 3. * z.im;
        assert!((solid_dissipation(&matrix.to_csr(), &u, 0, 1.) - expected).abs() < 1e-14);
        let mut one_sided = TripletMatrix::new(2, 2);
        one_sided.push(0, 1, Complex64::new(4., 6.));
        assert!(
            (solid_dissipation(&one_sided.to_csr(), &u, 0, 1.) - (Complex64::new(4., 6.) * z).im)
                .abs()
                < 1e-14
        );
    }
    #[test]
    fn nearly_rigid_motion_retains_small_strain_dissipation() {
        let mut matrix = TripletMatrix::new(2, 2);
        for (r, c, sign) in [(0, 0, 1.), (1, 1, 1.), (0, 1, -1.), (1, 0, -1.)] {
            matrix.push(r, c, Complex64::new(sign * 1e18, sign * 1e16));
        }
        let u = [Complex64::new(1., 0.), Complex64::new(1. + 1e-8, 0.)];
        let delta = u[1].re - u[0].re;
        let expected = 1e16 * delta * delta;
        assert!((solid_dissipation(&matrix.to_csr(), &u, 0, 1.) - expected).abs() < 1e-14);
    }
}
