//! Bounded 3D composite-diaphragm electromechanics with distributed acoustic loading.
//!
//! Thin CST/DKT shells retain arbitrary layups and projected fiber directions.
//! The reciprocal motor uses the same force vector for Lorentz force and back
//! EMF. RMS phasors use exp(+iωt); supplied exterior DtN maps use the BEM
//! exp(−iωt) convention and are conjugated once on entry. Acoustic work uses
//! the transpose of the normal-velocity trace with triangle-area weighting.
//! This dense reference path is limited to 600 free structural DOFs.

// Rust guideline compliant 2026-02-21

use crate::fem_bem_coupling::DtnMap;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use sonium_fem::{
    mesh::Point,
    physics::solid::{
        composites::{Laminate, OrthotropicPly},
        shell::composite::{CompositeShellElement, CompositeShellSection},
    },
};
use sonium_solvers::{dense::DenseMatrix, direct::lu_factorize};

/// One orthotropic lamina with explicit SI material properties.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiaphragmPly {
    pub e1_pa: f64,
    pub e2_pa: f64,
    pub g12_pa: f64,
    pub nu12: f64,
    pub thickness_m: f64,
    pub angle_rad: f64,
    pub density_kg_m3: f64,
}

/// Replayable small-signal composite diaphragm and reciprocal motor definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositeDiaphragmConfig {
    pub plies: Vec<DiaphragmPly>,
    /// Global reference projected onto each triangle before applying ply angles.
    pub reference_direction: [f64; 3],
    /// Uniform structural loss factor; frequency-dependent losses are not modeled.
    pub loss_factor: f64,
    /// Fixed global shell DOFs (six per node: translations, then rotations).
    pub fixed_dofs: Vec<usize>,
    /// Nodal Lorentz force vectors, N/A; their dot product with velocity gives back EMF.
    pub force_per_ampere: Vec<[f64; 3]>,
    pub coil_resistance_ohm: f64,
    pub coil_inductance_h: f64,
}

/// Composite study input, assembly, solve, or physical acceptance error.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("composite diaphragm: {0}")]
pub struct CompositeDiaphragmError(pub String);

/// Assembled free structural coordinates and work-conjugate element trace.
#[derive(Debug, Clone)]
pub struct CompositeDiaphragmModel {
    config: CompositeDiaphragmConfig,
    free_dofs: Vec<usize>,
    total_dofs: usize,
    stiffness: Vec<f64>,
    mass: Vec<f64>,
    motor: Vec<f64>,
    trace: Vec<Vec<f64>>,
    areas: Vec<f64>,
}

/// Accepted RMS response with explicit power and algebraic-residual diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositeDiaphragmResponse {
    pub frequency_hz: f64,
    pub nodal_displacement: Vec<[Complex64; 6]>,
    pub element_normal_velocity_rms: Vec<Complex64>,
    pub coil_current_rms_a: Complex64,
    /// Undefined at zero current, including a zero-voltage solve.
    pub electrical_impedance_ohm: Option<Complex64>,
    pub input_power_w: f64,
    pub copper_loss_w: f64,
    pub structural_loss_w: f64,
    pub radiation_power_w: f64,
    pub relative_power_defect: f64,
    pub relative_residual: f64,
}

impl CompositeDiaphragmConfig {
    /// Build a validated reusable FEM composite section.
    ///
    /// # Errors
    /// Rejects missing, nonfinite, or mechanically unstable ply data.
    pub fn section(&self) -> Result<CompositeShellSection, CompositeDiaphragmError> {
        CompositeShellSection::new(
            Laminate {
                plies: self
                    .plies
                    .iter()
                    .map(|p| OrthotropicPly {
                        e1: p.e1_pa,
                        e2: p.e2_pa,
                        g12: p.g12_pa,
                        nu12: p.nu12,
                        thickness: p.thickness_m,
                        angle_rad: p.angle_rad,
                    })
                    .collect(),
            },
            &self
                .plies
                .iter()
                .map(|p| p.density_kg_m3)
                .collect::<Vec<_>>(),
        )
        .map_err(|e| CompositeDiaphragmError(e.to_string()))
    }
}

impl CompositeDiaphragmModel {
    /// Assemble a triangulated diaphragm in its actual three-dimensional geometry.
    ///
    /// Triangle winding defines the front/outward acoustic normal. Structural
    /// and acoustic triangle orders must match exactly when supplying a DtN map.
    ///
    /// # Errors
    /// Rejects invalid meshes, unconnected nodes, inputs, and more than 600 free DOFs.
    pub fn build(
        nodes: &[[f64; 3]],
        triangles: &[[usize; 3]],
        config: CompositeDiaphragmConfig,
    ) -> Result<Self, CompositeDiaphragmError> {
        let error = |s: &str| CompositeDiaphragmError(s.into());
        let section = config.section()?;
        let ndof = nodes
            .len()
            .checked_mul(6)
            .ok_or_else(|| error("DOF overflow"))?;
        if nodes.is_empty()
            || triangles.is_empty()
            || config.force_per_ampere.len() != nodes.len()
            || !config.loss_factor.is_finite()
            || config.loss_factor < 0.0
            || !config.coil_resistance_ohm.is_finite()
            || config.coil_resistance_ohm <= 0.0
            || !config.coil_inductance_h.is_finite()
            || config.coil_inductance_h < 0.0
            || config
                .force_per_ampere
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
            || config.fixed_dofs.iter().any(|&i| i >= ndof)
        {
            return Err(error("invalid mesh, motor, constraints, or damping"));
        }
        let mut fixed = vec![false; ndof];
        for &i in &config.fixed_dofs {
            fixed[i] = true;
        }
        let free_dofs: Vec<_> = (0..ndof).filter(|&i| !fixed[i]).collect();
        let n = free_dofs.len();
        if n == 0 || n > 600 {
            return Err(error("dense MVP requires 1..=600 free structural DOFs"));
        }
        let mut inverse = vec![None; ndof];
        for (i, &dof) in free_dofs.iter().enumerate() {
            inverse[dof] = Some(i);
        }
        let mut stiffness = vec![0.0; n * n];
        let mut mass = vec![0.0; n * n];
        let mut trace = Vec::with_capacity(triangles.len());
        let mut areas = Vec::with_capacity(triangles.len());
        let mut seen = vec![false; nodes.len()];
        for &triangle in triangles {
            if triangle.iter().any(|&i| i >= nodes.len()) {
                return Err(error("triangle node out of bounds"));
            }
            let points = triangle.map(|i| {
                seen[i] = true;
                Point::new_3d(nodes[i][0], nodes[i][1], nodes[i][2])
            });
            let element = CompositeShellElement::from_points(
                triangle,
                &points,
                section.clone(),
                config.reference_direction,
            )
            .map_err(|e| error(&e.to_string()))?;
            let dofs = element.geometry().global_dofs();
            let ke = element.stiffness_global();
            let me = element.mass_global();
            for (i, &di) in dofs.iter().enumerate() {
                if let Some(ii) = inverse[di] {
                    for (j, &dj) in dofs.iter().enumerate() {
                        if let Some(jj) = inverse[dj] {
                            stiffness[ii * n + jj] += ke[i * 18 + j];
                            mass[ii * n + jj] += me[i * 18 + j];
                        }
                    }
                }
            }
            let mut row = vec![0.0; n];
            for &node in &triangle {
                for axis in 0..3 {
                    if let Some(i) = inverse[node * 6 + axis] {
                        row[i] = element.geometry().rotation[3 * axis + 2] / 3.0;
                    }
                }
            }
            trace.push(row);
            areas.push(element.geometry().area);
        }
        if seen.iter().any(|v| !v) {
            return Err(error("unconnected diaphragm node"));
        }
        let motor: Vec<f64> = free_dofs
            .iter()
            .map(|&dof| {
                if dof % 6 < 3 {
                    config.force_per_ampere[dof / 6][dof % 6]
                } else {
                    0.0
                }
            })
            .collect();
        if motor.iter().all(|&v| v == 0.0) {
            return Err(error("motor force has no free structural DOF"));
        }
        Ok(Self {
            config,
            free_dofs,
            total_dofs: ndof,
            stiffness,
            mass,
            motor,
            trace,
            areas,
        })
    }

    /// Return the structural triangle areas in acoustic trace order.
    pub fn element_areas_m2(&self) -> &[f64] {
        &self.areas
    }

    /// Solve voltage drive and optional distributed BEM pressure feedback together.
    ///
    /// The mechanical equation is `(K(1+iη)−ω²M)u + Tᵀ A p − b I=0`,
    /// with `p=conj(D_bem) iωTu` and `ZI+iωbᵀu=V`.
    ///
    /// # Errors
    /// Rejects invalid loads, singular solves, active responses, or failed residual/power gates.
    pub fn solve_frequency(
        &self,
        frequency_hz: f64,
        voltage_rms: Complex64,
        load: Option<&DtnMap>,
    ) -> Result<CompositeDiaphragmResponse, CompositeDiaphragmError> {
        let error = |s: &str| CompositeDiaphragmError(s.into());
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 || !voltage_rms.is_finite() {
            return Err(error("frequency must be positive and drive finite"));
        }
        let m = self.areas.len();
        if let Some(d) = load
            && (d.n != m
                || d.matrix.len() != m * m
                || !d.frequency_hz.is_finite()
                || (d.frequency_hz - frequency_hz).abs() > 1e-10 * frequency_hz
                || d.matrix.iter().any(|v| !v.is_finite()))
        {
            return Err(error("DtN frequency, dimensions, or entries do not match"));
        }
        let n = self.free_dofs.len();
        let omega = std::f64::consts::TAU * frequency_hz;
        let iw = Complex64::new(0.0, omega);
        let mut a = DenseMatrix::zeros(n + 1, n + 1);
        for i in 0..n {
            for j in 0..n {
                a[[i, j]] = Complex64::new(
                    self.stiffness[i * n + j] - omega * omega * self.mass[i * n + j],
                    self.config.loss_factor * self.stiffness[i * n + j],
                );
            }
            a[[i, n]] = Complex64::new(-self.motor[i], 0.0);
            a[[n, i]] = iw * self.motor[i];
        }
        if let Some(d) = load {
            // C = Tᵀ A D T. Form D*T first to avoid O(m² n²) work.
            let mut dt = vec![Complex64::default(); m * n];
            for i in 0..m {
                for j in 0..m {
                    for k in 0..n {
                        dt[i * n + k] += d.matrix[i * m + j].conj() * self.trace[j][k];
                    }
                }
            }
            for i in 0..m {
                for j in 0..n {
                    if self.trace[i][j] != 0.0 {
                        for k in 0..n {
                            a[[j, k]] += iw * self.trace[i][j] * self.areas[i] * dt[i * n + k];
                        }
                    }
                }
            }
        }
        a[[n, n]] = Complex64::new(
            self.config.coil_resistance_ohm,
            omega * self.config.coil_inductance_h,
        );
        let mut rhs = vec![Complex64::default(); n + 1];
        rhs[n] = voltage_rms;
        // Equilibrate rows before LU: translational, rotational, and electrical
        // equations have different units and can differ by many orders of magnitude.
        let mut scaled = a.clone();
        let mut scaled_rhs = rhs.clone();
        for i in 0..n + 1 {
            let scale = (0..n + 1).map(|j| a[[i, j]].norm()).fold(0.0, f64::max);
            if !scale.is_finite() || scale == 0.0 {
                return Err(error("singular or nonfinite equation"));
            }
            for j in 0..n + 1 {
                scaled[[i, j]] /= scale;
            }
            scaled_rhs[i] /= scale;
        }
        let solution = lu_factorize(&scaled)
            .map_err(|e| error(&e.to_string()))?
            .solve(&scaled_rhs)
            .map_err(|e| error(&e.to_string()))?;
        if solution.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite solution"));
        }
        let ax = a.matvec(&solution);
        let residual = ax
            .iter()
            .zip(&rhs)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let relative_residual = residual / voltage_rms.norm().max(1e-30);
        let mut nodal_displacement = vec![[Complex64::default(); 6]; self.total_dofs / 6];
        for (i, &dof) in self.free_dofs.iter().enumerate() {
            nodal_displacement[dof / 6][dof % 6] = solution[i];
        }
        let velocities: Vec<Complex64> = self
            .trace
            .iter()
            .map(|row| {
                iw * row
                    .iter()
                    .zip(&solution)
                    .map(|(t, u)| *t * *u)
                    .sum::<Complex64>()
            })
            .collect();
        let radiation_power_w = if let Some(d) = load {
            let p: Vec<Complex64> = (0..m)
                .map(|i| {
                    (0..m)
                        .map(|j| d.matrix[i * m + j].conj() * velocities[j])
                        .sum()
                })
                .collect();
            (0..m)
                .map(|i| (p[i] * velocities[i].conj()).re * self.areas[i])
                .sum()
        } else {
            0.0
        };
        let elastic_energy: Complex64 = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| solution[i].conj() * self.stiffness[i * n + j] * solution[j])
                    .sum::<Complex64>()
            })
            .sum();
        let structural_loss_w = omega * self.config.loss_factor * elastic_energy.re;
        let current = solution[n];
        let input_power_w = (voltage_rms * current.conj()).re;
        let copper_loss_w = self.config.coil_resistance_ohm * current.norm_sqr();
        let scale = input_power_w
            .abs()
            .max(copper_loss_w + structural_loss_w.abs() + radiation_power_w.abs())
            .max(1e-30);
        let relative_power_defect =
            (input_power_w - copper_loss_w - structural_loss_w - radiation_power_w).abs() / scale;
        if !relative_residual.is_finite()
            || relative_residual > 1e-8
            || !relative_power_defect.is_finite()
            || relative_power_defect > 1e-8
            || radiation_power_w < -1e-8 * scale
            || structural_loss_w < -1e-8 * scale
        {
            return Err(error(&format!(
                "physical gates: residual={relative_residual:e}, power defect={relative_power_defect:e}, radiation={radiation_power_w:e}"
            )));
        }
        Ok(CompositeDiaphragmResponse {
            frequency_hz,
            nodal_displacement,
            element_normal_velocity_rms: velocities,
            coil_current_rms_a: current,
            electrical_impedance_ohm: if current.norm() > 0.0 {
                Some(voltage_rms / current)
            } else {
                None
            },
            input_power_w,
            copper_loss_w,
            structural_loss_w,
            radiation_power_w,
            relative_power_defect,
            relative_residual,
        })
    }
}
