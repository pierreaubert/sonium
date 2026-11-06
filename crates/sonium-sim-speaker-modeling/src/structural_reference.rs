//! Independent clamped-plate bending comparisons using existing solid FEM forms.
//!
//! This homogeneous static reference isolates element degree from loudspeaker
//! motor, material partitions, fluid loading and resonance sampling. Kirchhoff
//! plate theory is a thin-plate limit, not the exact finite-thickness continuum
//! solution or a qualification of the composite moving assembly.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use sonium_fem::assembly::{TripletMatrix, assemble_bilinear};
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::boundary::generic::{
    FemSystem, try_apply_homogeneous_dirichlet_dofs, try_apply_traction_vector,
};
use sonium_fem::mesh::rectangular_mesh_triangles;
use sonium_fem::physics::solid::axisymmetric::{
    AxisymmetricElasticityForm, AxisymmetricVectorMassForm,
};
use sonium_fem::physics::solid::elasticity::IsotropicMaterial;
use sonium_fem::solver::{SolverConfig, SolverType, solve_csr};
use sonium_fem::spaces::{FunctionSpace, VectorH1Space};
use std::f64::consts::PI;

/// Element degree for the isolated structural reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Degree {
    /// Linear displacement on three-node triangles, as in the current source.
    P1,
    /// Quadratic displacement on the same straight-sided triangular mesh.
    P2,
}

/// Homogeneous disk, pressure and independently controlled mesh inputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Disk radius in meters.
    pub radius_m: f64,
    /// Full disk thickness in meters.
    pub thickness_m: f64,
    /// Young's modulus in pascals.
    pub youngs_modulus_pa: f64,
    /// Isotropic Poisson ratio.
    pub poisson_ratio: f64,
    /// Positive axial traction in pascals on the upper face.
    pub pressure_pa: f64,
    /// Radial meridional intervals.
    pub radial_cells: usize,
    /// Intervals through thickness.
    pub axial_cells: usize,
    /// Displacement polynomial degree.
    pub degree: Degree,
    /// Triangle quadrature order; held fixed when comparing element degrees.
    pub quadrature_order: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            // Match the assumed source dimensions and diaphragm material only.
            radius_m: 0.0525,
            thickness_m: 0.001,
            youngs_modulus_pa: 2.4e9,
            poisson_ratio: 0.32,
            // One pascal keeps analytic center deflection below 0.1% thickness.
            pressure_pa: 1.0,
            radial_cells: 24,
            axial_cells: 4,
            degree: Degree::P1,
            // Resolve quadratic bending terms; this does not change source FEM.
            quadrature_order: 5,
        }
    }
}
impl Config {
    /// Validate the bounded static reference before allocating a mesh.
    ///
    /// # Errors
    /// Rejects non-finite/material/geometry inputs, unsupported quadrature or
    /// mesh budgets, and loading outside the declared small-deflection regime.
    pub fn validate(&self) -> Result<(), Error> {
        let finite = [
            self.radius_m,
            self.thickness_m,
            self.youngs_modulus_pa,
            self.poisson_ratio,
            self.pressure_pa,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite
            || !(0.001..=1.0).contains(&self.radius_m)
            || !(0.005..=0.1).contains(&(self.thickness_m / self.radius_m))
            || !(1.0e3..=1.0e13).contains(&self.youngs_modulus_pa)
            || !(-0.9..=0.49).contains(&self.poisson_ratio)
            || self.pressure_pa <= 0.0
            || !(2..=96).contains(&self.radial_cells)
            || !(1..=16).contains(&self.axial_cells)
            || ![2, 5, 8].contains(&self.quadrature_order)
        {
            return Err(Error::InvalidConfig);
        }
        let factor = if self.degree == Degree::P1 { 1 } else { 2 };
        // This reference has its own conservative work cap, not a solver bypass.
        if 2 * (factor * self.radial_cells + 1) * (factor * self.axial_cells + 1) > 8_000
            || self.center_reference_m() / self.thickness_m > 0.01
        {
            return Err(Error::InvalidConfig);
        }
        Ok(())
    }
    /// Kirchhoff bending rigidity in newton meters for the supplied inputs.
    pub fn rigidity_nm(&self) -> f64 {
        self.youngs_modulus_pa * self.thickness_m.powi(3)
            / (12.0 * (1.0 - self.poisson_ratio.powi(2)))
    }
    /// Thin-plate center deflection under uniform pressure in meters.
    pub fn center_reference_m(&self) -> f64 {
        self.pressure_pa * self.radius_m.powi(4) / (64.0 * self.rigidity_nm())
    }
}

/// Original, unconstrained real CSR operator for independent equation audits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Matrix {
    /// Row offsets, including the terminal nonzero count.
    pub row_ptrs: Vec<usize>,
    /// Column indices of the assembled entries.
    pub col_indices: Vec<usize>,
    /// Real stiffness entries in newtons per meter.
    pub values: Vec<f64>,
}
impl Matrix {
    fn product(&self, x: &[f64]) -> Vec<f64> {
        self.row_ptrs
            .windows(2)
            .map(|range| {
                (range[0]..range[1])
                    .map(|k| self.values[k] * x[self.col_indices[k]])
                    .sum()
            })
            .collect()
    }
}

/// Upper-face displacement samples at scalar interpolation DOFs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sample {
    /// Radius in meters.
    pub radius_m: f64,
    /// Computed axial displacement in meters.
    pub displacement_m: f64,
    /// Corresponding thin-plate displacement in meters.
    pub reference_m: f64,
}

/// Bending comparison and numerical consistency observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Summary {
    /// Upper-face center displacement in meters.
    pub center_displacement_m: f64,
    /// Pressure-work-weighted mean upper-face displacement in meters.
    pub mean_displacement_m: f64,
    /// Kirchhoff center reference in meters.
    pub center_reference_m: f64,
    /// Kirchhoff area mean, equal to one third of the center value.
    pub mean_reference_m: f64,
    /// Absolute center discrepancy divided by the thin-plate reference.
    pub center_relative_error: f64,
    /// Absolute mean discrepancy divided by the thin-plate reference.
    pub mean_relative_error: f64,
    /// Integrated axial applied force in newtons, including constrained nodes.
    pub applied_force_n: f64,
    /// Sum of original axial support reactions in newtons.
    pub axial_reaction_n: f64,
    /// Relative discrepancy of reaction balance against applied force.
    pub reaction_relative_error: f64,
    /// Maximum free-row residual scaled by that row's absolute work terms.
    pub scaled_residual: f64,
    /// Elastic strain energy in joules from the original unmodified stiffness.
    pub strain_energy_j: f64,
    /// Static external force-displacement work in joules, twice strain energy.
    pub force_work_j: f64,
    /// Absolute work discrepancy scaled by force-displacement work.
    pub work_relative_error: f64,
}

/// Complete original reference, including operators, constraints and all DOFs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// Reference report schema, independent of whole-speaker campaign schemas.
    pub schema_version: u32,
    /// All explicitly selected inputs.
    pub config: Config,
    /// Original straight-sided meridional mesh nodes as radius, axial and zero.
    pub mesh_nodes: Vec<[f64; 3]>,
    /// Original triangle vertex connectivity.
    pub triangles: Vec<Vec<usize>>,
    /// Scalar interpolation coordinates, including P2 edge nodes when selected.
    pub dof_coordinates: Vec<[f64; 3]>,
    /// Original real stiffness before imposing constraints.
    pub stiffness: Matrix,
    /// Original consistent traction vector before imposing constraints.
    pub force_n: Vec<f64>,
    /// Full solved displacement, interleaved radial and axial in meters.
    pub displacement_m: Vec<f64>,
    /// Explicit zero constraints on all axis radial and outer-frame DOFs.
    pub constraints: Vec<usize>,
    /// Upper-face computed and analytical samples.
    pub surface: Vec<Sample>,
    /// Numerical observations; no loudspeaker convergence or physical approval.
    pub summary: Summary,
}

/// Invalid inputs, public FEM errors or an inadmissible numerical state.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Reference input or declared work/linearity budget was exceeded.
    #[error("invalid clamped-plate reference inputs or work/linearity budget")]
    InvalidConfig,
    /// Existing FEM boundary or solver API rejected the study.
    #[error("clamped-plate FEM operation failed: {0}")]
    Fem(String),
    /// Non-finite state or failed force/work/residual consistency checks.
    #[error("clamped-plate numerical consistency checks failed")]
    Inconsistent,
}

/// Solve an isolated homogeneous clamped disk using existing solid FEM APIs.
///
/// The outer cylindrical edge fixes both displacement components, the axis
/// fixes only radial displacement, and all other surfaces are traction-free
/// except the uniformly loaded upper face. The reference is static and has
/// no acoustic, magnetic, motor, damping or mass terms. Returns all original
/// equations even when discrepancies against thin-plate theory are large.
///
/// # Errors
/// Rejects invalid inputs, FEM assembly/boundary/solve errors, and non-finite
/// or inconsistent states. Thin-plate discrepancy never relaxes these checks.
pub fn solve(config: Config) -> Result<Report, Error> {
    config.validate()?;
    let mesh = rectangular_mesh_triangles(
        0.0,
        config.radius_m,
        -config.thickness_m,
        0.0,
        config.radial_cells,
        config.axial_cells,
    );
    let degree = if config.degree == Degree::P1 {
        PolynomialDegree::P1
    } else {
        PolynomialDegree::P2
    };
    let space = VectorH1Space::new(degree, 2);
    let coordinates = space.dof_coordinates(&mesh).ok_or(Error::Inconsistent)?;
    let matrix = assemble_bilinear(
        &AxisymmetricElasticityForm::new(IsotropicMaterial::new(
            config.youngs_modulus_pa,
            config.poisson_ratio,
        )),
        &space,
        &space,
        &mesh,
        config.quadrature_order,
    );
    let csr = matrix.to_csr();
    let stiffness = Matrix {
        row_ptrs: csr.row_ptrs.clone(),
        col_indices: csr.col_indices.clone(),
        values: csr.values.clone(),
    };
    let n = coordinates.len();
    let mut system = FemSystem::new(matrix, vec![0.0; n]);
    // Select the actual top-face marker, rather than depending on mesher numbering.
    let tolerance = config.radius_m * 1.0e-10;
    let top = mesh
        .boundaries
        .iter()
        .find(|b| {
            b.nodes
                .iter()
                .all(|&node| mesh.nodes[node].y.abs() <= tolerance)
        })
        .ok_or(Error::Inconsistent)?
        .marker;
    // The generic traction integrator is Cartesian; supplying 2πr lifts the
    // actual pressure to the full axisymmetric convention of the stiffness.
    try_apply_traction_vector(&mut system, &mesh, &space, top, &|r, _, _| {
        vec![0.0, 2.0 * PI * r * config.pressure_pa]
    })
    .map_err(|e| Error::Fem(e.to_string()))?;
    let force_n = system.rhs.clone();
    let constraints: Vec<_> = coordinates
        .iter()
        .enumerate()
        .filter_map(|(dof, p)| {
            ((p[0] - config.radius_m).abs() <= tolerance
                || (dof % 2 == 0 && p[0].abs() <= tolerance))
                .then_some(dof)
        })
        .collect();
    try_apply_homogeneous_dirichlet_dofs(&mut system, &constraints)
        .map_err(|e| Error::Fem(e.to_string()))?;
    let mut complex = TripletMatrix::new(n, n);
    for k in 0..system.matrix.nnz() {
        complex.push(
            system.matrix.rows[k],
            system.matrix.cols[k],
            Complex64::new(system.matrix.values[k], 0.0),
        );
    }
    let rhs: Vec<_> = system.rhs.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let solved = solve_csr(
        &complex.to_csr(),
        &rhs,
        &SolverConfig {
            solver_type: SolverType::Direct,
            ..Default::default()
        },
    )
    .map_err(|e| Error::Fem(e.to_string()))?;
    if !solved.converged
        || solved
            .values
            .iter()
            .any(|v| !v.re.is_finite() || v.im != 0.0)
    {
        return Err(Error::Inconsistent);
    }
    let displacement_m: Vec<_> = solved.values.iter().map(|v| v.re).collect();
    let product = stiffness.product(&displacement_m);
    let applied_force_n: f64 = force_n.iter().skip(1).step_by(2).sum();
    let axial_reaction_n: f64 = constraints
        .iter()
        .filter(|&&i| i % 2 == 1)
        .map(|&i| product[i] - force_n[i])
        .sum();
    let mut fixed = vec![false; n];
    for &i in &constraints {
        fixed[i] = true;
    }
    let scaled_residual = (0..n)
        .filter(|&i| !fixed[i])
        .map(|i| {
            let scale = force_n[i].abs()
                + (stiffness.row_ptrs[i]..stiffness.row_ptrs[i + 1])
                    .map(|k| (stiffness.values[k] * displacement_m[stiffness.col_indices[k]]).abs())
                    .sum::<f64>();
            (product[i] - force_n[i]).abs() / scale.max(f64::MIN_POSITIVE)
        })
        .fold(0.0_f64, f64::max);
    let force_work_j: f64 = force_n
        .iter()
        .zip(&displacement_m)
        .map(|(f, u)| f * u)
        .sum();
    let strain_energy_j = 0.5
        * displacement_m
            .iter()
            .zip(&product)
            .map(|(u, k)| u * k)
            .sum::<f64>();
    let center_reference_m = config.center_reference_m();
    let mut surface: Vec<_> = coordinates
        .iter()
        .step_by(2)
        .enumerate()
        .filter(|(_, p)| p[1].abs() <= tolerance)
        .map(|(i, p)| Sample {
            radius_m: p[0],
            displacement_m: displacement_m[2 * i + 1],
            reference_m: center_reference_m * (1.0 - (p[0] / config.radius_m).powi(2)).powi(2),
        })
        .collect();
    surface.sort_by(|a, b| a.radius_m.total_cmp(&b.radius_m));
    let center_displacement_m = surface.first().ok_or(Error::Inconsistent)?.displacement_m;
    let mean_displacement_m = force_work_j / (config.pressure_pa * PI * config.radius_m.powi(2));
    let summary = Summary {
        center_displacement_m,
        mean_displacement_m,
        center_reference_m,
        mean_reference_m: center_reference_m / 3.0,
        center_relative_error: (center_displacement_m / center_reference_m - 1.0).abs(),
        mean_relative_error: (mean_displacement_m / (center_reference_m / 3.0) - 1.0).abs(),
        applied_force_n,
        axial_reaction_n,
        reaction_relative_error: ((axial_reaction_n + applied_force_n) / applied_force_n).abs(),
        scaled_residual,
        strain_energy_j,
        force_work_j,
        work_relative_error: ((2.0 * strain_energy_j - force_work_j) / force_work_j).abs(),
    };
    // Tight consistency gates concern the computed equations, not plate accuracy.
    if force_work_j <= 0.0
        || !force_work_j.is_finite()
        || summary.scaled_residual > 1.0e-10
        || summary.work_relative_error > 1.0e-8
        || summary.reaction_relative_error > 1.0e-8
        || (applied_force_n / (config.pressure_pa * PI * config.radius_m.powi(2)) - 1.0).abs()
            > 1.0e-12
    {
        return Err(Error::Inconsistent);
    }
    Ok(Report {
        schema_version: 1,
        config,
        mesh_nodes: mesh.nodes.iter().map(|p| [p.x, p.y, p.z]).collect(),
        triangles: mesh.elements.iter().map(|e| e.nodes.clone()).collect(),
        dof_coordinates: coordinates.into_iter().step_by(2).collect(),
        stiffness,
        force_n,
        displacement_m,
        constraints,
        surface,
        summary,
    })
}

/// Analytic first clamped circular-plate bending frequency (Hz):
/// `f1 = (10.2158 / (2πa²)) · sqrt(D / (ρh))` in the Kirchhoff limit.
pub fn analytic_first_bending_frequency_hz(config: &Config, density_kg_per_m3: f64) -> f64 {
    (10.2158 / (2.0 * PI * config.radius_m.powi(2)))
        * (config.rigidity_nm() / (density_kg_per_m3 * config.thickness_m)).sqrt()
}

/// Smallest axisymmetric bending eigenfrequency of the same FEM disk.
///
/// Assembles the identical stiffness as [`solve`] plus the consistent
/// axisymmetric vector mass at the supplied density, restricts both to
/// the free DOFs under the same constraints, and runs inverse iteration
/// with Rayleigh-quotient updates seeded by the analytic static shape
/// `(1 − (r/a)²)²`. Returns `(frequency_hz, iterations)`. The result is
/// the finite-thickness continuum discretization's first mode; compare
/// with [`analytic_first_bending_frequency_hz`] only as a thin-plate
/// limit (shear/rotary effects lower the continuum value slightly).
///
/// # Errors
/// Rejects invalid configs/densities, assembly failures, singular
/// restricted stiffness, and non-converged or non-finite iteration.
pub fn first_bending_frequency_hz(
    config: Config,
    density_kg_per_m3: f64,
) -> Result<(f64, usize), Error> {
    config.validate()?;
    if !density_kg_per_m3.is_finite() || density_kg_per_m3 <= 0.0 {
        return Err(Error::InvalidConfig);
    }
    let mesh = rectangular_mesh_triangles(
        0.0,
        config.radius_m,
        -config.thickness_m,
        0.0,
        config.radial_cells,
        config.axial_cells,
    );
    let degree = if config.degree == Degree::P1 {
        PolynomialDegree::P1
    } else {
        PolynomialDegree::P2
    };
    let space = VectorH1Space::new(degree, 2);
    let coordinates = space.dof_coordinates(&mesh).ok_or(Error::Inconsistent)?;
    let material = IsotropicMaterial::new(config.youngs_modulus_pa, config.poisson_ratio);
    let stiffness_csr = assemble_bilinear(
        &AxisymmetricElasticityForm::new(material),
        &space,
        &space,
        &mesh,
        config.quadrature_order,
    )
    .to_csr();
    let mass_csr = assemble_bilinear(
        &AxisymmetricVectorMassForm::new(density_kg_per_m3),
        &space,
        &space,
        &mesh,
        config.quadrature_order,
    )
    .to_csr();
    let n = coordinates.len();
    let tolerance = config.radius_m * 1.0e-10;
    // `dof_coordinates` repeats each scalar position per component pair;
    // rebuild the free map on interleaved vector DOF indices.
    let scalar_count = n / 2;
    let mut vector_free = vec![usize::MAX; n];
    let mut count = 0usize;
    for scalar in 0..scalar_count {
        let p = coordinates[2 * scalar];
        for component in 0..2 {
            let dof = 2 * scalar + component;
            let fixed = (p[0] - config.radius_m).abs() <= tolerance
                || (component == 0 && p[0].abs() <= tolerance);
            if !fixed {
                vector_free[dof] = count;
                count += 1;
            }
        }
    }
    if count == 0 {
        return Err(Error::Inconsistent);
    }
    // Dense restricted operators (reference sizes are capped by validate).
    let mut k_dense = sonium_solvers::dense::DenseMatrix::zeros(count, count);
    let mut m_dense = sonium_solvers::dense::DenseMatrix::zeros(count, count);
    let fill = |row_ptrs: &[usize],
                col_indices: &[usize],
                values: &[f64],
                dense: &mut sonium_solvers::dense::DenseMatrix<f64>| {
        for row in 0..row_ptrs.len() - 1 {
            let free_row = vector_free[row];
            if free_row == usize::MAX {
                continue;
            }
            for k in row_ptrs[row]..row_ptrs[row + 1] {
                let free_col = vector_free[col_indices[k]];
                if free_col != usize::MAX {
                    dense[[free_row, free_col]] += values[k];
                }
            }
        }
    };
    fill(
        &stiffness_csr.row_ptrs,
        &stiffness_csr.col_indices,
        &stiffness_csr.values,
        &mut k_dense,
    );
    fill(
        &mass_csr.row_ptrs,
        &mass_csr.col_indices,
        &mass_csr.values,
        &mut m_dense,
    );
    let k_complex = {
        let mut dense = sonium_solvers::dense::DenseMatrix::zeros(count, count);
        for row in 0..count {
            for col in 0..count {
                dense[[row, col]] = Complex64::new(k_dense[[row, col]], 0.0);
            }
        }
        dense
    };
    let factor = sonium_solvers::direct::lu_factorize(&k_complex)
        .map_err(|error| Error::Fem(error.to_string()))?;
    let apply_m = |x: &[f64]| -> Vec<f64> {
        (0..count)
            .map(|row| (0..count).map(|col| m_dense[[row, col]] * x[col]).sum())
            .collect()
    };
    // Seed with the analytic static shape on axial DOFs.
    let mut x: Vec<f64> = vec![0.0; count];
    for scalar in 0..scalar_count {
        let dof = 2 * scalar + 1;
        let free = vector_free[dof];
        if free != usize::MAX {
            let r = coordinates[2 * scalar][0] / config.radius_m;
            x[free] = (1.0 - r * r).powi(2);
        }
    }
    if x.iter().all(|value| *value == 0.0) {
        return Err(Error::Inconsistent);
    }
    let mut omega2 = 0.0;
    let mut iterations = 0usize;
    for iteration in 1..=200 {
        iterations = iteration;
        let mx = apply_m(&x);
        let rhs: Vec<Complex64> = mx.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let y_complex = factor
            .solve(&rhs)
            .map_err(|error| Error::Fem(error.to_string()))?;
        let y: Vec<f64> = y_complex.iter().map(|value| value.re).collect();
        if y.iter().any(|value| !value.is_finite()) {
            return Err(Error::Inconsistent);
        }
        let my = apply_m(&y);
        let numerator: f64 = y.iter().zip(&mx).map(|(a, b)| a * b).sum();
        let denominator: f64 = y.iter().zip(&my).map(|(a, b)| a * b).sum();
        if denominator <= 0.0 || !denominator.is_finite() {
            return Err(Error::Inconsistent);
        }
        // Rayleigh quotient omega^2 = (y^T K y)/(y^T M y) with K y = M x.
        let new_omega2 = numerator / denominator;
        let norm = denominator.sqrt();
        x = y.iter().map(|value| value / norm).collect();
        if omega2 > 0.0 && (new_omega2 / omega2 - 1.0).abs() < 1.0e-10 {
            omega2 = new_omega2;
            break;
        }
        omega2 = new_omega2;
        if iteration == 200 {
            return Err(Error::Inconsistent);
        }
    }
    if !(omega2 > 0.0 && omega2.is_finite()) {
        return Err(Error::Inconsistent);
    }
    Ok((omega2.sqrt() / (2.0 * PI), iterations))
}

#[cfg(test)]
mod modal_tests {
    use super::*;

    #[test]
    fn p2_first_mode_converges_toward_kirchhoff_from_above() {
        let density = 1_200.0;
        let analytic = analytic_first_bending_frequency_hz(&Config::default(), density);
        let coarse = first_bending_frequency_hz(
            Config {
                degree: Degree::P2,
                radial_cells: 12,
                axial_cells: 1,
                ..Default::default()
            },
            density,
        )
        .unwrap()
        .0;
        let fine = first_bending_frequency_hz(
            Config {
                degree: Degree::P2,
                radial_cells: 24,
                axial_cells: 1,
                ..Default::default()
            },
            density,
        )
        .unwrap()
        .0;
        assert!(
            coarse > fine && fine > analytic,
            "{coarse} {fine} {analytic}"
        );
        assert!(
            (fine / analytic - 1.0).abs() < 0.01,
            "fine {fine} vs analytic {analytic}"
        );
        assert!(first_bending_frequency_hz(Config::default(), 0.0).is_err());
    }
}
