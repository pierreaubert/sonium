//! Explain existing method selection and workload costs without changing dispatch.
//!
//! Geometry statistics help interpret measured calibration data. They do not
//! establish compression error, quadrature accuracy, or a performance crossover.
//! Diagnostics preserve explicit methods and report existing CPU/CUDA policies.

// Rust guideline compliant 2026-02-21
use super::{AssemblyMethod, BemError, BemProblem, BemSolver, SolverMethod, count_dofs};

/// Backend whose existing assembly policy should be explained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BemExecutionBackend {
    /// Existing host assembly and solver policy.
    Cpu,
    /// Retained CUDA scattering entry point, requiring the CUDA feature to execute.
    Cuda,
}

/// Repeated work included in an execution diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BemExecutionWorkload {
    /// Execution backend; this does not initialize a device.
    pub backend: BemExecutionBackend,
    /// Number of incident fields at each frequency.
    pub right_hand_sides: usize,
    /// Number of numeric frequency generations.
    pub frequencies: usize,
    /// Optional memory budget, compared with the dense matrix alone.
    pub memory_budget_bytes: Option<usize>,
}

/// Geometry, reuse counts and existing dispatch decisions for one workload.
///
/// No method is substituted and no resource admission is bypassed. In particular,
/// a dense matrix estimate excludes setup, charts, factors, Krylov vectors and
/// field workspaces. It is a lower bound, not a total memory estimate.
#[derive(Debug, Clone)]
pub struct BemExecutionDiagnostics {
    /// Requested representation, including an unresolved explicit `Auto` choice.
    pub requested_method: AssemblyMethod,
    /// Method selected by the existing backend-specific automatic policy.
    pub policy_method: AssemblyMethod,
    /// Prepared basis dimension, accounting for shared degrees of freedom.
    pub num_dofs: usize,
    /// Number of solves requested across all frequencies.
    pub solve_count: usize,
    /// Wave number times the mesh bounding-box diagonal.
    ///
    /// This is an upper bound on object `kD`, not an exact diameter measurement.
    pub k_bounding_diameter: f64,
    /// Minimum and maximum `k * sqrt(panel area)` over prepared boundary panels.
    ///
    /// This explicitly defines panel scale; it is not a points-per-wavelength
    /// accuracy guarantee, especially on elongated or curved panels.
    pub kh_range: [f64; 2],
    /// Bytes in one dense c64 matrix, or `None` on checked integer overflow.
    pub dense_matrix_bytes: Option<usize>,
    /// Whether the dense matrix alone exceeds the supplied memory budget.
    pub dense_matrix_exceeds_budget: Option<bool>,
    /// Existing API restrictions or missing calibration relevant to this request.
    pub notes: Vec<&'static str>,
}

impl BemSolver {
    /// Explain existing selection and physical workload dimensions before assembly.
    ///
    /// This prepares the basis map but does not assemble an operator, initialize
    /// CUDA, or predict compressed ranks and near-field fractions. Those require
    /// measured hierarchy diagnostics. Automatic defaults remain unchanged until
    /// matched-accuracy calibration passes held-out workload checks.
    ///
    /// # Errors
    /// Rejects invalid solver/problem data, empty repeated-work counts, solve-count
    /// overflow, nonfinite derived geometry and failed basis preparation.
    pub fn diagnose_execution(
        &self,
        problem: &BemProblem,
        workload: BemExecutionWorkload,
    ) -> Result<BemExecutionDiagnostics, BemError> {
        self.validate()?;
        problem.validate()?;
        let solve_count = workload
            .right_hand_sides
            .checked_mul(workload.frequencies)
            .filter(|&n| n != 0)
            .ok_or_else(|| {
                BemError::InvalidParameters("positive, nonoverflowing solve counts required".into())
            })?;
        let elements = self.prepare_elements(problem)?;
        let num_dofs = count_dofs(&elements);
        let policy_method = match workload.backend {
            BemExecutionBackend::Cpu => self.assembly_method.resolve(num_dofs),
            BemExecutionBackend::Cuda => {
                // The exclusive CUDA dense ceiling is a storage admission rule;
                // it is independent of the CPU Auto crossover at 1280 DOFs.
                match self.assembly_method {
                    AssemblyMethod::Auto if num_dofs < 1000 => AssemblyMethod::Tbem,
                    AssemblyMethod::Auto => AssemblyMethod::Hmatrix,
                    explicit => explicit,
                }
            }
        };
        let mut lower = [f64::INFINITY; 3];
        let mut upper = [f64::NEG_INFINITY; 3];
        for point in &problem.mesh.nodes {
            for axis in 0..3 {
                lower[axis] = lower[axis].min(point[axis]);
                upper[axis] = upper[axis].max(point[axis]);
            }
        }
        let extent = (upper[0] - lower[0])
            .hypot(upper[1] - lower[1])
            .hypot(upper[2] - lower[2]);
        let k_bounding_diameter = problem.physics.wave_number.abs() * extent;
        let mut kh_range = [f64::INFINITY, 0.0_f64];
        for element in &elements {
            let kh = problem.physics.wave_number.abs() * element.area.sqrt();
            kh_range[0] = kh_range[0].min(kh);
            kh_range[1] = kh_range[1].max(kh);
        }
        if !k_bounding_diameter.is_finite() || !kh_range.iter().all(|v| v.is_finite()) {
            return Err(BemError::InvalidParameters(
                "nonfinite derived geometry in execution diagnostics".into(),
            ));
        }
        let dense_matrix_bytes = num_dofs
            .checked_mul(num_dofs)
            .and_then(|n| n.checked_mul(std::mem::size_of::<num_complex::Complex64>()));
        let dense_matrix_exceeds_budget = workload
            .memory_budget_bytes
            .map(|budget| dense_matrix_bytes.is_none_or(|matrix_bytes| matrix_bytes > budget));
        let mut notes = vec![
            "Policy selection is not a calibrated time-to-certified-result prediction.",
            "Near-field fraction, compression rank and physical accuracy require independent measurements.",
        ];
        if workload.backend == BemExecutionBackend::Cuda {
            if policy_method == AssemblyMethod::Tbem && num_dofs >= 1000 {
                notes.push(
                    "Explicit dense CUDA TBEM exceeds its exclusive 1000-DOF admission ceiling.",
                );
            }
            if matches!(
                policy_method,
                AssemblyMethod::Slfmm | AssemblyMethod::DirectionalMlfmm
            ) {
                notes.push(
                    "This representation has no common retained CUDA scattering entry point.",
                );
            }
            if matches!(
                policy_method,
                AssemblyMethod::Hmatrix | AssemblyMethod::Mlfmm
            ) && self.solver_method != SolverMethod::Gmres
            {
                notes.push("Common compressed CUDA scattering requires explicit GMRES.");
            }
            notes
                .push("CUDA diagnostics do not assert native capability or entry-point admission.");
        }
        if workload.frequencies > 1 {
            notes.push("Each frequency requires valid numeric coefficients; schedule/order/rank changes may require rebuilding.");
        }
        Ok(BemExecutionDiagnostics {
            requested_method: self.assembly_method,
            policy_method,
            num_dofs,
            solve_count,
            k_bounding_diameter,
            kh_range,
            dense_matrix_bytes,
            dense_matrix_exceeds_budget,
            notes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workload() -> BemExecutionWorkload {
        BemExecutionWorkload {
            backend: BemExecutionBackend::Cpu,
            right_hand_sides: 4,
            frequencies: 10,
            memory_budget_bytes: Some(1),
        }
    }

    #[test]
    fn diagnostics_explain_geometry_and_memory_without_changing_selection() {
        let problem = BemProblem::try_rigid_sphere_scattering_custom(1.0, 100.0, 343.0, 1.21, 5, 8)
            .expect("valid sphere");
        let solver = BemSolver::new().with_assembly_method(AssemblyMethod::Auto);
        let report = solver
            .diagnose_execution(&problem, workload())
            .expect("diagnostic");
        assert_eq!(report.solve_count, 40);
        assert_eq!(
            report.policy_method,
            AssemblyMethod::Auto.resolve(report.num_dofs)
        );
        assert_eq!(solver.assembly_method, AssemblyMethod::Auto);
        assert_eq!(
            report.dense_matrix_bytes,
            Some(16 * report.num_dofs * report.num_dofs)
        );
        assert_eq!(report.dense_matrix_exceeds_budget, Some(true));
        assert!(report.k_bounding_diameter >= 2.0 * problem.physics.wave_number);
        assert!(report.kh_range[0] > 0.0 && report.kh_range[1] >= report.kh_range[0]);
        for method in [
            AssemblyMethod::Tbem,
            AssemblyMethod::Hmatrix,
            AssemblyMethod::Mlfmm,
        ] {
            let report = solver
                .clone()
                .with_assembly_method(method)
                .diagnose_execution(&problem, workload())
                .expect("explicit diagnostic");
            assert_eq!(report.policy_method, method);
        }
    }

    #[test]
    fn diagnostics_reject_zero_and_overflowing_work() {
        let problem = BemProblem::try_rigid_sphere_scattering_custom(1.0, 100.0, 343.0, 1.21, 3, 3)
            .expect("valid sphere");
        let solver = BemSolver::new();
        for (right_hand_sides, frequencies) in [(0, 1), (1, 0), (usize::MAX, 2)] {
            let request = BemExecutionWorkload {
                right_hand_sides,
                frequencies,
                ..workload()
            };
            assert!(solver.diagnose_execution(&problem, request).is_err());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_diagnostic_policy_matches_actual_dispatch_at_its_distinct_boundary() {
        for n in [999, 1000, 1279, 1280] {
            let diagnostic = if n < 1000 {
                AssemblyMethod::Tbem
            } else {
                AssemblyMethod::Hmatrix
            };
            assert_eq!(AssemblyMethod::Auto.resolve_cuda(n), diagnostic);
        }
        assert_eq!(AssemblyMethod::Auto.resolve(1000), AssemblyMethod::Tbem);
        assert_eq!(
            AssemblyMethod::Auto.resolve_cuda(1000),
            AssemblyMethod::Hmatrix
        );
    }
}
