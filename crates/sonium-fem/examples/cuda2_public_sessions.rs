//! Compare certified public sessions on assembled Poisson and Helmholtz FEM systems.
//!
//! Three paired alternating rounds separate resident solves, host application
//! boundaries, and fixed-pattern numeric refresh. Every solve uses a zero guess;
//! warm-start/recycling effects are not folded into a fusion claim.

// Rust guideline compliant 2026-02-21
use anyhow::{Result, ensure};
use num_complex::Complex64;
use num_traits::{FromPrimitive, ToPrimitive};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_compute::{Backend, CudaBackend, DeviceScalar, MemoryPool, MemoryPoolConfig};
use sonium_fem::physics::acoustics::pressure::HelmholtzForm;
use sonium_fem::{
    assembly::assemble_bilinear_checked,
    basis::PolynomialDegree,
    forms::LaplacianForm,
    mesh::unit_cube_tetrahedra,
    spaces::{FunctionSpace, H1Space},
};
use sonium_solvers::iterative::DeviceInitialGuess;
use sonium_solvers::{
    ComplexField, CsrMatrix, CudaLinearSolveSession, LinearSolveConfig, LinearSolverType,
    LinearSystemAssumption,
};
use std::time::Instant;

type Real<T> = <T as ComplexField>::Real;
fn apply<T: ComplexField>(a: &CsrMatrix<T>, x: &[T]) -> Vec<T> {
    (0..a.num_rows)
        .map(|r| {
            (a.row_ptrs[r]..a.row_ptrs[r + 1])
                .map(|j| a.values[j] * x[a.col_indices[j]])
                .fold(T::zero(), |s, v| s + v)
        })
        .collect()
}
fn certify<T>(a: &CsrMatrix<T>, b: &[T], x: &[T]) -> (f64, f64)
where
    T: ComplexField + DeviceScalar<Real = Real<T>>,
{
    let ax = apply(a, x);
    let mut residual = 0.0_f64;
    let mut rhs_norm = 0.0_f64;
    let mut residual_inf = 0.0_f64;
    let mut a_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    for row in 0..a.num_rows {
        let r = (b[row] - ax[row]).magnitude().to_f64().unwrap();
        residual = residual.hypot(r);
        rhs_norm = rhs_norm.hypot(b[row].magnitude().to_f64().unwrap());
        residual_inf = residual_inf.max(r);
        a_inf = a_inf.max(
            (a.row_ptrs[row]..a.row_ptrs[row + 1])
                .map(|j| a.values[j].magnitude().to_f64().unwrap())
                .sum::<f64>(),
        );
        x_inf = x_inf.max(x[row].magnitude().to_f64().unwrap());
        b_inf = b_inf.max(b[row].magnitude().to_f64().unwrap());
    }
    let denominator = a_inf * x_inf + b_inf;
    (
        if rhs_norm == 0.0 {
            residual
        } else {
            residual / rhs_norm
        },
        if denominator == 0.0 {
            if residual_inf == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            residual_inf / denominator
        },
    )
}
fn compare<T>(
    pool: &MemoryPool<CudaBackend>,
    family: &str,
    matrix: &CsrMatrix<T>,
    updated: &CsrMatrix<T>,
    exact: &[T],
    config: &LinearSolveConfig,
    assumption: LinearSystemAssumption,
    samples: usize,
) -> Result<serde_json::Value>
where
    T: ComplexField + DeviceScalar<Real = Real<T>> + Serialize,
    Real<T>: num_traits::FromPrimitive + Send + Sync,
{
    let backend = pool.backend();
    let rhs_host = apply(matrix, exact);
    let fixture_hash = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            matrix.num_rows,
            &matrix.row_ptrs,
            &matrix.col_indices,
            &matrix.values,
            &rhs_host
        ))?)
    );
    let start = Instant::now();
    let baseline = CudaLinearSolveSession::try_new(pool, matrix, config, assumption)?;
    backend.try_synchronize()?;
    let baseline_setup_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let mut candidate = CudaLinearSolveSession::try_new(pool, matrix, config, assumption)?;
    ensure!(candidate.try_enable_cuda2()?, "unsupported candidate");
    backend.try_synchronize()?;
    let candidate_setup_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut sessions = [baseline, candidate];
    let mut rhs = pool.try_alloc::<T>(matrix.num_rows)?;
    backend.try_copy_h2d(&rhs_host, rhs.raw_mut())?;
    let mut first = Vec::new();
    for (index, session) in sessions.iter_mut().enumerate() {
        let start = Instant::now();
        let result = session.solve_host(&rhs_host, DeviceInitialGuess::Zero)?;
        backend.try_synchronize()?;
        first.push(json!({"candidate":index==1,"first_application_ms":start.elapsed().as_secs_f64()*1e3,"iterations":result.iterations,"true_relative_residual":result.residual,"backward_error":result.backward_error}));
    }
    let mut rows = Vec::new();
    let mut host_output = vec![<T as DeviceScalar>::zero(); matrix.num_rows];
    for round in 0..3 {
        for sample in 0..samples {
            let order = if (round + sample) % 2 == 0 {
                [0, 1]
            } else {
                [1, 0]
            };
            for index in order {
                let session = &mut sessions[index];
                let before = backend.begin_runtime_stats();
                let start = Instant::now();
                let result = session.solve_device(rhs.raw(), DeviceInitialGuess::Zero)?;
                backend.try_synchronize()?;
                let resident_ms = start.elapsed().as_secs_f64() * 1e3;
                let stats = backend.runtime_stats_since(before);
                backend.try_copy_d2h(
                    session
                        .solution_device()
                        .expect("published certified output"),
                    &mut host_output,
                )?;
                backend.try_synchronize()?;
                let (residual, backward_error) = certify(matrix, &rhs_host, &host_output);
                ensure!(
                    residual.is_finite()
                        && residual <= config.tolerance
                        && backward_error.is_finite(),
                    "invalid independent resident residual"
                );
                let start = Instant::now();
                let host = session.solve_host(&rhs_host, DeviceInitialGuess::Zero)?;
                backend.try_synchronize()?;
                let application_ms = start.elapsed().as_secs_f64() * 1e3;
                rows.push(json!({"round":round,"sample":sample,"candidate":index==1,"resident_ms":resident_ms,"application_ms":application_ms,"iterations":result.iterations,"host_iterations":host.iterations,"true_relative_residual":residual,"backward_error":backward_error,"termination":"converged","device_allocation_operations":stats.allocation_operations,"kernel_launches":stats.kernel_launches,"library_operations":stats.library_operations,"synchronization_calls":stats.synchronization_calls,"backend_live_allocation_bytes":stats.live_allocation_bytes,"backend_allocation_high_water_bytes":stats.allocation_high_water_bytes,"memory_scope":"both matched sessions alive","h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes}));
            }
        }
    }
    // Repeated load cases and coefficient refresh use the same public session.
    // No warm start is used in the comparison; it is tested separately.
    let mut repeats = Vec::new();
    for index in [0, 1] {
        let session = &mut sessions[index];
        let start = Instant::now();
        for repeat in 0..10 {
            let scale = <T as ComplexField>::from_real(
                Real::<T>::from_f64(1.0 + repeat as f64 * 0.1).unwrap(),
            );
            let b: Vec<_> = rhs_host.iter().map(|v| *v * scale).collect();
            session.solve_host(&b, DeviceInitialGuess::Zero)?;
        }
        backend.try_synchronize()?;
        let rhs_only_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        session.try_update_matrix(updated)?;
        backend.try_synchronize()?;
        let refresh_ms = start.elapsed().as_secs_f64() * 1e3;
        ensure!(
            session.solution_device().is_none(),
            "refresh published stale output"
        );
        let updated_rhs = apply(updated, exact);
        let start = Instant::now();
        let result = session.solve_host(&updated_rhs, DeviceInitialGuess::Zero)?;
        backend.try_synchronize()?;
        let refreshed_application_ms = start.elapsed().as_secs_f64() * 1e3;
        let (residual, backward_error) = certify(updated, &updated_rhs, &result.x);
        let changed = CsrMatrix::from_triplets(
            matrix.num_rows,
            matrix.num_cols,
            (0..matrix.num_rows)
                .map(|i| (i, i, <T as DeviceScalar>::one()))
                .collect(),
        );
        ensure!(
            session.try_update_matrix(&changed).is_err(),
            "structural mutation should require reconstruction"
        );
        ensure!(
            session.solution_device().is_none(),
            "failed update published stale output"
        );
        ensure!(
            session
                .solve_host(&updated_rhs, DeviceInitialGuess::PreviousSolution)
                .is_err(),
            "failed update retained warm output"
        );
        session.solve_host(&updated_rhs, DeviceInitialGuess::Zero)?;
        let rebuild_start = Instant::now();
        let mut rebuilt = CudaLinearSolveSession::try_new(pool, &changed, config, assumption)?;
        if index == 1 {
            ensure!(rebuilt.try_enable_cuda2()?, "unsupported rebuilt candidate");
        }
        backend.try_synchronize()?;
        let structure_rebuild_setup_ms = rebuild_start.elapsed().as_secs_f64() * 1e3;
        let changed_rhs = vec![<T as DeviceScalar>::one(); matrix.num_rows];
        let start = Instant::now();
        let rebuilt_result = rebuilt.solve_host(&changed_rhs, DeviceInitialGuess::Zero)?;
        backend.try_synchronize()?;
        let structure_rebuild_application_ms = start.elapsed().as_secs_f64() * 1e3;
        repeats.push(json!({"candidate":index==1,"rhs_only_repeats":10,"rhs_only_application_ms":rhs_only_ms,"refresh_ms":refresh_ms,"refreshed_application_ms":refreshed_application_ms,"true_relative_residual":residual,"backward_error":backward_error,"structural_update_rejected":true,"recovered_zero_start":true,"structure_rebuild_setup_ms":structure_rebuild_setup_ms,"structure_rebuild_application_ms":structure_rebuild_application_ms,"structure_rebuild_residual":rebuilt_result.residual,"structure_rebuilt_and_certified":true}));
    }
    // Supplementary cold-session counts measure preparation plus actual host
    // solves directly; no speedup promotion follows from these single trials.
    let mut count_comparisons = Vec::new();
    for count in [1, 10, 100] {
        for changed_rhs in [false, true] {
            for index in if count == 10 { [1, 0] } else { [0, 1] } {
                let cold_start = Instant::now();
                let mut fresh = CudaLinearSolveSession::try_new(pool, matrix, config, assumption)?;
                if index == 1 {
                    ensure!(
                        fresh.try_enable_cuda2()?,
                        "unsupported cold-session candidate"
                    );
                }
                backend.try_synchronize()?;
                let preparation_ms = cold_start.elapsed().as_secs_f64() * 1e3;
                let solve_start = Instant::now();
                let mut max_residual = 0.0_f64;
                let mut max_backward_error = 0.0_f64;
                let mut iterations = 0;
                for repeat in 0..count {
                    let factor = if changed_rhs {
                        1.0 + 0.01 * repeat as f64
                    } else {
                        1.0
                    };
                    let scale =
                        <T as ComplexField>::from_real(Real::<T>::from_f64(factor).unwrap());
                    let b: Vec<_> = rhs_host.iter().map(|value| *value * scale).collect();
                    let result = fresh.solve_host(&b, DeviceInitialGuess::Zero)?;
                    ensure!(
                        result.converged
                            && result.residual.is_finite()
                            && result.residual <= config.tolerance
                            && result.backward_error.is_finite(),
                        "uncertified repeated result"
                    );
                    max_residual = max_residual.max(result.residual);
                    max_backward_error = max_backward_error.max(result.backward_error);
                    iterations += result.iterations;
                }
                backend.try_synchronize()?;
                let repeated_application_ms = solve_start.elapsed().as_secs_f64() * 1e3;
                let cold_session_wall_ms = cold_start.elapsed().as_secs_f64() * 1e3;
                count_comparisons.push(json!({"candidate":index==1,"repeat_count":count,"changed_rhs":changed_rhs,"preparation_ms":preparation_ms,"repeated_application_ms":repeated_application_ms,"cold_session_wall_ms":cold_session_wall_ms,"amortized_cold_session_ms_per_rhs":cold_session_wall_ms/count as f64,"mean_application_ms_per_rhs":repeated_application_ms/count as f64,"total_iterations":iterations,"max_true_relative_residual":max_residual,"max_backward_error":max_backward_error,"all_results_independently_host_certified":true,"initial_guess":"zero_every_solve","scope":"fresh public session preparation plus N host solves; shared warm backend and FEM assembly excluded","decision":"diagnostic_single_trial_no_new_promotion"}));
            }
        }
    }
    Ok(
        json!({"task_id":"P7","family":family,"fixture_hash":fixture_hash,"n":matrix.num_rows,"nnz":matrix.nnz(),"dtype":std::any::type_name::<T>(),"preconditioner":format!("{:?}",config.solver),"tolerance":config.tolerance,"max_iterations":config.max_iterations,"restart":config.restart,"exact_residual_check_interval":config.exact_residual_check_interval,"baseline_setup_ms":baseline_setup_ms,"candidate_setup_ms":candidate_setup_ms,"first_solves":first,"samples":rows,"repeated_workflow":repeats,"repeat_count_comparisons":count_comparisons,"initial_guess":"zero, reset every solve","automatic_dispatch_promoted":false}),
    )
}
fn main() -> Result<()> {
    let subdivisions: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(7);
    let samples: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(10);
    ensure!(
        (3..=9).contains(&subdivisions) && samples >= 10,
        "require subdivisions3..9,samples>=10"
    );
    let reuse_only = std::env::args().nth(3).as_deref() == Some("reuse-only");
    let start = Instant::now();
    let mesh = unit_cube_tetrahedra(subdivisions);
    let space = H1Space::new(PolynomialDegree::P1);
    let points = space.dof_coordinates(&mesh).expect("P1 mesh coordinates");
    let constrained: Vec<_> = points
        .iter()
        .map(|p| {
            p.iter()
                .any(|x| x.abs() < 1e-12 || (*x - 1.0).abs() < 1e-12)
        })
        .collect();
    let mut poisson = assemble_bilinear_checked(&LaplacianForm, &space, &space, &mesh, 2)?.to_csr();
    let mut helmholtz = assemble_bilinear_checked(
        &HelmholtzForm::new(Complex64::new(8.0, -0.5)),
        &space,
        &space,
        &mesh,
        3,
    )?
    .to_csr();
    let mut helmholtz_updated = assemble_bilinear_checked(
        &HelmholtzForm::new(Complex64::new(8.2, -0.5)),
        &space,
        &space,
        &mesh,
        3,
    )?
    .to_csr();
    // Symmetric elimination preserves SPD for Poisson and matching pressure BCs.
    for row in 0..poisson.num_rows {
        for k in poisson.row_ptrs[row]..poisson.row_ptrs[row + 1] {
            let col = poisson.col_indices[k];
            if constrained[row] || constrained[col] {
                poisson.values[k] = if row == col { 1.0 } else { 0.0 };
            }
        }
    }
    for matrix in [&mut helmholtz, &mut helmholtz_updated] {
        for row in 0..matrix.num_rows {
            for k in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
                let col = matrix.col_indices[k];
                if constrained[row] || constrained[col] {
                    matrix.values[k] = if row == col {
                        Complex64::new(1.0, 0.0)
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                }
            }
        }
    }
    let mut poisson_updated = poisson.clone();
    for v in &mut poisson_updated.values {
        *v *= 1.03;
    }
    let exact: Vec<f64> = points
        .iter()
        .map(|p| {
            (std::f64::consts::PI * p[0]).sin()
                * (2.0 * std::f64::consts::PI * p[1]).sin()
                * (std::f64::consts::PI * p[2]).sin()
                + 0.1 * p[0]
        })
        .collect();
    let exact_complex: Vec<_> = points
        .iter()
        .zip(&exact)
        .map(|(p, x)| Complex64::new(*x, 0.2 + p[1] * p[2]))
        .collect();
    let assembly_ms = start.elapsed().as_secs_f64() * 1e3;
    let backend_start = Instant::now();
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        MemoryPoolConfig::with_cap(2 << 30),
    )?;
    let backend_setup_ms = backend_start.elapsed().as_secs_f64() * 1e3;
    let pcg = LinearSolveConfig {
        solver: LinearSolverType::Cg,
        tolerance: 1e-8,
        max_iterations: 400,
        restart: 30,
        ..Default::default()
    };
    let gmres = LinearSolveConfig {
        solver: LinearSolverType::GmresIlu,
        tolerance: 1e-8,
        max_iterations: 400,
        restart: 30,
        ..Default::default()
    };
    let real = compare(
        &pool,
        "assembled_P1_tetrahedral_Poisson_Dirichlet",
        &poisson,
        &poisson_updated,
        &exact,
        &pcg,
        LinearSystemAssumption::PositiveDefinite,
        if reuse_only { 0 } else { samples },
    )?;
    let complex = compare(
        &pool,
        "assembled_P1_tetrahedral_damped_Helmholtz_Dirichlet",
        &helmholtz,
        &helmholtz_updated,
        &exact_complex,
        &gmres,
        LinearSystemAssumption::General,
        if reuse_only { 0 } else { samples },
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2.p7/v1","subdivisions":subdivisions,"assembly_ms":assembly_ms,"backend_setup_ms":backend_setup_ms,"supplemental_reuse_only":reuse_only,"rows":[real,complex]})
        )?
    );
    Ok(())
}
