use serde::{Deserialize, Serialize};

pub const DEFAULT_MAX_ITERATIONS: u32 = 500;

fn default_max_iterations() -> u32 {
    DEFAULT_MAX_ITERATIONS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub schema_version: u32,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: u32,
    pub timestamp: String,
    pub platform: PlatformInfo,
    pub sonium_version: String,
    pub git_sha: Option<String>,
    pub petsc_available: bool,
    pub runs: Vec<RunResult>,
    pub validation: ValidationSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlatformInfo {
    pub name: String,
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub total_cores: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    /// "sonium" or "petsc"
    pub engine: String,
    pub solver: String,
    pub preconditioner: String,
    pub matrix: String,
    /// "f64" or "complex64"
    pub scalar: String,
    pub n: usize,
    pub nnz: usize,
    #[serde(default = "default_rhs_count")]
    pub rhs_count: usize,
    pub setup_ms: f64,
    pub solve_ms: f64,
    pub total_ms: f64,
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
    /// Rayon worker count available to the Sonium benchmark process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    /// Cumulative process high-water RSS after this case, in KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_vm_hwm_kib: Option<u64>,
    /// Raw repeated timings and the distribution-free median interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_samples: Option<TimingSamples>,
    #[serde(default)]
    pub bytes_per_spmv: Option<u64>,
    #[serde(default)]
    pub bytes_per_nnz: Option<f64>,
    #[serde(default)]
    pub estimated_spmv_gb_s: Option<f64>,
    #[serde(default)]
    pub setup_fraction: Option<f64>,
    #[serde(default)]
    pub time_limited_by: Option<String>,
    #[serde(default)]
    pub mean_solve_ms_per_rhs: Option<f64>,
    #[serde(default)]
    pub mean_iterations_per_rhs: Option<f64>,
    #[serde(default)]
    pub setup_reuse_scope: Option<String>,
    #[serde(default)]
    pub setup_reuse_break_even_rhs: Option<f64>,
    #[serde(default)]
    pub amortized_total_ms_per_rhs_4: Option<f64>,
    #[serde(default)]
    pub amortized_total_ms_per_rhs_16: Option<f64>,
    #[serde(default)]
    pub krylov_spmv_count: Option<usize>,
    #[serde(default)]
    pub krylov_preconditioner_count: Option<usize>,
    #[serde(default)]
    pub krylov_dot_reductions: Option<usize>,
    #[serde(default)]
    pub krylov_norm_count: Option<usize>,
    #[serde(default)]
    pub krylov_axpy_passes: Option<usize>,
    #[serde(default)]
    pub krylov_basis_bytes_touched: Option<u64>,
    #[serde(default)]
    pub krylov_synchronization_points: Option<usize>,
    #[serde(default)]
    pub krylov_exact_residual_checks: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingSamples {
    pub setup_ms: Vec<f64>,
    pub solve_ms: Vec<f64>,
    pub total_ms: Vec<f64>,
    /// For seven repeats, [minimum, maximum] covers the population median
    /// with probability 98.44% under independent continuous samples.
    pub median_total_ms_interval: [f64; 2],
    pub median_interval_coverage: f64,
}

pub fn summarize_repeats(
    runs: Vec<RunResult>,
    threads: usize,
    cumulative_vm_hwm_kib: Option<u64>,
) -> RunResult {
    assert!(!runs.is_empty(), "at least one timing sample is required");
    let setup_ms = runs.iter().map(|run| run.setup_ms).collect::<Vec<_>>();
    let solve_ms = runs.iter().map(|run| run.solve_ms).collect::<Vec<_>>();
    let total_ms = runs.iter().map(|run| run.total_ms).collect::<Vec<_>>();
    let mut ranked = runs.iter().collect::<Vec<_>>();
    ranked.sort_by(|left, right| left.total_ms.total_cmp(&right.total_ms));
    let mut representative = (*ranked[ranked.len() / 2]).clone();
    representative.converged = runs.iter().all(|run| run.converged);
    representative.residual = runs.iter().map(|run| run.residual).fold(0.0, f64::max);
    representative.threads = Some(threads);
    representative.cumulative_vm_hwm_kib = cumulative_vm_hwm_kib;
    representative.timing_samples = Some(TimingSamples {
        setup_ms,
        solve_ms,
        total_ms,
        median_total_ms_interval: [ranked[0].total_ms, ranked[ranked.len() - 1].total_ms],
        median_interval_coverage: 1.0 - 2.0_f64.powi(1 - ranked.len() as i32),
    });
    representative
}

fn default_rhs_count() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub total_comparisons: usize,
    pub passed: usize,
    pub failed: usize,
    pub warnings: usize,
    pub failures: Vec<ValidationFailure>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationFailure {
    pub solver: String,
    pub preconditioner: String,
    pub matrix: String,
    pub scalar: String,
    pub n: usize,
    pub reason: String,
    pub sonium_residual: f64,
    pub petsc_residual: f64,
    pub sonium_iterations: usize,
    pub petsc_iterations: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_case_keeps_raw_samples_and_rejects_any_failed_solve() {
        let fixture: RunResult = serde_json::from_str(
            r#"{"engine":"sonium","solver":"cg","preconditioner":"amg","matrix":"poisson_2d","scalar":"f64","n":1000,"nnz":5000,"rhs_count":1,"setup_ms":1.0,"solve_ms":4.0,"total_ms":5.0,"iterations":10,"residual":1e-9,"converged":true}"#,
        )
        .expect("minimal legacy benchmark row");
        let mut runs = (1..=7)
            .map(|total| RunResult {
                total_ms: total as f64,
                solve_ms: total as f64 - 1.0,
                ..fixture.clone()
            })
            .collect::<Vec<_>>();
        runs[0].converged = false;
        runs[0].residual = 1e-2;
        let result = summarize_repeats(runs, 16, Some(1234));
        assert_eq!(result.total_ms, 4.0);
        assert!(!result.converged);
        assert_eq!(result.residual, 1e-2);
        assert_eq!(result.threads, Some(16));
        assert_eq!(result.cumulative_vm_hwm_kib, Some(1234));
        let samples = result.timing_samples.expect("retained samples");
        assert_eq!(samples.total_ms, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(samples.median_total_ms_interval, [1.0, 7.0]);
        assert!((samples.median_interval_coverage - 0.984375).abs() < 1e-12);
    }
}
