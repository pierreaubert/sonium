// Rust guideline compliant 2026-10-09

use super::super::lsqr::{LsqrResult, LsqrStop};
use super::consts::FIXED_WORKSPACE_RESERVE_BYTES;
use super::consts::ORDER_COUNT;
use super::consts::PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES;
use super::error::PolynomialFitError;
use super::error_kind::bytes_for;
use super::error_kind::reusable_fit_fixed_bytes;
use super::error_kind::to_u64;
use serde::{Deserialize, Serialize};

/// Request limits for a finite parallel-Hammerstein fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelHammersteinFitOptions {
    /// Independently declared sample rate shared by all reference and capture records.
    pub sample_rate_hz: u32,
    /// Caller-declared finite response horizon, in samples.
    pub support_samples: usize,
    /// Exact trailing guard length after the declared convolution support.
    pub guard_samples: usize,
}

/// Numerical assessment of the input-only design; it is not a rank certificate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DesignNumericalStatus {
    /// The SVD converged and its estimated rank and condition pass the numeric gates.
    EstimateWithinLimits,
    /// The SVD estimates fewer independent columns than the model requires.
    EstimatedRankDeficient,
    /// The SVD condition estimate exceeds the unchanged run05 limit.
    EstimatedConditionExceeded,
    /// The bounded SVD iteration budget did not converge.
    SvdDidNotConverge,
}

/// SVD diagnostics for the scaled, input-only finite-design factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignNumericalDiagnostics {
    /// Number of stacked training rows.
    pub rows: usize,
    /// Number of order-major finite-kernel columns.
    pub columns: usize,
    /// SHA-256 over exact ordered reference bytes and finite-design settings.
    /// Signed zero is preserved as a distinct input bit pattern.
    pub input_design_sha256: String,
    /// Numerical rank estimate using max(rows, columns) times machine epsilon.
    pub estimated_rank: Option<usize>,
    /// Estimated largest singular value of the triangular factor.
    pub sigma_max_estimate: Option<f64>,
    /// Estimated smallest singular value of the triangular factor.
    pub sigma_min_estimate: Option<f64>,
    /// Estimated two-norm condition number of the triangular factor.
    pub condition_estimate: Option<f64>,
    /// Relative singular-value threshold used for the numerical rank estimate.
    pub relative_rank_threshold: Option<f64>,
    /// Whether the numeric-only design checks pass.
    pub status: DesignNumericalStatus,
    /// Explicitly states that this implementation has no finite-design certificate.
    pub finite_design_qualification: QualificationStatus,
}

/// Evidence limitation that prevents a numerical fit from being a metrology result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationStatus {
    /// This implementation reports numerical estimates, not an outward-rounded certificate.
    NotCertified,
    /// The support length came from the caller; this function cannot verify physical decay.
    CallerDeclaredOnly,
    /// No independent noise bound was provided to this math API.
    NotProvided,
    /// Acquisition quality, calibration and routing were outside this math API.
    NotEvaluated,
    /// This API returns finite kernels, not harmonic transfer or THD metrics.
    NotProduced,
}

/// A borrowed captured output and its independently declared sample rate.
#[derive(Debug, Clone, Copy)]
pub struct CapturedTrainingOutput<'a> {
    /// Recorded samples corresponding to the training references in the same order.
    pub samples: &'a [f64],
    /// Independently declared recording sample rate.
    pub sample_rate_hz: u32,
}

/// One training reference and its independently declared sample rate.
#[derive(Debug, Clone, Copy)]
pub struct TrainingInputReference<'a> {
    /// Exact sample array used as the input for this training capture.
    pub samples: &'a [f64],
    /// Independently declared source sample rate.
    pub sample_rate_hz: u32,
}

/// One held-out reference/capture pair with independent rate declarations.
#[derive(Debug, Clone, Copy)]
pub struct HeldOutRecord<'a> {
    /// Exact input/reference samples for this held-out take.
    pub reference: &'a [f64],
    /// Independently declared reference sample rate.
    pub reference_sample_rate_hz: u32,
    /// Recorded held-out samples.
    pub capture: &'a [f64],
    /// Independently declared capture sample rate.
    pub capture_sample_rate_hz: u32,
}

/// Matrix and factor sizes used by the checked dense-design preflight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignResourceEstimate {
    /// Dense design matrix bytes.
    pub design_matrix_bytes: usize,
    /// Square triangular factor bytes.
    pub triangular_factor_bytes: usize,
    /// Retained row-major factor capacity kept by the prepared design.
    pub prepared_factor_capacity_bytes: usize,
    /// Peak estimate for QR's matrix and extracted triangular factor.
    pub qr_phase_bytes: usize,
    /// Peak estimate for retained factor, SVD matrix and bidiagonal vectors.
    pub svd_phase_bytes: usize,
    /// Fixed extra workspace allowance; this is not an allocator or RSS guarantee.
    pub fixed_workspace_reserve_bytes: usize,
    /// Conservative estimated maximum of QR and SVD phase allocations.
    /// Also includes the fixed reuse-fit baseline, but excludes convolution
    /// operators, FFT planner internals, allocator overhead and process RSS.
    pub preflight_peak_bytes: usize,
    /// Fixed per-fit baseline for a borrowed/reused design: prepared factor,
    /// copied solver factor, solver/target/prediction/tap vectors, two stacked
    /// operator vectors, two right-map vectors, and the fixed workspace reserve.
    /// Convolution operator buffers are checked and added during each fit.
    pub reusable_fit_fixed_bytes: usize,
    /// Estimated-allocation ceiling applied by this API.
    pub working_set_limit_bytes: usize,
}

/// Stop or quality gate that prevented a numerical candidate from being returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitUnavailableReason {
    /// Input-only SVD did not converge within its bounded iteration budget.
    DesignSvdDidNotConverge,
    /// Input-only numerical rank estimate is below the required column count.
    DesignRankEstimateInsufficient,
    /// Input-only condition estimate exceeds the unchanged run05 numeric limit.
    DesignConditionEstimateExceeded,
    /// LSQR was cancelled by the caller.
    Cancelled,
    /// LSQR did not stop on either requested residual tolerance.
    SolverDidNotConverge,
    /// One or more training residuals exceed the unchanged run05 limit.
    TrainingResidualExceeded,
    /// One or more held-out residuals exceed the unchanged run05 limit.
    HeldOutResidualExceeded,
}

/// Residual diagnostics for a single training or held-out record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitRecordDiagnostics {
    /// Record position in the corresponding input list.
    pub record_index: usize,
    /// Whole-record RMSE divided by the centered RMS of the captured record.
    pub normalized_rmse: f64,
    /// Ungated trailing-guard RMS divided by the centered captured-record RMS.
    pub guard_rms_normalized: f64,
    /// Whether both unchanged run05 residual gates pass.
    pub residual_gates_passed: bool,
}

/// LSQR termination information; condition is an estimate, not a certificate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolverDiagnostics {
    /// Solver termination reason.
    pub stop: FitSolverStop,
    /// Number of completed bidiagonal updates.
    pub iterations: usize,
    /// Norm of the actual residual for the preconditioned matrix-free operator.
    pub residual_norm: f64,
    /// Norm of the actual normal residual when it was evaluated.
    pub normal_residual_norm: Option<f64>,
    /// LSQR recurrence condition estimate, not a bound.
    pub condition_estimate: Option<f64>,
}

/// Stable serialized LSQR termination spelling for the polynomial fit report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitSolverStop {
    /// Actual residual met the requested threshold.
    ResidualTolerance,
    /// Actual normal residual met the requested threshold.
    NormalResidualTolerance,
    /// Diagnostic condition estimate reached a configured stop.
    ConditionLimit,
    /// Iteration budget was exhausted.
    IterationLimit,
    /// Caller requested cancellation.
    Cancelled,
    /// Bidiagonalization broke down without meeting a tolerance.
    Breakdown,
}

/// Diagnostics common to a numerical candidate and an unavailable result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolynomialFitDiagnostics {
    /// Numerical input-only design analysis.
    pub design: DesignNumericalDiagnostics,
    /// Solver outcome, absent when fitting was refused before LSQR.
    pub solver: Option<SolverDiagnostics>,
    /// Training-record fit measurements.
    pub training: Vec<FitRecordDiagnostics>,
    /// Held-out-record fit measurements.
    pub held_out: Vec<FitRecordDiagnostics>,
    /// Fixed training and held-out numerical gates.
    pub normalized_residual_limit: f64,
}

/// A finite-kernel fit that passed the numerical-only gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelHammersteinCandidate {
    /// Candidate method revision.
    pub method_version: u32,
    /// Independently declared sample rate.
    pub sample_rate_hz: u32,
    /// Input reference length, excluding convolution tail and guard.
    pub input_samples: usize,
    /// Output length, including the declared convolution tail and guard.
    pub output_samples: usize,
    /// Caller-declared finite response horizon.
    pub support_samples: usize,
    /// Exact trailing guard length.
    pub guard_samples: usize,
    /// Fitted taps, order-major from first through fifth order.
    pub taps_order_major: Vec<f64>,
    /// Fit and input-design diagnostics.
    pub diagnostics: PolynomialFitDiagnostics,
    /// Qualification limits that remain unresolved by this implementation.
    pub qualification: [QualificationStatus; 5],
}

/// Fit diagnostics with a typed reason for refusing a numerical candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitUnavailable {
    /// Specific numerical gate or stop that prevented a candidate.
    pub reason: FitUnavailableReason,
    /// Design, solver and residual diagnostics observed before refusal.
    pub diagnostics: PolynomialFitDiagnostics,
}

/// Result of bounded fitting, kept separate from physical qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", content = "result", rename_all = "snake_case")]
pub enum ParallelHammersteinOutcome {
    /// Numerical candidate only; it is not a certified or measured THD result.
    NumericalOnly(ParallelHammersteinCandidate),
    /// A model or residual gate refused the candidate.
    Unavailable(FitUnavailable),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ErrorKind {
    InvalidRequest,
    NonFiniteInput,
    ResourceLimit,
    Allocation,
    Factorization,
    Cancelled,
}

pub(super) fn estimate_design_resources(
    rows: usize,
    columns: usize,
) -> Result<DesignResourceEstimate, PolynomialFitError> {
    let design_matrix_bytes = bytes_for(rows.checked_mul(columns).ok_or_else(|| {
        PolynomialFitError::new(
            ErrorKind::ResourceLimit,
            "design matrix entry count overflow",
        )
    })?)?;
    let triangular_factor_bytes = bytes_for(columns.checked_mul(columns).ok_or_else(|| {
        PolynomialFitError::new(ErrorKind::ResourceLimit, "factor entry count overflow")
    })?)?;
    let qr_phase_bytes = design_matrix_bytes
        .checked_add(triangular_factor_bytes)
        .and_then(|bytes| bytes.checked_add(bytes_for(columns).ok()?))
        .ok_or_else(|| {
            PolynomialFitError::new(ErrorKind::ResourceLimit, "QR phase estimate overflow")
        })?;
    let svd_phase_bytes = triangular_factor_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(bytes_for(columns.checked_mul(8)?).ok()?))
        .ok_or_else(|| {
            PolynomialFitError::new(ErrorKind::ResourceLimit, "SVD phase estimate overflow")
        })?;
    let reusable_fit_fixed_bytes = reusable_fit_fixed_bytes(
        rows,
        columns,
        triangular_factor_bytes,
        triangular_factor_bytes,
    )?;
    let preflight_peak_bytes = qr_phase_bytes
        .max(svd_phase_bytes)
        .checked_add(FIXED_WORKSPACE_RESERVE_BYTES)
        .ok_or_else(|| {
            PolynomialFitError::new(ErrorKind::ResourceLimit, "factorization estimate overflow")
        })?
        .max(reusable_fit_fixed_bytes);
    Ok(DesignResourceEstimate {
        design_matrix_bytes,
        triangular_factor_bytes,
        prepared_factor_capacity_bytes: triangular_factor_bytes,
        qr_phase_bytes,
        svd_phase_bytes,
        fixed_workspace_reserve_bytes: FIXED_WORKSPACE_RESERVE_BYTES,
        preflight_peak_bytes,
        reusable_fit_fixed_bytes,
        working_set_limit_bytes: PARALLEL_HAMMERSTEIN_MAX_WORKING_BYTES,
    })
}

/// Minimal self-contained FIPS 180-4 SHA-256 hasher (avoids an extra crate dependency).
struct Sha256Hasher {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl Sha256Hasher {
    // Initial hash values (first 32 bits of fractional parts of square roots of first 8 primes).
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    // Round constants (first 32 bits of fractional parts of cube roots of first 64 primes).
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
        0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
        0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
        0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
        0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
        0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
        0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
        0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::INIT,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..64].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0u8; 64];
            self.buffer_len = 0;
        } else {
            self.buffer[self.buffer_len..56].fill(0);
        }
        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub(super) fn input_design_sha256(
    references: &[TrainingInputReference<'_>],
    options: ParallelHammersteinFitOptions,
    input_samples: usize,
    order_scales: &[f64; ORDER_COUNT],
) -> Result<String, PolynomialFitError> {
    let mut digest = Sha256Hasher::new();
    digest.update(b"math-dsp/parallel-hammerstein/input-design/v1\0");
    digest.update(&(ORDER_COUNT as u32).to_le_bytes());
    digest.update(&options.sample_rate_hz.to_le_bytes());
    digest.update(&to_u64(options.support_samples)?);
    digest.update(&to_u64(options.guard_samples)?);
    digest.update(&to_u64(references.len())?);
    digest.update(&to_u64(input_samples)?);
    for reference in references {
        digest.update(&reference.sample_rate_hz.to_le_bytes());
        digest.update(&to_u64(reference.samples.len())?);
        for sample in reference.samples {
            // Hash exact IEEE-754 bits: +0 and -0 are distinct design inputs.
            digest.update(&sample.to_bits().to_le_bytes());
        }
    }
    for scale in order_scales {
        digest.update(&scale.to_bits().to_le_bytes());
    }
    let bytes = digest.finalize();
    let hex_digits = b"0123456789abcdef";
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        hex.push(hex_digits[(byte >> 4) as usize] as char);
        hex.push(hex_digits[(byte & 0x0f) as usize] as char);
    }
    Ok(hex)
}

pub(super) fn solver_diagnostics(result: &LsqrResult) -> SolverDiagnostics {
    SolverDiagnostics {
        stop: match result.stop {
            LsqrStop::ResidualTolerance => FitSolverStop::ResidualTolerance,
            LsqrStop::NormalResidualTolerance => FitSolverStop::NormalResidualTolerance,
            LsqrStop::ConditionLimit => FitSolverStop::ConditionLimit,
            LsqrStop::IterationLimit => FitSolverStop::IterationLimit,
            LsqrStop::Cancelled => FitSolverStop::Cancelled,
            LsqrStop::Breakdown => FitSolverStop::Breakdown,
        },
        iterations: result.iterations,
        residual_norm: result.residual_norm,
        normal_residual_norm: result
            .normal_residual_norm
            .filter(|value| value.is_finite()),
        condition_estimate: result
            .condition_estimate
            .is_finite()
            .then_some(result.condition_estimate),
    }
}
