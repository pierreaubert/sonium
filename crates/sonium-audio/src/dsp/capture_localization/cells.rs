use super::model::norm;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_direct::cholesky_factorize;

use super::consts::CONVERGENCE_STEP_M;
use super::consts::HUBER_SIGMA_MULTIPLE;
use super::consts::LEVENBERG_DAMPING;
use super::consts::MAX_REFINEMENT_ITERATIONS;
use super::consts::MIN_MODEL_DISTANCE_M;
use super::model::model_distance;
use super::model::unit_jacobian;
use super::types::PositionEstimate;

/// Usable cells gathered for one solve attempt.
pub(super) struct Cells {
    /// Original input indices, parallel to the vectors below.
    pub(super) index: Vec<usize>,
    pub(super) mics: Vec<[f64; 3]>,
    pub(super) dist: Vec<f64>,
    pub(super) sig: Vec<f64>,
}

impl Cells {
    /// Gather cells flagged in `used` with valid range payloads. Total: cells
    /// whose payload disagrees with the flag are skipped, never unwrapped.
    pub(super) fn gather(
        microphones_m: &[[f64; 3]],
        ranges_m: &[Option<(f64, f64)>],
        used: &[bool],
    ) -> Self {
        let mut cells = Cells {
            index: Vec::new(),
            mics: Vec::new(),
            dist: Vec::new(),
            sig: Vec::new(),
        };
        for (index, range) in ranges_m.iter().enumerate() {
            if !used[index] {
                continue;
            }
            if let Some((distance, sigma)) = range {
                cells.index.push(index);
                cells.mics.push(microphones_m[index]);
                cells.dist.push(*distance);
                cells.sig.push(*sigma);
            }
        }
        cells
    }

    pub(super) fn len(&self) -> usize {
        self.dist.len()
    }
}

/// Closed-form seed from differenced squared ranges (exact on noiseless data).
/// Weighted least squares against the first cell; `None` when singular.
pub(super) fn linear_init(cells: &Cells) -> Option<[f64; 3]> {
    let reference = cells.mics[0];
    let reference_norm_sq =
        reference[0] * reference[0] + reference[1] * reference[1] + reference[2] * reference[2];
    let reference_dist_sq = cells.dist[0] * cells.dist[0];
    let mut normal = DenseMatrix::zeros(3, 3);
    let mut target = [0.0; 3];
    for cell in 1..cells.len() {
        let mic = cells.mics[cell];
        let row = [
            2.0 * (mic[0] - reference[0]),
            2.0 * (mic[1] - reference[1]),
            2.0 * (mic[2] - reference[2]),
        ];
        let rhs = (mic[0] * mic[0] + mic[1] * mic[1] + mic[2] * mic[2])
            - reference_norm_sq
            - (cells.dist[cell] * cells.dist[cell] - reference_dist_sq);
        let weight = 1.0 / (cells.sig[cell] * cells.sig[cell]);
        for i in 0..3 {
            for j in 0..3 {
                normal[(i, j)] += row[i] * row[j] * weight;
            }
        }
        for i in 0..3 {
            target[i] += row[i] * (rhs * weight);
        }
    }
    cholesky_factorize(&normal)
        .ok()?
        .solve(&target)
        .ok()?
        .try_into()
        .ok()
}

/// Fallback seed: uncertainty-weighted microphone centroid pulled outward
/// along the mic-0-to-centroid axis by the reference range. Total.
pub(super) fn centroid_init(cells: &Cells) -> [f64; 3] {
    let mut weight_sum = 0.0_f64;
    let mut centroid = [0.0; 3];
    for cell in 0..cells.len() {
        let weight = 1.0 / (cells.sig[cell] * cells.sig[cell]);
        weight_sum += weight;
        for i in 0..3 {
            centroid[i] += cells.mics[cell][i] * weight;
        }
    }
    if weight_sum.is_finite() && weight_sum > 0.0 {
        centroid = centroid.map(|v| v / weight_sum);
    } else {
        centroid = [0.0; 3];
        for mic in &cells.mics {
            for i in 0..3 {
                centroid[i] += mic[i];
            }
        }
        centroid = centroid.map(|v| v / cells.len() as f64);
    }
    let origin = [cells.mics[0][0], cells.mics[0][1], cells.mics[0][2]];
    let axis = std::array::from_fn(|i| centroid[i] - origin[i]);
    let axis_norm = norm(axis);
    if axis_norm > 1.0e-9 {
        std::array::from_fn(|i| origin[i] + axis[i] * (cells.dist[0] / axis_norm))
    } else {
        [origin[0] + cells.dist[0], origin[1], origin[2]]
    }
}

/// Huber-IRLS Gauss-Newton from one seed. Returns the fixpoint and its robust
/// cost, or `None` when a modelled distance collapses, the step diverges, the
/// normal matrix stays singular under damping, or the iteration cap exhausts.
pub(super) fn refine(seed: [f64; 3], cells: &Cells) -> Option<([f64; 3], f64)> {
    if !seed.iter().all(|c| c.is_finite()) {
        return None;
    }
    let mut position = seed;
    let mut converged = false;
    for _ in 0..MAX_REFINEMENT_ITERATIONS {
        let (mut normal, gradient) = weighted_normal_system(&position, cells)?;
        for i in 0..3 {
            normal[(i, i)] += LEVENBERG_DAMPING;
        }
        let step: [f64; 3] = cholesky_factorize(&normal)
            .ok()?
            .solve(&gradient.map(|v| -v))
            .ok()?
            .try_into()
            .ok()?;
        for i in 0..3 {
            position[i] += step[i];
        }
        if !position.iter().all(|c| c.is_finite()) || norm(position) > 1.0e9 {
            return None;
        }
        if norm(step) < CONVERGENCE_STEP_M {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    robust_cost(&position, cells).map(|cost| (position, cost))
}

/// Weighted normal system `(J'WJ, J'Wr)` with Huber IRLS weights. `None` when
/// a modelled source-to-microphone distance collapses.
pub(super) fn weighted_normal_system(
    position: &[f64; 3],
    cells: &Cells,
) -> Option<(DenseMatrix<f64>, [f64; 3])> {
    let mut normal = DenseMatrix::zeros(3, 3);
    let mut gradient = [0.0; 3];
    for cell in 0..cells.len() {
        let jacobian = unit_jacobian(position, &cells.mics[cell])?;
        let residual = model_distance(position, &cells.mics[cell]) - cells.dist[cell];
        let sigma = cells.sig[cell];
        let huber = (HUBER_SIGMA_MULTIPLE * sigma / residual.abs()).min(1.0);
        let weight = huber / (sigma * sigma);
        for i in 0..3 {
            for j in 0..3 {
                normal[(i, j)] += jacobian[i] * jacobian[j] * weight;
            }
        }
        for i in 0..3 {
            gradient[i] += jacobian[i] * (residual * weight);
        }
    }
    Some((normal, gradient))
}

/// Huber robust cost, sigma-normalised. `None` on collapsed model distance.
pub(super) fn robust_cost(position: &[f64; 3], cells: &Cells) -> Option<f64> {
    let mut cost = 0.0_f64;
    for cell in 0..cells.len() {
        let residual = (model_distance(position, &cells.mics[cell]) - cells.dist[cell]).abs();
        if !residual.is_finite() {
            return None;
        }
        let delta = HUBER_SIGMA_MULTIPLE * cells.sig[cell];
        let rho = if residual <= delta {
            0.5 * residual * residual
        } else {
            delta * (residual - 0.5 * delta)
        };
        cost += rho / (cells.sig[cell] * cells.sig[cell]);
    }
    Some(cost)
}

/// Residuals (`model - measured`) over all cells. `None` on collapse.
pub(super) fn residuals_at(position: &[f64; 3], cells: &Cells) -> Option<Vec<f64>> {
    let mut residuals = Vec::with_capacity(cells.len());
    for cell in 0..cells.len() {
        let distance = model_distance(position, &cells.mics[cell]);
        if distance.is_nan() || distance <= MIN_MODEL_DISTANCE_M {
            return None;
        }
        residuals.push(distance - cells.dist[cell]);
    }
    Some(residuals)
}

/// Assemble the estimate: damped covariance, per-axis sigma, GDOP, RMS.
pub(super) fn finish(
    position: [f64; 3],
    cells: &Cells,
    mirror_ambiguous: bool,
    used: &[bool],
) -> Option<PositionEstimate> {
    let (mut normal, _) = weighted_normal_system(&position, cells)?;
    for i in 0..3 {
        normal[(i, i)] += LEVENBERG_DAMPING;
    }
    let diagonal = super::model::inverse_diagonal(&normal)?;
    let sigma_m = std::array::from_fn(|i| diagonal[i].sqrt());
    let trace: f64 = diagonal.iter().sum();
    let mut sorted_sigmas = cells.sig.clone();
    sorted_sigmas.sort_by(f64::total_cmp);
    let count = sorted_sigmas.len();
    let median_sigma = if count % 2 == 1 {
        sorted_sigmas[count / 2]
    } else {
        f64::midpoint(sorted_sigmas[count / 2 - 1], sorted_sigmas[count / 2])
    };
    let residuals = residuals_at(&position, cells)?;
    let rms_residual_m = (residuals.iter().map(|r| r * r).sum::<f64>() / count as f64).sqrt();
    Some(PositionEstimate {
        position_m: [position[0], position[1], position[2]],
        sigma_m,
        rms_residual_m,
        gdop: trace.max(0.0).sqrt() / median_sigma,
        mirror_ambiguous,
        used: used.to_vec(),
    })
}
