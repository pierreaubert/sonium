//! Explicit QR-core recompression of accepted complex UV-transpose factors.

// Rust guideline compliant 2026-02-21
use super::*;
use sonium_solvers::direct::QrFactorization;

/// Result of independently certified factor recompression.
#[derive(Debug, Clone)]
pub struct HMatrixRecompressionReport {
    /// Original and retained factor ranks.
    pub ranks: [usize; 2],
    /// Original and new factor storage in bytes.
    pub bytes: [usize; 2],
    /// Frobenius error against the complete original represented block.
    pub relative_factor_error: f64,
}

/// Failure before a recompressed block is published.
#[derive(Debug, thiserror::Error)]
pub enum HMatrixRecompressionError {
    /// Invalid tolerance, factor dimensions or nonfinite coefficients.
    #[error("invalid recompression input: {0}")]
    Invalid(String),
    /// The checked QR routine rejected or could not factor the data.
    #[error("recompression QR failed: {0}")]
    Factorization(String),
    /// Direct reconstruction exceeded the requested factor error budget.
    #[error("recompression error {error:e} exceeds tolerance {tolerance:e}")]
    Certification {
        /// Observed direct factor reconstruction error.
        error: f64,
        /// Requested budget including a documented rounding allowance.
        tolerance: f64,
    },
}

impl LowRankBlock {
    /// Recompress one accepted block through two factor QRs and a pivoted core QR.
    ///
    /// This is explicit and never changes builder defaults. For A=UV-transpose,
    /// Pivoted U/V QRs give a small core after undoing both column permutations,
    /// without conjugation. This also admits redundant/rank-deficient inputs.
    /// Truncation uses its pivoted QR tail Frobenius norm; a direct full-block
    /// reconstruction independently certifies the result before mutation.
    /// Scaled c32 inputs are upcast and the result stores c64, which may increase
    /// bytes even when rank falls. The caller must recertify final operator and
    /// field errors and refresh aggregate HMatrix storage statistics.
    ///
    /// # Errors
    /// Rejects invalid/unresolved factors, invalid tolerances, checked QR failure,
    /// nonfinite arithmetic and failed direct error certification. Errors preserve
    /// the original factors, rank and metadata.
    pub fn try_recompress_qr(
        &mut self,
        tolerance: f64,
    ) -> Result<HMatrixRecompressionReport, HMatrixRecompressionError> {
        use HMatrixRecompressionError as E;
        if !tolerance.is_finite() || tolerance < 0. || !self.converged {
            return Err(E::Invalid(
                "finite nonnegative tolerance and resolved factors required".into(),
            ));
        }
        let (u, v) = match &self.factors {
            LowRankFactors::F64 { u, v } => (u.clone(), v.clone()),
            LowRankFactors::F32 {
                u,
                v,
                scale_u,
                scale_v,
            } => (
                DenseMatrix::from_fn(u.nrows(), u.ncols(), |i, j| {
                    Complex64::new(u[(i, j)].re as f64 * scale_u, u[(i, j)].im as f64 * scale_u)
                }),
                DenseMatrix::from_fn(v.nrows(), v.ncols(), |i, j| {
                    Complex64::new(v[(i, j)].re as f64 * scale_v, v[(i, j)].im as f64 * scale_v)
                }),
            ),
        };
        let old_rank = self.rank;
        let old_bytes = self.factors.bytes();
        if u.ncols() != old_rank
            || v.ncols() != old_rank
            || u.nrows() < old_rank
            || v.nrows() < old_rank
            || u.as_slice()
                .iter()
                .chain(v.as_slice())
                .any(|z| !z.is_finite())
        {
            return Err(E::Invalid("incompatible, wide or nonfinite factors".into()));
        }
        if old_rank == 0 {
            return Ok(HMatrixRecompressionReport {
                ranks: [0, 0],
                bytes: [old_bytes, old_bytes],
                relative_factor_error: 0.,
            });
        }
        let qu =
            QrFactorization::factorize_pivoted(&u).map_err(|e| E::Factorization(e.to_string()))?;
        let qv =
            QrFactorization::factorize_pivoted(&v).map_err(|e| E::Factorization(e.to_string()))?;
        let mut inverse_u = vec![0; old_rank];
        let mut inverse_v = vec![0; old_rank];
        for (slot, &original) in qu.permutation().iter().enumerate() {
            inverse_u[original] = slot;
        }
        for (slot, &original) in qv.permutation().iter().enumerate() {
            inverse_v[original] = slot;
        }
        let core = DenseMatrix::from_fn(old_rank, old_rank, |i, j| {
            (0..old_rank)
                .map(|k| qu.r()[(i, inverse_u[k])] * qv.r()[(j, inverse_v[k])])
                .sum::<Complex64>()
        });
        let qc = QrFactorization::factorize_pivoted(&core)
            .map_err(|e| E::Factorization(e.to_string()))?;
        let norm = core
            .as_slice()
            .iter()
            .fold(0.0_f64, |s, z| s.hypot(z.norm()));
        let mut rank = old_rank;
        for candidate in 0..=old_rank {
            let tail = (candidate..old_rank)
                .flat_map(|i| (0..old_rank).map(move |j| (i, j)))
                .fold(0.0_f64, |s, (i, j)| s.hypot(qc.r()[(i, j)].norm()));
            if tail <= tolerance * norm {
                rank = candidate;
                break;
            }
        }
        let mut inverse = vec![0; old_rank];
        for (slot, &original) in qc.permutation().iter().enumerate() {
            inverse[original] = slot;
        }
        let new_u = DenseMatrix::from_fn(u.nrows(), rank, |i, j| {
            (0..old_rank)
                .map(|k| qu.q()[(i, k)] * qc.q()[(k, j)])
                .sum::<Complex64>()
        });
        let new_v = DenseMatrix::from_fn(v.nrows(), rank, |i, j| {
            (0..old_rank)
                .map(|k| qv.q()[(i, k)] * qc.r()[(j, inverse[k])])
                .sum::<Complex64>()
        });
        let mut error = 0.0_f64;
        let mut original_norm = 0.0_f64;
        for i in 0..u.nrows() {
            for j in 0..v.nrows() {
                let original = (0..old_rank)
                    .map(|k| u[(i, k)] * v[(j, k)])
                    .sum::<Complex64>();
                let new = (0..rank)
                    .map(|k| new_u[(i, k)] * new_v[(j, k)])
                    .sum::<Complex64>();
                original_norm = original_norm.hypot(original.norm());
                error = error.hypot((original - new).norm());
            }
        }
        let error = if original_norm > 0. {
            error / original_norm
        } else {
            error
        };
        // Account explicitly for c64 roundoff in the independent reconstruction.
        let admitted = tolerance + 128. * f64::EPSILON * old_rank.max(1) as f64;
        if !error.is_finite() || error > admitted {
            return Err(E::Certification {
                error,
                tolerance: admitted,
            });
        }
        let factors = LowRankFactors::F64 { u: new_u, v: new_v };
        let bytes = factors.bytes();
        self.factors = factors;
        self.rank = rank;
        Ok(HMatrixRecompressionReport {
            ranks: [old_rank, rank],
            bytes: [old_bytes, bytes],
            relative_factor_error: error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complex_recompression_preserves_nonconjugate_factors_and_reduces_redundancy() {
        let mut block = LowRankBlock {
            source_cluster: 0,
            field_cluster: 1,
            rank: 3,
            requested_max_rank: 3,
            converged: true,
            factors: LowRankFactors::F64 {
                u: DenseMatrix::from_fn(5, 3, |i, j| {
                    Complex64::new(i as f64 + 0.3, 0.2 * i as f64) * [1., 2., -0.5][j]
                }),
                v: DenseMatrix::from_fn(4, 3, |i, j| {
                    Complex64::new(0.1 + i as f64, 0.4 - j as f64)
                }),
            },
        };
        let LowRankFactors::F64 { u, v } = &block.factors else {
            unreachable!()
        };
        let matrix = DenseMatrix::from_fn(u.nrows(), v.nrows(), |i, j| {
            (0..3).map(|k| u[(i, k)] * v[(j, k)]).sum::<Complex64>()
        });
        let report = block.try_recompress_qr(1e-10).unwrap();
        let input = (0..5)
            .map(|i| Complex64::new(i as f64 * 0.3, 0.2 - i as f64 * 0.1))
            .collect::<Vec<_>>();
        for hermitian in [false, true] {
            let got = if hermitian {
                block.factors.apply_hermitian(&input)
            } else {
                block.factors.apply_transpose(&input)
            };
            for (j, value) in got.iter().enumerate() {
                let expected = (0..5)
                    .map(|i| {
                        let a = matrix[(i, j)];
                        let factor = if hermitian { a.conj() } else { a };
                        factor * input[i]
                    })
                    .sum::<Complex64>();
                assert!((*value - expected).norm() < 1e-10);
            }
        }
        assert!(report.ranks[1] < report.ranks[0]);
        assert!(report.relative_factor_error < 1e-10);
        let old = block.rank;
        assert!(block.try_recompress_qr(f64::NAN).is_err());
        assert_eq!(block.rank, old);
    }
}
