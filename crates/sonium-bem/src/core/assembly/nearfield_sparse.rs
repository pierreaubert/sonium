//! Checked sparse extraction of exact FMM near-field blocks.
//!
//! Preconditioner setup needs the near matrix, not a dense copy of every
//! possible interaction. These helpers preserve the dense extraction's block
//! accumulation order and MLFMM row ownership, then apply the CSR threshold
//! after duplicate contributions have been summed. Storage is proportional
//! to the number of supplied near entries plus the operator dimension.
//! Geometry and numerical coefficients are borrowed for one extraction; the
//! returned CSR must be rebuilt after any relevant numeric generation changes.

// Rust guideline compliant 2026-02-21
use super::{mlfmm::MlfmmSystem, slfmm::SlfmmSystem};
use num_complex::Complex64;
use sonium_solvers::{CsrMatrix, dense::DenseMatrix};

/// Checked near-field sparse-construction failure.
#[derive(Debug, thiserror::Error)]
pub enum NearFieldSparseError {
    /// The threshold is negative or non-finite.
    #[error("near-field CSR threshold must be finite and nonnegative")]
    InvalidThreshold,
    /// The block topology, coefficient or dimension is invalid.
    #[error("invalid near-field block {block}: {reason}")]
    InvalidBlock {
        /// Block index in the original block list.
        block: usize,
        /// Description of the rejected layout or coefficient.
        reason: String,
    },
    /// Required storage exceeds addressable or available host memory.
    #[error("near-field CSR storage: {0}")]
    Storage(String),
    /// The constructed CSR does not satisfy the solver's checked contract.
    #[error("near-field CSR construction: {0}")]
    Construction(String),
}

// The measured transition lies between 320 and 1280 DOFs. Keep one shared
// binary boundary for policy and its allocation-free small-system fast path.
const MIN_SPARSE_DOFS: usize = 1024;

/// Recommend sparse preparation only in the measured large, compressed regime.
///
/// The CPU study found dense staging faster for small or all-near operators.
/// Sparse preparation is selected from 1024 DOFs when stored near entries are
/// at most three quarters of N². Repeated/shared incidences count conservatively
/// toward that budget. Unknown or overflowing estimates retain dense staging.
/// This selects preparation only; it does not change the BEM assembly method,
/// accuracy parameters, preconditioner kind or CUDA dense resource admission.
pub fn prefer_sparse_near_field_csr(num_dofs: usize, stored_entries: Option<usize>) -> bool {
    // The measured dimension transition lies between 320 and 1280 DOFs.
    // 1024 is a conservative binary boundary, separate from CUDA admission.
    if num_dofs < MIN_SPARSE_DOFS {
        return false;
    }
    let Some(square) = num_dofs.checked_mul(num_dofs) else {
        return false;
    };
    let limit = (square / 4) * 3 + ((square % 4) * 3) / 4;
    stored_entries.is_some_and(|entries| entries <= limit)
}

fn dense_extent(num_dofs: usize) -> Result<(), NearFieldSparseError> {
    num_dofs
        .checked_mul(num_dofs)
        .and_then(|entries| entries.checked_mul(std::mem::size_of::<Complex64>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or_else(|| NearFieldSparseError::Storage("dense fallback extent overflow".into()))
}

fn stored_entries<'a>(
    mut matrices: impl Iterator<Item = &'a DenseMatrix<Complex64>>,
) -> Option<usize> {
    matrices.try_fold(0usize, |sum, matrix| {
        sum.checked_add(matrix.nrows().checked_mul(matrix.ncols())?)
    })
}

/// Prepare an SLFMM near-field preconditioner CSR with conservative dispatch.
///
/// Uses [`prefer_sparse_near_field_csr`] to preserve the measured faster dense
/// path for small/all-near systems, and the sparse path for large compressed
/// systems. The explicit [`try_slfmm_near_field_csr`] remains available when
/// callers prioritize its bounded preparation memory over latency.
///
/// # Errors
/// Rejects invalid thresholds, block topology, coefficients, accumulation
/// overflow, unaddressable fallback extents and checked allocation failures.
pub fn try_slfmm_near_field_csr_for_preconditioner(
    system: &SlfmmSystem,
    threshold: f64,
) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(NearFieldSparseError::InvalidThreshold);
    }
    let count = if system.num_dofs >= MIN_SPARSE_DOFS {
        stored_entries(system.near_matrix.iter().map(|b| &b.coefficients))
    } else {
        None
    };
    if prefer_sparse_near_field_csr(system.num_dofs, count) {
        return try_slfmm_near_field_csr(system, threshold);
    }
    dense_extent(system.num_dofs)?;
    let dense = system
        .try_extract_near_field_matrix()
        .map_err(|e| NearFieldSparseError::Construction(e.to_string()))?;
    CsrMatrix::try_from_dense(&dense, threshold)
        .map_err(|e| NearFieldSparseError::Construction(e.to_string()))
}

/// Prepare an MLFMM near-field preconditioner CSR with conservative dispatch.
///
/// Both branches preserve shared-row ownership and duplicate summation order.
/// Numeric refresh always rebuilds the CSR from the current stored blocks.
/// The full near-plus-far operator remains responsible for outer residuals.
/// The explicit [`try_mlfmm_near_field_csr`] allows a memory-priority choice.
///
/// # Errors
/// Rejects invalid thresholds, block topology, coefficients, accumulation
/// overflow, unaddressable fallback extents and checked allocation failures.
pub fn try_mlfmm_near_field_csr_for_preconditioner(
    system: &MlfmmSystem,
    threshold: f64,
) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(NearFieldSparseError::InvalidThreshold);
    }
    let count = if system.num_dofs >= MIN_SPARSE_DOFS {
        stored_entries(system.near_matrix.iter().map(|b| &b.coefficients))
    } else {
        None
    };
    if prefer_sparse_near_field_csr(system.num_dofs, count) {
        return try_mlfmm_near_field_csr(system, threshold);
    }
    dense_extent(system.num_dofs)?;
    let dense = system
        .try_extract_near_field_matrix()
        .map_err(|e| NearFieldSparseError::Construction(e.to_string()))?;
    CsrMatrix::try_from_dense(&dense, threshold)
        .map_err(|e| NearFieldSparseError::Construction(e.to_string()))
}

/// Extract SLFMM near blocks directly into CSR.
///
/// Duplicate contributions are accumulated in their original block order.
/// Values survive exactly when their final complex norm exceeds `threshold`.
/// No global dense matrix is allocated. This does not approximate the full
/// SLFMM operator: far interactions remain in the outer operator action.
///
/// # Errors
/// Rejects negative/non-finite thresholds, malformed cluster maps or block
/// shapes, non-finite coefficients or sums, arithmetic overflow and allocation
/// failures. Empty systems produce an empty, checked CSR.
pub fn try_slfmm_near_field_csr(
    system: &SlfmmSystem,
    threshold: f64,
) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
    extract(
        system.num_dofs,
        &system.cluster_dof_indices,
        system.near_matrix.iter().map(|b| Block {
            source: b.source_cluster,
            field: b.field_cluster,
            coefficients: &b.coefficients,
        }),
        |_, _| true,
        threshold,
    )
}

/// Extract MLFMM near blocks directly into CSR with shared-row ownership.
///
/// This matches dense extraction followed by checked CSR conversion while
/// preserving continuous/shared-DOF row ownership. Duplicate column incidences
/// are accumulated; they are not removed before their contributions are added.
/// The returned matrix contains only exact stored near interactions and must
/// never replace the complete near-plus-far operator in a residual certificate.
///
/// # Errors
/// Rejects negative/non-finite thresholds, malformed cluster maps or block
/// shapes, non-finite coefficients or sums, arithmetic overflow and allocation
/// failures. Coefficients in unowned rows are validated before being omitted.
pub fn try_mlfmm_near_field_csr(
    system: &MlfmmSystem,
    threshold: f64,
) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
    extract(
        system.num_dofs,
        &system.leaf_dof_indices,
        system.near_matrix.iter().map(|b| Block {
            source: b.source_cluster,
            field: b.field_cluster,
            coefficients: &b.coefficients,
        }),
        |cluster, local| system.leaf_row_is_owner(cluster, local),
        threshold,
    )
}

struct Block<'a> {
    source: usize,
    field: usize,
    coefficients: &'a DenseMatrix<Complex64>,
}

fn invalid(block: usize, reason: impl Into<String>) -> NearFieldSparseError {
    NearFieldSparseError::InvalidBlock {
        block,
        reason: reason.into(),
    }
}

fn reserve<T>(items: &mut Vec<T>, additional: usize) -> Result<(), NearFieldSparseError> {
    items
        .try_reserve(additional)
        .map_err(|e| NearFieldSparseError::Storage(e.to_string()))
}

fn extract<'a>(
    n: usize,
    maps: &[Vec<usize>],
    blocks: impl Iterator<Item = Block<'a>>,
    owns_row: impl Fn(usize, usize) -> bool,
    threshold: f64,
) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(NearFieldSparseError::InvalidThreshold);
    }
    let ptr_len = n
        .checked_add(1)
        .ok_or_else(|| NearFieldSparseError::Storage("row pointer length overflow".into()))?;
    let mut rows: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut retained = Vec::new();
    reserve(&mut rows, n)?;
    rows.resize_with(n, Vec::new);
    for (block_index, block) in blocks.enumerate() {
        let source = maps
            .get(block.source)
            .ok_or_else(|| invalid(block_index, "source cluster outside map"))?;
        let field = maps
            .get(block.field)
            .ok_or_else(|| invalid(block_index, "field cluster outside map"))?;
        if block.coefficients.nrows() != source.len() || block.coefficients.ncols() != field.len() {
            return Err(invalid(
                block_index,
                "coefficient shape differs from DOF maps",
            ));
        }
        if source.iter().chain(field).any(|&global| global >= n) {
            return Err(invalid(
                block_index,
                "global DOF outside operator dimension",
            ));
        }
        for (local_row, &global_row) in source.iter().enumerate() {
            let owned = owns_row(block.source, local_row);
            if owned {
                reserve(&mut rows[global_row], 1)?;
                rows[global_row].push((block_index, local_row));
            }
            for local_col in 0..field.len() {
                let value = block.coefficients[[local_row, local_col]];
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(invalid(block_index, "non-finite coefficient"));
                }
            }
        }
        reserve(&mut retained, 1)?;
        retained.push(block);
    }

    let mut row_ptrs = Vec::new();
    reserve(&mut row_ptrs, ptr_len)?;
    row_ptrs.push(0);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    let mut accumulator = Vec::new();
    reserve(&mut accumulator, n)?;
    accumulator.resize(n, Complex64::new(0.0, 0.0));
    let mut generation = Vec::new();
    reserve(&mut generation, n)?;
    generation.resize(n, usize::MAX);
    let mut touched = Vec::new();
    for (row_index, tasks) in rows.into_iter().enumerate() {
        touched.clear();
        for (block_index, local_row) in tasks {
            let block = &retained[block_index];
            let field = &maps[block.field];
            reserve(&mut touched, field.len())?;
            for (local_col, &global_col) in field.iter().enumerate() {
                if generation[global_col] != row_index {
                    generation[global_col] = row_index;
                    accumulator[global_col] = Complex64::new(0.0, 0.0);
                    touched.push(global_col);
                }
                // Add immediately in original block/local-row order. Sorting
                // only unique column indices cannot reorder floating sums.
                accumulator[global_col] += block.coefficients[[local_row, local_col]];
            }
        }
        // Scanning the reusable row is cheaper than sorting when most
        // columns are present; sparse rows sort only their touched indices.
        // The one-eighth boundary keeps sorting work below a dense scan's
        // linear range in the measured near-field workloads.
        if touched.len() > n / 8 {
            touched.clear();
            reserve(&mut touched, n)?;
            touched.extend((0..n).filter(|&column| generation[column] == row_index));
        } else {
            touched.sort_unstable();
        }
        reserve(&mut col_indices, touched.len())?;
        reserve(&mut values, touched.len())?;
        for &column in &touched {
            let value = accumulator[column];
            let magnitude = value.norm();
            if !magnitude.is_finite() {
                return Err(NearFieldSparseError::Construction(format!(
                    "non-finite accumulated value at ({row_index}, {column})"
                )));
            }
            if magnitude > threshold {
                col_indices.push(column);
                values.push(value);
            }
        }
        row_ptrs.push(values.len());
    }
    CsrMatrix::try_from_raw_parts(n, n, row_ptrs, col_indices, values)
        .map_err(|e| NearFieldSparseError::Construction(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(value: f64) -> Complex64 {
        Complex64::new(value, 0.0)
    }

    fn run(
        n: usize,
        maps: &[Vec<usize>],
        matrices: &[(usize, usize, DenseMatrix<Complex64>)],
        threshold: f64,
    ) -> Result<CsrMatrix<Complex64>, NearFieldSparseError> {
        extract(
            n,
            maps,
            matrices.iter().map(|(source, field, coefficients)| Block {
                source: *source,
                field: *field,
                coefficients,
            }),
            |_, _| true,
            threshold,
        )
    }

    #[test]
    fn duplicates_accumulate_before_threshold_in_original_order() {
        let maps = vec![vec![1, 0]];
        let matrix = |a| DenseMatrix::from_row_major_vec(2, 2, vec![c(a), c(0.0), c(0.0), c(a)]);
        let blocks = vec![
            (0, 0, matrix(1e16)),
            (0, 0, matrix(1.0)),
            (0, 0, matrix(-1e16)),
        ];
        let result = run(2, &maps, &blocks, 0.5).unwrap();
        assert!(result.values.is_empty());
        let blocks = vec![(0, 0, matrix(0.4)), (0, 0, matrix(0.4))];
        let result = run(2, &maps, &blocks, 0.5).unwrap();
        assert_eq!(result.values, vec![c(0.8), c(0.8)]);
        assert_eq!(result.col_indices, vec![0, 1]);
    }

    #[test]
    fn owner_filter_keeps_duplicate_columns_and_validates_unowned_values() {
        let maps = vec![vec![0, 1], vec![1, 1]];
        let matrix = DenseMatrix::from_row_major_vec(2, 2, vec![c(1.0), c(2.0), c(3.0), c(4.0)]);
        let result = extract(
            2,
            &maps,
            [Block {
                source: 0,
                field: 1,
                coefficients: &matrix,
            }]
            .into_iter(),
            |_, local| local == 0,
            0.0,
        )
        .unwrap();
        assert_eq!(result.row_ptrs, vec![0, 1, 1]);
        assert_eq!(result.values, vec![c(3.0)]);
        let matrix =
            DenseMatrix::from_row_major_vec(2, 2, vec![c(1.0), c(2.0), c(f64::NAN), c(4.0)]);
        assert!(
            extract(
                2,
                &maps,
                [Block {
                    source: 0,
                    field: 1,
                    coefficients: &matrix
                }]
                .into_iter(),
                |_, local| local == 0,
                0.0
            )
            .is_err()
        );
    }

    #[test]
    fn malformed_layouts_and_nonfinite_sums_fail_checked() {
        let matrix = DenseMatrix::from_row_major_vec(1, 1, vec![c(1.0)]);
        assert!(run(1, &[vec![0]], &[(1, 0, matrix.clone())], 0.0).is_err());
        assert!(run(1, &[vec![1]], &[(0, 0, matrix.clone())], 0.0).is_err());
        assert!(run(1, &[vec![0, 0]], &[(0, 0, matrix.clone())], 0.0).is_err());
        for threshold in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(run(1, &[vec![0]], &[(0, 0, matrix.clone())], threshold).is_err());
        }
        let huge = DenseMatrix::from_row_major_vec(1, 1, vec![c(f64::MAX)]);
        assert!(run(1, &[vec![0]], &[(0, 0, huge.clone()), (0, 0, huge)], 0.0).is_err());
        assert!(run(usize::MAX, &[], &[], 0.0).is_err());
        assert_eq!(run(0, &[], &[], 0.0).unwrap().row_ptrs, vec![0]);
    }

    #[test]
    fn preparation_dispatch_preserves_small_dense_and_unknown_regimes() {
        assert!(!prefer_sparse_near_field_csr(320, Some(320 * 40)));
        assert!(!prefer_sparse_near_field_csr(1023, Some(0)));
        assert!(prefer_sparse_near_field_csr(
            1024,
            Some(1024 * 1024 * 3 / 4)
        ));
        assert!(!prefer_sparse_near_field_csr(
            1024,
            Some(1024 * 1024 * 3 / 4 + 1)
        ));
        assert!(!prefer_sparse_near_field_csr(1280, Some(1280 * 1280)));
        assert!(!prefer_sparse_near_field_csr(1280, None));
        assert!(!prefer_sparse_near_field_csr(usize::MAX, Some(0)));
        assert!(dense_extent(usize::MAX).is_err());
    }
}
