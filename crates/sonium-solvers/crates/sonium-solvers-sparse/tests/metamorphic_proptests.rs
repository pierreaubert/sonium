//! Metamorphic property tests for `sonium-solvers-sparse`.
//!
//! Error-contract oracles for the four malformed-CSR classes encoded in
//! sonium-compute's segmented_fixture.rs and the solvers_csr_inputs fuzz
//! target: non-monotone indptr, out-of-range column index, wrong offset
//! count, and offsets outside the value range. Valid-CSR numerics are
//! covered by the facade suite; this file only exercises the checked error
//! contracts: typed errors, preserved output buffers, and no panics.
//! Boundary style mirrors tests/csr_checked_boundaries.rs.

// Rust guideline compliant 2026-12-15

use proptest::prelude::*;
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_core::traits::{LinearOperator, SolverError};
use sonium_solvers_sparse::CsrMatrix;
use sonium_solvers_sparse::spmv_plan::{
    CompactCsrMatrix, RowBucketedCsrMatrix, SellCSigmaMatrix, SpmvPlan, SpmvPlanConfig,
};

/// Assert a checked boundary rejected the malformed matrix with the expected
/// operation tag.
fn assert_rejected<T>(result: Result<T, SolverError>, class: &str, operation: &'static str) {
    match result {
        Ok(_) => panic!("class {class}: malformed CSR accepted by the {operation} boundary"),
        Err(SolverError::OperationFailed {
            operation: actual, ..
        }) => {
            assert_eq!(
                actual, operation,
                "class {class}: the {operation} boundary produced a different operation tag"
            );
        }
        Err(_) => {
            panic!("class {class}: the {operation} boundary produced a non-OperationFailed error")
        }
    }
}

/// Build a valid square CSR matrix from bytes — monotone row-pointer
/// partition (the segmented_fixture.rs valid_partition pattern), in-range
/// column indices, finite values — then apply one of the four malformed
/// classes. Returns the matrix, its dimension, and the class name.
fn malformed_case(bytes: &[u8]) -> (CsrMatrix<f64>, usize, &'static str) {
    // Divide by 256 so the scaled byte lands in [0, 1): a 255 byte must not
    // push generated column indices up to num_cols and invalidate the base.
    let byte = |index: usize| f64::from(bytes.get(index).copied().unwrap_or(0)) / 256.0;
    let rows = 2 + (byte(0) * 5.0) as usize % 5;
    let nnz = 1 + (byte(1) * 16.0) as usize % 16;

    let mut cuts: Vec<usize> = (0..rows - 1)
        .map(|index| (byte(2 + index) * nnz as f64) as usize)
        .collect();
    cuts.sort_unstable();
    let mut row_ptrs = vec![0];
    row_ptrs.extend(cuts);
    row_ptrs.push(nnz);
    let col_indices: Vec<usize> = (0..nnz)
        .map(|index| (byte(rows + 1 + index) * rows as f64) as usize)
        .collect();
    let values: Vec<f64> = (0..nnz)
        .map(|index| byte(rows + 1 + nnz + index) - 0.5)
        .collect();

    let mut matrix = CsrMatrix::from_raw_parts(rows, rows, row_ptrs, col_indices, values);

    let class = usize::from(bytes.get(40).copied().unwrap_or(0) % 4);
    let detail = usize::from(bytes.get(41).copied().unwrap_or(0));
    let extra = usize::from(bytes.get(42).copied().unwrap_or(0));
    let name = match class {
        0 => {
            // Non-monotone indptr: one offset jumps past its successor.
            let k = detail % (matrix.row_ptrs.len() - 1);
            matrix.row_ptrs[k] = matrix.row_ptrs[k + 1] + 1;
            "non-monotone indptr"
        }
        1 => {
            // Column index outside 0..num_cols (including exact boundary col == num_cols).
            let j = detail % matrix.col_indices.len();
            matrix.col_indices[j] = rows + extra % 8;
            "column index out of range"
        }
        2 => {
            // Wrong offset count: one short or one too many.
            if detail % 2 == 0 {
                matrix.row_ptrs.truncate(matrix.row_ptrs.len() - 1);
            } else {
                let last = *matrix.row_ptrs.last().unwrap_or(&0);
                matrix.row_ptrs.push(last);
            }
            "wrong offset count"
        }
        _ => {
            // Offsets outside the valid range: either the first offset is
            // non-zero or the terminal offset exceeds the value count.
            if detail % 2 == 0 {
                matrix.row_ptrs[0] = 1 + extra % 4;
            } else {
                let last = matrix.row_ptrs.len() - 1;
                matrix.row_ptrs[last] = matrix.values.len() + 1 + extra % 8;
            }
            "offset outside value range"
        }
    };
    (matrix, rows, name)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// Every malformed-CSR class must be rejected by every checked boundary
    /// with a typed OperationFailed error, output buffers must stay
    /// untouched, and no boundary may panic on the malformed structure.
    #[test]
    fn malformed_csr_rejected_by_checked_boundaries(
        bytes in prop::collection::vec(any::<u8>(), 48),
    ) {
        let (matrix, rows, class) = malformed_case(&bytes);

        // The checked constructor rejects the malformed parts directly.
        let constructed = CsrMatrix::<f64>::try_from_raw_parts(
            rows,
            rows,
            matrix.row_ptrs.clone(),
            matrix.col_indices.clone(),
            matrix.values.clone(),
        );
        assert_rejected(constructed, class, "CSR construction");

        // Structure validation and the sparse-format constructors.
        assert_rejected(matrix.validate_structure(), class, "CSR validation");
        assert_rejected(
            matrix.try_spmv_plan(SpmvPlanConfig::default()),
            class,
            "CSR validation",
        );
        assert_rejected(
            SpmvPlan::try_from_csr(&matrix, SpmvPlanConfig::default()),
            class,
            "CSR validation",
        );
        assert_rejected(CompactCsrMatrix::try_from_csr(&matrix), class, "CSR validation");
        assert_rejected(
            RowBucketedCsrMatrix::try_from_csr(&matrix),
            class,
            "CSR validation",
        );
        assert_rejected(
            SellCSigmaMatrix::try_from_csr(&matrix, 2, 8),
            class,
            "CSR validation",
        );
        assert_rejected(
            CompactCsrMatrix::try_transpose_from_csr(&matrix),
            class,
            "CSR validation",
        );
        assert_rejected(
            CompactCsrMatrix::try_hermitian_from_csr(&matrix),
            class,
            "CSR validation",
        );

        // Vector actions reject before traversal.
        let x = vec![0.5_f64; rows];
        assert_rejected(matrix.try_matvec(&x), class, "CSR validation");
        assert_rejected(matrix.try_matvec_transpose(&x), class, "CSR validation");
        assert_rejected(matrix.try_matvec_hermitian(&x), class, "CSR validation");
        assert_rejected(matrix.try_apply(&x), class, "CSR validation");
        assert_rejected(matrix.try_apply_transpose(&x), class, "CSR validation");
        assert_rejected(matrix.try_apply_hermitian(&x), class, "CSR validation");

        // Block action rejects and preserves the output block.
        let x_block = DenseMatrix::from_row_major_vec(rows, 1, x.clone());
        let mut y_block = DenseMatrix::from_row_major_vec(rows, 1, vec![1.5_f64; rows]);
        let y_original = y_block.as_slice().to_vec();
        assert_rejected(
            matrix.try_apply_block(&x_block, &mut y_block),
            class,
            "CSR validation",
        );
        assert_eq!(
            y_block.as_slice(),
            y_original.as_slice(),
            "class {class}: try_apply_block mutated the output block"
        );

        // into_buf / add reject and preserve the caller-owned buffers.
        let mut buffer = vec![7.0_f64; rows];
        let buffer_original = buffer.clone();
        assert_rejected(
            matrix.try_matvec_into_buf(&x, &mut buffer),
            class,
            "CSR validation",
        );
        assert_eq!(
            buffer, buffer_original,
            "class {class}: try_matvec_into_buf mutated the output buffer"
        );

        let mut accumulator = vec![3.0_f64; rows];
        let accumulator_original = accumulator.clone();
        assert_rejected(
            matrix.try_matvec_add(&x, &mut accumulator),
            class,
            "CSR validation",
        );
        assert_eq!(
            accumulator, accumulator_original,
            "class {class}: try_matvec_add mutated the accumulator"
        );
    }
}
