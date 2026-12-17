#![no_main]

//! Structured variant of `checked_csr`: inputs are generated as typed
//! values via `arbitrary` instead of decoded byte-by-byte, so a much
//! larger fraction of runs reach the checked CSR constructor with
//! plausible (sorted, in-range, or near-miss) structure rather than
//! dying on the first length check.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use sonium_solvers::sparse::CsrMatrix;

#[derive(Arbitrary, Debug)]
struct CsrInput {
    rows: u8,
    cols: u8,
    /// When true the generated row pointers are sorted into a valid
    /// monotone shell; when false they are used verbatim (near-miss).
    sort_row_ptrs: bool,
    row_ptr_bytes: Vec<u8>,
    col_bytes: Vec<u8>,
    values: Vec<f64>,
}

fuzz_target!(|input: CsrInput| {
    let rows = usize::from(input.rows % 17);
    let cols = usize::from(input.cols % 17);
    let nnz = input.values.len().min(33);
    let values: Vec<f64> = input.values.iter().take(nnz).copied().collect();

    let mut row_ptrs: Vec<usize> = (0..=rows)
        .map(|i| {
            usize::from(
                input
                    .row_ptr_bytes
                    .get(i)
                    .copied()
                    .unwrap_or_default(),
            ) % (nnz + 1)
        })
        .collect();
    if input.sort_row_ptrs {
        row_ptrs.sort_unstable();
        // Force the CSR shell invariants exactly: start 0, end nnz.
        if let Some(first) = row_ptrs.first_mut() {
            *first = 0;
        }
        if let Some(last) = row_ptrs.last_mut() {
            *last = nnz;
        }
    }
    let col_indices: Vec<usize> = (0..nnz)
        .map(|i| {
            usize::from(input.col_bytes.get(i).copied().unwrap_or_default())
                % (cols + 3).max(1)
        })
        .collect();

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        CsrMatrix::<f64>::try_from_raw_parts(rows, cols, row_ptrs, col_indices, values).map(
            |matrix| {
                let _ = matrix.validate_structure();
                let _ = matrix.validate_canonical_structure();
            },
        )
    }));
    assert!(
        result.is_ok(),
        "structured CSR boundary panicked on fuzz input"
    );
});
