//! Optional out-of-core MUMPS factor for the Phase B6 cavity solve.

use super::MonolithicCouplingError;
use libloading::{Library, Symbol};
use num_complex::Complex64;
use sonium_solvers::sparse::CsrMatrix;
use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr::NonNull;
use std::sync::Mutex;

type FactorFn = unsafe extern "C" fn(
    *const usize,
    *const usize,
    *const f64,
    usize,
    usize,
    *const c_char,
    *mut c_int,
) -> *mut c_void;
type SolveFn = unsafe extern "C" fn(*mut c_void, *mut f64, usize) -> c_int;
type FreeFn = unsafe extern "C" fn(*mut c_void);

struct MumpsHandle(NonNull<c_void>);

static MUMPS_LIBRARY_LOCK: Mutex<()> = Mutex::new(());

// The native handle is uniquely owned, never dereferenced in Rust, and all
// native calls are serialized by MUMPS_LIBRARY_LOCK. The per-factor Mutex
// additionally prevents two solves on the same handle from overlapping.
unsafe impl Send for MumpsHandle {}

pub(super) struct MumpsFactor {
    library: Library,
    handle: Mutex<MumpsHandle>,
    n: usize,
}

impl MumpsFactor {
    pub(super) fn factorize(
        matrix: &CsrMatrix<Complex64>,
    ) -> Result<Self, MonolithicCouplingError> {
        if matrix.num_rows != matrix.num_cols {
            return Err(MonolithicCouplingError::FieldSplitSetup(
                "MUMPS cavity matrix must be square".into(),
            ));
        }
        let shim_path = std::env::var_os("PHASE_B6_MUMPS_SHIM").ok_or_else(|| {
            MonolithicCouplingError::FieldSplitSetup("PHASE_B6_MUMPS_SHIM is required".into())
        })?;
        // SAFETY: The shim exports the declared C ABI. Its library handle is
        // retained until after the native factor is destroyed in Drop.
        let library = unsafe { Library::new(shim_path) }
            .map_err(|error| MonolithicCouplingError::FieldSplitSetup(error.to_string()))?;
        let ooc_dir = std::env::var("PHASE_B6_MUMPS_OOC_DIR").unwrap_or_else(|_| "/tmp".to_owned());
        if !std::path::Path::new(&ooc_dir).is_dir() {
            return Err(MonolithicCouplingError::FieldSplitSetup(format!(
                "MUMPS out-of-core directory does not exist: {ooc_dir}"
            )));
        }
        let ooc_dir = CString::new(ooc_dir)
            .map_err(|error| MonolithicCouplingError::FieldSplitSetup(error.to_string()))?;
        let value_count = matrix.values.len().checked_mul(2).ok_or_else(|| {
            MonolithicCouplingError::FieldSplitSetup("MUMPS matrix size overflow".into())
        })?;
        let mut interleaved = Vec::with_capacity(value_count);
        for value in &matrix.values {
            interleaved.push(value.re);
            interleaved.push(value.im);
        }
        let mut status = 0;
        let _library_guard = MUMPS_LIBRARY_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: The symbol uses FactorFn's C ABI. Every input buffer stays
        // alive during the call; the shim copies all matrix data it retains.
        let raw = unsafe {
            let factor: Symbol<'_, FactorFn> = library
                .get(b"phase_b_mumps_factor")
                .map_err(|error| MonolithicCouplingError::FieldSplitSetup(error.to_string()))?;
            factor(
                matrix.row_ptrs.as_ptr(),
                matrix.col_indices.as_ptr(),
                interleaved.as_ptr(),
                matrix.num_rows,
                matrix.values.len(),
                ooc_dir.as_ptr(),
                &mut status,
            )
        };
        let handle = NonNull::new(raw).ok_or_else(|| {
            MonolithicCouplingError::FieldSplitSetup(format!(
                "MUMPS cavity factorization failed with status {status}"
            ))
        })?;
        Ok(Self {
            library,
            handle: Mutex::new(MumpsHandle(handle)),
            n: matrix.num_rows,
        })
    }

    pub(super) fn solve(&self, rhs: &[Complex64]) -> Vec<Complex64> {
        if rhs.len() != self.n {
            return vec![Complex64::new(f64::NAN, f64::NAN); self.n];
        }
        let mut interleaved = Vec::with_capacity(self.n * 2);
        for value in rhs {
            interleaved.push(value.re);
            interleaved.push(value.im);
        }
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let _library_guard = MUMPS_LIBRARY_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: The stored handle came from this live library. The shim
        // updates only the provided 2*n doubles while the lock is held.
        let status = unsafe {
            let solve: Symbol<'_, SolveFn> = self
                .library
                .get(b"phase_b_mumps_solve")
                .expect("MUMPS shim lost its solve symbol");
            solve(handle.0.as_ptr(), interleaved.as_mut_ptr(), self.n)
        };
        if status < 0 {
            return vec![Complex64::new(f64::NAN, f64::NAN); self.n];
        }
        let (pairs, remainder) = interleaved.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        pairs
            .iter()
            .map(|part| Complex64::new(part[0], part[1]))
            .collect()
    }
}

impl Drop for MumpsFactor {
    fn drop(&mut self) {
        let handle = self
            .handle
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        let _library_guard = MUMPS_LIBRARY_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: This factor uniquely owns the native handle. It is freed
        // once, before the dynamic library is unloaded with the struct.
        unsafe {
            let free: Symbol<'_, FreeFn> = self
                .library
                .get(b"phase_b_mumps_free")
                .expect("MUMPS shim lost its free symbol");
            free(handle.0.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_solvers::sparse::TripletMatrix;

    #[test]
    #[ignore = "requires a built MUMPS shim in PHASE_B6_MUMPS_SHIM"]
    fn native_factor_reuses_complex_csr_for_two_rhs_vectors() {
        let mut entries = TripletMatrix::new(2, 2);
        entries.push(0, 0, Complex64::new(4.0, 1.0));
        entries.push(0, 1, Complex64::new(1.0, -2.0));
        entries.push(1, 0, Complex64::new(2.0, 1.0));
        entries.push(1, 1, Complex64::new(3.0, -0.5));
        let matrix = entries.try_to_csr().expect("valid complex CSR matrix");
        let factor = MumpsFactor::factorize(&matrix).expect("native cavity factor");
        for rhs in [
            [Complex64::new(1.0, 1.0), Complex64::new(2.0, -1.0)],
            [Complex64::new(-3.0, 0.5), Complex64::new(0.25, 4.0)],
        ] {
            let solution = factor.solve(&rhs);
            let reconstructed = matrix.matvec(&solution);
            for (actual, expected) in reconstructed.iter().zip(rhs) {
                assert!((*actual - expected).norm() < 1.0e-12);
            }
        }
    }
}
