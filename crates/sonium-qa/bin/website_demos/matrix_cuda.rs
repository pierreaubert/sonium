//! CUDA sparse stiffness actions for the plate's host LOBPCG iteration.

use sonium_compute::{
    Backend, Buffer, CudaBackend, DeviceCsr, DeviceOperator, MemoryPool, MemoryPoolConfig,
    PooledDeviceCsr,
};
use sonium_solvers::{CsrMatrix, SolverError};
use sonium_solvers_core::dense::DenseMatrix;
use sonium_solvers_core::traits::LinearOperator;
use std::collections::HashMap;
use std::sync::Mutex;

type Workspace = (Buffer<f64, CudaBackend>, Buffer<f64, CudaBackend>);

struct State {
    pool: MemoryPool<CudaBackend>,
    matrix: PooledDeviceCsr<CudaBackend>,
    workspaces: HashMap<usize, Workspace>,
}

impl State {
    fn apply(&mut self, columns: usize, input: &[f64]) -> Result<Vec<f64>, String> {
        let n = self.matrix.n;
        if input.len() != n * columns {
            return Err("CUDA plate action input dimensions differ".into());
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err("CUDA plate action input is non-finite".into());
        }
        if columns == 0 {
            return Ok(Vec::new());
        }
        if !self.workspaces.contains_key(&columns) {
            let x = self
                .pool
                .try_alloc(n * columns)
                .map_err(|e| e.to_string())?;
            let y = self
                .pool
                .try_alloc(n * columns)
                .map_err(|e| e.to_string())?;
            self.workspaces.insert(columns, (x, y));
        }
        let (x, y) = self
            .workspaces
            .get_mut(&columns)
            .ok_or("CUDA plate workspace missing")?;
        let backend = self.pool.backend();
        backend
            .try_copy_h2d(input, x.raw_mut())
            .map_err(|e| e.to_string())?;
        self.matrix
            .try_apply_colmajor(backend, columns, x.raw(), y.raw_mut())
            .map_err(|e| e.to_string())?;
        let mut output = vec![0.0; n * columns];
        backend
            .try_copy_d2h(y.raw(), &mut output)
            .map_err(|e| e.to_string())?;
        if output.iter().any(|v| !v.is_finite()) {
            return Err("CUDA plate action output is non-finite".into());
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_plate_block_action_matches_host_stiffness() {
        if let Err(error) = CudaBackend::new(0) {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP CUDA plate: {error}");
            return;
        }
        let matrix = CsrMatrix::from_triplets(
            3,
            3,
            vec![
                (0, 0, 4.0),
                (0, 1, -1.0),
                (1, 0, -1.0),
                (1, 1, 3.0),
                (1, 2, -0.5),
                (2, 1, -0.5),
                (2, 2, 2.0),
            ],
        );
        let device = GpuMatrixOperator::new(&matrix).unwrap();
        let mut x = DenseMatrix::zeros(3, 2);
        for i in 0..3 {
            x[[i, 0]] = i as f64 - 0.25;
            x[[i, 1]] = 0.5 - i as f64;
        }
        let mut y = DenseMatrix::zeros(3, 2);
        device.try_apply_block(&x, &mut y).unwrap();
        for j in 0..2 {
            let input: Vec<_> = (0..3).map(|i| x[[i, j]]).collect();
            let mut reference = vec![0.0; 3];
            matrix.matvec_into_buf(&input, &mut reference);
            for i in 0..3 {
                assert!((y[[i, j]] - reference[i]).abs() < 1e-12);
            }
        }
    }
}

/// Retains sparse stiffness and uses native GPU SpMM for LOBPCG blocks.
pub(super) struct GpuMatrixOperator {
    n: usize,
    state: Mutex<State>,
}

fn failure(reason: impl ToString) -> SolverError {
    SolverError::OperationFailed {
        operation: "movie CUDA stiffness action",
        reason: reason.to_string(),
    }
}

impl GpuMatrixOperator {
    pub(super) fn new(matrix: &CsrMatrix<f64>) -> Result<Self, String> {
        let pool = MemoryPool::new(
            CudaBackend::new(0).map_err(|e| e.to_string())?,
            MemoryPoolConfig::default(),
        )
        .map_err(|e| e.to_string())?;
        let indices = |values: &[usize]| -> Result<Vec<i32>, String> {
            values
                .iter()
                .map(|&v| i32::try_from(v).map_err(|e| e.to_string()))
                .collect()
        };
        let resident = DeviceCsr::try_from_pool(
            &pool,
            matrix.num_rows,
            matrix.num_cols,
            &indices(&matrix.row_ptrs)?,
            &indices(&matrix.col_indices)?,
            &matrix.values,
        )
        .map_err(|e| e.to_string())?;
        eprintln!(
            "plate backend=Cuda scope=stiffness_spmm host_lobpcg=true rows={}",
            matrix.num_rows
        );
        Ok(Self {
            n: matrix.num_rows,
            state: Mutex::new(State {
                pool,
                matrix: resident,
                workspaces: HashMap::new(),
            }),
        })
    }
}

impl LinearOperator<f64> for GpuMatrixOperator {
    fn num_rows(&self) -> usize {
        self.n
    }
    fn num_cols(&self) -> usize {
        self.n
    }

    fn apply_into(&self, x: &[f64], y: &mut [f64]) {
        match self.try_apply(x) {
            Ok(result) => y.copy_from_slice(&result),
            Err(error) => {
                eprintln!("CUDA plate action failed: {error}");
                y.fill(f64::NAN);
            }
        }
    }

    fn try_apply(&self, x: &[f64]) -> Result<Vec<f64>, SolverError> {
        self.state
            .lock()
            .map_err(failure)?
            .apply(1, x)
            .map_err(failure)
    }

    fn apply_transpose_into(&self, x: &[f64], y: &mut [f64]) {
        // The assembled plate stiffness is symmetric.
        self.apply_into(x, y);
    }

    fn try_apply_block(
        &self,
        x: &DenseMatrix<f64>,
        y: &mut DenseMatrix<f64>,
    ) -> Result<(), SolverError> {
        if x.nrows() != self.n || y.nrows() != self.n || x.ncols() != y.ncols() {
            return Err(failure("CUDA plate block dimensions differ"));
        }
        let mut packed = Vec::with_capacity(self.n * x.ncols());
        for j in 0..x.ncols() {
            for i in 0..self.n {
                packed.push(x[[i, j]]);
            }
        }
        let applied = self
            .state
            .lock()
            .map_err(failure)?
            .apply(x.ncols(), &packed)
            .map_err(failure)?;
        for j in 0..y.ncols() {
            for i in 0..self.n {
                y[[i, j]] = applied[j * self.n + i];
            }
        }
        Ok(())
    }
}
