//! Resident upper-triangular ILUT-Schur action for variable-density BDF systems.

// Rust guideline compliant 2026-02-21
use sonium_compute::{
    Backend, BackendError, BackendResult, Buffer, BufferView, CudaBackend, CudaBuffer,
    DeviceBufferLike, DevicePreconditioner, MemoryPool, PersistentDeviceCsr,
};
use sonium_solvers::traits::Preconditioner;
use sonium_solvers::{
    CsrMatrix, DiagonalPreconditioner, IlutConfig, IlutPreconditioner,
    preconditioners::CudaIlutPreconditioner,
};
use std::sync::Mutex;

fn invalid(reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgument {
        operation: "bdf_cuda_ilut_schur",
        reason: reason.into(),
    }
}

struct Vectors {
    velocity_rhs: Buffer<f64, CudaBackend>,
    velocity_output: Buffer<f64, CudaBackend>,
    pressure_rhs: Buffer<f64, CudaBackend>,
    pressure_output: Buffer<f64, CudaBackend>,
    pressure_extended: Buffer<f64, CudaBackend>,
    modified_rhs: Buffer<f64, CudaBackend>,
    result: Buffer<f64, CudaBackend>,
}

enum PressureAction {
    Ilut(Box<CudaIlutPreconditioner<f64>>),
    Diagonal(Box<PersistentDeviceCsr<CudaBackend, f64>>),
}

impl PressureAction {
    fn new(
        backend: &CudaBackend,
        schur: &CsrMatrix<f64>,
        controls: &IlutConfig,
    ) -> BackendResult<Self> {
        match IlutPreconditioner::try_from_csr_with_config(schur, controls) {
            Ok(host) => Ok(Self::Ilut(Box::new(CudaIlutPreconditioner::try_from_host(
                backend, &host,
            )?))),
            Err(error) => {
                // CPU BDF ILUT-Schur retries rejected pressure ILUT setup with
                // diagonal scaling. Keep that recovery entirely on the device;
                // errors during device upload/application still propagate.
                let diagonal = DiagonalPreconditioner::try_from_csr(schur)
                    .map_err(|error| invalid(error.to_string()))?;
                let inverse = diagonal.apply(&vec![1.0; schur.num_rows]);
                let inverse = CsrMatrix::from_diagonal(&inverse);
                let action =
                    PersistentDeviceCsr::try_from_host_csr_ref(backend, inverse.as_host_csr_ref())?;
                eprintln!("BDF_PRESSURE_PRECONDITIONER action=diagonal reason={error}");
                Ok(Self::Diagonal(Box::new(action)))
            }
        }
    }

    fn try_apply(
        &self,
        backend: &CudaBackend,
        input: &CudaBuffer<f64>,
        output: &mut CudaBuffer<f64>,
    ) -> BackendResult<()> {
        match self {
            Self::Ilut(action) => action.try_apply(backend, input, output),
            Self::Diagonal(action) => action.try_apply(backend, input, output),
        }
    }
}

pub(super) struct IlutSchur {
    n: usize,
    nv: usize,
    operator: PersistentDeviceCsr<CudaBackend, f64>,
    velocity: CudaIlutPreconditioner<f64>,
    pressure: PressureAction,
    vectors: Mutex<Vectors>,
}

impl IlutSchur {
    pub(super) fn new(
        pool: &MemoryPool<CudaBackend>,
        matrix: &CsrMatrix<f64>,
        schur: &CsrMatrix<f64>,
        nv: usize,
    ) -> BackendResult<Self> {
        let n = matrix.num_rows;
        if nv == 0 || nv >= n || matrix.num_cols != n {
            return Err(invalid("requires nonempty velocity and pressure blocks"));
        }
        let np = n - nv;
        if schur.num_rows != np || schur.num_cols != np {
            return Err(invalid(
                "pressure Schur dimensions do not match field layout",
            ));
        }
        schur
            .validate_structure()
            .map_err(|error| invalid(error.to_string()))?;
        if schur.values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("pressure Schur matrix contains non-finite values"));
        }
        let backend = pool.backend();
        // Validate the full operator before indexing its leading block.
        let operator =
            PersistentDeviceCsr::try_from_host_csr_ref(backend, matrix.as_host_csr_ref())?;
        let mut rows = Vec::with_capacity(nv + 1);
        let mut columns = Vec::new();
        let mut values = Vec::new();
        rows.push(0);
        for row in 0..nv {
            for index in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
                if matrix.col_indices[index] < nv {
                    columns.push(matrix.col_indices[index]);
                    values.push(matrix.values[index]);
                }
            }
            rows.push(values.len());
        }
        let velocity_block = CsrMatrix::from_raw_parts(nv, nv, rows, columns, values);
        // Same drop tolerance, fill factor and pivot threshold as CPU BDF ILUT-Schur.
        let controls = IlutConfig::new(1.0e-3, 2, 1.0e-12);
        let velocity =
            CudaIlutPreconditioner::try_from_csr_with_config(backend, &velocity_block, &controls)?;
        let pressure = PressureAction::new(backend, schur, &controls)?;
        let mut pressure_extended = pool.try_alloc(n)?;
        if !backend.try_zero_native::<f64>(pressure_extended.raw_mut())? {
            return Err(invalid(
                "native pressure extension initialization unavailable",
            ));
        }
        Ok(Self {
            n,
            nv,
            operator,
            velocity,
            pressure,
            vectors: Mutex::new(Vectors {
                velocity_rhs: pool.try_alloc(nv)?,
                velocity_output: pool.try_alloc(nv)?,
                pressure_rhs: pool.try_alloc(np)?,
                pressure_output: pool.try_alloc(np)?,
                pressure_extended,
                modified_rhs: pool.try_alloc(n)?,
                result: pool.try_alloc(n)?,
            }),
        })
    }
}

impl DevicePreconditioner<CudaBackend, f64> for IlutSchur {
    fn apply(&self, backend: &CudaBackend, rhs: &CudaBuffer<f64>, output: &mut CudaBuffer<f64>) {
        self.try_apply(backend, rhs, output)
            .expect("CUDA BDF ILUT-Schur application failed");
    }

    fn try_apply(
        &self,
        backend: &CudaBackend,
        rhs: &CudaBuffer<f64>,
        output: &mut CudaBuffer<f64>,
    ) -> BackendResult<()> {
        if rhs.len() != self.n || output.len() != self.n {
            return Err(invalid("vector dimensions do not match field layout"));
        }
        let mut vectors = self
            .vectors
            .lock()
            .map_err(|_| BackendError::OperationFailed {
                operation: "bdf_cuda_ilut_schur",
                reason: "workspace mutex poisoned".into(),
            })?;
        let Vectors {
            velocity_rhs,
            velocity_output,
            pressure_rhs,
            pressure_output,
            pressure_extended,
            modified_rhs,
            result,
        } = &mut *vectors;
        let velocity_view = BufferView::contiguous(0, self.nv);
        let pressure_view = BufferView::contiguous(self.nv, self.n - self.nv);
        let pressure_local = BufferView::contiguous(0, self.n - self.nv);
        backend.try_copy_views_d2d(rhs, pressure_view, pressure_rhs.raw_mut(), pressure_local)?;
        self.pressure
            .try_apply(backend, pressure_rhs.raw(), pressure_output.raw_mut())?;
        // Velocity entries remain zero from construction. Replace all pressure
        // entries before using the full operator to form B * y_pressure.
        backend.try_copy_views_d2d(
            pressure_output.raw(),
            pressure_local,
            pressure_extended.raw_mut(),
            pressure_view,
        )?;
        self.operator
            .try_apply(backend, pressure_extended.raw(), modified_rhs.raw_mut())?;
        backend.try_scale(-1.0, modified_rhs.raw_mut())?;
        backend.try_axpy(1.0, rhs, modified_rhs.raw_mut())?;
        backend.try_copy_views_d2d(
            modified_rhs.raw(),
            velocity_view,
            velocity_rhs.raw_mut(),
            velocity_view,
        )?;
        self.velocity
            .try_apply(backend, velocity_rhs.raw(), velocity_output.raw_mut())?;
        backend.try_copy_views_d2d(
            velocity_output.raw(),
            velocity_view,
            result.raw_mut(),
            velocity_view,
        )?;
        backend.try_copy_views_d2d(
            pressure_output.raw(),
            pressure_local,
            result.raw_mut(),
            pressure_view,
        )?;
        // Publish only after every intermediate operation succeeds.
        backend.try_copy_d2d(result.raw(), output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_compute::MemoryPoolConfig;
    use sonium_solvers::traits::Preconditioner;
    use sonium_solvers::{
        BlockPreconditionerConfig, SaddlePointConfig, SaddlePointPreconditioner, SchurStrategy,
    };

    fn cuda_pool() -> Option<MemoryPool<CudaBackend>> {
        let backend = match CudaBackend::new(0) {
            Ok(backend) => backend,
            Err(error) => {
                assert!(
                    std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                    "{error}"
                );
                eprintln!("SKIP native BDF ILUT-Schur: {error}");
                return None;
            }
        };
        Some(MemoryPool::new(backend, MemoryPoolConfig::default()).unwrap())
    }

    #[test]
    fn native_ilut_schur_matches_cpu_for_density_contrast_and_repeated_rhs() {
        let Some(pool) = cuda_pool() else { return };
        let mut entries = vec![
            (0, 0, 8300.0),
            (1, 1, 8300.0),
            (2, 2, 10.0),
            (3, 3, 10.0),
            (0, 1, -20.0),
            (1, 0, -20.0),
            (1, 2, -0.1),
            (2, 1, -0.1),
            (2, 3, -0.2),
            (3, 2, -0.2),
            (4, 4, -0.01),
            (5, 5, -0.01),
        ];
        for (row, a, b) in [
            (0, 1.0, 0.2),
            (1, -0.5, 0.8),
            (2, 0.4, -0.3),
            (3, -0.7, 1.1),
        ] {
            entries.extend([(row, 4, a), (4, row, a), (row, 5, b), (5, row, b)]);
        }
        let matrix = CsrMatrix::from_triplets(6, 6, entries);
        let schur = sonium_solvers::btdiagb_schur_from_monolithic(&matrix, 4);
        let controls = IlutConfig::new(1.0e-3, 2, 1.0e-12);
        let reference = SaddlePointPreconditioner::try_from_matrix(
            &matrix,
            SaddlePointConfig {
                block1_size: 4,
                block1_config: BlockPreconditionerConfig::Ilut(controls.clone()),
                block2_config: BlockPreconditionerConfig::Ilut(controls),
                schur_strategy: SchurStrategy::BtDiagB,
                upper_triangular: true,
            },
        )
        .unwrap();
        let native = IlutSchur::new(&pool, &matrix, &schur, 4).unwrap();
        let mut input = pool.try_alloc(6).unwrap();
        let mut output = pool.try_alloc(6).unwrap();
        for step in 0..16 {
            let rhs: Vec<f64> = (0..6)
                .map(|i| ((i + 1) as f64 * (step + 1) as f64).sin())
                .collect();
            let expected = reference.apply(&rhs);
            pool.backend().try_copy_h2d(&rhs, input.raw_mut()).unwrap();
            native
                .try_apply(pool.backend(), input.raw(), output.raw_mut())
                .unwrap();
            let mut actual = vec![0.0; 6];
            pool.backend()
                .try_copy_d2h(output.raw(), &mut actual)
                .unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() <= 2.0e-11 * b.abs().max(1.0), "{a} != {b}");
            }
        }
        let bad = pool.try_alloc::<f64>(5).unwrap();
        let sentinel = vec![17.0; 6];
        pool.backend()
            .try_copy_h2d(&sentinel, output.raw_mut())
            .unwrap();
        assert!(
            native
                .try_apply(pool.backend(), bad.raw(), output.raw_mut())
                .is_err()
        );
        let mut actual = vec![0.0; 6];
        pool.backend()
            .try_copy_d2h(output.raw(), &mut actual)
            .unwrap();
        assert_eq!(actual, sentinel);

        let config = super::super::NavierStokesConfig {
            linear_solver_backend_preconditioner:
                super::super::BackendPreconditionerKind::IlutSchur,
            linear_solver_max_iterations: 64,
            linear_solver_tolerance: 1.0e-11,
            ..Default::default()
        };
        let mut retained =
            super::super::BdfCudaSolver::new(&matrix, Some(&schur), &config, 4).unwrap();
        let expected = [0.1, -0.2, 0.7, -0.4, 0.5, -0.9];
        let zero = vec![0.0; 6];
        for changed in [false, true, true] {
            let mut operator = matrix.clone();
            if changed {
                operator.values[operator.row_ptrs[0]] *= 1.03;
            }
            let pressure = sonium_solvers::btdiagb_schur_from_monolithic(&operator, 4);
            let rhs: Vec<_> = (0..6)
                .map(|row| {
                    (operator.row_ptrs[row]..operator.row_ptrs[row + 1])
                        .map(|i| operator.values[i] * expected[operator.col_indices[i]])
                        .sum()
                })
                .collect();
            let previous_builds = retained.setup_builds;
            let (actual, _, reused) = retained
                .solve(&operator, Some(&pressure), &config, 4, &rhs, &zero)
                .unwrap();
            let needs_refresh = changed && previous_builds == 1;
            assert_eq!(reused, !needs_refresh);
            assert_eq!(
                retained.setup_builds,
                previous_builds + usize::from(needs_refresh)
            );
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1.0e-8, "retained solve: {a} != {b}");
            }
        }
    }

    #[test]
    fn native_ilut_schur_retains_cuda_when_pressure_ilut_needs_regularization() {
        let Some(pool) = cuda_pool() else { return };
        // Identical coupling columns make BtDiagB rank deficient. The actual
        // system remains invertible through its pressure stabilization block.
        let matrix = CsrMatrix::from_triplets(
            4,
            4,
            vec![
                (0, 0, 2.0),
                (1, 1, 4.0),
                (2, 2, -0.1),
                (3, 3, -0.1),
                (0, 2, 1.0),
                (2, 0, 1.0),
                (0, 3, 1.0),
                (3, 0, 1.0),
                (1, 2, 0.5),
                (2, 1, 0.5),
                (1, 3, 0.5),
                (3, 1, 0.5),
            ],
        );
        let schur = sonium_solvers::btdiagb_schur_from_monolithic(&matrix, 2);
        let controls = IlutConfig::new(1.0e-3, 2, 1.0e-12);
        assert!(IlutPreconditioner::try_from_csr_with_config(&schur, &controls).is_err());
        let compatibility = IlutPreconditioner::from_csr_with_config(&schur, &controls);
        assert_eq!(compatibility.regularized_pivots(), &[1]);
        let reference = SaddlePointPreconditioner::try_from_matrix(
            &matrix,
            SaddlePointConfig {
                block1_size: 2,
                block1_config: BlockPreconditionerConfig::Ilut(controls),
                block2_config: BlockPreconditionerConfig::Diagonal,
                schur_strategy: SchurStrategy::BtDiagB,
                upper_triangular: true,
            },
        )
        .unwrap();
        let native = IlutSchur::new(&pool, &matrix, &schur, 2).unwrap();
        assert!(matches!(native.pressure, PressureAction::Diagonal(_)));
        let mut input = pool.try_alloc(4).unwrap();
        let mut output = pool.try_alloc(4).unwrap();
        for step in 0..16 {
            let rhs: Vec<_> = (0..4).map(|i| ((i + step + 1) as f64).sin()).collect();
            let expected = reference.apply(&rhs);
            pool.backend().try_copy_h2d(&rhs, input.raw_mut()).unwrap();
            native
                .try_apply(pool.backend(), input.raw(), output.raw_mut())
                .unwrap();
            let mut actual = vec![0.0; 4];
            pool.backend()
                .try_copy_d2h(output.raw(), &mut actual)
                .unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2.0e-11 * b.abs().max(1.0), "{a} != {b}");
            }
        }
        let config = super::super::NavierStokesConfig {
            linear_solver_backend_preconditioner:
                super::super::BackendPreconditionerKind::IlutSchur,
            linear_solver_max_iterations: 64,
            linear_solver_tolerance: 1.0e-11,
            ..Default::default()
        };
        let expected = [-0.3, 0.2, 0.7, -0.6];
        let rhs: Vec<_> = (0..4)
            .map(|row| {
                (matrix.row_ptrs[row]..matrix.row_ptrs[row + 1])
                    .map(|i| matrix.values[i] * expected[matrix.col_indices[i]])
                    .sum()
            })
            .collect();
        let mut retained =
            super::super::BdfCudaSolver::new(&matrix, Some(&schur), &config, 2).unwrap();
        let (actual, _, _) = retained
            .solve(&matrix, Some(&schur), &config, 2, &rhs, &[0.0; 4])
            .unwrap();
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1.0e-8, "{a} != {b}");
        }
        let mut invalid = schur;
        invalid.values[0] = f64::NAN;
        assert!(IlutSchur::new(&pool, &matrix, &invalid, 2).is_err());
    }
}
