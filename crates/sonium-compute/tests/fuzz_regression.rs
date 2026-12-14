//! Deterministic fuzz-corpus replay and adversarial hardening tests.
//!
//! Replays every checked-in seed under `fuzz/corpus/` and runs deterministic
//! adversarial fuzzing across checked views, BLAS-1/2/3 (`try_*`), CSR,
//! segmented reductions, and 2D transpose.

// Rust guideline compliant 2026-10-09

use std::fs;
use std::path::PathBuf;

use num_complex::Complex64;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use sonium_compute::cpu::blas3::trsm::{TrsmSide, TrsmUplo};
use sonium_compute::{
    Backend, BackendError, CpuBackend, DeviceBufferLike, DeviceCsr, MemoryPool, MemoryPoolConfig,
    PersistentDeviceCsr, SegmentedReductionError, Transpose, TransposeError, ViewAliasing,
    segmented_sum, transpose_2d,
};

#[path = "support/segmented_fixture.rs"]
mod segmented_fixture;

use segmented_fixture::{reference_sums, valid_partition};

fn corpus_files(subdir: &str) -> Vec<(String, Vec<u8>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz")
        .join("corpus")
        .join(subdir);
    let mut entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("failed to read corpus dir {}: {err}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.is_file())
        .collect();
    entries.sort();
    assert!(
        !entries.is_empty(),
        "expected at least one seed in {}",
        dir.display()
    );
    entries
        .into_iter()
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let bytes = fs::read(&path)
                .unwrap_or_else(|err| panic!("failed to read seed {}: {err}", path.display()));
            (name, bytes)
        })
        .collect()
}

fn replay_checked_views_seed(bytes: &[u8]) {
    let backend = CpuBackend::new();
    let buffer_len = usize::from(bytes.first().copied().unwrap_or_default());
    let buffer = backend
        .raw_alloc::<f64>(buffer_len)
        .expect("CPU allocation must succeed");
    let read = |offset: usize| {
        let start = offset.min(bytes.len());
        let end = (start + std::mem::size_of::<usize>()).min(bytes.len());
        let mut value = 0usize;
        for (shift, byte) in bytes[start..end].iter().enumerate() {
            value |= (*byte as usize) << (shift * 8);
        }
        value
    };
    let offset = read(1);
    let len = read(1 + std::mem::size_of::<usize>());
    let stride = read(1 + 2 * std::mem::size_of::<usize>());

    let checked = backend.checked_view_descriptor_with_aliasing(
        &buffer,
        offset,
        len,
        stride,
        ViewAliasing::ReadOnly,
    );
    if let Ok(descriptor) = checked {
        descriptor
            .validate_for_buffer::<f64>(buffer.len(), backend.capabilities().backend_name)
            .expect("checked descriptor must validate against its source buffer");
    }
}

fn replay_compute_blas_seed(bytes: &[u8]) {
    let byte = |index: usize| usize::from(bytes.get(index).copied().unwrap_or_default());
    let m = byte(0) % 9;
    let n = byte(1) % 9;
    let lda = n.saturating_add(byte(2) % 3);
    let matrix_len = m.saturating_mul(lda.max(n));
    let pool = MemoryPool::new(CpuBackend, MemoryPoolConfig::with_cap(1 << 20))
        .expect("CPU fuzz pool must be available");
    let mut a = pool.try_alloc::<f64>(matrix_len).expect("matrix alloc");
    let mut x = pool.try_alloc::<f64>(n).expect("x alloc");
    let mut y = pool.try_alloc::<f64>(m).expect("y alloc");
    pool.backend().copy_h2d(&vec![0.25; matrix_len], a.raw_mut());
    pool.backend().copy_h2d(&vec![1.0; n], x.raw_mut());
    pool.backend().copy_h2d(&vec![0.0; m], y.raw_mut());

    let op = match byte(3) % 3 {
        0 => Transpose::NoTrans,
        1 => Transpose::Trans,
        _ => Transpose::ConjTrans,
    };
    let _ = pool.backend().try_gemv(
        op,
        m,
        n,
        1.0,
        a.raw(),
        lda,
        x.raw(),
        0.0,
        y.raw_mut(),
    );
}

fn replay_fuzz_compute_blas_seed(bytes: &[u8]) {
    let value = |index: usize| {
        let re = f64::from(bytes.get(index).copied().unwrap_or(0)) / 32.0 - 4.0;
        let im = f64::from(bytes.get(index + 1).copied().unwrap_or(0)) / 32.0 - 4.0;
        Complex64::new(re, im)
    };
    let m = usize::from(bytes.first().copied().unwrap_or(1) % 9).max(1);
    let n = usize::from(bytes.get(1).copied().unwrap_or(1) % 9).max(1);
    let k = usize::from(bytes.get(2).copied().unwrap_or(1) % 9).max(1);
    let trans = match bytes.get(3).copied().unwrap_or(0) % 3 {
        0 => Transpose::NoTrans,
        1 => Transpose::Trans,
        _ => Transpose::ConjTrans,
    };

    let pool = MemoryPool::new(CpuBackend, MemoryPoolConfig::with_cap(1 << 20))
        .expect("bounded fuzz pool must construct");
    let backend = pool.backend();

    let a_len = m.saturating_mul(n).saturating_add(8);
    let mut a = pool.try_alloc::<Complex64>(a_len).expect("a alloc");
    let mut x = pool.try_alloc::<Complex64>(n).expect("x alloc");
    let mut y = pool.try_alloc::<Complex64>(m).expect("y alloc");
    let a_values: Vec<_> = (0..a_len).map(|i| value(4 + i * 2)).collect();
    let x_values: Vec<_> = (0..n).map(|i| value(4 + i * 3)).collect();
    let y_values: Vec<_> = (0..m).map(|i| value(4 + i * 5)).collect();
    backend.copy_h2d(&a_values, a.raw_mut());
    backend.copy_h2d(&x_values, x.raw_mut());
    backend.copy_h2d(&y_values, y.raw_mut());
    let lda = match trans {
        Transpose::NoTrans => n,
        Transpose::Trans | Transpose::ConjTrans => m,
    };
    let _ = backend.try_gemv(
        trans,
        m,
        n,
        value(0),
        a.raw(),
        lda,
        x.raw(),
        value(2),
        y.raw_mut(),
    );

    let mut a_gemm = pool.try_alloc::<Complex64>(m * k).expect("a_gemm alloc");
    let mut b = pool.try_alloc::<Complex64>(k * n).expect("b alloc");
    let mut c = pool.try_alloc::<Complex64>(m * n).expect("c alloc");
    let a_gemm_values: Vec<_> = (0..m * k).map(|i| value(8 + i * 2)).collect();
    let b_values: Vec<_> = (0..k * n).map(|i| value(9 + i * 3)).collect();
    let c_values: Vec<_> = (0..m * n).map(|i| value(10 + i * 5)).collect();
    backend.copy_h2d(&a_gemm_values, a_gemm.raw_mut());
    backend.copy_h2d(&b_values, b.raw_mut());
    backend.copy_h2d(&c_values, c.raw_mut());
    let _ = backend.try_gemm(
        Transpose::NoTrans,
        Transpose::NoTrans,
        m,
        n,
        k,
        value(1),
        a_gemm.raw(),
        k,
        b.raw(),
        n,
        value(3),
        c.raw_mut(),
        n,
    );
}

fn replay_fuzz_segmented_seed(bytes: &[u8]) {
    let (values, offsets) = valid_partition(bytes);
    let expected = reference_sums(&values, &offsets);
    let mut output = vec![f64::NAN; expected.len()];
    segmented_sum(&values, &offsets, &mut output).expect("valid partition");
    assert_eq!(output, expected);

    let segment = usize::from(bytes.get(2).copied().unwrap_or(0)) % output.len();
    let start = offsets[segment];
    let end = offsets[segment + 1];
    let middle = start + (end - start) / 2;
    let mut split_offsets = offsets.clone();
    split_offsets.insert(segment + 1, middle);
    let mut split = vec![0.0; output.len() + 1];
    segmented_sum(&values, &split_offsets, &mut split).expect("valid split");
    let right = split.remove(segment + 1);
    split[segment] += right;
    assert_eq!(split, output);

    let mut invalid = offsets;
    let error = match bytes.get(3).copied().unwrap_or(0) % 4 {
        0 => {
            invalid[0] = -1;
            SegmentedReductionError::NegativeOffset {
                position: 0,
                offset: -1,
            }
        }
        1 => {
            invalid.pop();
            SegmentedReductionError::OffsetCount {
                actual: invalid.len(),
                expected: output.len() + 1,
            }
        }
        2 => {
            let offset = values.len() + 1;
            *invalid.last_mut().unwrap() = offset as i32;
            SegmentedReductionError::OutOfBounds {
                offset,
                values_len: values.len(),
            }
        }
        _ if !values.is_empty() => {
            invalid[0] = 1;
            invalid[1] = 0;
            SegmentedReductionError::NonMonotone {
                position: 1,
                previous: 1,
                current: 0,
            }
        }
        _ => {
            invalid[0] = -1;
            SegmentedReductionError::NegativeOffset {
                position: 0,
                offset: -1,
            }
        }
    };
    assert_eq!(segmented_sum(&values, &invalid, &mut output), Err(error));
    assert_eq!(output, expected);
}

#[test]
fn replay_all_checked_in_fuzz_corpora() {
    for (name, bytes) in corpus_files("checked_views") {
        replay_checked_views_seed(&bytes);
        let _ = name;
    }
    for (_, bytes) in corpus_files("compute_blas") {
        replay_compute_blas_seed(&bytes);
    }
    for (_, bytes) in corpus_files("fuzz_compute_blas") {
        replay_fuzz_compute_blas_seed(&bytes);
    }
    for (_, bytes) in corpus_files("fuzz_segmented") {
        replay_fuzz_segmented_seed(&bytes);
    }
}

#[test]
fn adversarial_checked_blas_and_views_never_panic() {
    let backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(0x5049_0001_F022_0001);

    // 1. Adversarial view descriptors with extreme offsets/strides/lengths.
    let buf = backend.raw_alloc::<f64>(16).unwrap();
    let wild_values = [
        0usize,
        1,
        2,
        15,
        16,
        17,
        usize::MAX / 2,
        usize::MAX - 1,
        usize::MAX,
    ];
    for &offset in &wild_values {
        for &len in &wild_values {
            for &stride in &wild_values {
                let res = backend.checked_view_descriptor_with_aliasing(
                    &buf,
                    offset,
                    len,
                    stride,
                    ViewAliasing::ReadOnly,
                );
                if let Ok(desc) = res {
                    desc.validate_for_buffer::<f64>(buf.len(), backend.capabilities().backend_name)
                        .expect("accepted descriptor must validate");
                }
            }
        }
    }

    // 2. Adversarial BLAS-1/2/3 malformed shapes, strides, and non-finite scalars.
    let small_buf_a = backend.raw_alloc::<f64>(12).unwrap();
    let small_buf_b = backend.raw_alloc::<f64>(12).unwrap();
    let mut small_buf_c = backend.raw_alloc::<f64>(12).unwrap();

    // Non-finite scalars must be rejected by checked entry points.
    assert!(matches!(
        backend.try_axpy(f64::NAN, &small_buf_a, &mut small_buf_c),
        Err(BackendError::OperationFailed { .. })
    ));
    assert!(matches!(
        backend.try_scale(f64::INFINITY, &mut small_buf_c),
        Err(BackendError::OperationFailed { .. })
    ));
    assert!(matches!(
        backend.try_gemv(
            Transpose::NoTrans,
            3,
            3,
            f64::NAN,
            &small_buf_a,
            3,
            &small_buf_b,
            0.0,
            &mut small_buf_c,
        ),
        Err(BackendError::InvalidArgument { .. } | BackendError::OperationFailed { .. })
    ));
    assert!(matches!(
        backend.try_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            3,
            3,
            3,
            1.0,
            &small_buf_a,
            3,
            &small_buf_b,
            3,
            f64::INFINITY,
            &mut small_buf_c,
            3,
        ),
        Err(BackendError::OperationFailed { .. })
    ));

    // Random malformed shapes/strides for try_gemv, try_gemm, try_syrk, try_trsm.
    for _ in 0..256 {
        let a_len = rng.random_range(0usize..=20);
        let b_len = rng.random_range(0usize..=20);
        let c_len = rng.random_range(0usize..=20);
        let a = backend.raw_alloc::<f64>(a_len).unwrap();
        let b = backend.raw_alloc::<f64>(b_len).unwrap();
        let mut c = backend.raw_alloc::<f64>(c_len).unwrap();

        let m = rng.random_range(0usize..=8);
        let n = rng.random_range(0usize..=8);
        let k = rng.random_range(0usize..=8);
        let lda = rng.random_range(0usize..=10);
        let ldb = rng.random_range(0usize..=10);
        let ldc = rng.random_range(0usize..=10);
        let ta = match rng.random_range(0u8..3) {
            0 => Transpose::NoTrans,
            1 => Transpose::Trans,
            _ => Transpose::ConjTrans,
        };
        let tb = match rng.random_range(0u8..3) {
            0 => Transpose::NoTrans,
            1 => Transpose::Trans,
            _ => Transpose::ConjTrans,
        };
        let uplo = if rng.random_bool(0.5) {
            TrsmUplo::Lower
        } else {
            TrsmUplo::Upper
        };
        let side = if rng.random_bool(0.5) {
            TrsmSide::Left
        } else {
            TrsmSide::Right
        };

        let _ = backend.try_gemv(ta, m, n, 1.0, &a, lda, &b, 0.0, &mut c);
        let _ = backend.try_gemm(ta, tb, m, n, k, 1.0, &a, lda, &b, ldb, 0.0, &mut c, ldc);
        let _ = backend.try_syrk(uplo, ta, n, k, 1.0, &a, lda, 0.0, &mut c, ldc);
        // For trsm with unit=true, zero-filled diagonal is never divided by.
        let _ = backend.try_trsm(side, uplo, ta, true, m, n, 1.0, &a, lda, &mut c, ldc);
    }

    // Extreme-scale BLAS-1 via Backend::try_nrm2_deterministic.
    for &scale in &[1e-300_f64, 1e-160, 1e160, 1e300] {
        let mut x = backend.raw_alloc::<f64>(2).unwrap();
        backend.copy_h2d(&[3.0 * scale, 4.0 * scale], &mut x);
        let norm = backend.try_nrm2_deterministic(&x).expect("finite extreme norm");
        assert!(
            (norm - 5.0 * scale).abs() <= 1e-13 * (5.0 * scale),
            "extreme try_nrm2_deterministic mismatch at scale {scale:e}: got {norm:e}"
        );
    }
}

#[test]
fn adversarial_csr_segmented_and_transpose_never_panic() {
    let backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(0x5049_0002_F022_0002);

    // 1. Adversarial CSR uploads (malformed row_ptr, out-of-range col_idx, NaN/Inf values).
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 1], &[0], &[1.0_f64]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, -1, 1], &[0], &[1.0_f64]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 2, 1], &[0], &[1.0_f64]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 1, 1], &[2], &[1.0_f64]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 1, 1], &[-1], &[1.0_f64]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 1, 1], &[0], &[f64::NAN]).is_err());
    assert!(DeviceCsr::try_from_host(&backend, 2, 2, &[0, 1, 1], &[0], &[f64::INFINITY]).is_err());

    // Valid CSR with empty rows and duplicate/unsorted columns must still apply cleanly.
    let csr = DeviceCsr::try_from_host(
        &backend,
        3,
        3,
        &[0, 2, 2, 4],
        &[2, 0, 1, 1],
        &[3.0_f64, 1.0, 2.0, 4.0],
    )
    .expect("unsorted/duplicate CSR with empty row");
    let pers = PersistentDeviceCsr::try_from_device_csr(&backend, csr).expect("prebake");
    let mut x = backend.raw_alloc::<f64>(3).unwrap();
    let mut y = backend.raw_alloc::<f64>(3).unwrap();
    backend.copy_h2d(&[10.0, 20.0, 30.0], &mut x);
    pers.try_apply(&backend, &x, &mut y).expect("apply");
    let mut out = [0.0; 3];
    backend.copy_d2h(&y, &mut out);
    assert_eq!(out, [100.0, 0.0, 120.0]);

    // 2. Adversarial segmented_sum with random malformed offsets.
    for _ in 0..128 {
        let vlen = rng.random_range(0usize..=16);
        let olen = rng.random_range(0usize..=8);
        let off_len = rng.random_range(0usize..=10);
        let values: Vec<f64> = (0..vlen).map(|i| i as f64).collect();
        let offsets: Vec<i32> = (0..off_len).map(|_| rng.random_range(-3..=20)).collect();
        let mut out = vec![0.0_f64; olen];
        let _ = segmented_sum(&values, &offsets, &mut out);
    }

    // 3. Adversarial transpose_2d with overflow and short buffers.
    let input = [1.0_f64; 6];
    let mut output = [0.0_f64; 6];
    assert_eq!(
        transpose_2d(&input, &mut output, usize::MAX, 2),
        Err(TransposeError::LengthOverflow)
    );
    assert_eq!(
        transpose_2d(&input[..5], &mut output, 2, 3),
        Err(TransposeError::InputTooShort {
            required: 6,
            actual: 5
        })
    );
    assert_eq!(
        transpose_2d(&input, &mut output[..5], 2, 3),
        Err(TransposeError::OutputTooShort {
            required: 6,
            actual: 5
        })
    );
    assert_eq!(transpose_2d(&input[..0], &mut output[..0], 0, 999), Ok(()));
    assert_eq!(transpose_2d(&input[..0], &mut output[..0], 999, 0), Ok(()));
}
