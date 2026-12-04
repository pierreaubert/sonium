//! Native block hierarchy parity, orientation and checked publication contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use sonium_compute::cuda::{
    CudaMlfmmC64, CudaMlfmmLevelC64Input as Level, CudaMlfmmNearBlockC64Input as Near,
    CudaMlfmmPhaseTransferC64Input as Phase, CudaMlfmmTransferC64Input as Transfer,
    CudaMlfmmTranslationC64Input as Translation,
};
use sonium_compute::{
    Backend, CudaBackend, CudaFailureInjectionPoint, DeviceOperator, MemoryPool, MemoryPoolConfig,
    Transpose,
};

fn transfer(src: &[i32], dst: &[i32], seed: f64) -> Transfer {
    Transfer {
        src_indices: src.to_vec(),
        dst_indices: dst.to_vec(),
        matrix: (0..src.len() * dst.len())
            .map(|j| C::new(seed + 0.07 * j as f64, 0.11 - 0.03 * j as f64))
            .collect(),
    }
}
fn fixture() -> (Vec<Level>, Vec<Near>) {
    let mut levels = Vec::new();
    for level in 0..3 {
        let (t, s) = if level == 0 {
            (
                vec![transfer(&[0, 1, 2, 3], &[0, 1], 0.2)],
                vec![transfer(&[0, 1], &[0, 1, 2, 3], 0.3)],
            )
        } else {
            (
                vec![
                    transfer(&[0, 1], &[0, 1], 0.4),
                    transfer(&[2, 3], &[2, 3], 0.5),
                ],
                vec![
                    transfer(&[0, 1], &[0, 1], 0.6),
                    transfer(&[2, 3], &[2, 3], 0.7),
                ],
            )
        };
        let mut translations = if level == 0 {
            vec![Translation {
                source_cluster: 0,
                field_cluster: 0,
                diagonal: vec![C::new(0.3, 0.2), C::new(-0.2, 0.1)],
            }]
        } else {
            vec![(0, 1, 0.2), (1, 0, 0.3), (0, 1, -0.1), (1, 0, 0.2)]
                .into_iter()
                .map(|(source_cluster, field_cluster, v)| Translation {
                    source_cluster,
                    field_cluster,
                    diagonal: vec![C::new(v, 0.1), C::new(0.2, -v)],
                })
                .collect()
        };
        // The middle grid has an extra angular direction. Phase transfers
        // use only the shared directions with the adjacent finer grid.
        if level == 1 {
            for edge in &mut translations {
                edge.diagonal.push(C::new(0.1, -0.15));
            }
        }
        let phases = if level == 1 {
            (0..2)
                .map(|cluster| Phase {
                    source_cluster: cluster,
                    destination_cluster: cluster,
                    phase: vec![C::new(0.7, 0.2), C::new(0.9, -0.1)],
                })
                .collect()
        } else {
            Vec::new()
        };
        levels.push(Level {
            sphere_points: if level == 1 { 3 } else { 2 },
            t_transfers: t,
            s_transfers: s,
            t_phase_transfers: phases.clone(),
            s_phase_transfers: phases,
            translations,
        });
    }
    let near = vec![
        Near {
            row_indices: vec![0, 1],
            col_indices: vec![0, 1, 2],
            matrix: (0..6).map(|j| C::new(j as f64 * 0.1, 0.07)).collect(),
        },
        Near {
            row_indices: vec![1, 2, 3],
            col_indices: vec![2, 3],
            matrix: (0..6).map(|j| C::new(j as f64 * 0.13, -0.04)).collect(),
        },
    ];
    (levels, near)
}
fn backend() -> Option<CudaBackend> {
    match CudaBackend::new(0) {
        Ok(b) => Some(b),
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP native block MLFMM: {error}");
            None
        }
    }
}

#[test]
fn batched_hierarchy_orientations_and_true_rhs_execution() {
    let Some(backend) = backend() else { return };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(64 << 20)).unwrap();
    let (levels, near) = fixture();
    let legacy = CudaMlfmmC64::new(pool.clone(), 4, levels.clone(), near.clone()).unwrap();
    let batch = CudaMlfmmC64::new_batched(pool.clone(), 4, levels, near).unwrap();
    let b = pool.backend();
    for bad in 0..7 {
        let (mut levels, mut near) = fixture();
        match bad {
            0 => levels[1].t_transfers[0].matrix[0] = C::new(f64::NAN, 0.),
            1 => levels[1].s_transfers[0].src_indices[0] = -1,
            2 => levels[1].t_phase_transfers[0]
                .phase
                .pop()
                .map(|_| ())
                .unwrap(),
            3 => levels[0].translations[0].field_cluster = usize::MAX,
            4 => near[0].matrix[0] = C::new(0., f64::INFINITY),
            5 => levels[0].sphere_points = 0,
            _ => {
                levels[0].s_transfers.clear();
            }
        }
        let before = b.begin_runtime_stats();
        assert!(CudaMlfmmC64::new_batched(pool.clone(), 4, levels, near).is_err());
        assert_eq!(
            b.runtime_stats_since(before).allocation_operations,
            0,
            "invalid descriptor validation precedes allocation"
        );
    }
    // Build the full independent orientation oracle from scalar forward basis
    // actions, rather than trusting the candidate's transpose implementation.
    let mut matrix = vec![C::default(); 16];
    let mut scalar_x = pool.try_alloc(4).unwrap();
    let mut scalar_y = pool.try_alloc(4).unwrap();
    for column in 0..4 {
        let mut unit = vec![C::default(); 4];
        unit[column] = C::new(1., 0.);
        b.try_copy_h2d(&unit, scalar_x.raw_mut()).unwrap();
        legacy
            .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
            .unwrap();
        let mut result = vec![C::default(); 4];
        b.try_copy_d2h(scalar_y.raw(), &mut result).unwrap();
        for row in 0..4 {
            matrix[row * 4 + column] = result[row];
        }
    }
    let mut launch_counts = Vec::new();
    let mut diagnostic = pool.try_alloc(4).unwrap();
    b.try_copy_h2d(
        &[
            C::new(f64::NAN, 0.),
            C::new(f64::INFINITY, 0.),
            C::new(f64::MAX, f64::MAX),
            C::new(1., 2.),
        ],
        diagnostic.raw_mut(),
    )
    .unwrap();
    b.try_scale(C::new(0., 0.), diagnostic.raw_mut()).unwrap();
    let mut scaled = vec![C::default(); 4];
    b.try_copy_d2h(diagnostic.raw(), &mut scaled).unwrap();
    eprintln!(
        "vendor_zero_scale_nonfinite_count={}",
        scaled
            .iter()
            .filter(|z| !z.re.is_finite() || !z.im.is_finite())
            .count()
    );
    drop(diagnostic);
    for packed in [false, true] {
        let operator = if packed { &batch } else { &legacy };
        for rhs in if packed { vec![1, 4] } else { vec![1] } {
            if packed {
                operator.try_reserve_block(rhs).unwrap();
            }
            let mut poison_x = pool.try_alloc(4 * rhs).unwrap();
            let mut poison_y = pool.try_alloc(4 * rhs).unwrap();
            let finite = (0..4 * rhs)
                .map(|j| C::new(0.03 * j as f64 - 0.1, 0.2 - 0.07 * j as f64))
                .collect::<Vec<_>>();
            for value in [C::new(f64::NAN, f64::NAN), C::new(f64::MAX, f64::MAX)] {
                b.try_copy_h2d(&vec![value; 4 * rhs], poison_x.raw_mut())
                    .unwrap();
                let apply = |x: &sonium_compute::CudaBuffer<C>,
                             y: &mut sonium_compute::CudaBuffer<C>| {
                    if packed {
                        operator.try_apply_block_raw(rhs, x, y, Transpose::NoTrans)
                    } else {
                        operator.try_apply_raw(x, y, Transpose::NoTrans)
                    }
                };
                apply(poison_x.raw(), poison_y.raw_mut()).unwrap();
                let mut nonfinite = vec![C::default(); 4 * rhs];
                b.try_copy_d2h(poison_y.raw(), &mut nonfinite).unwrap();
                assert!(
                    nonfinite
                        .iter()
                        .any(|z| !z.re.is_finite() || !z.im.is_finite()),
                    "test must exercise nonfinite scratch"
                );
                b.try_copy_h2d(&finite, poison_x.raw_mut()).unwrap();
                let before = b.begin_runtime_stats();
                apply(poison_x.raw(), poison_y.raw_mut()).unwrap();
                assert_eq!(
                    b.runtime_stats_since(before).allocation_operations,
                    0,
                    "finite retry must retain the same workspace width"
                );
                let mut retried = vec![C::default(); 4 * rhs];
                b.try_copy_d2h(poison_y.raw(), &mut retried).unwrap();
                for column in 0..rhs {
                    for row in 0..4 {
                        let expected = (0..4)
                            .map(|j| matrix[row * 4 + j] * finite[column * 4 + j])
                            .sum::<C>();
                        assert!(
                            (retried[column * 4 + row] - expected).norm() < 1e-11,
                            "poisoned retry packed{packed} rhs{rhs} got{} expected{expected}",
                            retried[column * 4 + row]
                        );
                    }
                }
            }
        }
    }
    for rhs in [1, 4, 16, 64, 3, 1] {
        let values = (0..4 * rhs)
            .map(|j| C::new((j as f64 * 0.37).sin(), (j as f64 * 0.21).cos()))
            .collect::<Vec<_>>();
        let mut x = pool.try_alloc(values.len()).unwrap();
        let mut y = pool.try_alloc(values.len()).unwrap();
        b.try_copy_h2d(&values, x.raw_mut()).unwrap();
        batch.try_reserve_block(rhs).unwrap();
        for action in [Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans] {
            let before = b.begin_runtime_stats();
            batch
                .try_apply_block_raw(rhs, x.raw(), y.raw_mut(), action)
                .unwrap();
            let stats = b.runtime_stats_since(before);
            assert_eq!(stats.allocation_operations, 0, "{stats:?}");
            assert_eq!(stats.transfer.h2d_bytes, 0, "{stats:?}");
            assert_eq!(stats.transfer.d2h_bytes, 0, "{stats:?}");
            if action == Transpose::NoTrans {
                launch_counts.push(stats.kernel_launches);
            }
            let mut got = vec![C::default(); values.len()];
            b.try_copy_d2h(y.raw(), &mut got).unwrap();
            if rhs == 4 {
                let mut near = pool.try_alloc(values.len()).unwrap();
                let mut far = pool.try_alloc(values.len()).unwrap();
                batch
                    .try_apply_near_block_raw(rhs, x.raw(), near.raw_mut(), action)
                    .unwrap();
                batch
                    .try_apply_far_block_raw(rhs, x.raw(), far.raw_mut(), action)
                    .unwrap();
                let mut near_values = vec![C::default(); values.len()];
                let mut far_values = near_values.clone();
                b.try_copy_d2h(near.raw(), &mut near_values).unwrap();
                b.try_copy_d2h(far.raw(), &mut far_values).unwrap();
                for ((whole, near), far) in got.iter().zip(near_values).zip(far_values) {
                    assert!(
                        (*whole - near - far).norm() < 1e-11,
                        "near+far must reconstruct full action in every orientation"
                    );
                }
            }
            for column in 0..rhs {
                for row in 0..4 {
                    let expected = (0..4)
                        .map(|j| {
                            let a = match action {
                                Transpose::NoTrans => matrix[row * 4 + j],
                                Transpose::Trans => matrix[j * 4 + row],
                                Transpose::ConjTrans => matrix[j * 4 + row].conj(),
                            };
                            a * values[column * 4 + j]
                        })
                        .sum::<C>();
                    assert!(
                        (expected - got[column * 4 + row]).norm() < 1e-11,
                        "rhs{rhs} action{action:?} expected{expected} got{}",
                        got[column * 4 + row]
                    );
                }
            }
        }
        assert!(
            batch
                .try_apply_block_raw(usize::MAX, x.raw(), y.raw_mut(), Transpose::NoTrans)
                .is_err()
        );
        assert!(
            batch
                .try_apply_block_raw(rhs + 1, x.raw(), y.raw_mut(), Transpose::NoTrans)
                .is_err()
        );
    }
    assert!(
        launch_counts.windows(2).all(|x| x[0] == x[1]),
        "stage launches must be independent of RHS width: {launch_counts:?}"
    );
    let mut empty_x = pool.try_alloc::<C>(0).unwrap();
    let mut empty_y = pool.try_alloc::<C>(0).unwrap();
    batch
        .try_apply_colmajor(b, 0, empty_x.raw(), empty_y.raw_mut())
        .unwrap();
    let empty = CudaMlfmmC64::new_batched(pool.clone(), 0, Vec::new(), Vec::new()).unwrap();
    empty
        .try_apply_block_raw(4, empty_x.raw(), empty_y.raw_mut(), Transpose::NoTrans)
        .unwrap();
    assert!(
        legacy
            .try_apply_colmajor(b, 4, scalar_x.raw(), scalar_y.raw_mut())
            .is_err()
    );
    // Whole action failure is observed before caller publication and retry
    // rebuilds all numerical scratch after backend recovery.
    let sentinel = vec![C::new(123., -456.); 4];
    b.try_copy_h2d(&sentinel, scalar_y.raw_mut()).unwrap();
    for point in [
        CudaFailureInjectionPoint::Launch,
        CudaFailureInjectionPoint::TransferD2D,
    ] {
        b.try_copy_h2d(&sentinel, scalar_y.raw_mut()).unwrap();
        b.inject_failure(point);
        assert!(
            batch
                .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
                .is_err()
        );
        b.recover_after_error().unwrap();
        let mut after = vec![C::default(); 4];
        b.try_copy_d2h(scalar_y.raw(), &mut after).unwrap();
        assert_eq!(sentinel, after);
        batch
            .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
            .unwrap();
    }
    assert!(batch.try_reserve_block(usize::MAX).is_err());
    let (levels, near) = fixture();
    let mixed = CudaMlfmmC64::new_batched_with_precision(
        pool.clone(),
        4,
        levels,
        near,
        sonium_compute::CudaMlfmmCoefficientPrecision::F32,
    )
    .unwrap();
    let (levels, mut overflow) = fixture();
    overflow[0].matrix[0].re = f64::MAX;
    assert!(
        CudaMlfmmC64::new_batched_with_precision(
            pool.clone(),
            4,
            levels,
            overflow,
            sonium_compute::CudaMlfmmCoefficientPrecision::F32,
        )
        .is_err()
    );
    let host_input = vec![C::new(0.2, -0.3); 4];
    for action in [Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans] {
        let actual = batch.try_apply(&host_input, action).unwrap();
        let rounded = mixed.try_apply(&host_input, action).unwrap();
        for (reference, value) in actual.iter().zip(rounded) {
            assert!((*reference - value).norm() <= 1e-6 * reference.norm().max(1.0));
        }
        for row in 0..4 {
            let expected: C = (0..4)
                .map(|j| {
                    let a = match action {
                        Transpose::NoTrans => matrix[row * 4 + j],
                        Transpose::Trans => matrix[j * 4 + row],
                        Transpose::ConjTrans => matrix[j * 4 + row].conj(),
                    };
                    a * host_input[j]
                })
                .sum();
            assert!((actual[row] - expected).norm() < 1e-11);
        }
    }
    let capture_bytes = pool.bytes_in_use();
    let before = b.begin_runtime_stats();
    b.stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    for action in [Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans] {
        assert!(batch.try_apply(&host_input, action).is_err());
    }
    let graph = b.stream().end_capture(
        cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    ).unwrap();
    drop(graph);
    let stats = b.runtime_stats_since(before);
    assert_eq!(stats.allocation_operations, 0);
    assert_eq!(stats.kernel_launches, 0);
    assert_eq!(stats.synchronization_calls, 0);
    assert_eq!(stats.transfer.h2d_bytes, 0);
    assert_eq!(stats.transfer.d2h_bytes, 0);
    assert_eq!(pool.bytes_in_use(), capture_bytes);
    batch
        .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
        .unwrap();
    assert!(
        b.try_capture_graph_checked(|_| batch.try_apply_raw(
            scalar_x.raw(),
            scalar_y.raw_mut(),
            Transpose::NoTrans
        ))
        .is_err()
    );
    assert!(
        b.try_capture_graph_checked(|_| batch.try_reserve_block(4))
            .is_err()
    );
    let (capture_levels, capture_near) = fixture();
    let before = b.begin_runtime_stats();
    assert!(
        b.try_capture_graph_checked(|_| CudaMlfmmC64::new_batched(
            pool.clone(),
            4,
            capture_levels,
            capture_near
        )
        .map(|_| ()))
            .is_err()
    );
    assert_eq!(
        b.runtime_stats_since(before).allocation_operations,
        0,
        "capture admission precedes legacy-plan allocation"
    );
    let foreign = MemoryPool::new(
        CudaBackend::new(0).unwrap(),
        MemoryPoolConfig::with_cap(1 << 20),
    )
    .unwrap();
    let foreign_x = foreign.try_alloc::<C>(4).unwrap();
    assert!(
        batch
            .try_apply_raw(foreign_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
            .is_err()
    );
    let remainder = pool.cap_bytes() - pool.bytes_in_use();
    let quota_guard = pool.try_alloc::<u32>(remainder / size_of::<u32>()).unwrap();
    let before = b.begin_runtime_stats();
    batch
        .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
        .unwrap();
    assert_eq!(b.runtime_stats_since(before).allocation_operations, 0);
    assert!(
        batch.try_reserve_block(4).is_err(),
        "width growth must honor saturated pool quota"
    );
    batch
        .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
        .unwrap();
    drop(quota_guard);
    // A zero-cap preparation fails through pool accounting.
    let small =
        MemoryPool::new(CudaBackend::new(0).unwrap(), MemoryPoolConfig::with_cap(1)).unwrap();
    let (levels, near) = fixture();
    assert!(CudaMlfmmC64::new_batched(small, 4, levels, near).is_err());
    let before = b.begin_runtime_stats();
    b.inject_failure(CudaFailureInjectionPoint::Synchronization);
    assert!(
        batch
            .try_apply_raw(scalar_x.raw(), scalar_y.raw_mut(), Transpose::NoTrans)
            .is_err()
    );
    assert_eq!(
        b.runtime_stats_since(before).transfer.d2d_bytes,
        0,
        "failed synchronization must precede publication"
    );
    assert!(
        b.recover_after_error().is_err(),
        "terminal synchronization failure requires a new context"
    );
    // Keep mutable empty input alive across the action (no fabricated host path).
    let _ = &mut empty_x;
}
