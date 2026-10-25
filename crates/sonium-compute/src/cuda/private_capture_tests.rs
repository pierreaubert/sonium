//! Contract regressions for isolated prepared custom-kernel capture.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::MemoryPoolConfig;

// Separate cudarc wrappers retain the same CUDA primary context. Serializing
// fixture initialization avoids one test's context synchronization invalidating
// another test's capture. Concurrency within the isolation test remains explicit.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn pool() -> Option<MemoryPool<CudaBackend>> {
    let backend = match CudaBackend::new_default() {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "{error}"
            );
            eprintln!("SKIP private capture contract: {error}");
            return None;
        }
    };
    Some(MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap())
}

fn kernel(backend: &CudaBackend) -> CudaFunction {
    backend
        .context()
        .load_module(
            compile_ptx(
                r#"
extern "C" __global__ void private_add_one(double* value) { *value += 1.0; }
"#,
            )
            .unwrap(),
        )
        .unwrap()
        .load_function("private_add_one")
        .unwrap()
}

fn pointer(buffer: &CudaBuffer<f64>, backend: &CudaBackend) -> u64 {
    let (pointer, guard) = buffer.raw().unwrap().device_ptr(&backend.stream);
    // All cudarc event tracking completes before private capture begins.
    drop(guard);
    pointer
}

unsafe fn enqueue(
    stream: &Arc<CudaStream>,
    function: &CudaFunction,
    pointer: u64,
) -> BackendResult<()> {
    // SAFETY: caller retains one admitted f64 allocation and function for every
    // replay; pointer arguments introduce no cross-stream cudarc event tracking.
    unsafe {
        stream
            .launch_builder(function)
            .arg(&pointer)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|error| BackendError::OperationFailed {
                operation: "private_capture_test",
                reason: format!("{error:?}"),
            })?;
    }
    Ok(())
}

#[test]
fn private_capture_excludes_concurrent_shared_stream_submissions() {
    let _guard = TEST_LOCK.lock().unwrap();
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    let function = kernel(backend);
    let mut owned = pool.try_alloc::<f64>(1).unwrap();
    let mut foreign = pool.try_alloc::<f64>(1).unwrap();
    backend.try_copy_h2d(&[10.0], owned.raw_mut()).unwrap();
    backend.try_copy_h2d(&[1.0], foreign.raw_mut()).unwrap();
    let address = pointer(owned.raw(), backend);
    // SAFETY: capture only borrows an admitted raw pointer to owned storage.
    // The graph is dropped explicitly before owned/function, and all replay
    // and mutation occur serially on the original backend submission stream.
    let graph =
        unsafe {
            backend.try_capture_private_graph_checked(|stream| {
                assert!(!Arc::ptr_eq(stream, &backend.stream));
                enqueue(stream, &function, address)?;
                // Start and join the foreign worker while capture is active. No
                // barrier can strand it if an earlier capture/launch error occurs.
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| {
                            // This also binds this worker before using cuBLAS.
                            assert_eq!(backend.stream.capture_status().unwrap(),
                        cuda_driver_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE);
                            backend.try_scale(3.0, foreign.raw_mut()).unwrap();
                            let mut value = [0.0];
                            backend.try_copy_d2h(foreign.raw(), &mut value).unwrap();
                            assert_eq!(value, [3.0]);
                        })
                        .join()
                        .unwrap();
                });
                Ok(())
            })
        }
        .unwrap();
    graph.try_upload().unwrap();
    graph.try_launch().unwrap();
    backend.try_scale(2.0, owned.raw_mut()).unwrap();
    graph.try_launch().unwrap();
    let mut value = [0.0];
    backend.try_copy_d2h(owned.raw(), &mut value).unwrap();
    assert_eq!(
        value,
        [23.0],
        "graph replay must use original stream ordering"
    );
    backend.try_copy_d2h(foreign.raw(), &mut value).unwrap();
    assert_eq!(
        value,
        [3.0],
        "foreign submission must not become a graph node"
    );
    // Sanitizer must also observe safe replay after unrelated storage is freed.
    drop(foreign);
    graph.try_launch().unwrap();
    backend.try_copy_d2h(owned.raw(), &mut value).unwrap();
    assert_eq!(value, [24.0]);
    drop(graph);
}

#[test]
fn private_capture_error_and_unwind_do_not_publish_partial_graphs() {
    let _guard = TEST_LOCK.lock().unwrap();
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    let function = kernel(backend);
    let mut owned = pool.try_alloc::<f64>(1).unwrap();
    backend.try_copy_h2d(&[0.0], owned.raw_mut()).unwrap();
    let address = pointer(owned.raw(), backend);
    let failure = BackendError::InvalidArgument {
        operation: "private_capture_test",
        reason: "intentional enqueue failure".into(),
    };
    // SAFETY: all three captures use the same retained single-f64 allocation
    // and kernel. Error/unwind captures expose no handle and never execute.
    let result = unsafe {
        backend.try_capture_private_graph_checked(|stream| {
            enqueue(stream, &function, address)?;
            Err(failure.clone())
        })
    };
    assert!(matches!(result, Err(ref error) if *error == failure));
    let unwound = catch_unwind(AssertUnwindSafe(|| unsafe {
        backend.try_capture_private_graph_checked(|stream| {
            enqueue(stream, &function, address)?;
            panic!("intentional private-capture unwind")
        })
    }));
    assert!(unwound.is_err());
    assert_eq!(
        backend.stream.capture_status().unwrap(),
        cuda_driver_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    );
    // SAFETY: graph is private, all dependencies remain alive and are dropped
    // only after synchronization and explicit graph destruction below.
    let graph = unsafe {
        backend.try_capture_private_graph_checked(|stream| enqueue(stream, &function, address))
    }
    .unwrap();
    graph.try_launch().unwrap();
    let mut value = [0.0];
    backend.try_copy_d2h(owned.raw(), &mut value).unwrap();
    assert_eq!(
        value,
        [1.0],
        "failed captures must never execute their kernels"
    );
    drop(graph);
}

#[test]
fn private_capture_foreign_context_sync_fails_without_escaping_and_recovers() {
    let _guard = TEST_LOCK.lock().unwrap();
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    let function = kernel(backend);
    let mut owned = pool.try_alloc::<f64>(1).unwrap();
    backend.try_copy_h2d(&[0.0], owned.raw_mut()).unwrap();
    let address = pointer(owned.raw(), backend);
    // SAFETY: own sequence contains only the retained single-f64 custom kernel.
    // A distinct thread attempts an unrelated context-wide synchronization,
    // which CUDA rejects while capture is active. No handle may escape this
    // invalidated capture, and no captured operation has executed.
    let failed = unsafe {
        backend.try_capture_private_graph_checked(|stream| {
            enqueue(stream, &function, address)?;
            std::thread::scope(|scope| {
                let synchronized = scope
                    .spawn(|| backend.context().synchronize())
                    .join()
                    .unwrap();
                assert!(
                    synchronized.is_err(),
                    "context synchronization must reject active capture"
                );
            });
            Ok(())
        })
    };
    assert!(
        failed.is_err(),
        "invalidated capture must not publish a graph"
    );
    assert!(backend.pending_error().unwrap().is_none());
    // The existing native-error mapper retains device loss, but a private
    // capture invalidation must not poison the healthy original stream.
    backend.recover_after_error().unwrap();
    let mut value = [0.0];
    backend.try_copy_d2h(owned.raw(), &mut value).unwrap();
    assert_eq!(value, [0.0]);
    // SAFETY: same retained storage and kernel; the successful handle is dropped
    // after synchronization, before either captured dependency is released.
    let graph = unsafe {
        backend.try_capture_private_graph_checked(|stream| enqueue(stream, &function, address))
    }
    .unwrap();
    graph.try_launch().unwrap();
    backend.try_copy_d2h(owned.raw(), &mut value).unwrap();
    assert_eq!(value, [1.0]);
    drop(graph);
}
