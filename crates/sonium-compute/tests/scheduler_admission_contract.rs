use sonium_compute::{CpuBackend, DeviceBudget, DeviceScheduler, DeviceSnapshot, WorkRequest};
fn snapshot(scheduler: &DeviceScheduler) -> Result<DeviceSnapshot, String> {
    scheduler
        .snapshots()
        .map_err(|error| format!("scheduler snapshot failed: {error}"))?
        .into_iter()
        .next()
        .ok_or_else(|| "scheduler returned no device snapshot".into())
}

pub fn check() -> Result<f64, String> {
    let scheduler = DeviceScheduler::new([DeviceBudget::new("cpu", 128, 1)])
        .map_err(|error| format!("scheduler setup failed: {error}"))?;

    let lease = scheduler
        .acquire(WorkRequest::new(64, 1))
        .map_err(|error| format!("scheduler admission failed: {error}"))?;
    let admitted = snapshot(&scheduler)?;
    if admitted.bytes_in_use != 64 || admitted.active != 1 {
        return Err(format!("unexpected admitted snapshot: {admitted:?}"));
    }
    lease
        .complete()
        .map_err(|error| format!("scheduler completion failed: {error}"))?;
    let released = snapshot(&scheduler)?;
    if released.bytes_in_use != 0 || released.active != 0 || released.completed != 1 {
        return Err(format!("unexpected released snapshot: {released:?}"));
    }

    let backend = CpuBackend::new();
    let value = scheduler
        .execute_backend(WorkRequest::new(16, 1), &backend, |_device, _backend| {
            Ok::<_, sonium_compute::error::BackendError>(9usize)
        })
        .map_err(|error| format!("backend completion bridge failed: {error}"))?;
    if value != 9 {
        return Err(format!("backend completion returned {value}, expected 9"));
    }
    let after_backend = snapshot(&scheduler)?;
    if after_backend.completed != 2 || after_backend.bytes_in_use != 0 {
        return Err(format!(
            "backend completion was not accounted: {after_backend:?}"
        ));
    }

    let mut scheduler_typed_rejections = 0.0;
    if scheduler.acquire(WorkRequest::new(1, 0)).is_err() {
        scheduler_typed_rejections += 1.0;
    }
    if scheduler.acquire_on(4, WorkRequest::new(1, 1)).is_err() {
        scheduler_typed_rejections += 1.0;
    }
    scheduler
        .mark_device_lost(0)
        .map_err(|error| format!("device-loss transition failed: {error}"))?;
    if scheduler.acquire(WorkRequest::new(1, 1)).is_err() {
        scheduler_typed_rejections += 1.0;
    }
    if scheduler_typed_rejections != 3.0 {
        return Err(format!(
            "expected three typed scheduler rejections, got {scheduler_typed_rejections}"
        ));
    }

    Ok(scheduler_typed_rejections)
}

#[test]
fn scheduler_admission_and_completion() -> Result<(), String> {
    assert_eq!(check()?, 3.0);
    Ok(())
}
