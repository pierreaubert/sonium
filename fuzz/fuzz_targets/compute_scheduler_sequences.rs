#![no_main]

// Rust guideline compliant 2026-10-09

use libfuzzer_sys::fuzz_target;
use sonium_compute::{
    DeviceBudget, DeviceScheduler, ScheduleError, WorkCompletion, WorkLease, WorkRequest,
};

const MAX_BYTES: [usize; 2] = [256, 128];
const MAX_SLOTS: [usize; 2] = [4, 2];

struct Reservation {
    lease: WorkLease,
    device: usize,
    request: WorkRequest,
}

#[derive(Default)]
struct ModelDevice {
    lost: bool,
    completed: usize,
    cancelled: usize,
    device_lost: usize,
}

fn used(leases: &[Reservation], device: usize) -> (usize, usize) {
    leases
        .iter()
        .filter(|reservation| reservation.device == device)
        .fold((0, 0), |(bytes, slots), reservation| {
            (
                bytes + reservation.request.bytes,
                slots + reservation.request.active_slots,
            )
        })
}

fn verify(scheduler: &DeviceScheduler, leases: &[Reservation], model: &[ModelDevice; 2]) {
    let snapshots = scheduler.snapshots().expect("snapshots");
    assert_eq!(snapshots.len(), model.len());
    for (device, (snapshot, expected)) in snapshots.iter().zip(model).enumerate() {
        assert_eq!(
            (snapshot.bytes_in_use, snapshot.active),
            used(leases, device)
        );
        assert_eq!(snapshot.lost, expected.lost);
        assert_eq!(snapshot.completed, expected.completed);
        assert_eq!(snapshot.cancelled, expected.cancelled);
        assert_eq!(snapshot.device_lost, expected.device_lost);
        assert_eq!(snapshot.failed, 0);
    }
}

fuzz_target!(|data: &[u8]| {
    let scheduler = DeviceScheduler::new([
        DeviceBudget::new("fuzz-a", MAX_BYTES[0], MAX_SLOTS[0]),
        DeviceBudget::new("fuzz-b", MAX_BYTES[1], MAX_SLOTS[1]),
    ])
    .expect("valid budgets");
    let mut leases: Vec<Reservation> = Vec::new();
    let mut model = [ModelDevice::default(), ModelDevice::default()];
    for command in data.chunks(3).take(128) {
        let opcode = command[0];
        let bytes = usize::from(command.get(1).copied().unwrap_or(0));
        let slots = usize::from(command.get(2).copied().unwrap_or(0) % 6);
        let selected = usize::from(opcode >> 7);
        match opcode % 8 {
            0 | 1 => {
                let request = WorkRequest::new(bytes, slots);
                let (used_bytes, used_slots) = used(&leases, selected);
                let result = scheduler.acquire_on(selected, request);
                if slots == 0 {
                    assert!(matches!(result, Err(ScheduleError::InvalidRequest { .. })));
                } else if model[selected].lost {
                    assert!(matches!(
                        result,
                        Err(ScheduleError::DeviceUnavailable { .. })
                    ));
                } else if used_bytes + bytes > MAX_BYTES[selected]
                    || used_slots + slots > MAX_SLOTS[selected]
                {
                    assert!(matches!(result, Err(ScheduleError::QuotaExceeded { .. })));
                } else {
                    let lease = result.expect("model predicts admission");
                    assert_eq!(lease.device_index(), selected);
                    leases.push(Reservation {
                        lease,
                        device: selected,
                        request,
                    });
                }
            }
            4 => {
                scheduler.mark_device_lost(selected).expect("mark lost");
                // Device loss stops admission. Outstanding leases remain
                // charged until they report completion or get cancelled.
                model[selected].lost = true;
            }
            5 => {
                let result = scheduler.restore_device(selected);
                if used(&leases, selected) == (0, 0) {
                    result.expect("idle device can be restored");
                    model[selected].lost = false;
                } else {
                    assert!(matches!(result, Err(ScheduleError::DeviceBusy { .. })));
                }
            }
            operation if !leases.is_empty() => {
                let index = bytes % leases.len();
                let Reservation { lease, device, .. } = leases.swap_remove(index);
                match operation {
                    2 => {
                        lease.complete().expect("complete admitted work");
                        model[device].completed += 1;
                    }
                    3 => {
                        lease.cancel().expect("cancel admitted work");
                        model[device].cancelled += 1;
                    }
                    6 => {
                        lease
                            .finish(WorkCompletion::DeviceLost)
                            .expect("refund lost work");
                        model[device].device_lost += 1;
                        model[device].lost = true;
                    }
                    _ => {
                        drop(lease);
                        model[device].cancelled += 1;
                    }
                }
            }
            _ => {}
        }
        verify(&scheduler, &leases, &model);
    }
    for reservation in leases.drain(..) {
        model[reservation.device].cancelled += 1;
        drop(reservation.lease);
    }
    verify(&scheduler, &leases, &model);
});
