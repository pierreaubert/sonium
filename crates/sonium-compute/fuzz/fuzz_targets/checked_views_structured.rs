#![no_main]

//! Structured variant of `checked_views`: typed (offset, len, stride)
//! triples via `arbitrary`, including huge `usize` values that exercise
//! the checked descriptor arithmetic for overflow instead of only the
//! small values a byte-decoded input can express.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use sonium_compute::{Backend, CpuBackend, DeviceBufferLike, ViewAliasing};

#[derive(Arbitrary, Debug)]
struct ViewInput {
    buffer_len: u8,
    offset: usize,
    len: usize,
    stride: usize,
    writable: bool,
}

fuzz_target!(|input: ViewInput| {
    let backend = CpuBackend::new();
    let buffer = backend
        .raw_alloc::<f64>(usize::from(input.buffer_len))
        .expect("CPU fuzz allocation must be available");
    let aliasing = if input.writable {
        ViewAliasing::Disjoint
    } else {
        ViewAliasing::ReadOnly
    };
    let checked = backend.checked_view_descriptor_with_aliasing(
        &buffer,
        input.offset,
        input.len,
        input.stride,
        aliasing,
    );
    if let Ok(descriptor) = checked {
        descriptor
            .validate_for_buffer::<f64>(buffer.len(), backend.capabilities().backend_name)
            .expect("a checked descriptor must validate against its source buffer");
    }
});
