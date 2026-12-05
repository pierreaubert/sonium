#![no_main]

// Rust guideline compliant 2026-10-09

use libfuzzer_sys::fuzz_target;
use sonium_compute::{SegmentedReductionError, segmented_sum};

#[path = "../../tests/support/segmented_fixture.rs"]
mod segmented_fixture;

use segmented_fixture::{reference_sums, valid_partition};

fuzz_target!(|bytes: &[u8]| {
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
});
