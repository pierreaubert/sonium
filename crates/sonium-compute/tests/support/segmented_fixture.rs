// Rust guideline compliant 2026-10-09

pub fn valid_partition(bytes: &[u8]) -> (Vec<f64>, Vec<i32>) {
    let byte = |index: usize| bytes.get(index).copied().unwrap_or_default();
    let value_len = usize::from(byte(0) % 17);
    let segment_count = usize::from(byte(1) % 8) + 1;
    let values = (0..value_len)
        .map(|index| f64::from(i16::from(byte(index + 4)) - 128))
        .collect();
    let mut offsets = Vec::with_capacity(segment_count + 1);
    offsets.push(0);
    offsets.extend(
        (0..segment_count - 1)
            .map(|i| (usize::from(byte(i + value_len + 4)) % (value_len + 1)) as i32),
    );
    offsets.sort_unstable();
    offsets.push(value_len as i32);
    (values, offsets)
}

pub fn reference_sums(values: &[f64], offsets: &[i32]) -> Vec<f64> {
    offsets
        .windows(2)
        .map(|range| {
            values[range[0] as usize..range[1] as usize]
                .iter()
                .map(|&value| value as i64)
                .sum::<i64>() as f64
        })
        .collect()
}
