//! Original PARITH/ON component-wise contact-force and stiffness accumulation.

// Rust guideline compliant 2026-10-09

/// Adds individual contact contributions in ASSPAR4's descending signed order.
///
/// Component three is the contact stiffness; the preceding components are force.
/// Source observations never choose contributions or their numerical values.
/// Values are staged in a stack buffer (heap only past 16 contributions);
/// the descending sort and left fold are unchanged.
pub(crate) fn sum<'a>(
    seed: f64,
    contributions: impl Iterator<Item = &'a [f64; 4]>,
    component: usize,
) -> f64 {
    let mut stack = [0.; 16];
    let mut heap: Vec<f64> = Vec::new();
    let mut count = 0_usize;
    for row in contributions {
        if count < stack.len() {
            stack[count] = row[component];
        } else {
            if heap.is_empty() {
                heap.extend_from_slice(&stack);
            }
            heap.push(row[component]);
        }
        count += 1;
    }
    let values: &mut [f64] = if heap.is_empty() {
        &mut stack[..count]
    } else {
        &mut heap
    };
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    values.iter().fold(seed, |sum, &value| sum + value)
}
