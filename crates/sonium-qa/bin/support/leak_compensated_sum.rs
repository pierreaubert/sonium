//! Compensated scalar accumulation for long passive work ledgers.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Sum {
    high: f64,
    low: f64,
}
impl Sum {
    pub(super) fn add(&mut self, value: f64) -> f64 {
        let (next, rounding) = super::rounded_add(self.high, value);
        self.high = next;
        self.low -= rounding;
        self.high + self.low
    }
    pub(super) fn finite(self) -> bool {
        self.high.is_finite() && self.low.is_finite()
    }
}

#[test]
fn small_increments_survive_a_large_offset_and_cancellation() {
    let mut sum = Sum::default();
    sum.add(1.);
    let tiny = 2_f64.powi(-54);
    for _ in 0..10000 {
        sum.add(tiny);
    }
    assert_eq!(sum.add(-1.), 10000. * tiny);
}
