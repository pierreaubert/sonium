//! Phase 3 stateful proptests for the `sonium-compute` memory pool
//! (20261217-testing.md §3, Phase 3).
//!
//! A generated sequence of alloc/drop operations is replayed against a
//! quota-capped `MemoryPool` and a simple model (sum of live bytes).
//! After every step the pool's accounting must equal the model, an
//! allocation must succeed iff the model says it fits, and a rejected
//! allocation must leave the accounting untouched (failure atomicity).

use proptest::prelude::*;
use sonium_compute::{Buffer, CpuBackend, MemoryPool, MemoryPoolConfig};

#[derive(Debug, Clone)]
enum Op {
    Alloc(usize),
    Drop(usize),
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0_usize..=32_usize).prop_map(Op::Alloc),
        (0_usize..=7_usize).prop_map(Op::Drop),
    ]
}

proptest! {
    #![proptest_config(sonium_qa_support::cases(128))]

    #[test]
    fn pool_accounting_matches_model_over_sequences(
        cap_units in 1_usize..=64_usize,
        ops in prop::collection::vec(op_strategy(), 1..=40usize),
    ) {
        // Units are f64 elements (8 bytes); the cap counts bytes.
        let cap_bytes = cap_units * 8;
        let pool = MemoryPool::new(
            CpuBackend::new(),
            MemoryPoolConfig::with_cap(cap_bytes),
        )
        .expect("pool with explicit cap");
        let mut live: Vec<Option<Buffer<f64, CpuBackend>>> = Vec::new();
        let mut model_bytes = 0_usize;
        let mut model_high = 0_usize;

        for op in &ops {
            match *op {
                Op::Alloc(units) => {
                    let bytes = units * 8;
                    let before = pool.bytes_in_use();
                    match pool.try_alloc::<f64>(units) {
                        Ok(buffer) => {
                            prop_assert!(
                                model_bytes + bytes <= cap_bytes,
                                "pool allocated {bytes}B over cap (model {model_bytes}B)"
                            );
                            model_bytes += bytes;
                            model_high = model_high.max(model_bytes);
                            live.push(Some(buffer));
                        }
                        Err(_) => {
                            prop_assert!(
                                model_bytes + bytes > cap_bytes,
                                "pool rejected {bytes}B that fits (model {model_bytes}B)"
                            );
                            prop_assert_eq!(
                                pool.bytes_in_use(),
                                before,
                                "rejected allocation mutated accounting"
                            );
                            live.push(None);
                        }
                    }
                }
                Op::Drop(slot) => {
                    if !live.is_empty() {
                        let index = slot % live.len();
                        if let Some(buffer) = live[index].take() {
                            model_bytes -= buffer.len() * 8;
                            drop(buffer);
                        }
                    }
                }
            }
            prop_assert_eq!(pool.bytes_in_use(), model_bytes);
            prop_assert_eq!(pool.high_water_bytes(), model_high);
        }
    }
}
