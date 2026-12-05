#![no_main]

use libfuzzer_sys::fuzz_target;

#[path = "../../crates/sonium-fastmath/fuzz/fuzz_targets/sincos_oracle.rs"]
mod sincos_oracle;

fuzz_target!(|data: &[u8]| sincos_oracle::check(data));
