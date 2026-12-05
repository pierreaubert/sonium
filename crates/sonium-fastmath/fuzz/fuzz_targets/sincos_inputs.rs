#![no_main]

use libfuzzer_sys::fuzz_target;

mod sincos_oracle;

fuzz_target!(|data: &[u8]| sincos_oracle::check(data));
