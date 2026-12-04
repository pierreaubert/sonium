#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_pc_fan.rs"]
mod fixture;

use fixture::pc_fan_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-pcfan": pc_fan_case()}),
        &["sonium-sim-pcfan"],
    );
}
