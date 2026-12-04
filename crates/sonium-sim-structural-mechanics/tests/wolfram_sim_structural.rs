#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_structural.rs"]
mod fixture;

use fixture::structural_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-structural-mechanics": structural_case()}),
        &["sonium-sim-structural-mechanics"],
    );
}
