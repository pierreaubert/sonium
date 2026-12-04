#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_propeller.rs"]
mod fixture;

use fixture::propeller_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-propellers": propeller_case()}),
        &["sonium-sim-propellers"],
    );
}
