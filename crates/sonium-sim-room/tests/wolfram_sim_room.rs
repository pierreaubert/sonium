#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_room.rs"]
mod fixture;

use fixture::room_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-room": room_case()}),
        &["sonium-sim-room"],
    );
}
