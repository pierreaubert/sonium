#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_speaker.rs"]
mod fixture;

use fixture::speaker_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-speaker": speaker_case()}),
        &["sonium-sim-speaker"],
    );
}
