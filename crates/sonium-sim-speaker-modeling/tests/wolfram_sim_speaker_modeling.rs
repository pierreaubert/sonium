#![cfg(feature = "sim-wolfram")]

#[path = "support/wolfram_sim_speaker_modeling.rs"]
mod fixture;

use fixture::speaker_modeling_case;
use serde_json::json;

#[test]
fn matches_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({"sonium-sim-speaker-modeling": speaker_modeling_case()}),
        &["sonium-sim-speaker-modeling"],
    );
}
