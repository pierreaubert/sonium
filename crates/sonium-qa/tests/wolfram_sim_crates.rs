#![cfg(feature = "sim-wolfram")]
use serde_json::json;
#[path = "../../sonium-sim-pcfan/tests/support/wolfram_sim_pc_fan.rs"]
mod pc_fan;
#[path = "../../sonium-sim-propellers/tests/support/wolfram_sim_propeller.rs"]
mod propeller;
#[path = "../../sonium-sim-room/tests/support/wolfram_sim_room.rs"]
mod room;
#[path = "../../sonium-sim-speaker/tests/support/wolfram_sim_speaker.rs"]
mod speaker;
#[path = "../../sonium-sim-speaker-modeling/tests/support/wolfram_sim_speaker_modeling.rs"]
mod speaker_modeling;
#[path = "../../sonium-sim-structural-mechanics/tests/support/wolfram_sim_structural.rs"]
mod structural;
const EXPECTED_CRATES: &[&str] = &[
    "sonium-sim-pcfan",
    "sonium-sim-propellers",
    "sonium-sim-room",
    "sonium-sim-speaker",
    "sonium-sim-speaker-modeling",
    "sonium-sim-structural-mechanics",
];

#[test]
fn every_simulation_crate_matches_an_independent_wolfram_reference() {
    sonium_qa_support::sim_reference::compare(
        json!({
            "sonium-sim-room": room::room_case(),
            "sonium-sim-pcfan": pc_fan::pc_fan_case(),
            "sonium-sim-propellers": propeller::propeller_case(),
            "sonium-sim-speaker": speaker::speaker_case(),
            "sonium-sim-speaker-modeling": speaker_modeling::speaker_modeling_case(),
            "sonium-sim-structural-mechanics": structural::structural_case()
        }),
        EXPECTED_CRATES,
    );
}
