//! Optional contact-pair force observations for independent/source-state diagnostics.

// Rust guideline compliant 2026-02-21
use super::{
    contact::Topology,
    forces::{Forces, Selected},
};
use std::collections::BTreeMap;

/// Samples selected resultant forces and every contributing secondary/main pair.
///
/// # Errors
/// Rejects mismatched pair/owner counts or invalid selected segment indices.
pub fn sample(
    total: &BTreeMap<usize, [f64; 3]>,
    contact: &Forces,
    selected: &[Selected],
    topology: &Topology,
) -> Result<serde_json::Value, &'static str> {
    if selected.len() != contact.pairs.len() {
        return Err("HA8 force probe owner/pair count mismatch");
    }
    let mut result = BTreeMap::new();
    // Full-state comparison first identified error growth at node408; retain
    // three other independent solid-node controls alongside that diagnostic.
    for node in [13, 408, 430, 472] {
        let mut pairs = Vec::new();
        for (owner, pair) in selected.iter().zip(&contact.pairs) {
            let index = owner
                .segment
                .checked_sub(1)
                .ok_or("invalid force probe segment")?;
            let segment = topology
                .segments
                .get(index)
                .ok_or("unknown force probe segment")?;
            let mut record = |force: [f64; 3]| {
                pairs.push(
                    serde_json::json!({"secondary":owner.secondary,"segment":owner.segment,
                    "subtriangle":owner.subtriangle,"coordinates":owner.coordinates,"force":force}),
                );
            };
            if owner.secondary == node {
                record(pair.secondary_force);
            }
            for (main, force) in segment.nodes.into_iter().zip(pair.main_force) {
                if main == node {
                    record(force);
                }
            }
        }
        result.insert(
            node.to_string(),
            serde_json::json!({
            "total":total.get(&node).copied().unwrap_or([0.;3]),
            "contact":contact.nodal.get(&node).copied().unwrap_or([0.;3]),"pairs":pairs}),
        );
    }
    Ok(serde_json::json!(result))
}
