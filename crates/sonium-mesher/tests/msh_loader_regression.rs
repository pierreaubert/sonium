//! Regression tests for malformed `$Nodes` headers found by the `msh_loader`
//! fuzz target (`sonium/fuzz`).
//!
//! `mshio` 0.4.2 computes `max_node_tag - min_node_tag > num_nodes - 1` without
//! overflow guards. `from_msh_bytes` pre-validates ASCII v4 `$Nodes` headers so
//! zero-node counts and inverted tag bounds return typed `Err` in both debug
//! and release builds instead of panicking or wrapping.

// Rust guideline compliant 2026-10-09

use sonium_mesher::mesh::gmsh::from_msh_bytes;

/// Minimized fuzz reproducer: `$Nodes` header with `num_nodes = 0`.
const ZERO_NODE_COUNT: &[u8] = b"$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 0 1 4nts\n";

/// Sibling underflow case: `max_node_tag < min_node_tag`.
const INVERTED_NODE_TAGS: &[u8] = b"$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 2 5 1\n";

#[test]
fn rejects_zero_node_count_without_panicking() {
    let err = from_msh_bytes(ZERO_NODE_COUNT)
        .expect_err("zero-node $Nodes header must be rejected with Err");
    assert!(
        err.contains("zero nodes"),
        "unexpected error message: {err}"
    );
}

#[test]
fn rejects_inverted_node_tag_bounds_without_panicking() {
    let err = from_msh_bytes(INVERTED_NODE_TAGS)
        .expect_err("inverted min/max node tags must be rejected with Err");
    assert!(
        err.contains("max_node_tag"),
        "unexpected error message: {err}"
    );
}
