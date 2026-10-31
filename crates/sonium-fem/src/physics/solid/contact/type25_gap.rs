//! Source-compatible initial main gaps and secondary gap exclusions for TYPE25.

// Rust guideline compliant 2026-02-21
use std::collections::{BTreeMap, BTreeSet};

/// Main-segment connectivity and source solid/shell classification.
#[derive(Debug, Clone, Copy)]
pub struct MainGapSegment {
    pub nodes: [usize; 4],
    pub solid: bool,
}

/// Main nodal gaps and their maximum used by contact search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MainFaceGap {
    pub nodal: [f64; 4],
    pub sorting: f64,
}

/// Initializes I25INI_GAP_N gaps from resolved shell half-thickness maxima.
///
/// The map contains each node's maximum incident shell half-thickness before
/// gap scaling. Property/element thickness overrides are resolved by the caller.
/// All nodes on any solid main face lose their shell contribution, including
/// nodes shared with shell main faces. Gaps are then capped and scattered in
/// the supplied segment order. This implements ordinary GAPSCALE, not IGAP=5's
/// separate thickness overrides or evolving-thickness updates.
///
/// # Errors
/// Rejects invalid node IDs, nonfinite/negative parameters and scaling overflow.
pub fn initial_main_gaps(
    shell_half_thickness: &BTreeMap<usize, f64>,
    segments: &[MainGapSegment],
    scale: f64,
    maximum: f64,
) -> Result<Vec<MainFaceGap>, &'static str> {
    let valid_node = |n: usize| n > 0 && n <= i32::MAX as usize;
    if !scale.is_finite()
        || scale < 0.
        || !maximum.is_finite()
        || maximum < 0.
        || shell_half_thickness
            .iter()
            .any(|(&n, &t)| !valid_node(n) || !t.is_finite() || t < 0.)
        || segments
            .iter()
            .flat_map(|s| s.nodes)
            .any(|n| !valid_node(n))
    {
        return Err("invalid TYPE25 initial main gap input");
    }
    let mut nodal = BTreeMap::new();
    for (&node, &thickness) in shell_half_thickness {
        let gap = thickness * scale;
        if !gap.is_finite() {
            return Err("TYPE25 main gap scaling overflow");
        }
        nodal.insert(node, gap);
    }
    for segment in segments.iter().filter(|s| s.solid) {
        for node in segment.nodes {
            nodal.insert(node, 0.);
        }
    }
    Ok(segments
        .iter()
        .map(|segment| {
            let nodal = segment
                .nodes
                .map(|n| nodal.get(&n).copied().unwrap_or(0.).min(maximum));
            MainFaceGap {
                sorting: nodal.iter().copied().fold(0., f64::max),
                nodal,
            }
        })
        .collect())
}

/// Returns I25BORD node tags for IGAP0=1 and ILEV different from three.
///
/// Supply the starter's four-slot main segments, including repeated fourth
/// nodes on triangles. This preserves the source's edge enumeration and final
/// duplicate-run state; it is not a general mesh boundary extractor. Tagged
/// secondary nodes receive zero gap. Main nodal gaps are initialized separately.
///
/// # Errors
/// Rejects empty input and node IDs outside the positive 32-bit source range.
pub fn initial_secondary_gap_exclusions(
    segments: &[[usize; 4]],
) -> Result<BTreeSet<usize>, &'static str> {
    if segments.is_empty()
        || segments
            .iter()
            .flatten()
            .any(|&n| n == 0 || n > i32::MAX as usize)
    {
        return Err("invalid TYPE25 starter gap segments");
    }
    let mut edges = Vec::with_capacity(segments.len() * 4);
    for nodes in segments {
        // I25BORD visits the first three slots unconditionally, including a
        // repeated-node edge. Its fourth edge is skipped when slots 3/4 match.
        let count = if nodes[2] == nodes[3] { 3 } else { 4 };
        for k in 0..count {
            let (a, b) = (nodes[k], nodes[(k + 1) % 4]);
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    let mut previous = edges[0];
    let mut border = true;
    let mut old_border = true;
    let mut tagged = BTreeSet::new();
    for &edge in &edges[1..] {
        if edge == previous {
            border = false;
            old_border = false;
        } else if !old_border {
            // The source restores BOLD here, but leaves BORD unchanged.
            old_border = true;
        } else {
            border = true;
            old_border = true;
            tagged.extend([previous.0, previous.1]);
        }
        previous = edge;
    }
    if border {
        tagged.extend([previous.0, previous.1]);
    }
    Ok(tagged)
}

/// Initializes ordinary shell/solid secondary gaps for ILEV one or two.
///
/// Supply resolved incident shell half-thickness maxima and the expanded main
/// segment list (both sides of shells). Shell contributions survive only at
/// nodes belonging to a nonsolid main segment. Scaling and capping precede
/// optional I25BORD exclusions. Beams, springs, thickness overrides, and ILEV
/// three require separate initialization and are not represented here.
///
/// # Errors
/// Rejects empty segments, invalid source node IDs, negative/nonfinite thickness,
/// scale or maximum, and scaling overflow.
pub fn initial_shell_solid_secondary_gaps(
    shell_half_thickness: &BTreeMap<usize, f64>,
    segments: &[MainGapSegment],
    secondary: &[usize],
    scale: f64,
    maximum: f64,
    exclude_free_edges: bool,
) -> Result<BTreeMap<usize, f64>, &'static str> {
    // Reuse input validation; main and secondary rules differ at shared nodes.
    initial_main_gaps(shell_half_thickness, segments, scale, maximum)?;
    if segments.is_empty() || secondary.iter().any(|&n| n == 0 || n > i32::MAX as usize) {
        return Err("invalid TYPE25 secondary gap nodes or segments");
    }
    let shell_nodes: BTreeSet<_> = segments
        .iter()
        .filter(|s| !s.solid)
        .flat_map(|s| s.nodes)
        .collect();
    let excluded = if exclude_free_edges {
        initial_secondary_gap_exclusions(&segments.iter().map(|s| s.nodes).collect::<Vec<_>>())?
    } else {
        BTreeSet::new()
    };
    Ok(secondary
        .iter()
        .map(|&node| {
            let gap = if shell_nodes.contains(&node) && !excluded.contains(&node) {
                (scale * shell_half_thickness.get(&node).copied().unwrap_or(0.)).min(maximum)
            } else {
                0.
            };
            (node, gap)
        })
        .collect())
}
