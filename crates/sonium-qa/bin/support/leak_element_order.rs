//! Computes selected single-domain shell ordering from physical connectivity.
//!
//! Mirrors the starter's grouped quad Cuthill–McKee traversal, including its
//! pseudo-peripheral root and degree/index tie breaks. No observed permutation
//! is consumed by initialization or motion. Selected triangle groups follow
//! the source's small-group cost ordering. PARITH/ON gathers loads by external ID.

// Rust guideline compliant 2026-10-09
use sonium_qa::rad_parse::{ElemType, RadDeck, TypedCard};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Element = (i64, Vec<i64>);

/// Element traversal and independent PARITH/ON nodal scatter schedule.
#[derive(Debug)]
pub(crate) struct Order {
    pub(crate) elements: Vec<i64>,
    pub(crate) scatter: Vec<(i64, usize)>,
}

fn root(adjacency: &[Vec<usize>], assigned: &[bool]) -> usize {
    let mut root = assigned
        .iter()
        .position(|&done| !done)
        .expect("an incomplete element permutation must contain an unassigned vertex");
    let mut deepest = None;
    for _ in adjacency {
        let mut level = vec![usize::MAX; adjacency.len()];
        let mut queue = VecDeque::from([root]);
        level[root] = 0;
        while let Some(vertex) = queue.pop_front() {
            if level[vertex] > level[root]
                || level[vertex] == level[root] && adjacency[vertex].len() > adjacency[root].len()
                || level[vertex] == level[root]
                    && adjacency[vertex].len() == adjacency[root].len()
                    && vertex < root
            {
                root = vertex;
            }
            for &next in &adjacency[vertex] {
                if level[next] == usize::MAX {
                    level[next] = level[vertex] + 1;
                    queue.push_back(next);
                }
            }
        }
        if deepest.is_some_and(|previous| previous >= level[root]) {
            break;
        }
        deepest = Some(level[root]);
    }
    root
}

fn reorder(elements: &[Element]) -> Vec<i64> {
    let mut incident: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (element, (_, nodes)) in elements.iter().enumerate() {
        for &node in nodes {
            incident.entry(node).or_default().push(element);
        }
    }
    let adjacency: Vec<Vec<usize>> = elements
        .iter()
        .map(|(_, nodes)| {
            let mut seen = BTreeSet::new();
            nodes
                .iter()
                .flat_map(|node| incident[node].iter().copied())
                .filter(|&element| seen.insert(element))
                .collect()
        })
        .collect();
    let mut assigned = vec![false; elements.len()];
    let mut result = Vec::with_capacity(elements.len());
    while result.len() < elements.len() {
        let root = root(&adjacency, &assigned);
        assigned[root] = true;
        result.push(elements[root].0);
        let mut queue = VecDeque::from([root]);
        while let Some(vertex) = queue.pop_front() {
            let mut next = Vec::new();
            for &neighbor in &adjacency[vertex] {
                if !assigned[neighbor] {
                    assigned[neighbor] = true;
                    next.push(neighbor);
                }
            }
            next.sort_unstable_by_key(|&i| (adjacency[i].len(), i));
            for neighbor in next {
                result.push(elements[neighbor].0);
                queue.push_back(neighbor);
            }
        }
    }
    result
}

/// Returns computed ordinary quad and triangle group/scatter ordering.
///
/// # Errors
/// Rejects unsupported element blocks, missing parts, or duplicate elements.
pub(crate) fn from_deck(deck: &RadDeck) -> Result<Order, String> {
    let mut groups: BTreeMap<(u8, i64), Vec<Element>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for card in &deck.cards {
        if let Some(TypedCard::Elems(block)) = &card.typed {
            let kind = match block.etype {
                ElemType::Shell => 0,
                ElemType::Tri => 1,
                _ => return Err("unsupported original shell-ordering element".into()),
            };
            let part = card.id.ok_or("missing original shell-ordering part")?;
            for element in &block.elems {
                if !seen.insert(element.id) {
                    return Err("duplicate shell-ordering element".into());
                }
                groups
                    .entry((kind, part))
                    .or_default()
                    .push((element.id, element.nodes.clone()));
            }
        }
    }
    let mut result = Order {
        elements: Vec::new(),
        scatter: Vec::new(),
    };
    let mut triangles = Vec::new();
    for (&(kind, _), elements) in &groups {
        if kind == 0 {
            let ordered = reorder(elements);
            result.elements.extend(ordered);
        } else {
            triangles.push(elements);
        }
    }
    // INITWG_TRI scales the common selected material cost for groups below
    // 80 elements by 18.248 * count^(-0.625). SORT_MID_PID therefore visits
    // smaller groups first; all unscaled groups retain their part order.
    // Both original fabrics have one common law and one integration point.
    triangles.sort_by_key(|elements| elements.len().min(80));
    for elements in triangles {
        let ordered: Vec<_> = elements.iter().map(|e| e.0).collect();
        result.elements.extend(ordered);
    }
    // DOMDEC2 builds the skyline in external-ID order, quads before triangles.
    // ASSPAR4 gathers those slots; the runtime group's traversal order does
    // not affect this selected PARITH/ON accumulation sequence.
    let mut contributions: Vec<_> = groups
        .iter()
        .flat_map(|(&(kind, _), elements)| {
            elements
                .iter()
                .map(move |(id, nodes)| (kind, *id, nodes.len()))
        })
        .collect();
    contributions.sort_unstable_by_key(|&(kind, id, _)| (kind, id));
    for (_, id, corners) in contributions {
        result
            .scatter
            .extend((0..corners).map(|corner| (id, corner)));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computed_original_quad_order_matches_all_observed_source_positions() {
        let fixture: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            include_bytes!(
                "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/quad_startup/controls.json.gz"
            )
            .as_slice(),
        ))
        .unwrap();
        let expected: Vec<_> = fixture["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r[0].as_f64() == Some(0.) && r[2].as_f64() == Some(0.))
            .map(|r| r[1].as_f64().unwrap() as i64)
            .collect();
        assert_eq!(expected.len(), 588);
        for folder in ["run2_LAW19_quads", "law58"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original")
                .join(folder)
                .join("RBPLI_0000.rad");
            let actual = from_deck(&RadDeck::parse_file(path).unwrap()).unwrap();
            assert_eq!(actual.elements.len(), 612);
            assert_eq!(&actual.elements[..588], expected.as_slice());
            let mut sorted = expected.clone();
            sorted.sort_unstable();
            let expected_scatter: Vec<_> = sorted
                .into_iter()
                .flat_map(|id| (0..4).map(move |corner| (id, corner)))
                .collect();
            assert_eq!(&actual.scatter[..588 * 4], expected_scatter.as_slice());
        }
    }

    #[test]
    fn computed_triangle_order_matches_all_original_source_positions() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/triangle_startup/flags_and_directions.json"
        ))
        .unwrap();
        let expected: Vec<_> = fixture["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["element"].as_i64().unwrap())
            .collect();
        assert_eq!(expected.len(), 24);
        for folder in ["run2_LAW19_quads", "law58"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original")
                .join(folder)
                .join("RBPLI_0000.rad");
            let actual = from_deck(&RadDeck::parse_file(path).unwrap()).unwrap();
            assert_eq!(&actual.elements[588..], expected.as_slice());
            let mut sorted = expected.clone();
            sorted.sort_unstable();
            let scatter: Vec<_> = sorted
                .into_iter()
                .flat_map(|id| (0..3).map(move |corner| (id, corner)))
                .collect();
            assert_eq!(&actual.scatter[588 * 4..], scatter.as_slice());
        }
    }

    #[test]
    fn disconnected_groups_produce_one_complete_permutation() {
        let elements = vec![(9, vec![1, 2, 3]), (7, vec![2, 3, 4]), (5, vec![8, 9, 10])];
        let order = reorder(&elements);
        assert_eq!(order.len(), 3);
        assert_eq!(
            order.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([5, 7, 9])
        );
    }
}
