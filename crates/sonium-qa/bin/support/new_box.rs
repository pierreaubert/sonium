//! Full spatial admission for the two original NEW_BOX_V11 fixtures.
//!
//! Admission is not transient parity. All source cards remain available for
//! constitutive, contact, rigid-body, and geometric-selection interpretation.

// Rust guideline compliant 2026-02-21
#[path = "new_box_bricks.rs"]
mod bricks;
#[path = "new_box_conditions.rs"]
mod conditions;
#[path = "new_box_contact.rs"]
pub mod contact;
#[path = "new_box_dynamics.rs"]
pub mod dynamics;
#[path = "new_box_interfaces.rs"]
mod interfaces;
#[path = "new_box_mass.rs"]
mod mass;
#[path = "new_box_material.rs"]
mod material;
#[path = "new_box_search.rs"]
pub mod search;
#[path = "new_box_selection.rs"]
mod selection;

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
pub enum Case {
    Brick,
    Shell,
}

impl Case {
    pub fn sources(self) -> (&'static str, &'static str) {
        match self {
            Self::Brick => (
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/original_starter.rad"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/original_engine.rad"
                ),
            ),
            Self::Shell => (
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/original_starter.rad"
                ),
                include_str!(
                    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRSHEL/original_engine.rad"
                ),
            ),
        }
    }

    fn hashes(self) -> [&'static str; 2] {
        match self {
            Self::Brick => [
                "1b9ebd372aeded065169ce80e6a5e95e892491252efaf6df2637af2a311a1691",
                "9f747003742cb0d88d1be8c095b049234b48a9d76da3380e5c2cfe4850c034db",
            ],
            Self::Shell => [
                "052c5ecad76173d1ce97b5e052b01b29aad04dea436c338bb83508f1d26e5e80",
                "034d372dba3a2ebf709ef1b4d9070cb097bda0ee2998466a4e4927dfcf05a6fe",
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Element {
    pub id: usize,
    pub part: usize,
    pub nodes: Vec<usize>,
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub bricks: Vec<Element>,
    pub shells: Vec<Element>,
    pub triangles: Vec<Element>,
    pub groups: BTreeMap<usize, BTreeSet<usize>>,
    pub cards: BTreeMap<String, Vec<String>>,
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("invalid NEW_BOX field {s:?}"))
}

fn resolve_group(
    id: usize,
    cards: &BTreeMap<String, Vec<String>>,
    parts: &BTreeMap<usize, BTreeSet<usize>>,
    visiting: &mut BTreeSet<usize>,
) -> Result<BTreeSet<usize>, String> {
    if !visiting.insert(id) {
        return Err("cyclic node group".into());
    }
    let mut result = BTreeSet::new();
    let mut found = false;
    for kind in ["NODE", "PART", "GRNOD"] {
        if let Some(rows) = cards.get(&format!("/GRNOD/{kind}/{id}")) {
            if found {
                return Err("ambiguous node group".into());
            }
            found = true;
            for token in rows.iter().skip(1).flat_map(|r| r.split_whitespace()) {
                let member = number(token)?;
                match kind {
                    "NODE" => {
                        result.insert(member);
                    }
                    "PART" => {
                        result.extend(parts.get(&member).ok_or("missing group part")?);
                    }
                    _ => {
                        result.extend(resolve_group(member, cards, parts, visiting)?);
                    }
                }
            }
        }
    }
    visiting.remove(&id);
    if !found {
        return Err(format!("missing node group {id}"));
    }
    Ok(result)
}

impl Model {
    /// Loads all original mesh entities and resolves every node group.
    ///
    /// # Errors
    /// Rejects source changes, duplicate entities, and unresolved references.
    pub fn original(case: Case) -> Result<Self, String> {
        let (starter, engine) = case.sources();
        Self::from_sources(case, starter, engine)
    }

    /// Parses the hash-pinned fixture without reducing its mesh.
    ///
    /// # Errors
    /// Rejects altered decks and inconsistent connectivity or node groups.
    pub fn from_sources(case: Case, starter: &str, engine: &str) -> Result<Self, String> {
        for (source, hash) in [starter, engine].into_iter().zip(case.hashes()) {
            if format!("{:x}", Sha256::digest(source.as_bytes())) != hash {
                return Err("original NEW_BOX deck identity mismatch".into());
            }
        }
        let mut cards = BTreeMap::<String, Vec<String>>::new();
        let mut key = String::new();
        for line in starter
            .lines()
            .filter(|s| !s.starts_with('#') && !s.trim().is_empty())
        {
            if line.starts_with('/') {
                key = line.trim().to_owned();
                if cards.insert(key.clone(), Vec::new()).is_some() {
                    return Err("duplicate card".into());
                }
            } else {
                cards
                    .get_mut(&key)
                    .ok_or("data before first card")?
                    .push(line.to_owned());
            }
        }
        let mut nodes = BTreeMap::new();
        for row in cards.get("/NODE").ok_or("missing nodes")? {
            if row.len() < 70 || !row.is_ascii() {
                return Err("invalid node row".into());
            }
            let id = number(&row[..10])?;
            let p = [
                number::<f64>(&row[10..30])?,
                number(&row[30..50])?,
                number(&row[50..70])?,
            ];
            if !p.iter().all(|v| v.is_finite()) || nodes.insert(id, p).is_some() {
                return Err("invalid node".into());
            }
        }
        let mut bricks = Vec::new();
        let mut shells = Vec::new();
        let mut triangles = Vec::new();
        let mut ids = BTreeSet::new();
        let mut parts = BTreeMap::<usize, BTreeSet<usize>>::new();
        for (prefix, count, destination) in [
            ("/BRICK/", 8, &mut bricks),
            ("/SHELL/", 4, &mut shells),
            ("/SH3N/", 3, &mut triangles),
        ] {
            for (key, rows) in cards.iter().filter(|(key, _)| key.starts_with(prefix)) {
                let part = number(&key[prefix.len()..])?;
                if !cards.contains_key(&format!("/PART/{part}")) {
                    return Err("missing element part".into());
                }
                for row in rows {
                    let v = row
                        .split_whitespace()
                        .map(number::<usize>)
                        .collect::<Result<Vec<_>, _>>()?;
                    if v.len() < count + 1
                        || v[count + 1..].iter().any(|&n| n != 0)
                        || !ids.insert(v[0])
                    {
                        return Err("invalid element row".into());
                    }
                    let connectivity = v[1..=count].to_vec();
                    if connectivity.iter().any(|n| !nodes.contains_key(n))
                        || connectivity.iter().collect::<BTreeSet<_>>().len() != count
                    {
                        return Err("invalid element connectivity".into());
                    }
                    parts.entry(part).or_default().extend(&connectivity);
                    destination.push(Element {
                        id: v[0],
                        part,
                        nodes: connectivity,
                    });
                }
            }
        }
        let mut groups = BTreeMap::new();
        for key in cards.keys().filter(|k| k.starts_with("/GRNOD/")) {
            let id = number(key.rsplit('/').next().ok_or("invalid group key")?)?;
            let members = resolve_group(id, &cards, &parts, &mut BTreeSet::new())?;
            if members.iter().any(|n| !nodes.contains_key(n)) {
                return Err("missing group node".into());
            }
            if groups.insert(id, members).is_some() {
                return Err("duplicate group identity".into());
            }
        }
        Ok(Self {
            nodes,
            bricks,
            shells,
            triangles,
            groups,
            cards,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_models_have_identical_spatial_and_gravity_entities() {
        let brick = Model::original(Case::Brick).unwrap();
        let shell = Model::original(Case::Shell).unwrap();
        assert_eq!(brick.nodes.len(), 4906);
        assert_eq!(brick.bricks.len(), 2800);
        assert_eq!(brick.shells.len(), 1429);
        assert_eq!(brick.triangles.len(), 12);
        assert_eq!(brick.nodes, shell.nodes);
        assert_eq!(brick.bricks, shell.bricks);
        assert_eq!(brick.shells, shell.shells);
        assert_eq!(brick.triangles, shell.triangles);
        assert_eq!(brick.groups, shell.groups);
        assert_eq!(brick.groups[&18].len(), 1436);
        assert_eq!(brick.groups[&22].len(), 1437);
        assert!(brick.groups[&22].contains(&6144));
        assert_eq!(
            brick.groups[&100],
            BTreeSet::from([10001, 10002, 10003, 10004])
        );
    }

    #[test]
    fn altered_source_cannot_be_admitted() {
        let (starter, engine) = Case::Brick.sources();
        assert!(
            Model::from_sources(Case::Brick, &starter.replace("5E-8", "6E-8"), engine).is_err()
        );
        assert!(Model::from_sources(Case::Brick, starter, &format!("{engine}\n")).is_err());
    }

    #[test]
    fn recursive_groups_reject_cycles_and_missing_parts() {
        let cards = BTreeMap::from([("/GRNOD/GRNOD/1".into(), vec!["cycle".into(), "1".into()])]);
        assert!(resolve_group(1, &cards, &BTreeMap::new(), &mut BTreeSet::new()).is_err());
        let cards = BTreeMap::from([("/GRNOD/PART/1".into(), vec!["missing".into(), "2".into()])]);
        assert!(resolve_group(1, &cards, &BTreeMap::new(), &mut BTreeSet::new()).is_err());
    }
}
