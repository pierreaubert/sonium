//! Original axisymmetric LAW49/LAW4 ALE model and boundary data.
//!
//! Masses use the original per-radian convention. This is model admission,
//! not a transient parity result; grid transport and dynamics remain required.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI49/bar2_v44/loi_4_49/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI49/bar2_v44/loi_4_49/original_engine.rad"
);
pub const END: f64 = 71.;

#[derive(Debug, serde::Serialize)]
pub struct Quad {
    pub id: usize,
    pub part: usize,
    pub nodes: [usize; 4],
    /// Volume per radian, without a 2 pi multiplier.
    pub volume: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Boundary {
    pub id: usize,
    pub translation: [bool; 3],
    /// Second mask: rotations for BCS, follow-material components for ALE/BCS.
    pub rotation: [bool; 3],
    pub skew: usize,
    pub group: usize,
    pub nodes: Vec<usize>,
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub elements: Vec<Quad>,
    pub nodal_mass: BTreeMap<usize, f64>,
    pub initial_velocity: BTreeMap<usize, [f64; 3]>,
    pub material_boundaries: Vec<Boundary>,
    pub grid_boundaries: Vec<Boundary>,
    pub observed_elements: Vec<usize>,
    /// Retains every original material, EOS, grid, and property card.
    pub cards: BTreeMap<String, Vec<String>>,
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("invalid LAW49 field {s:?}"))
}

fn group(
    cards: &BTreeMap<String, Vec<String>>,
    id: usize,
    visiting: &mut BTreeSet<usize>,
) -> Result<BTreeSet<usize>, String> {
    if !visiting.insert(id) {
        return Err("cyclic node group".into());
    }
    let direct = format!("/GRNOD/NODE/{id}");
    let nested = format!("/GRNOD/GRNOD/{id}");
    let mut nodes = BTreeSet::new();
    if let Some(rows) = cards.get(&direct) {
        for token in rows.iter().skip(1).flat_map(|r| r.split_whitespace()) {
            nodes.insert(number(token)?);
        }
    } else if let Some(rows) = cards.get(&nested) {
        for token in rows.iter().skip(1).flat_map(|r| r.split_whitespace()) {
            nodes.extend(group(cards, number(token)?, visiting)?);
        }
    } else {
        return Err(format!("missing node group {id}"));
    }
    visiting.remove(&id);
    Ok(nodes)
}

fn flags(s: &str) -> Result<[bool; 3], String> {
    let v: Vec<_> = s.chars().collect();
    if v.len() != 3 || v.iter().any(|c| !matches!(c, '0' | '1')) {
        return Err("invalid boundary flags".into());
    }
    Ok(std::array::from_fn(|i| v[i] == '1'))
}

impl Model {
    /// Loads the complete hash-pinned spatial model.
    ///
    /// # Errors
    /// Rejects altered source decks and inconsistent geometry or constraints.
    pub fn original() -> Result<Self, String> {
        Self::from_sources(STARTER, ENGINE)
    }

    /// Parses both original decks and resolves nested node groups.
    ///
    /// # Errors
    /// Rejects altered decks, missing references, and conflicting initialization.
    pub fn from_sources(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes()))
            != "4d090b6c4c11d9a1246223f1ca391afef0eb03c90d0129c02b31516ccc49a39e"
            || format!("{:x}", Sha256::digest(engine.as_bytes()))
                != "b1c8de36479520263b5f86a1ea2ccc6f43b1706c1a1b8ec45f281a2bceec61d3"
        {
            return Err("original LAW49 deck identity mismatch".into());
        }
        let mut cards = BTreeMap::<String, Vec<String>>::new();
        let mut key = String::new();
        for line in starter.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            if line.starts_with('/') {
                key = line.trim().to_owned();
                if cards.insert(key.clone(), vec![]).is_some() {
                    return Err("duplicate card".into());
                }
            } else if let Some(rows) = cards.get_mut(&key) {
                rows.push(line.to_owned());
            }
        }
        let mut nodes = BTreeMap::new();
        for row in &cards["/NODE"] {
            let id = number::<usize>(&row[..10])?;
            let p = [
                number::<f64>(&row[10..30])?,
                number(&row[30..50])?,
                number(&row[50..])?,
            ];
            if !p.iter().all(|x| x.is_finite())
                || p[0] != 0.
                || p[1] < 0.
                || nodes.insert(id, p).is_some()
            {
                return Err("invalid axisymmetric node".into());
            }
        }
        let mut nodal_mass: BTreeMap<_, _> = nodes.keys().map(|&n| (n, 0.)).collect();
        let mut elements = Vec::new();
        let mut ids = BTreeSet::new();
        for part in [4, 5] {
            let material = if part == 4 {
                "/MAT/LAW49/4"
            } else {
                "/MAT/HYD_JCOOK/5"
            };
            let rho: f64 = number(
                cards[material][1]
                    .split_whitespace()
                    .next()
                    .ok_or("missing density")?,
            )?;
            for row in &cards[&format!("/QUAD/{part}")] {
                let v = row
                    .split_whitespace()
                    .map(number::<usize>)
                    .collect::<Result<Vec<_>, _>>()?;
                if v.len() != 5 || !ids.insert(v[0]) {
                    return Err("invalid element identity".into());
                }
                let connectivity: [usize; 4] = v[1..].try_into().map_err(|_| "invalid quad")?;
                if connectivity.iter().any(|n| !nodes.contains_key(n)) {
                    return Err("missing quad node".into());
                }
                let p = connectivity.map(|n| nodes[&n]);
                // Exact polygon first moment: integral r dA = sum (ri+rj)*cross/6.
                let signed_volume: f64 = (0..4)
                    .map(|i| {
                        let j = (i + 1) % 4;
                        (p[i][1] + p[j][1]) * (p[i][1] * p[j][2] - p[j][1] * p[i][2]) / 6.
                    })
                    .sum();
                let volume = signed_volume.abs();
                if volume <= 0. || !volume.is_finite() {
                    return Err("invalid ring volume".into());
                }
                for n in connectivity {
                    *nodal_mass.get_mut(&n).ok_or("missing mass node")? += rho * volume / 4.;
                }
                elements.push(Quad {
                    id: v[0],
                    part,
                    nodes: connectivity,
                    volume,
                });
            }
        }
        let mut material_boundaries = vec![];
        let mut grid_boundaries = vec![];
        for (key, rows) in &cards {
            let destination = if key.starts_with("/BCS/") {
                &mut material_boundaries
            } else if key.starts_with("/ALE/BCS/") {
                &mut grid_boundaries
            } else {
                continue;
            };
            let v: Vec<_> = rows[1].split_whitespace().collect();
            if v.len() != 4 {
                return Err("invalid boundary card".into());
            }
            let group_id = number(v[3])?;
            let members = group(&cards, group_id, &mut BTreeSet::new())?;
            if members.iter().any(|n| !nodes.contains_key(n)) {
                return Err("missing boundary node".into());
            }
            destination.push(Boundary {
                id: number(key.rsplit('/').next().ok_or("missing boundary ID")?)?,
                translation: flags(v[0])?,
                rotation: flags(v[1])?,
                skew: number(v[2])?,
                group: group_id,
                nodes: members.into_iter().collect(),
            });
        }
        let mut initial_velocity = BTreeMap::new();
        for key in ["/INIVEL/TRA/1", "/INIVEL/T+G/2"] {
            let row = &cards[key][1];
            let velocity = [
                number::<f64>(&row[..20])?,
                number(&row[20..40])?,
                number(&row[40..60])?,
            ];
            let group_id = number(&row[60..70])?;
            if number::<usize>(&row[70..])? != 0 {
                return Err("unsupported initial velocity frame".into());
            }
            for n in group(&cards, group_id, &mut BTreeSet::new())? {
                if !nodes.contains_key(&n) || initial_velocity.insert(n, velocity).is_some() {
                    return Err("conflicting initial velocity".into());
                }
            }
        }
        let observed_elements = cards["/TH/QUAD/3"]
            .iter()
            .skip(2)
            .map(|r| number::<usize>(&r[..10]))
            .collect::<Result<Vec<_>, _>>()?;
        if nodes.len() != 612
            || elements.len() != 500
            || initial_velocity.len() != nodes.len()
            || observed_elements.len() != 14
            || observed_elements.iter().any(|id| !ids.contains(id))
        {
            return Err("incomplete LAW49 model".into());
        }
        Ok(Self {
            nodes,
            elements,
            nodal_mass,
            initial_velocity,
            material_boundaries,
            grid_boundaries,
            observed_elements,
            cards,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_model_matches_independent_starter_mass() {
        let m = Model::original().unwrap();
        // Original starter reports mass per radian, not full revolution mass.
        assert!((m.nodal_mass.values().sum::<f64>() - 2.962759546253).abs() < 1e-12);
        assert_eq!(m.elements.iter().filter(|e| e.part == 4).count(), 250);
        assert_eq!(
            m.initial_velocity.values().filter(|v| v[2] == 0.).count(),
            12
        );
        assert_eq!(m.material_boundaries.len(), 7);
        assert_eq!(m.grid_boundaries.len(), 7);
        let material = m.material_boundaries.iter().find(|b| b.id == 6).unwrap();
        let grid = m.grid_boundaries.iter().find(|b| b.id == 6).unwrap();
        assert_eq!(material.nodes, grid.nodes);
        assert_eq!(material.rotation, [false; 3]);
        assert_eq!(grid.rotation, [false, true, true]);
    }

    #[test]
    fn altered_geometry_or_duration_is_rejected() {
        assert!(
            Model::from_sources(&STARTER.replace(".0227000006", ".0227000007"), ENGINE).is_err()
        );
        assert!(Model::from_sources(STARTER, &ENGINE.replace("71", "70")).is_err());
    }

    #[test]
    fn nested_groups_reject_cycles() {
        let cards = BTreeMap::from([("/GRNOD/GRNOD/1".into(), vec!["cycle".into(), "1".into()])]);
        assert!(group(&cards, 1, &mut BTreeSet::new()).is_err());
    }
}
