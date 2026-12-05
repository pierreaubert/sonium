//! Complete original axisymmetric ACTIV mesh, mass and boundary admission.
//!
//! All material, interface, sensor and property cards are retained. This module
//! does not claim to execute the coupled impact transient.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
const ROOT_STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/HYPE_0000.rad"
);
const GEOMETRY: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/HYPED0B"
);
const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/HYPE_0001.rad"
);
const DIAGNOSTICS: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/qadiags.inc"
);
pub const END: f64 = 1.017;
#[derive(Debug, serde::Serialize)]
pub struct Quad {
    pub id: usize,
    pub part: usize,
    pub nodes: [usize; 4],
    pub volume_per_radian: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub quads: Vec<Quad>,
    pub nodal_mass: BTreeMap<usize, f64>,
    pub part_mass: BTreeMap<usize, f64>,
    pub initial_velocity: BTreeMap<usize, [f64; 2]>,
    /// Radial Y and axial Z constraints; X is absent from the axisymmetric model.
    pub fixed: BTreeSet<(usize, usize)>,
    pub free_dofs: Vec<(usize, usize)>,
    pub cards: BTreeMap<String, Vec<String>>,
    pub engine_cards: BTreeMap<String, Vec<String>>,
}
fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("invalid ACTIV field {s:?}"))
}
fn parse(cards: &mut BTreeMap<String, Vec<String>>, source: &str) -> Result<(), String> {
    let mut key = String::new();
    for line in source.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if line.starts_with('/') {
            key = line.trim().to_owned();
            if cards.insert(key.clone(), Vec::new()).is_some() {
                return Err(format!("duplicate ACTIV card {key}"));
            }
        } else {
            cards
                .get_mut(&key)
                .ok_or("data before ACTIV card")?
                .push(line.to_owned());
        }
    }
    Ok(())
}
impl Model {
    /// Loads the full original mesh and all source controls with hash checks.
    ///
    /// # Errors
    /// Rejects altered inputs, invalid geometry, missing groups or conflicting BCs.
    pub fn original() -> Result<Self, String> {
        for (source, hash) in [
            (
                ROOT_STARTER,
                "efb1b1e1dbf9cf2e4a9f4d3df878eea9109005a65fdd8b12b8e3d53d76ca2a38",
            ),
            (
                GEOMETRY,
                "bee043b9dd3d58bf7cc3db902cc01aa40671972d5e9e1befffeb95d07529d11b",
            ),
            (
                ENGINE,
                "c99059026e71a6110869ab18366739f2432a86606c03b8eed4ee9a4b1883627f",
            ),
            (
                DIAGNOSTICS,
                "e983679ccc6394dae8d65ea6ee9aa26534addf3792af11db4bfe2232ff36074b",
            ),
        ] {
            if format!("{:x}", Sha256::digest(source.as_bytes())) != hash {
                return Err("original ACTIV source hash mismatch".into());
            }
        }
        let mut cards = BTreeMap::new();
        parse(&mut cards, ROOT_STARTER)?;
        parse(&mut cards, GEOMETRY)?;
        parse(&mut cards, DIAGNOSTICS)?;
        let mut engine_cards = BTreeMap::new();
        parse(&mut engine_cards, ENGINE)?;
        if number::<f64>(&engine_cards["/RUN/HYPE/1"][0])? != END {
            return Err("original ACTIV duration changed".into());
        }
        let mut nodes = BTreeMap::new();
        for row in &cards["/NODE"] {
            let id = number::<usize>(row.get(..10).ok_or("short node row")?)?;
            let p = [
                number::<f64>(row.get(10..30).ok_or("short node x")?)?,
                number(row.get(30..50).ok_or("short node y")?)?,
                number(row.get(50..).ok_or("short node z")?)?,
            ];
            if p[0] != 0.
                || p[1] < -1e-7
                || p.iter().any(|v| !v.is_finite())
                || nodes.insert(id, p).is_some()
            {
                return Err("invalid axisymmetric ACTIV node".into());
            }
        }
        let mut nodal_mass: BTreeMap<_, _> = nodes.keys().map(|&n| (n, 0.)).collect();
        let mut quads = Vec::new();
        let mut ids = BTreeSet::new();
        let mut part_mass = BTreeMap::new();
        for part in [1, 2, 3] {
            let rho = number::<f64>(
                cards[&format!("/MAT/HYD_JCOOK/{part}")][1]
                    .split_whitespace()
                    .next()
                    .ok_or("missing density")?,
            )?;
            let mut mass = 0.;
            for row in &cards[&format!("/QUAD/{part}")] {
                let values: Vec<usize> = row
                    .split_whitespace()
                    .map(number)
                    .collect::<Result<_, _>>()?;
                if values.len() != 5 || !ids.insert(values[0]) {
                    return Err("invalid ACTIV quad identity".into());
                }
                let connectivity: [usize; 4] =
                    values[1..].try_into().map_err(|_| "invalid quad nodes")?;
                if connectivity.iter().any(|n| !nodes.contains_key(n)) {
                    return Err("missing ACTIV quad node".into());
                }
                let p = connectivity.map(|n| nodes[&n]);
                let volume: f64 = (0..4)
                    .map(|i| {
                        let j = (i + 1) % 4;
                        (p[i][1] + p[j][1]) * (p[i][1] * p[j][2] - p[j][1] * p[i][2]) / 6.
                    })
                    .sum();
                if !volume.is_finite() || volume <= 0. {
                    return Err("inverted or collapsed ACTIV quad".into());
                }
                // Original QMASI2 assigns one quarter of rho*VOL to each node.
                for n in connectivity {
                    *nodal_mass.get_mut(&n).ok_or("missing mass node")? += rho * volume / 4.;
                }
                mass += rho * volume;
                quads.push(Quad {
                    id: values[0],
                    part,
                    nodes: connectivity,
                    volume_per_radian: volume,
                });
            }
            part_mass.insert(part, mass);
        }
        let group = |id: usize| -> Result<Vec<usize>, String> {
            cards
                .get(&format!("/GRNOD/NODE/{id}"))
                .ok_or("missing direct node group")?
                .iter()
                .skip(1)
                .flat_map(|r| r.split_whitespace())
                .map(number)
                .collect()
        };
        let mut fixed = BTreeSet::new();
        for id in [1, 2] {
            let fields: Vec<_> = cards[&format!("/BCS/{id}")][1].split_whitespace().collect();
            if fields.len() != 4 || fields[0].len() != 3 || fields[1] != "000" || fields[2] != "0" {
                return Err("unsupported original ACTIV boundary".into());
            }
            for n in group(number(fields[3])?)? {
                if !nodes.contains_key(&n) {
                    return Err("missing constrained node".into());
                }
                for d in 0..2 {
                    match fields[0].as_bytes()[d + 1] {
                        b'1' => {
                            fixed.insert((n, d));
                        }
                        b'0' => {}
                        _ => return Err("invalid boundary mask".into()),
                    }
                }
            }
        }
        // Seven original axis nodes carry radius -1e-7 from mesh rounding.
        // Preserve those coordinates (and their mass contribution), but require
        // their original radial constraints instead of moving the mesh.
        if nodes
            .iter()
            .any(|(&n, p)| p[1] < 0. && !fixed.contains(&(n, 0)))
        {
            return Err("unconstrained negative-radius ACTIV node".into());
        }
        let mut initial_velocity: BTreeMap<_, _> = nodes.keys().map(|&n| (n, [0.; 2])).collect();
        let initial: Vec<_> = cards["/INIVEL/TRA/1"][1].split_whitespace().collect();
        if initial.len() != 5 || number::<f64>(initial[0])? != 0. || initial[4] != "0" {
            return Err("unsupported initial velocity".into());
        }
        let v = [number(initial[1])?, number(initial[2])?];
        for n in group(number(initial[3])?)? {
            for d in 0..2 {
                if fixed.contains(&(n, d)) && v[d] != 0. {
                    return Err("initial velocity violates boundary".into());
                }
            }
            *initial_velocity
                .get_mut(&n)
                .ok_or("missing initial velocity node")? = v;
        }
        let free_dofs = nodes
            .keys()
            .flat_map(|&n| [(n, 0), (n, 1)])
            .filter(|pair| !fixed.contains(pair))
            .collect();
        if nodes.len() != 1144
            || quads.len() != 1020
            || nodal_mass.values().any(|m| *m <= 0. || !m.is_finite())
        {
            return Err("incomplete ACTIV spatial model".into());
        }
        Ok(Self {
            nodes,
            quads,
            nodal_mass,
            part_mass,
            initial_velocity,
            fixed,
            free_dofs,
            cards,
            engine_cards,
        })
    }
    pub fn initial_kinetic_energy(&self) -> f64 {
        self.nodal_mass
            .iter()
            .map(|(n, m)| 0.5 * m * self.initial_velocity[n].iter().map(|v| v * v).sum::<f64>())
            .sum()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_original_mass_center_and_initial_energy_match_starter() {
        let m = Model::original().unwrap();
        let mass: f64 = m.nodal_mass.values().sum();
        assert!((mass - 87.80481195761).abs() < 2e-10);
        let center: [f64; 3] = std::array::from_fn(|d| {
            m.nodal_mass
                .iter()
                .map(|(n, w)| w * m.nodes[n][d])
                .sum::<f64>()
                / mass
        });
        for (a, b) in center
            .into_iter()
            .zip([0., 2.586370374795, -1.649253045582])
        {
            assert!((a - b).abs() < 1e-11);
        }
        assert_eq!(m.free_dofs.len(), 2183);
        assert!(
            (m.initial_kinetic_energy() - 0.5 * m.part_mass[&3] * 0.25_f64.powi(2)).abs() < 1e-14
        );
        assert_eq!(
            m.quads
                .iter()
                .filter(|e| [904, 909, 914].contains(&e.id))
                .count(),
            3
        );
    }
}
