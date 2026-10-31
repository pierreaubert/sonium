//! Original contact topology, gravity, and kinematic boundary definitions.

// Rust guideline compliant 2026-02-21
use super::{Model, number};
use std::collections::BTreeSet;

#[derive(Debug, serde::Serialize)]
pub struct Facet {
    pub element: usize,
    pub nodes: Vec<usize>,
}
#[derive(Debug, serde::Serialize)]
pub struct Contact {
    pub id: usize,
    pub secondary: BTreeSet<usize>,
    pub facets: Vec<Facet>,
    pub friction: f64,
    pub minimum_gap: f64,
    pub stiffness_mode: usize,
    pub multi: usize,
    pub formulation: usize,
    /// Retains all original fields for subsequent force-law initialization.
    pub rows: Vec<String>,
}
#[derive(Debug, serde::Serialize)]
pub struct Boundary {
    pub id: usize,
    pub nodes: BTreeSet<usize>,
    pub fixed: [bool; 6],
}
#[derive(Debug, serde::Serialize)]
pub struct Conditions {
    pub contacts: Vec<Contact>,
    pub boundaries: Vec<Boundary>,
    pub gravity_nodes: BTreeSet<usize>,
    pub gravity_axis: usize,
    pub gravity_curve: Vec<[f64; 2]>,
    pub gravity_time_scale: f64,
    pub gravity_amplitude_scale: f64,
}

fn field<T: std::str::FromStr>(line: &str, start: usize, width: usize) -> Result<T, String> {
    let value = line
        .get(start..start + width)
        .ok_or("short condition row")?;
    number(if value.trim().is_empty() { "0" } else { value })
}

impl Model {
    /// Resolves every original contact surface, constraint, and gravity node.
    ///
    /// # Errors
    /// Rejects missing surfaces, non-global constraints, and unsupported surface cards.
    pub fn conditions(&self) -> Result<Conditions, String> {
        let mut contacts = Vec::new();
        for (key, rows) in self
            .cards
            .iter()
            .filter(|(k, _)| k.starts_with("/INTER/TYPE7/"))
        {
            let id = number(key.rsplit('/').next().ok_or("missing contact ID")?)?;
            let group: usize = field(&rows[1], 0, 10)?;
            let surface: usize = field(&rows[1], 10, 10)?;
            let secondary = self
                .groups
                .get(&group)
                .ok_or("missing contact group")?
                .clone();
            let all = format!("/SURF/PART/ALL/{surface}");
            let outer = format!("/SURF/PART/{surface}");
            let (surface_rows, include_internal) = if let Some(r) = self.cards.get(&all) {
                (r, true)
            } else {
                (
                    self.cards.get(&outer).ok_or("missing contact surface")?,
                    false,
                )
            };
            let parts = surface_rows
                .iter()
                .skip(1)
                .flat_map(|r| r.split_whitespace())
                .map(number::<usize>)
                .collect::<Result<BTreeSet<_>, _>>()?;
            let mut facets = Vec::new();
            for e in self.bricks.iter().filter(|e| parts.contains(&e.part)) {
                if !include_internal {
                    return Err("external-only brick surface needs face cancellation".into());
                }
                // Outward-oriented HEX8 faces, including internal faces for ALL.
                for face in [
                    [3, 2, 1, 0],
                    [4, 5, 6, 7],
                    [0, 1, 5, 4],
                    [1, 2, 6, 5],
                    [2, 3, 7, 6],
                    [3, 0, 4, 7],
                ] {
                    facets.push(Facet {
                        element: e.id,
                        nodes: face.map(|i| e.nodes[i]).to_vec(),
                    });
                }
            }
            for e in self
                .shells
                .iter()
                .chain(&self.triangles)
                .filter(|e| parts.contains(&e.part))
            {
                facets.push(Facet {
                    element: e.id,
                    nodes: e.nodes.clone(),
                });
            }
            if facets.is_empty() {
                return Err("empty contact surface".into());
            }
            contacts.push(Contact {
                id,
                secondary,
                facets,
                friction: field(&rows[4], 20, 20)?,
                minimum_gap: field(&rows[4], 40, 20)?,
                stiffness_mode: field(&rows[1], 20, 10)?,
                multi: field(&rows[1], 50, 10)?,
                formulation: field(&rows[6], 40, 10)?,
                rows: rows.clone(),
            });
        }
        let mut boundaries = Vec::new();
        for (key, rows) in self.cards.iter().filter(|(k, _)| k.starts_with("/BCS/")) {
            let v: Vec<_> = rows[1].split_whitespace().collect();
            if v.len() != 4 || v[0].len() != 3 || v[1].len() != 3 || number::<usize>(v[2])? != 0 {
                return Err("unsupported boundary".into());
            }
            let bits = format!("{}{}", v[0], v[1]);
            if bits.bytes().any(|b| b != b'0' && b != b'1') {
                return Err("invalid boundary mask".into());
            }
            boundaries.push(Boundary {
                id: number(key.rsplit('/').next().ok_or("missing boundary ID")?)?,
                nodes: self
                    .groups
                    .get(&number::<usize>(v[3])?)
                    .ok_or("missing boundary group")?
                    .clone(),
                fixed: std::array::from_fn(|i| bits.as_bytes()[i] == b'1'),
            });
        }
        let row = &self.cards["/GRAV/1"][1];
        let function: usize = field(row, 0, 10)?;
        let gravity_axis = match row.get(10..20).ok_or("missing gravity axis")?.trim() {
            "X" => 0,
            "Y" => 1,
            "Z" => 2,
            _ => return Err("invalid gravity axis".into()),
        };
        if field::<usize>(row, 20, 10)? != 0 || field::<usize>(row, 30, 10)? != 0 {
            return Err("unsupported gravity frame or sensor".into());
        }
        let group: usize = field(row, 40, 10)?;
        let gravity_nodes = self
            .groups
            .get(&group)
            .ok_or("missing gravity group")?
            .clone();
        let time_scale: f64 = field(row, 60, 20)?;
        let gravity_time_scale = if time_scale == 0. { 1. } else { time_scale };
        let gravity_amplitude_scale = field(row, 80, 20)?;
        let gravity_curve = self
            .cards
            .get(&format!("/FUNCT/{function}"))
            .ok_or("missing gravity function")?
            .iter()
            .skip(1)
            .map(|r| {
                let v = r
                    .split_whitespace()
                    .map(number::<f64>)
                    .collect::<Result<Vec<_>, _>>()?;
                v.try_into().map_err(|_| "invalid gravity sample".into())
            })
            .collect::<Result<Vec<[f64; 2]>, String>>()?;
        Ok(Conditions {
            contacts,
            boundaries,
            gravity_nodes,
            gravity_axis,
            gravity_curve,
            gravity_time_scale,
            gravity_amplitude_scale,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn original_contact_topology_and_loads_are_complete() {
        for case in [Case::Brick, Case::Shell] {
            let model = Model::original(case).unwrap();
            let c = model.conditions().unwrap();
            assert_eq!(c.contacts.len(), 3);
            assert_eq!(
                c.contacts
                    .iter()
                    .map(|x| x.facets.len())
                    .collect::<Vec<_>>(),
                vec![16800, 1440, 1]
            );
            assert_eq!(c.contacts[0].facets[0].nodes, vec![2217, 3579, 2218, 92]);
            assert_eq!(c.contacts[0].secondary.len(), 1436);
            assert_eq!(c.contacts[1].secondary, model.groups[&28]);
            assert_eq!(c.contacts[2].secondary, model.groups[&103]);
            assert_eq!(
                c.contacts.iter().map(|x| x.friction).collect::<Vec<_>>(),
                vec![0.4, 0.3, 0.3]
            );
            assert!(
                c.contacts
                    .iter()
                    .all(|x| x.minimum_gap == 1. && x.stiffness_mode == 4)
            );
            assert_eq!(
                c.contacts.iter().map(|x| x.formulation).collect::<Vec<_>>(),
                vec![2, 2, 0]
            );
            assert_eq!(c.gravity_nodes.len(), 1437);
            assert_eq!(c.gravity_axis, 1);
            assert_eq!(c.gravity_curve, vec![[0., -0.00981], [1., -0.00981]]);
            assert_eq!(c.gravity_time_scale, 1.);
            assert_eq!(c.gravity_amplitude_scale, 7.);
            assert_eq!(c.boundaries.len(), 2);
            let rigid = c.boundaries.iter().find(|x| x.id == 2).unwrap();
            assert_eq!(rigid.nodes, BTreeSet::from([6144]));
            assert_eq!(rigid.fixed, [true, false, true, true, true, true]);
            assert!(
                c.boundaries
                    .iter()
                    .find(|x| x.id == 10)
                    .unwrap()
                    .fixed
                    .into_iter()
                    .all(|x| x)
            );
        }
    }
}
