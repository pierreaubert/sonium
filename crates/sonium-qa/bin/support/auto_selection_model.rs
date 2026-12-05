//! Initializes the complete original AMS automatic-selection physical model.
//!
//! Only pinned physical cards drive initialization. Declared orphan nodes remain
//! present, with zero physical inertia; rigid masters carry separate aggregate
//! masses to avoid double-counting their members. Force evolution is separate.

// Rust guideline compliant 2026-10-09
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::shell::fabric_mass::{FabricShellMass, QuadInertia};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/original_starter.rad"
);
pub(crate) const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/original_engine.rad"
);
const STARTER_SHA: &str = "f4c964496dfc979e779ef8dd82e53d41682e5b30d6e2a4639299941e17ab978c";
const ENGINE_SHA: &str = "9f56b5bec59917e6e09a4f1b9a5612385d4a91c1311745f920b5179cbec41b53";
type Vector = [f64; 3];
type Cards<'a> = BTreeMap<&'a str, Vec<&'a str>>;

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Node {
    pub(crate) position: Vector,
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Shell {
    pub(crate) id: i64,
    pub(crate) part: i64,
    pub(crate) nodes: [i64; 4],
    pub(crate) area: f64,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Spring {
    pub(crate) id: i64,
    pub(crate) nodes: [i64; 2],
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Grip {
    pub(crate) master: i64,
    pub(crate) members: BTreeSet<i64>,
    pub(crate) center: Vector,
    pub(crate) mass: f64,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Tie {
    pub(crate) id: i64,
    pub(crate) secondaries: BTreeSet<i64>,
    pub(crate) masters: Vec<i64>,
    pub(crate) formulation: i32,
}
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Model {
    pub(crate) nodes: BTreeMap<i64, Node>,
    /// Source card/group order, including the fourteen part12 patch elements.
    pub(crate) shells: Vec<Shell>,
    pub(crate) springs: Vec<Spring>,
    pub(crate) grips: BTreeMap<i64, Grip>,
    pub(crate) ties: [Tie; 2],
    pub(crate) contact_masters: Vec<i64>,
    pub(crate) contact_secondaries: BTreeSet<i64>,
    pub(crate) fixed: BTreeSet<(i64, usize)>,
    pub(crate) driven: BTreeSet<i64>,
    pub(crate) functions: BTreeMap<i64, Vec<[f64; 2]>>,
    pub(crate) spring_property: Vec<Vec<f64>>,
    pub(crate) density: f64,
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) hardening: [f64; 3],
    pub(crate) thickness: f64,
    pub(crate) formulation: i32,
    pub(crate) thickness_points: usize,
    pub(crate) end: f64,
}

fn cards(input: &str) -> Result<Cards<'_>, String> {
    let mut result = BTreeMap::new();
    let mut active = "";
    for line in input.lines().map(str::trim) {
        if line.is_empty() || line.starts_with(['#', '$']) {
            continue;
        }
        if line.starts_with('/') {
            active = line;
            if result.insert(line, Vec::new()).is_some() {
                return Err("duplicate automatic-selection card".into());
            }
        } else {
            result
                .get_mut(active)
                .ok_or("data before automatic-selection card")?
                .push(line);
        }
    }
    Ok(result)
}
fn get<'a>(cards: &'a Cards<'a>, key: &str) -> Result<&'a [&'a str], String> {
    cards
        .get(key)
        .map(Vec::as_slice)
        .ok_or_else(|| format!("missing original {key}"))
}
fn numbers(line: &str) -> Result<Vec<f64>, String> {
    line.split_whitespace()
        .map(|x| x.parse::<f64>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .and_then(|v| {
            if v.iter().any(|x| !x.is_finite()) {
                Err("nonfinite automatic-selection scalar".into())
            } else {
                Ok(v)
            }
        })
}
fn ids(line: &str) -> Result<Vec<i64>, String> {
    line.split_whitespace()
        .map(|x| {
            x.parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())
        })
        .collect()
}
fn group(cards: &Cards<'_>, key: &str) -> Result<BTreeSet<i64>, String> {
    get(cards, key)?
        .iter()
        .skip(1)
        .flat_map(|l| l.split_whitespace())
        .map(|x| {
            x.parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())
        })
        .collect()
}
fn area(p: [Vector; 4]) -> Result<f64, String> {
    let a: Vector = std::array::from_fn(|i| p[2][i] - p[0][i]);
    let b: Vector = std::array::from_fn(|i| p[3][i] - p[1][i]);
    let n = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let value = 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if !value.is_finite() || value <= 0. {
        Err("degenerate original selection shell".into())
    } else {
        Ok(value)
    }
}

impl Model {
    /// Initializes every declared node, shell, spring, grip and interface group.
    ///
    /// # Errors
    /// Rejects changed original cards, unsupported property shapes, invalid
    /// connectivity/geometry or incomplete original physical coverage.
    pub(crate) fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE)
    }
    pub(crate) fn from_decks(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes())) != STARTER_SHA
            || format!("{:x}", Sha256::digest(engine.as_bytes())) != ENGINE_SHA
        {
            return Err("changed original automatic-selection physical cards".into());
        }
        let c = cards(starter)?;
        let e = cards(engine)?;
        let material = get(&c, "/MAT/PLAS_JOHNS/1")?;
        let density = numbers(material[1])?[0];
        let elastic = numbers(material[2])?;
        let law = numbers(material[3])?;
        let property = get(&c, "/PROP/SHELL/1")?;
        let shell_flags = numbers(property[1])?;
        let integration = numbers(property[3])?;
        let thickness = integration[2];
        if shell_flags[0] != 24.
            || integration[0] != 5.
            || integration.len() != 6
            || integration[4..] != [1., 1.]
            || numbers(get(&c, "/RANDOM")?[0])? != [0.]
        {
            return Err("unsupported original automatic-selection shell controls".into());
        }
        let mut nodes = BTreeMap::new();
        for line in get(&c, "/NODE")? {
            let mut values = line.split_whitespace();
            let id = values
                .next()
                .ok_or("missing node ID")?
                .parse::<i64>()
                .map_err(|e| e.to_string())?;
            let xyz = values
                .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let position: Vector = xyz
                .try_into()
                .map_err(|_| "invalid original node coordinates")?;
            if position.iter().any(|x| !x.is_finite())
                || nodes
                    .insert(
                        id,
                        Node {
                            position,
                            mass: 0.,
                            inertia: 0.,
                        },
                    )
                    .is_some()
            {
                return Err("invalid or duplicate automatic-selection node".into());
            }
        }
        let mut shells = Vec::new();
        let mut seen = BTreeSet::new();
        for part in [9, 10, 12] {
            for line in get(&c, &format!("/SHELL/{part}"))? {
                let row: [i64; 6] = ids(line)?
                    .try_into()
                    .map_err(|_| "invalid original shell")?;
                if row[5] != 0 {
                    return Err("unsupported original shell trailing flag".into());
                }
                let connectivity = [row[1], row[2], row[3], row[4]];
                if !seen.insert(row[0]) || connectivity.iter().any(|n| !nodes.contains_key(n)) {
                    return Err("duplicate shell or unknown physical corner".into());
                }
                let area = area(connectivity.map(|id| nodes[&id].position))?;
                // CINMAS selects divisor12 for this IHBE>=11 family.
                let mass =
                    FabricShellMass::quadrilateral(area, density, thickness, QuadInertia::Batoz)?;
                for (i, n) in connectivity.iter().enumerate() {
                    let node = nodes.get_mut(n).ok_or("unknown shell corner")?;
                    node.mass += mass.mass[i];
                    node.inertia += mass.inertia[i];
                }
                shells.push(Shell {
                    id: row[0],
                    part,
                    nodes: connectivity,
                    area,
                });
            }
        }
        let spring_property = get(&c, "/PROP/SPR_BEAM/2")?
            .iter()
            .skip(1)
            .map(|l| numbers(l))
            .collect::<Result<Vec<_>, _>>()?;
        let mut springs = Vec::new();
        for line in get(&c, "/SPRING/11")? {
            let row: [i64; 3] = ids(line)?
                .try_into()
                .map_err(|_| "invalid original spring")?;
            if !seen.insert(row[0]) {
                return Err("duplicate automatic-selection element".into());
            }
            for id in &row[1..] {
                let node = nodes.get_mut(id).ok_or("unknown spring endpoint")?;
                node.mass += 0.5 * spring_property[0][0];
                node.inertia += 0.5 * spring_property[0][1];
            }
            springs.push(Spring {
                id: row[0],
                nodes: [row[1], row[2]],
            });
        }
        let mut grips = BTreeMap::new();
        for (id, master, gid) in [(5, 789, 20), (6, 790, 21)] {
            let members = group(&c, &format!("/GRNOD/NODE/{gid}"))?;
            if members.len() != 8
                || members.contains(&master)
                || !nodes.contains_key(&master)
                || members.iter().any(|n| !nodes.contains_key(n))
            {
                return Err("invalid original rigid-grip membership".into());
            }
            let mass: f64 = members.iter().map(|n| nodes[n].mass).sum();
            if mass <= 0. {
                return Err("massless original rigid grip".into());
            }
            let center = std::array::from_fn(|i| {
                members
                    .iter()
                    .map(|n| nodes[n].mass * nodes[n].position[i])
                    .sum::<f64>()
                    / mass
            });
            nodes
                .get_mut(&master)
                .ok_or("unknown grip master")?
                .position = center;
            grips.insert(
                id,
                Grip {
                    master,
                    members,
                    center,
                    mass,
                },
            );
        }
        let mut fixed = BTreeSet::new();
        for id in [5, 6] {
            let row = get(&c, &format!("/BCS/{id}"))?[1]
                .split_whitespace()
                .collect::<Vec<_>>();
            let group_id = row[3].parse::<i64>().map_err(|e| e.to_string())?;
            for (block, code) in row[..2].iter().enumerate() {
                if code.len() != 3 {
                    return Err("invalid original constraint code".into());
                }
                for (axis, flag) in code.bytes().enumerate() {
                    if flag == b'1' {
                        for n in group(&c, &format!("/GRNOD/NODE/{group_id}"))? {
                            fixed.insert((n, 3 * block + axis));
                        }
                    }
                }
            }
        }
        let driven = group(&c, "/GRNOD/NODE/3")?;
        let masters = |key: &str| -> Result<Vec<i64>, String> {
            let parts = group(&c, key)?;
            Ok(shells
                .iter()
                .filter(|q| parts.contains(&q.part))
                .map(|q| q.id)
                .collect())
        };
        let contact_masters = masters("/SURF/PART/17")?;
        let selected: BTreeSet<_> = contact_masters.iter().copied().collect();
        let contact_secondaries = shells
            .iter()
            .filter(|q| selected.contains(&q.id))
            .flat_map(|q| q.nodes)
            .collect();
        let ties = [
            Tie {
                id: 6,
                secondaries: group(&c, "/GRNOD/NODE/23")?,
                masters: masters("/SURF/PART/31")?,
                formulation: 28,
            },
            Tie {
                id: 7,
                secondaries: group(&c, "/GRNOD/NODE/24")?,
                masters: masters("/SURF/PART/32")?,
                formulation: 28,
            },
        ];
        let mut functions = BTreeMap::new();
        for id in [1, 2, 3] {
            let values = get(&c, &format!("/FUNCT/{id}"))?
                .iter()
                .skip(1)
                .map(|l| {
                    numbers(l)?
                        .try_into()
                        .map_err(|_| "invalid original function point".into())
                })
                .collect::<Result<Vec<[f64; 2]>, String>>()?;
            if values.len() < 2 || values.windows(2).any(|w| w[1][0] <= w[0][0]) {
                return Err("invalid original loading/function curve".into());
            }
            functions.insert(id, values);
        }
        let end = numbers(get(&e, "/RUN/tstpeel_28/1")?[0])?[0];
        if nodes.len() != 786
            || shells.len() != 322
            || springs.len() != 7
            || fixed.len() != 11
            || driven != BTreeSet::from([790])
            || end != 0.015
            || ties
                .iter()
                .any(|t| t.secondaries.len() != 7 || t.masters.len() != 154)
        {
            return Err("incomplete original automatic-selection scope".into());
        }
        Ok(Self {
            nodes,
            shells,
            springs,
            grips,
            ties,
            contact_masters,
            contact_secondaries,
            fixed,
            driven,
            functions,
            spring_property,
            density,
            young: elastic[0],
            poisson: elastic[1],
            hardening: [law[0], law[1], law[2]],
            thickness,
            formulation: 24,
            thickness_points: 5,
            end,
        })
    }
}
