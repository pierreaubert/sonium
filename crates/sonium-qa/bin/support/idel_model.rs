//! Original IDEL7=2 mesh, shell inertia and rigid-plate initial conditions.
//!
//! Reads only pinned physical cards. The original test configuration executes
//! engine stage 1 through 0.05; the supplied stage-2 file is not part of that
//! test. This initializer alone establishes no transient or parity qualification.

// Rust guideline compliant 2026-10-09
#[path = "cforc_geometry.rs"]
pub(crate) mod quad;
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::{
    nonlinear_solid::HexExplicitGeom,
    shell::fabric_mass::{FabricShellMass, QuadInertia},
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const STARTER: &str = include_str!("../../decks/idel_original/IDEL8_0000.rad");
const ENGINE: &str = include_str!("../../decks/idel_original/IDEL8_0001.rad");
const CONFIG: &str = include_str!("../../decks/idel_original/test_files.json");
const STARTER_SHA: &str = "09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48";
const ENGINE_SHA: &str = "be29e17d343154c233883b9b1befab34db9a9ac340acfb9811e54bc1e8976257";

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) position: [f64; 3],
    pub(crate) mass: f64,
    /// CBILAN/C3BILAN section-report weights; triangles use equal thirds.
    pub(crate) reporting_mass: f64,
    pub(crate) inertia: f64,
    pub(crate) velocity: [f64; 3],
}

#[derive(Debug, Clone)]
pub(crate) struct Element<const N: usize> {
    pub(crate) id: usize,
    pub(crate) nodes: [usize; N],
}

#[derive(Debug)]
pub(crate) struct Plate {
    pub(crate) master: usize,
    pub(crate) secondary: BTreeSet<usize>,
    pub(crate) center: [f64; 3],
    pub(crate) mass: f64,
    pub(crate) inertia: [[f64; 3]; 3],
}

#[derive(Debug)]
pub(crate) struct Model {
    pub(crate) nodes: BTreeMap<usize, Node>,
    pub(crate) bricks: Vec<Element<8>>,
    pub(crate) quads: Vec<Element<4>>,
    pub(crate) triangles: Vec<Element<3>>,
    pub(crate) plate: Plate,
    pub(crate) end: f64,
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse()
        .map_err(|_| format!("invalid IDEL physical field {s}"))
}

fn elements<const N: usize>(rows: &[&str]) -> Result<Vec<Element<N>>, String> {
    rows.iter()
        .map(|row| {
            let fields = row
                .split_whitespace()
                .map(number::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            if fields.len() < N + 1 {
                return Err("incomplete IDEL element connectivity".into());
            }
            Ok(Element {
                id: fields[0],
                nodes: std::array::from_fn(|i| fields[i + 1]),
            })
        })
        .collect()
}

impl Model {
    /// Initializes the original physical mesh and unconstrained mass contributions.
    ///
    /// The plate retains original corner masses for physical accounting; its
    /// massless master is placed at the independently computed center of mass.
    ///
    /// # Errors
    /// Rejects changed inputs, malformed cards, invalid geometry or incomplete topology.
    pub(crate) fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE)
    }

    pub(crate) fn from_decks(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes())) != STARTER_SHA
            || format!("{:x}", Sha256::digest(engine.as_bytes())) != ENGINE_SHA
        {
            return Err("original IDEL physical input identity changed".into());
        }
        let config: serde_json::Value = serde_json::from_str(CONFIG).map_err(|e| e.to_string())?;
        if config["engines"] != serde_json::json!(["IDEL8_0001.rad"]) {
            return Err("original IDEL executed-stage scope changed".into());
        }
        let mut cards = BTreeMap::<&str, Vec<&str>>::new();
        let mut active = None;
        for line in starter.lines().map(str::trim) {
            if line.is_empty() || line.starts_with(['#', '$']) {
                continue;
            }
            if line.starts_with('/') {
                if cards.insert(line, Vec::new()).is_some() {
                    return Err("repeated IDEL card".into());
                }
                active = Some(line);
            } else if let Some(key) = active {
                cards.get_mut(key).ok_or("missing IDEL card")?.push(line);
            }
        }
        let rows = |key| {
            cards
                .get(key)
                .ok_or_else(|| format!("missing original IDEL card {key}"))
        };
        let mut nodes = BTreeMap::new();
        for row in rows("/NODE")? {
            let v: Vec<_> = row.split_whitespace().collect();
            if v.len() != 4 {
                return Err("invalid IDEL node".into());
            }
            let node = Node {
                position: [number(v[1])?, number(v[2])?, number(v[3])?],
                mass: 0.,
                reporting_mass: 0.,
                inertia: 0.,
                velocity: [0.; 3],
            };
            if nodes.insert(number::<usize>(v[0])?, node).is_some() {
                return Err("duplicate IDEL node".into());
            }
        }
        let bricks = elements::<8>(rows("/BRICK/1")?)?;
        let quads = elements::<4>(rows("/SHELL/2")?)?;
        let triangles = elements::<3>(rows("/SH3N/2")?)?;
        if nodes.len() != 450 || bricks.len() != 24 || quads.len() != 350 || triangles.len() != 8 {
            return Err("original IDEL physical mesh coverage changed".into());
        }
        let mut seen = BTreeSet::new();
        let mut plate_nodes = BTreeSet::new();
        for element in &bricks {
            if !seen.insert(element.id) {
                return Err("duplicate IDEL element".into());
            }
            let corners = element.nodes.map(|id| nodes.get(&id).map(|n| n.position));
            let corners = corners
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or("unknown IDEL brick node")?;
            let geometry = HexExplicitGeom::new(corners.try_into().map_err(|_| "brick arity")?)
                .map_err(|e| e.to_string())?;
            // Original LAW1 density; all 24 bricks belong to the active rigid plate.
            for id in element.nodes {
                nodes.get_mut(&id).ok_or("unknown brick node")?.mass += 1e-9 * geometry.volume / 8.;
                plate_nodes.insert(id);
            }
        }
        for element in &quads {
            if !seen.insert(element.id) {
                return Err("duplicate IDEL element".into());
            }
            let mut corners = [[0.; 3]; 4];
            for (slot, id) in element.nodes.iter().enumerate() {
                corners[slot] = nodes.get(id).ok_or("unknown quad node")?.position;
            }
            let area = quad::Geometry::from_current(corners)?.area;
            let m = FabricShellMass::quadrilateral(area, 3e-10, 3., QuadInertia::Ordinary)?;
            for (slot, id) in element.nodes.iter().enumerate() {
                let node = nodes.get_mut(id).ok_or("unknown shell node")?;
                node.mass += m.mass[slot];
                node.reporting_mass += m.mass[slot];
                node.inertia += m.inertia[slot];
            }
        }
        for element in &triangles {
            if !seen.insert(element.id) {
                return Err("duplicate IDEL element".into());
            }
            let mut corners = [[0.; 3]; 3];
            for (slot, id) in element.nodes.iter().enumerate() {
                corners[slot] = nodes.get(id).ok_or("unknown triangle node")?.position;
            }
            let m = FabricShellMass::triangle(corners, 3e-10, 3.)?;
            let reporting_mass = m.mass.iter().sum::<f64>() / 3.;
            for (slot, id) in element.nodes.iter().enumerate() {
                let node = nodes.get_mut(id).ok_or("unknown triangle node")?;
                node.mass += m.mass[slot];
                node.reporting_mass += reporting_mass;
                node.inertia += m.inertia[slot];
            }
        }
        let declared: BTreeSet<usize> = rows("/GRNOD/NODE/4")?
            .iter()
            .skip(1)
            .flat_map(|r| r.split_whitespace())
            .map(number)
            .collect::<Result<_, _>>()?;
        if declared != plate_nodes || declared.len() != 70 {
            return Err("rigid plate membership differs from solid nodes".into());
        }
        let mass: f64 = declared.iter().map(|id| nodes[id].mass).sum();
        let center: [f64; 3] = std::array::from_fn(|axis| {
            declared
                .iter()
                .map(|id| nodes[id].mass * nodes[id].position[axis])
                .sum::<f64>()
                / mass
        });
        let mut inertia = [[0.; 3]; 3];
        for id in &declared {
            let node = nodes.get_mut(id).ok_or("missing plate node")?;
            let r: [f64; 3] = std::array::from_fn(|i| node.position[i] - center[i]);
            let r2 = r.iter().map(|x| x * x).sum::<f64>();
            for i in 0..3 {
                for j in 0..3 {
                    inertia[i][j] += node.mass * (if i == j { r2 } else { 0. } - r[i] * r[j]);
                }
            }
            node.velocity = [1000., 0., 0.];
        }
        let master = nodes.get_mut(&450).ok_or("missing rigid master")?;
        if master.mass != 0. {
            return Err("original rigid master must have no uncondensed physical mass".into());
        }
        master.position = center;
        master.velocity = [1000., 0., 0.];
        Ok(Self {
            nodes,
            bricks,
            quads,
            triangles,
            plate: Plate {
                master: 450,
                secondary: declared,
                center,
                mass,
                inertia,
            },
            end: 0.05,
        })
    }
}
