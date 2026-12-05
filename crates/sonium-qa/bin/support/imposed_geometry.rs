//! Complete original final-geometry displacement fixture and prescribed trajectory.
//!
//! Both spatial shell meshes and every original target are retained. This module
//! admits the model; it does not claim transient FEM or mass-scaling parity.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;
use std::collections::{BTreeMap, BTreeSet};

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/IMPOSED/IMPDISP_FGEO/original_engine.rad"
);
pub const END: f64 = 25.;
pub const DENSITY: f64 = 7.8e-6;
pub const YOUNG: f64 = 210.;
pub const POISSON: f64 = 0.3;

#[derive(Debug, serde::Serialize)]
pub struct Shell {
    pub id: usize,
    pub part: usize,
    /// Original node identifiers, including gaps in numbering.
    pub nodes: [usize; 4],
    pub area: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub shells: Vec<Shell>,
    /// Physical translational mass before the original dynamic mass scaling.
    pub physical_mass: BTreeMap<usize, f64>,
    pub target: BTreeMap<usize, [f64; 3]>,
    /// Original table after the /MOVE_FUNCT abscissa multiplier of twenty.
    pub curve: Vec<[f64; 2]>,
    pub observed_nodes: Vec<usize>,
    pub cards: BTreeMap<String, Vec<String>>,
}

fn number<T: std::str::FromStr>(field: &str) -> Result<T, String> {
    field
        .trim()
        .parse()
        .map_err(|_| format!("invalid original field {field}"))
}

impl Model {
    /// Loads both full meshes and all hash-pinned boundary data.
    ///
    /// # Errors
    /// Rejects altered input, duplicate identifiers, missing nodes, or bad geometry.
    pub fn original() -> Result<Self, String> {
        Self::from_sources(STARTER, ENGINE)
    }

    /// Parses the original decks without substituting material or boundary data.
    ///
    /// # Errors
    /// Rejects altered input and inconsistent original topology.
    pub fn from_sources(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes()))
            != "ad841cab2870a1df0418df09dc35a6ee8aca732a682769aa513151c39b24b50d"
            || format!("{:x}", Sha256::digest(engine.as_bytes()))
                != "e4f6873eb903ac7f059814d62130fd891b272398103564df05ed6ed804813f66"
        {
            return Err("original final-geometry deck identity mismatch".into());
        }
        let mut cards = BTreeMap::<String, Vec<String>>::new();
        let mut key = String::new();
        for line in starter.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('/') {
                key = line.trim().to_owned();
                if cards.insert(key.clone(), Vec::new()).is_some() {
                    return Err("duplicate original card".into());
                }
            } else if let Some(rows) = cards.get_mut(&key) {
                // Preserve leading columns for adjacent fixed-width real fields.
                rows.push(line.to_owned());
            }
        }
        let mut nodes = BTreeMap::new();
        for row in &cards["/NODE"] {
            let id = number::<usize>(&row[..10])?;
            let point = [
                number::<f64>(&row[10..30])?,
                number(&row[30..50])?,
                number(&row[50..])?,
            ];
            if !point.iter().all(|v| v.is_finite()) || nodes.insert(id, point).is_some() {
                return Err("invalid or repeated original node".into());
            }
        }
        let mut physical_mass: BTreeMap<_, _> = nodes.keys().map(|&n| (n, 0.)).collect();
        let mut shells = Vec::new();
        let mut ids = BTreeSet::new();
        for part in [1, 2] {
            for row in &cards[&format!("/SHELL/{part}")] {
                let fields = row
                    .split_whitespace()
                    .map(number::<usize>)
                    .collect::<Result<Vec<_>, _>>()?;
                if fields.len() != 5 || !ids.insert(fields[0]) {
                    return Err("invalid original shell identity".into());
                }
                let connectivity: [usize; 4] = fields[1..].try_into().unwrap();
                if connectivity.iter().any(|n| !nodes.contains_key(n)) {
                    return Err("missing original shell node".into());
                }
                let geom = Q4CrashGeom::from_corners(connectivity.map(|n| nodes[&n]), 1.)
                    .map_err(|e| e.to_string())?;
                for n in connectivity {
                    *physical_mass.get_mut(&n).unwrap() += DENSITY * geom.area / 4.;
                }
                shells.push(Shell {
                    id: fields[0],
                    part,
                    nodes: connectivity,
                    area: geom.area,
                });
            }
        }
        let mut target = BTreeMap::new();
        for id in [10, 11] {
            let rows = &cards[&format!("/IMPDISP/FGEO/{id}")];
            for row in &rows[3..] {
                let v: Vec<_> = row.split_whitespace().collect();
                if v.len() != 4 {
                    return Err("invalid final geometry row".into());
                }
                let n = number(v[0])?;
                let point = [number::<f64>(v[1])?, number(v[2])?, number(v[3])?];
                if !nodes.contains_key(&n) || target.insert(n, point).is_some() {
                    return Err("invalid or repeated final-geometry constraint".into());
                }
            }
        }
        let mut curve = Vec::new();
        for row in &cards["/FUNCT/1"][1..] {
            curve.push([20. * number::<f64>(&row[..20])?, number(&row[20..])?]);
        }
        if curve.len() != 82 || !curve.windows(2).all(|w| w[0][0] < w[1][0]) {
            return Err("original motion curve mismatch".into());
        }
        let observed_nodes = cards["/TH/NODE/1"][2..]
            .iter()
            .map(|r| number(r))
            .collect::<Result<Vec<_>, _>>()?;
        if nodes.len() != 8428 || shells.len() != 8200 || target.len() != 4214 {
            return Err("incomplete original final-geometry model".into());
        }
        Ok(Self {
            nodes,
            shells,
            physical_mass,
            target,
            curve,
            observed_nodes,
            cards,
        })
    }

    /// Evaluates original piecewise-linear motion and its right-hand derivative.
    ///
    /// # Errors
    /// Rejects times outside the original simulation interval or nonfinite times.
    pub fn motion(&self, time: f64) -> Result<[f64; 2], String> {
        if !time.is_finite() || !(0. ..=END).contains(&time) {
            return Err("time outside original final-geometry run".into());
        }
        let hi = self
            .curve
            .partition_point(|p| p[0] <= time)
            .min(self.curve.len() - 1);
        let lo = hi.saturating_sub(1);
        let slope =
            (self.curve[hi][1] - self.curve[lo][1]) / (self.curve[hi][0] - self.curve[lo][0]);
        Ok([
            self.curve[lo][1] + slope * (time - self.curve[lo][0]),
            slope,
        ])
    }

    /// Returns exact constrained positions and velocities without a FEM parity claim.
    ///
    /// # Errors
    /// Rejects times outside the original run and unconstrained nodes.
    pub fn prescribed(&self, node: usize, time: f64) -> Result<[[f64; 3]; 2], String> {
        let target = self
            .target
            .get(&node)
            .ok_or("node has no FGEO constraint")?;
        let start = self.nodes[&node];
        let [value, rate] = self.motion(time)?;
        Ok([
            std::array::from_fn(|d| start[d] + value * (target[d] - start[d])),
            std::array::from_fn(|d| rate * (target[d] - start[d])),
        ])
    }
}
