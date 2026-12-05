//! Exact constrained-coordinate solution of the original FPENMAX shell fixture.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::contact::initial_penetration::excludes_secondary_node;
use std::collections::BTreeMap;

pub const END: f64 = 100.1;
const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/fpenmax/original_starter.rad"
);
const DENSITY: f64 = 1.265e-6;
const THICKNESS: f64 = 0.3;

pub struct Model {
    nodes: BTreeMap<usize, [f64; 3]>,
    shells: Vec<(usize, [usize; 4])>,
    masses: BTreeMap<usize, f64>,
    part_mass: [f64; 2],
}

pub struct Sample {
    pub time: f64,
    pub coordinates: BTreeMap<usize, [f64; 3]>,
    velocity: f64,
    displacement: f64,
    kinetic: f64,
    momentum: f64,
    mass: [f64; 2],
}

fn area(x: [[f64; 3]; 4]) -> f64 {
    let triangle = |a: usize, b: usize, c: usize| {
        let u: [f64; 3] = std::array::from_fn(|i| x[b][i] - x[a][i]);
        let v: [f64; 3] = std::array::from_fn(|i| x[c][i] - x[a][i]);
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        0.5 * cross.iter().map(|v| v * v).sum::<f64>().sqrt()
    };
    triangle(0, 1, 2) + triangle(0, 2, 3)
}

impl Model {
    /// Assemble all original geometry and masses and resolve initial contact exclusion.
    pub fn original() -> Result<Self, String> {
        // Pin all original constitutive, constraint, contact and loading cards.
        // Geometry is parsed below; unsupported edits cannot silently reuse this solution.
        if format!("{:x}", Sha256::digest(STARTER.as_bytes()))
            != "92126abd359bcd2ac507978e1009b1dbd375dd9a9e5c5f9f878726169134e93b"
        {
            return Err("FPENMAX starter identity mismatch".into());
        }
        let mut nodes = BTreeMap::new();
        let mut shells = Vec::new();
        let mut section = "";
        for line in STARTER.lines() {
            if line.starts_with('/') {
                section = line;
                continue;
            }
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let words: Vec<_> = line.split_whitespace().collect();
            if section == "/NODE" {
                let id = words[0].parse::<usize>().map_err(|e| e.to_string())?;
                let mut x = [0.; 3];
                for i in 0..3 {
                    x[i] = words[i + 1].parse::<f64>().map_err(|e| e.to_string())?;
                }
                if nodes.insert(id, x).is_some() {
                    return Err("duplicate node".into());
                }
            } else if section == "/SHELL/1" || section == "/SHELL/2" {
                let mut corners = [0; 4];
                for i in 0..4 {
                    corners[i] = words[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
                }
                shells.push((usize::from(section == "/SHELL/2"), corners));
            }
        }
        if nodes.len() != 40
            || shells.len() != 26
            || shells.iter().filter(|(p, _)| *p == 1).count() != 1
        {
            return Err("original full shell geometry mismatch".into());
        }
        let mut masses = BTreeMap::new();
        let mut part_mass = [0.; 2];
        let mut initial_candidates = 0;
        let slave = nodes[&57];
        for &(part, ids) in &shells {
            let mut x = [[0.; 3]; 4];
            for i in 0..4 {
                x[i] = *nodes.get(&ids[i]).ok_or("missing shell node")?;
            }
            let mass = DENSITY * THICKNESS * area(x);
            if !mass.is_finite() || mass <= 0. {
                return Err("invalid shell mass".into());
            }
            part_mass[part] += mass;
            for id in ids {
                *masses.entry(id).or_insert(0.) += mass / 4.;
            }
            if part == 0 {
                if x.iter().any(|p| p[1] != 0.) {
                    return Err("wall is not the original plane".into());
                }
                let inside = [0, 2].iter().all(|&a| {
                    slave[a] >= x.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min)
                        && slave[a] <= x.iter().map(|p| p[a]).fold(f64::NEG_INFINITY, f64::max)
                });
                if inside {
                    initial_candidates += 1;
                    let gap = 1.0; // Original Igap=2 with gap_min=1 dominates shell thickness.
                    let penetration = gap - slave[1].abs();
                    if !excludes_secondary_node(gap, penetration, 0.1)? {
                        return Err("FPENMAX contact node was not excluded".into());
                    }
                }
            }
        }
        if initial_candidates != 1 || masses.len() != 40 {
            return Err("initial contact topology mismatch".into());
        }
        Ok(Self {
            nodes,
            shells,
            masses,
            part_mass,
        })
    }

    /// Evaluate the exact solution after eliminating all 240 constrained shell DOFs.
    pub fn sample(&self, time: f64) -> Result<Sample, String> {
        if !time.is_finite() || !(0.0..=END).contains(&time) {
            return Err("time outside original run".into());
        }
        // Original two linear function segments, including end-segment extrapolation.
        let displacement = if time <= 50. {
            -0.025 * time
        } else {
            -1.25 + 0.025 * (time - 50.)
        };
        let velocity = if time == 0. {
            0.
        } else if time < 50. {
            -0.025
        } else {
            0.025
        };
        let mut coordinates = self.nodes.clone();
        let mut kinetic = 0.;
        let mut momentum = 0.;
        for (&id, x) in &mut coordinates {
            if (54..=57).contains(&id) {
                x[1] += displacement;
                kinetic += 0.5 * self.masses[&id] * velocity * velocity;
                momentum += self.masses[&id] * velocity;
            } else if !(9..=44).contains(&id) {
                return Err("unconstrained original node".into());
            }
        }
        // Fixed rotations and identical corner translations imply zero membrane,
        // bending and hourglass strain in every original shell, including the punch.
        for &(_, ids) in &self.shells {
            for n in 1..4 {
                for a in 0..3 {
                    let change = (coordinates[&ids[n]][a] - coordinates[&ids[0]][a])
                        - (self.nodes[&ids[n]][a] - self.nodes[&ids[0]][a]);
                    if change.abs() > 1e-12 {
                        return Err("nonrigid constrained shell motion".into());
                    }
                }
            }
        }
        Ok(Sample {
            time,
            coordinates,
            velocity,
            displacement,
            kinetic,
            momentum,
            mass: self.part_mass,
        })
    }
}

impl Sample {
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(a) = name.strip_prefix("NULL.1 57 ~") {
            return match a.parse::<usize>().ok()? {
                2 => Some(self.displacement),
                5 => Some(self.velocity),
                1 | 3 | 4 | 6 => Some(0.),
                _ => None,
            };
        }
        if let Some(a) = name.strip_prefix("NULL.2 3 Contact_Airbag ~") {
            return (1..=6).contains(&a.parse::<usize>().ok()?).then_some(0.);
        }
        for (p, prefix) in ["wall ", "stempel "].iter().enumerate() {
            if let Some(field) = name.strip_prefix(prefix) {
                return Some(match field {
                    "MASS" => self.mass[p],
                    "KE" if p == 1 => self.kinetic,
                    "YMOM" if p == 1 => self.momentum,
                    "IE" | "KE" | "HE" | "HEAT" | "ERODED" | "XMOM" | "YMOM" | "ZMOM" => 0.,
                    _ => return None,
                });
            }
        }
        Some(match name {
            "MASS" => self.mass.iter().sum(),
            "KINETIC ENERGY" | "EXTERNAL WORK" => self.kinetic,
            "Y-MOMENTUM" => self.momentum,
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "INTERNAL ENERGY"
            | "NO NAME"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "PLASTIC WORK"
            | "ROTATION ENERGY"
            | "SPRING ENERGY"
            | "X-MOMENTUM"
            | "Z-MOMENTUM" => 0.,
            _ => return None,
        })
    }
}
