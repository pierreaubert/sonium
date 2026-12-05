//! Original accelerometer shell mesh, material, rigid grips, and prescribed motion.
//!
//! Admission preserves the exceptional element thickness and all spatial degrees
//! of freedom. It does not establish native transient parity.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::plasticity::law_metals::{Law36, RateCurve};
use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;
use std::collections::BTreeMap;

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/ACCELEROMETRES/original_engine.rad"
);

#[derive(Debug, serde::Serialize)]
pub struct Shell {
    pub id: usize,
    pub nodes: [usize; 4],
    pub thickness: f64,
    pub area: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Grip {
    pub main: usize,
    pub secondary: Vec<usize>,
    pub fixed: [bool; 6],
    pub mass: f64,
    pub center: [f64; 3],
    pub inertia: [[f64; 3]; 3],
}

#[derive(Debug, serde::Serialize)]
pub struct Material {
    pub density: f64,
    pub young: f64,
    pub poisson: f64,
    pub maximum_plastic_strain: f64,
    pub tensile_damage_start: f64,
    pub tensile_failure: f64,
    pub yield_curve: Vec<[f64; 2]>,
    pub rates: Vec<f64>,
}

impl Material {
    /// Constructs the original isotropic LAW36 model and both rate curves.
    ///
    /// # Errors
    /// Rejects invalid hardening curves or material parameters.
    pub fn native(&self) -> Result<Law36, String> {
        if !self.young.is_finite()
            || self.young <= 0.
            || !self.poisson.is_finite()
            || !(-1. ..0.5).contains(&self.poisson)
            || self.rates.is_empty()
            || self.rates.iter().any(|r| !r.is_finite() || *r < 0.)
            || self.rates.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid original LAW36 parameters".into());
        }
        let curves = self
            .rates
            .iter()
            .map(|&rate| {
                RateCurve::new(
                    rate,
                    self.yield_curve.iter().map(|p| p[0]).collect(),
                    self.yield_curve.iter().map(|p| p[1]).collect(),
                    1.,
                )
            })
            .collect::<Result<_, _>>()?;
        // Original C_hard=0 (isotropic), VP=0 (total strain rate),
        // pressure/modulus functions absent, and Eps_f=0 (no deletion limit).
        Ok(Law36::new(
            self.young,
            self.poisson,
            curves,
            0.,
            self.maximum_plastic_strain,
            self.tensile_damage_start,
            self.tensile_failure,
            1e20,
        ))
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub shells: Vec<Shell>,
    pub mass: BTreeMap<usize, [f64; 6]>,
    pub grips: Vec<Grip>,
    pub material: Material,
    pub velocity: Vec<[f64; 2]>,
    pub accelerometer_node: usize,
    pub cutoff: f64,
    pub end: f64,
    pub observed_shells: Vec<usize>,
    /// Retained original cards include every output request and default override.
    pub cards: BTreeMap<String, Vec<String>>,
}

fn fields<T: std::str::FromStr>(row: &str) -> Result<Vec<T>, String> {
    row.split_whitespace()
        .map(|v| v.parse().map_err(|_| format!("invalid original field {v}")))
        .collect()
}

fn cards(source: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut result = BTreeMap::new();
    let mut key = String::new();
    for line in source.lines().map(str::trim) {
        if line.is_empty() || line.starts_with(['#', '$']) {
            continue;
        }
        if line.starts_with('/') {
            key = line.to_owned();
            if result.insert(key.clone(), Vec::new()).is_some() {
                return Err(format!("duplicate original card {key}"));
            }
        } else if let Some(rows) = result.get_mut(&key) {
            rows.push(line.to_owned());
        }
    }
    Ok(result)
}

fn curve(rows: &[String]) -> Result<Vec<[f64; 2]>, String> {
    rows.iter()
        .skip(1)
        .map(|row| {
            fields::<f64>(row)?
                .try_into()
                .map_err(|_| "original curve row must contain two values".into())
        })
        .collect()
}

impl Model {
    /// Loads the hash-pinned complete original problem.
    ///
    /// # Errors
    /// Rejects malformed or changed original cards and degenerate shells.
    pub fn original() -> Result<Self, String> {
        Self::from_sources(STARTER, ENGINE)
    }

    /// Admits only the original starter and engine, without substituting geometry.
    ///
    /// # Errors
    /// Rejects changed deck hashes, malformed fields, and invalid shell geometry.
    pub fn from_sources(starter: &str, engine: &str) -> Result<Self, String> {
        for (source, expected) in [
            (
                starter,
                "3fe4665454b18d4dcd93ab16bad14b13fbe609f2802dad4117442241bb281e2f",
            ),
            (
                engine,
                "6ce01c3e9bd77d97ec8fa19bfa94950d88ef05f8630a0bfad931925b0686f462",
            ),
        ] {
            if format!("{:x}", Sha256::digest(source.as_bytes())) != expected {
                return Err("ACCELEROMETRES original deck hash mismatch".into());
            }
        }
        // Hash admission above makes subsequent positional decoding specific to
        // this original deck, including its title rows and fixed card layout.
        let cards = cards(starter)?;
        let engine = self::cards(engine)?;
        let mut nodes = BTreeMap::new();
        for row in &cards["/NODE"] {
            let values = fields::<f64>(row)?;
            nodes.insert(values[0] as usize, [values[1], values[2], values[3]]);
        }
        let law = &cards["/MAT/LAW36/1"];
        let elastic = fields::<f64>(&law[2])?;
        let material = Material {
            density: fields::<f64>(&law[1])?[0],
            young: elastic[0],
            poisson: elastic[1],
            maximum_plastic_strain: elastic[2],
            tensile_damage_start: elastic[3],
            tensile_failure: elastic[4],
            yield_curve: curve(&cards["/FUNCT/7277"])?,
            rates: fields(&law[7])?,
        };
        let thickness = fields::<f64>(&cards["/PROP/TYPE1/1"][3])?[2];
        let mut mass: BTreeMap<usize, [f64; 6]> = nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let mut shells = Vec::new();
        for row in &cards["/SHELL/1"] {
            let values = fields::<f64>(row)?;
            let connectivity = std::array::from_fn(|i| values[i + 1] as usize);
            // The final /SHELL field is an element thickness, not a material
            // parameter: shell 40 deliberately overrides 1.2 with 10000.
            let local_thickness = if values[6] > 0. { values[6] } else { thickness };
            let geometry =
                Q4CrashGeom::from_corners(connectivity.map(|n| nodes[&n]), local_thickness)
                    .map_err(|e| e.to_string())?;
            let mut lumped = geometry.lumped_masses(material.density);
            // Original CINMAS uses FAC=9 for ISHELL=4. Its rotary inertia
            // includes the in-plane element size as well as thickness inertia.
            for i in 0..4 {
                for d in 3..6 {
                    lumped[6 * i + d] += lumped[6 * i] * geometry.area / 9.;
                }
            }
            for (i, n) in connectivity.iter().enumerate() {
                for d in 0..6 {
                    mass.get_mut(n).unwrap()[d] += lumped[6 * i + d];
                }
            }
            shells.push(Shell {
                id: values[0] as usize,
                nodes: connectivity,
                thickness: local_thickness,
                area: geometry.area,
            });
        }
        let mut grips = Vec::new();
        for main in [207, 208] {
            let body = fields::<f64>(&cards[&format!("/RBODY/{main}")][1])?;
            let group = body[5] as usize;
            let secondary = cards[&format!("/GRNOD/NODE/{group}")]
                .iter()
                .skip(1)
                .map(|row| fields::<usize>(row))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            let total: f64 = secondary.iter().map(|n| mass[n][0]).sum();
            let center = std::array::from_fn(|d| {
                secondary
                    .iter()
                    .map(|n| mass[n][0] * nodes[n][d])
                    .sum::<f64>()
                    / total
            });
            let mut inertia = [[0.; 3]; 3];
            for n in &secondary {
                let r: [f64; 3] = std::array::from_fn(|d| nodes[n][d] - center[d]);
                let rr: f64 = r.iter().map(|x| x * x).sum();
                for i in 0..3 {
                    for j in 0..3 {
                        inertia[i][j] += mass[n][0] * (if i == j { rr } else { 0. } - r[i] * r[j]);
                        if i == j {
                            inertia[i][j] += mass[n][3 + i];
                        }
                    }
                }
            }
            let boundary = &cards[if main == 207 { "/BCS/2" } else { "/BCS/1" }][1];
            let flags: Vec<_> = boundary
                .split_whitespace()
                .take(2)
                .flat_map(str::chars)
                .map(|c| c == '1')
                .collect();
            grips.push(Grip {
                main,
                secondary,
                fixed: flags
                    .try_into()
                    .map_err(|_| "invalid original boundary flags")?,
                mass: total,
                center,
                inertia,
            });
        }
        let accel = fields::<f64>(&cards["/ACCEL/9"][1])?;
        let observed_shells = cards["/TH/SHEL/2"]
            .iter()
            .skip(2)
            .map(|row| {
                row.split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            nodes,
            shells,
            mass,
            grips,
            material,
            velocity: curve(&cards["/FUNCT/7278"])?,
            accelerometer_node: accel[0] as usize,
            cutoff: accel[2],
            end: engine["/RUN/ACCELERO/1"][0]
                .parse::<f64>()
                .map_err(|e| e.to_string())?,
            observed_shells,
            cards,
        })
    }

    /// Evaluates original linearly interpolated velocity and its exact time integral.
    ///
    /// # Errors
    /// Rejects nonfinite times or times outside the original simulation interval.
    pub fn motion(&self, time: f64) -> Result<(f64, f64), String> {
        if !time.is_finite() || !(0. ..=self.end).contains(&time) {
            return Err("invalid original motion time".into());
        }
        let mut displacement = 0.;
        for pair in self.velocity.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let dt = (time.min(b[0]) - a[0]).max(0.);
            let slope = (b[1] - a[1]) / (b[0] - a[0]);
            displacement += dt * (a[1] + 0.5 * dt * slope);
            if time <= b[0] {
                return Ok((a[1] + dt * slope, displacement));
            }
        }
        Err("original velocity curve does not cover integration time".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_rate_curves_and_damage_limits_are_preserved() {
        let model = Model::original().unwrap();
        let law = model.material.native().unwrap();
        assert_eq!(law.curves.len(), 2);
        for rate in [0., 0.1, 500., 1000.] {
            for [strain, stress] in &model.material.yield_curve {
                assert!((law.nominal_yield(*strain, rate) - stress).abs() < 1e-14);
            }
        }
        assert_eq!(law.rupture_strain, 0.0086);
        assert_eq!(law.tensile_t1, 0.0075);
        assert_eq!(law.tensile_t2, 0.0085);
        assert!(!law.plastic_rate);
    }

    #[test]
    fn complete_mesh_and_exceptional_thickness_match_starter() {
        let m = Model::original().unwrap();
        assert_eq!(m.nodes.len(), 207);
        assert_eq!(m.shells.len(), 160);
        assert_eq!(m.observed_shells, [51, 85, 86, 91, 92]);
        assert_eq!(m.shells.iter().filter(|s| s.thickness != 1.2).count(), 1);
        assert_eq!(m.shells[39].thickness, 10000.);
        assert!((m.mass.values().map(|v| v[0]).sum::<f64>() - 0.1607634975315).abs() < 1e-12);
        for (n, expected) in [
            (48, 0.039350128197616),
            (49, 0.039349710997318),
            (62, 0.039359177792151),
            (63, 0.039359995676008),
        ] {
            assert!((m.mass[&n][0] - expected).abs() < 1e-14);
        }
        assert!(
            m.mass
                .values()
                .all(|v| v.iter().all(|x| x.is_finite() && *x >= 0.))
        );
    }

    #[test]
    fn original_grips_and_motion_are_preserved() {
        let m = Model::original().unwrap();
        for (i, expected) in [0.00076071411761006, 0.00076071381628994]
            .into_iter()
            .enumerate()
        {
            assert_eq!(m.grips[i].secondary.len(), 35);
            assert!((m.grips[i].mass - expected).abs() < 1e-16);
        }
        assert_eq!(m.grips[0].fixed, [true; 6]);
        assert_eq!(m.grips[1].fixed, [false, true, true, true, true, true]);
        assert!((m.grips[0].center[0] + 67.11585).abs() < 1e-5);
        assert!((m.grips[1].center[0] - 67.11586).abs() < 1e-5);
        for (g, expected) in m.grips.iter().zip([
            [0.027762103919227, 0.063985773222135, 0.089731192491314],
            [0.027762092187119, 0.063985712204812, 0.089731121020311],
        ]) {
            for (d, value) in expected.into_iter().enumerate() {
                assert!((g.inertia[d][d] - value).abs() < 1e-13);
            }
        }
        assert_eq!(m.motion(0.).unwrap(), (11.4, 0.));
        let (v, u) = m.motion(0.01).unwrap();
        assert_eq!(v, 11.422823);
        assert!((u - 0.005 * (11.4 + 11.422823)).abs() < 1e-15);
        assert!(m.motion(f64::NAN).is_err());
        assert!(m.motion(m.end + 1e-6).is_err());
    }

    #[test]
    fn changed_geometry_load_or_duration_is_rejected() {
        assert!(Model::from_sources(&STARTER.replace("10000", "1.2"), ENGINE).is_err());
        assert!(Model::from_sources(&STARTER.replace("11.4", "12.4"), ENGINE).is_err());
        assert!(Model::from_sources(STARTER, &ENGINE.replace("0.02551", "0.02")).is_err());
    }
}
