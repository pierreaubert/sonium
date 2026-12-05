//! Original Python-driven tube geometry, mass, constraints, and boundary motion.
//!
//! Spatial admission is not transient parity. Material and failure cards remain
//! available for the full shell integration, which must evolve every free node.

// Rust guideline compliant 2026-02-21
#[path = "python_tube_drilling.rs"]
pub mod drilling;
#[path = "python_tube_dynamics.rs"]
pub mod dynamics;
#[path = "python_tube_element.rs"]
pub mod element;
#[path = "python_tube_failure.rs"]
pub mod failure;
#[path = "python_tube_frame.rs"]
pub mod frame;
#[path = "python_tube_gate.rs"]
pub mod gate;
#[path = "python_tube_kinematics.rs"]
pub mod kinematics;
#[path = "python_tube_mass_scaling.rs"]
pub mod mass_scaling;
#[path = "python_tube_material.rs"]
pub mod material;
#[path = "python_tube_observation.rs"]
pub mod observation;
#[path = "python_tube_projection.rs"]
pub mod projection;
#[path = "python_tube_qeph.rs"]
pub mod qeph;
#[path = "python_tube_section.rs"]
pub mod section;
#[path = "python_tube_stabilization.rs"]
pub mod stabilization;
#[path = "python_tube_step.rs"]
pub mod step;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/original_starter.rad"
);
const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/original_engine.rad"
);
pub const END: f64 = 0.0015;
type Point = [f64; 3];

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, Point>,
    pub shells: BTreeMap<usize, [usize; 4]>,
    pub groups: BTreeMap<usize, BTreeSet<usize>>,
    pub cards: BTreeMap<String, Vec<String>>,
    pub nodal_mass: BTreeMap<usize, f64>,
    pub nodal_inertia: BTreeMap<usize, f64>,
    pub total_mass: f64,
    pub rigid_mass: [f64; 2],
    pub rigid_center: [Point; 2],
    pub rigid_inertia: [[[f64; 3]; 3]; 2],
    pub free_nodes: Vec<usize>,
}
fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("invalid tube field {s:?}"))
}
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
impl Model {
    /// Admits every node and shell from the pinned original tube.
    ///
    /// # Errors
    /// Rejects changed decks, invalid topology, or nonpositive element area.
    pub fn original() -> Result<Self, String> {
        for (text, hash) in [
            (
                STARTER,
                "94dd99cbf40590f14f819ff47c410a7f17f24df42d9ff125e182dc6b7eed01c6",
            ),
            (
                ENGINE,
                "b04c72f1bb2c628e552e57e49abd452d825f4fe7ae567b345df37fd916bf72fc",
            ),
        ] {
            if format!("{:x}", Sha256::digest(text.as_bytes())) != hash {
                return Err("original tube deck changed".into());
            }
        }
        let mut cards = BTreeMap::<String, Vec<String>>::new();
        let mut key = String::new();
        for line in STARTER.lines() {
            if line.starts_with('/') {
                key = line.trim().to_owned();
                if cards.insert(key.clone(), Vec::new()).is_some() {
                    return Err("duplicate card".into());
                }
            } else if !line.trim().is_empty() && !line.trim_start().starts_with('#') {
                cards
                    .get_mut(&key)
                    .ok_or("data before first card")?
                    .push(line.to_owned());
            }
        }
        let mut nodes = BTreeMap::new();
        for line in &cards["/NODE"] {
            if line.len() < 70 {
                return Err("short node row".into());
            }
            let id = number(&line[..10])?;
            let p = [
                number::<f64>(&line[10..30])?,
                number(&line[30..50])?,
                number(&line[50..70])?,
            ];
            if p.iter().any(|v| !v.is_finite()) || nodes.insert(id, p).is_some() {
                return Err("invalid node".into());
            }
        }
        let mut shells = BTreeMap::new();
        for line in &cards["/SHELL/1"] {
            let fields = line
                .split_whitespace()
                .map(number::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            if fields.len() != 5 {
                return Err("invalid shell row".into());
            }
            let n = [fields[1], fields[2], fields[3], fields[4]];
            if n.iter().any(|n| !nodes.contains_key(n)) || shells.insert(fields[0], n).is_some() {
                return Err("invalid shell topology".into());
            }
        }
        let mut groups = BTreeMap::new();
        for id in 1..=4 {
            let group = cards[&format!("/GRNOD/NODE/{id}")]
                .iter()
                .skip(1)
                .flat_map(|s| s.split_whitespace())
                .map(number::<usize>)
                .collect::<Result<BTreeSet<_>, _>>()?;
            if group.iter().any(|n| !nodes.contains_key(n)) {
                return Err("missing group node".into());
            }
            groups.insert(id, group);
        }
        if nodes.len() != 1052
            || shells.len() != 1000
            || groups[&1].len() != 50
            || groups[&2].len() != 50
            || groups[&3] != BTreeSet::from([1054])
            || groups[&4] != BTreeSet::from([1053])
        {
            return Err("incomplete tube model".into());
        }
        // Original density and thickness, pinned above; ISHELL=24 uses area/12
        // plus thickness squared/12 in each node's isotropic rotational inertia.
        let density = 7.8e-9;
        let thickness = 3.;
        let mut nodal_mass: BTreeMap<_, _> = nodes.keys().map(|&n| (n, 0.)).collect();
        let mut nodal_inertia = nodal_mass.clone();
        for n in shells.values() {
            let p = n.map(|n| nodes[&n]);
            let normal = cross(sub(p[2], p[0]), sub(p[3], p[1]));
            let area = 0.5 * dot(normal, normal).sqrt();
            if !area.is_finite() || area <= 0. {
                return Err("nonpositive shell area".into());
            }
            let mass = density * thickness * area;
            for n in n {
                *nodal_mass.get_mut(n).ok_or("missing mass node")? += mass / 4.;
                *nodal_inertia.get_mut(n).ok_or("missing inertia node")? +=
                    mass * (area + thickness * thickness) / 48.;
            }
        }
        let total_mass = nodal_mass.values().sum();
        let mut rigid_mass = [0.; 2];
        let mut rigid_center = [[0.; 3]; 2];
        let mut rigid_inertia = [[[0.; 3]; 3]; 2];
        for b in 0..2 {
            let group = &groups[&(b + 1)];
            rigid_mass[b] = group.iter().map(|n| nodal_mass[n]).sum();
            for n in group {
                for d in 0..3 {
                    rigid_center[b][d] += nodal_mass[n] * nodes[n][d] / rigid_mass[b];
                }
            }
            for n in group {
                let r = sub(nodes[n], rigid_center[b]);
                for i in 0..3 {
                    for j in 0..3 {
                        rigid_inertia[b][i][j] += nodal_mass[n]
                            * ((if i == j { dot(r, r) } else { 0. }) - r[i] * r[j])
                            + if i == j { nodal_inertia[n] } else { 0. };
                    }
                }
            }
        }
        let free_nodes = nodes
            .keys()
            .copied()
            .filter(|n| !groups.values().any(|g| g.contains(n)))
            .collect::<Vec<_>>();
        if free_nodes.len() != 950 || free_nodes.iter().any(|n| nodal_mass[n] <= 0.) {
            return Err("incorrect free spatial domain".into());
        }
        Ok(Self {
            nodes,
            shells,
            groups,
            cards,
            nodal_mass,
            nodal_inertia,
            total_mass,
            rigid_mass,
            rigid_center,
            rigid_inertia,
            free_nodes,
        })
    }
}

/// Exact prescribed master translation and rotation, with their derivatives.
#[derive(Debug, serde::Serialize)]
pub struct Motion {
    pub displacement: f64,
    pub velocity: f64,
    pub acceleration: f64,
    pub angle: f64,
    pub angular_velocity: f64,
    pub angular_acceleration: f64,
}
/// Evaluates the pinned deck's clamped quintic Python function and scale factors.
///
/// # Errors
/// Rejects nonfinite time; no external response is used.
pub fn motion(time: f64) -> Result<Motion, String> {
    if !time.is_finite() {
        return Err("nonfinite motion time".into());
    }
    // /FUNCT_PYTHON/3 calls identity /1, then evaluates smootherstep.
    // Both /IMPDISP cards use time scale .05; amplitudes are 5 and 1.57.
    let x = time / 0.05;
    let (f, v, a) = if x <= 0. {
        (0., 0., 0.)
    } else if x >= 1. {
        (1., 0., 0.)
    } else {
        (
            x.powi(3) * (10. - 15. * x + 6. * x * x),
            30. * x * x * (1. - x).powi(2) / 0.05,
            60. * x * (1. - x) * (1. - 2. * x) / 0.05_f64.powi(2),
        )
    };
    Ok(Motion {
        displacement: 5. * f,
        velocity: 5. * v,
        acceleration: 5. * a,
        angle: 1.57 * f,
        angular_velocity: 1.57 * v,
        angular_acceleration: 1.57 * a,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_full_mesh_mass_and_rigid_inertia_match_starter() {
        let m = Model::original().unwrap();
        assert!((m.total_mass - 5.8771926279437e-4).abs() < 1e-16);
        assert_eq!(m.free_nodes.len() * 6, 5700);
        for b in 0..2 {
            assert!((m.rigid_mass[b] - m.total_mass / 40.).abs() < 1e-17);
            for (d, expected) in [1.1796157656939e-2, 1.1796157656939e-2, 2.3550542912826e-2]
                .into_iter()
                .enumerate()
            {
                assert!((m.rigid_inertia[b][d][d] - expected).abs() < 1e-14);
            }
            assert!(m.rigid_center[b][0].abs() < 1e-10);
            assert!(m.rigid_center[b][1].abs() < 1e-10);
            assert!((m.rigid_center[b][2] - if b == 0 { 100. } else { 0. }).abs() < 1e-10);
        }
    }
    #[test]
    fn imposed_motion_has_smooth_clamps_and_analytic_derivatives() {
        assert!(motion(f64::NAN).is_err());
        for t in [-1., 0., 0.05, 1.] {
            let m = motion(t).unwrap();
            assert_eq!(m.velocity, 0.);
            assert_eq!(m.acceleration, 0.);
        }
        for t in [0.0001, END, 0.025, 0.049] {
            let h = 1e-7;
            let a = motion(t - h).unwrap();
            let m = motion(t).unwrap();
            let b = motion(t + h).unwrap();
            assert!(((b.displacement - a.displacement) / (2. * h) - m.velocity).abs() < 1e-7);
            assert!(((b.velocity - a.velocity) / (2. * h) - m.acceleration).abs() < 1e-4);
            assert!((m.angle / m.displacement - 1.57 / 5.).abs() < 1e-15);
        }
    }
}

/// Original finite rigid-ring boundary state in global coordinates.
#[derive(Debug, serde::Serialize)]
pub struct Boundary {
    pub position: BTreeMap<usize, Point>,
    pub velocity: BTreeMap<usize, Point>,
    pub acceleration: BTreeMap<usize, Point>,
    pub rotation: BTreeMap<usize, Point>,
    pub angular_velocity: BTreeMap<usize, Point>,
    pub angular_acceleration: BTreeMap<usize, Point>,
}
impl Model {
    /// Exact finite prescribed translations without subtracting absolute positions.
    ///
    /// # Errors
    /// Rejects reversed, nonfinite or invalid motion times.
    pub fn boundary_increment(
        &self,
        start: f64,
        end: f64,
    ) -> Result<BTreeMap<usize, Point>, String> {
        if end < start {
            return Err("reversed tube boundary interval".into());
        }
        let before = motion(start)?;
        let after = motion(end)?;
        let half_angle = 0.5 * (after.angle - before.angle);
        let (sin, cos) = (0.5 * (after.angle + before.angle)).sin_cos();
        let factor = 2. * half_angle.sin();
        let dz = after.displacement - before.displacement;
        let mut increments = BTreeMap::new();
        for b in 0..2 {
            let primary = 1053 + b;
            for n in self.groups[&(b + 1)].iter().copied().chain([primary]) {
                let value = if b == 1 {
                    [0.; 3]
                } else {
                    let p = if n == primary {
                        [0.; 3]
                    } else {
                        sub(self.nodes[&n], self.rigid_center[b])
                    };
                    [
                        -factor * (sin * p[0] + cos * p[1]),
                        factor * (cos * p[0] - sin * p[1]),
                        dz,
                    ]
                };
                increments.insert(n, value);
            }
        }
        Ok(increments)
    }

    /// Evaluates the prescribed rings without constraining any interior node.
    ///
    /// # Errors
    /// Rejects nonfinite time through the original motion evaluator.
    pub fn boundary(&self, time: f64) -> Result<Boundary, String> {
        let m = motion(time)?;
        let mut result = Boundary {
            position: BTreeMap::new(),
            velocity: BTreeMap::new(),
            acceleration: BTreeMap::new(),
            rotation: BTreeMap::new(),
            angular_velocity: BTreeMap::new(),
            angular_acceleration: BTreeMap::new(),
        };
        for b in 0..2 {
            let upper = b == 0;
            let center = self.rigid_center[b];
            let (angle, omega, alpha, u, v, a) = if upper {
                (
                    m.angle,
                    m.angular_velocity,
                    m.angular_acceleration,
                    m.displacement,
                    m.velocity,
                    m.acceleration,
                )
            } else {
                (0., 0., 0., 0., 0., 0.)
            };
            let (sin, cos) = angle.sin_cos();
            let main = if upper { 1053 } else { 1054 };
            for n in self.groups[&(b + 1)].iter().copied().chain([main]) {
                // ICOG=0 relocates the primary node to the assembled mass center.
                let p = if n == main {
                    [0.; 3]
                } else {
                    sub(self.nodes[&n], center)
                };
                let r = [cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]];
                result.position.insert(
                    n,
                    [center[0] + r[0], center[1] + r[1], center[2] + r[2] + u],
                );
                result.velocity.insert(n, [-omega * r[1], omega * r[0], v]);
                result.acceleration.insert(
                    n,
                    [
                        -alpha * r[1] - omega * omega * r[0],
                        alpha * r[0] - omega * omega * r[1],
                        a,
                    ],
                );
                result.rotation.insert(n, [0., 0., angle]);
                result.angular_velocity.insert(n, [0., 0., omega]);
                result.angular_acceleration.insert(n, [0., 0., alpha]);
            }
        }
        Ok(result)
    }
}
#[cfg(test)]
mod boundary_tests {
    use super::*;
    #[test]
    fn finite_boundary_increment_preserves_sub_ulp_motion() {
        let model = Model::original().unwrap();
        let dt = 1e-7;
        let increment = model.boundary_increment(0., dt).unwrap();
        let dz = motion(dt).unwrap().displacement;
        assert!(dz > 0. && dz < f64::EPSILON * 100.);
        assert_eq!(increment[&1053][2], dz);
        for &n in &model.groups[&1] {
            assert_eq!(increment[&n][2], dz);
        }
        for value in model.boundary_increment(0.01, 0.01).unwrap().values() {
            assert_eq!(*value, [0.; 3]);
        }
        let a = model.boundary(0.02).unwrap();
        let b = model.boundary(0.03).unwrap();
        for (n, change) in model.boundary_increment(0.02, 0.03).unwrap() {
            for d in 0..3 {
                assert!((change[d] - (b.position[&n][d] - a.position[&n][d])).abs() < 2e-14);
            }
        }
    }
    #[test]
    fn finite_rings_preserve_geometry_and_leave_all_free_nodes_unconstrained() {
        let model = Model::original().unwrap();
        let b = model.boundary(END).unwrap();
        assert_eq!(b.position.len(), 102);
        assert!(model.free_nodes.iter().all(|n| !b.position.contains_key(n)));
        for group in [1, 2] {
            for &i in &model.groups[&group] {
                for &j in &model.groups[&group] {
                    let original = sub(model.nodes[&i], model.nodes[&j]);
                    let moved = sub(b.position[&i], b.position[&j]);
                    assert!((dot(original, original) - dot(moved, moved)).abs() < 1e-10);
                }
            }
        }
        for n in &model.groups[&2] {
            assert_eq!(b.velocity[n], [0.; 3]);
            assert_eq!(b.rotation[n], [0.; 3]);
        }
    }
    #[test]
    fn boundary_derivatives_include_rotation_and_centripetal_acceleration() {
        let model = Model::original().unwrap();
        let t = 0.025;
        let h = 1e-7;
        let a = model.boundary(t - h).unwrap();
        let b = model.boundary(t).unwrap();
        let c = model.boundary(t + h).unwrap();
        for n in b.position.keys() {
            for d in 0..3 {
                assert!(
                    ((c.position[n][d] - a.position[n][d]) / (2. * h) - b.velocity[n][d]).abs()
                        < 1e-6
                );
                assert!(
                    ((c.velocity[n][d] - a.velocity[n][d]) / (2. * h) - b.acceleration[n][d]).abs()
                        < 1e-4
                );
            }
        }
    }
}
