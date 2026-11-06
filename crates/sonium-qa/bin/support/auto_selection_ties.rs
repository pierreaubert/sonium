//! Complete original14-secondary TYPE2 initialization, transfer and projection.
//!
//! Physical starter geometry chooses each main face independently. Runtime
//! source observations are validation data and never drive this system.

// Rust guideline compliant 2026-10-09
use super::{model, native};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug)]
pub(crate) struct Connection {
    pub(crate) interface: i64,
    pub(crate) secondary: usize,
    pub(crate) main: [usize; 4],
}
#[derive(Debug)]
pub(crate) struct System {
    pub(crate) node_ids: Vec<i64>,
    pub(crate) connections: Vec<Connection>,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input<'a> {
    pub(crate) positions: &'a [[f64; 3]],
    pub(crate) force: &'a [[f64; 6]],
    pub(crate) mass: &'a [f64],
    pub(crate) inertia: &'a [f64],
    pub(crate) stiffness: &'a [[f64; 2]],
}
#[derive(Debug)]
pub(crate) struct Assembly {
    pub(crate) force: Vec<[f64; 6]>,
    pub(crate) mass: Vec<f64>,
    pub(crate) inertia: Vec<f64>,
    pub(crate) stiffness: Vec<[f64; 2]>,
    pub(crate) matrices: Vec<[f64; 7]>,
}
#[derive(Debug)]
pub(crate) struct Motion {
    pub(crate) velocity: Vec<[f64; 6]>,
    pub(crate) acceleration: Vec<[f64; 6]>,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
// Closest interior point on the physical bilinear face. Original secondaries
// are strictly interior; do not admit extended faces or boundary guesses.
fn distance(p: [f64; 3], q: [[f64; 3]; 4]) -> Option<f64> {
    let signs = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
    let [mut s, mut t] = [0_f64; 2];
    for _ in 0..32 {
        let h = signs.map(|[a, b]| 0.25 * (1. + a * s) * (1. + b * t));
        let ds = signs.map(|[a, b]| 0.25 * a * (1. + b * t));
        let dt = signs.map(|[a, b]| 0.25 * b * (1. + a * s));
        let x = std::array::from_fn(|d| (0..4).map(|i| h[i] * q[i][d]).sum::<f64>() - p[d]);
        let u = std::array::from_fn(|d| (0..4).map(|i| ds[i] * q[i][d]).sum::<f64>());
        let v = std::array::from_fn(|d| (0..4).map(|i| dt[i] * q[i][d]).sum::<f64>());
        let [uu, vv, uv] = [dot(u, u), dot(v, v), dot(u, v)];
        let det = uu * vv - uv * uv;
        if !det.is_finite() || det <= 0. {
            return None;
        }
        let [ux, vx] = [dot(u, x), dot(v, x)];
        let a = (vv * ux - uv * vx) / det;
        let b = (uu * vx - uv * ux) / det;
        s -= a;
        t -= b;
        if !s.is_finite() || !t.is_finite() {
            return None;
        }
        if a.abs().max(b.abs()) <= 1e-12 {
            if s.abs() >= 1. || t.abs() >= 1. {
                return None;
            }
            let h = signs.map(|[a, b]| 0.25 * (1. + a * s) * (1. + b * t));
            let delta = std::array::from_fn(|d| (0..4).map(|i| h[i] * q[i][d]).sum::<f64>() - p[d]);
            return Some(dot(delta, delta));
        }
    }
    None
}
impl System {
    /// Finds all original tied faces from their physical starter geometry.
    ///
    /// # Errors
    /// Rejects incomplete ties, ambiguous or missing main faces, and unsupported
    /// geometry. Original secondaries must project strictly inside a main face.
    pub(crate) fn original(model: &model::Model) -> Result<Self, String> {
        if model.nodes.len() != 786
            || model
                .ties
                .iter()
                .any(|t| t.secondaries.len() != 7 || t.formulation != 28)
        {
            return Err("incomplete original TYPE2 initialization".into());
        }
        let node_ids = model.nodes.keys().copied().collect::<Vec<_>>();
        let slots = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let mut connections = Vec::with_capacity(14);
        let mut secondaries = BTreeSet::new();
        for tie in &model.ties {
            for secondary in &tie.secondaries {
                if !secondaries.insert(*secondary) {
                    return Err("repeated original tied secondary".into());
                }
                let p = model
                    .nodes
                    .get(secondary)
                    .ok_or("missing tied secondary")?
                    .position;
                let mut candidates = Vec::new();
                for id in &tie.masters {
                    let face = model
                        .shells
                        .iter()
                        .find(|q| q.id == *id)
                        .ok_or("missing tied main face")?;
                    let mut indices = [0; 4];
                    for (index, id) in indices.iter_mut().zip(face.nodes) {
                        *index = *slots.get(&id).ok_or("missing tied main node")?;
                    }
                    let q = face.nodes.map(|id| model.nodes[&id].position);
                    if let Some(d) = distance(p, q) {
                        candidates.push((d, indices));
                    }
                }
                candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (d, main) = candidates
                    .first()
                    .ok_or("no interior original tied main face")?;
                // Original coincident skin/spring attachment geometry is within
                // 1e-6 mm. This is an admission bound, not a search response fit.
                if *d > 1e-12
                    || candidates
                        .get(1)
                        .is_some_and(|next| (next.0 - d).abs() <= 1e-20)
                {
                    return Err("missing or ambiguous original TYPE2 main face".into());
                }
                connections.push(Connection {
                    interface: tie.id,
                    secondary: slots[secondary],
                    main: *main,
                });
            }
        }
        if connections
            .iter()
            .any(|c| c.main.iter().any(|i| secondaries.contains(&node_ids[*i])))
        {
            return Err("unsupported dependency among original tied secondaries".into());
        }
        Ok(Self {
            node_ids,
            connections,
        })
    }
    /// Transfers complete current nodal loads and physical inertia without mutation.
    ///
    /// # Errors
    /// Rejects missing/nonfinite/invalid nodal data or a failed current-face transfer.
    pub(crate) fn assemble(&self, input: Input<'_>) -> Result<Assembly, String> {
        let n = self.node_ids.len();
        if input.positions.len() != n
            || input.force.len() != n
            || input.mass.len() != n
            || input.inertia.len() != n
            || input.stiffness.len() != n
            || self.connections.len() != 14
            || input
                .positions
                .iter()
                .flatten()
                .chain(input.force.iter().flatten())
                .chain(input.mass)
                .chain(input.inertia)
                .chain(input.stiffness.iter().flatten())
                .any(|v| !v.is_finite())
            || input
                .mass
                .iter()
                .chain(input.inertia)
                .chain(input.stiffness.iter().flatten())
                .any(|v| *v < 0.)
        {
            return Err("incomplete or invalid original tied nodal assembly".into());
        }
        let node = |i: usize| native::Node {
            position: input.positions[i],
            force: std::array::from_fn(|d| input.force[i][d]),
            moment: std::array::from_fn(|d| input.force[i][d + 3]),
            mass: input.mass[i],
            inertia: input.inertia[i],
            stiffness: input.stiffness[i],
        };
        let mut a = Assembly {
            force: input.force.to_vec(),
            mass: input.mass.to_vec(),
            inertia: input.inertia.to_vec(),
            stiffness: input.stiffness.to_vec(),
            matrices: Vec::with_capacity(14),
        };
        for c in &self.connections {
            let t = native::transfer(node(c.secondary), c.main.map(node))?;
            for (i, f) in c.main.into_iter().zip(t.main) {
                for d in 0..3 {
                    a.force[i][d] += f.force[d];
                }
                a.mass[i] += f.mass;
                a.inertia[i] += f.inertia;
                a.stiffness[i][0] += f.stiffness;
            }
            a.force[c.secondary] = [0.; 6];
            a.mass[c.secondary] = 0.;
            a.inertia[c.secondary] = 0.;
            // Source protects the eliminated secondary stiffness at 1e-20.
            a.stiffness[c.secondary] = [1e-20; 2];
            a.matrices.push(t.matrix);
        }
        if a.force
            .iter()
            .flatten()
            .chain(&a.mass)
            .chain(&a.inertia)
            .chain(a.stiffness.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite original TYPE2 global assembly".into());
        }
        Ok(a)
    }
    /// Projects all fourteen secondaries from current native main-node motion.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite motion or invalid current transfer tensors.
    pub(crate) fn project(
        &self,
        positions: &[[f64; 3]],
        matrices: &[[f64; 7]],
        velocity: &[[f64; 6]],
        acceleration: &[[f64; 6]],
    ) -> Result<Motion, String> {
        let n = self.node_ids.len();
        if positions.len() != n
            || velocity.len() != n
            || acceleration.len() != n
            || matrices.len() != 14
            || positions
                .iter()
                .flatten()
                .chain(velocity.iter().flatten())
                .chain(acceleration.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("incomplete or nonfinite original TYPE2 motion".into());
        }
        let mut result = Motion {
            velocity: velocity.to_vec(),
            acceleration: acceleration.to_vec(),
        };
        for (c, matrix) in self.connections.iter().zip(matrices) {
            result.velocity[c.secondary] = native::project(
                positions[c.secondary],
                c.main.map(|i| positions[i]),
                c.main.map(|i| std::array::from_fn(|d| velocity[i][d])),
                *matrix,
            )?;
            result.acceleration[c.secondary] = native::project(
                positions[c.secondary],
                c.main.map(|i| positions[i]),
                c.main.map(|i| std::array::from_fn(|d| acceleration[i][d])),
                *matrix,
            )?;
        }
        Ok(result)
    }
}
