//! Original Donea grid update for the complete LAW49 axisymmetric mesh.
//!
//! The update follows ALEW and ALEWDX: previous grid velocity is smoothed over
//! unique element edges, displacement gradients restore mesh quality, and
//! distinct stationary/follow-material masks are applied in that order.

// Rust guideline compliant 2026-02-21
use super::native::Model;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct Grid {
    pub node_ids: Vec<usize>,
    pub reference: Vec<[f64; 3]>,
    pub neighbors: Vec<Vec<usize>>,
    stationary: Vec<[bool; 3]>,
    follow: Vec<[bool; 3]>,
    material_fixed: Vec<[bool; 3]>,
    alpha: f64,
    gamma: f64,
    scale: [f64; 3],
}

impl Grid {
    /// Builds unique edge neighbors and all original boundary masks.
    ///
    /// # Errors
    /// Rejects non-global constraints, disconnected nodes, and malformed controls.
    pub fn new(model: &Model) -> Result<Self, String> {
        let node_ids: Vec<_> = model.nodes.keys().copied().collect();
        let indices: BTreeMap<_, _> = node_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let reference = node_ids.iter().map(|id| model.nodes[id]).collect();
        let mut neighbors = vec![BTreeSet::new(); node_ids.len()];
        for quad in &model.elements {
            for a in 0..4 {
                let i = *indices.get(&quad.nodes[a]).ok_or("missing grid node")?;
                let j = *indices
                    .get(&quad.nodes[(a + 1) % 4])
                    .ok_or("missing grid node")?;
                if i == j {
                    return Err("collapsed grid edge".into());
                }
                neighbors[i].insert(j);
                neighbors[j].insert(i);
            }
        }
        if neighbors.iter().any(BTreeSet::is_empty) {
            return Err("isolated grid node".into());
        }
        let mut stationary = vec![[false; 3]; node_ids.len()];
        let mut follow = stationary.clone();
        let mut material_fixed = stationary.clone();
        for b in &model.grid_boundaries {
            if b.skew != 0 {
                return Err("non-global grid constraint".into());
            }
            for id in &b.nodes {
                let n = *indices.get(id).ok_or("missing grid boundary node")?;
                for d in 0..3 {
                    stationary[n][d] |= b.translation[d];
                    follow[n][d] |= b.rotation[d];
                }
            }
        }
        for b in &model.material_boundaries {
            if b.skew != 0 {
                return Err("non-global material constraint".into());
            }
            for id in &b.nodes {
                let n = *indices.get(id).ok_or("missing material boundary node")?;
                for d in 0..3 {
                    material_fixed[n][d] |= b.translation[d];
                }
            }
        }
        let rows = model
            .cards
            .get("/ALE/GRID/DONEA")
            .ok_or("missing Donea control")?;
        let values = rows[0]
            .split_whitespace()
            .map(|s| s.parse::<f64>().map_err(|_| "invalid Donea control"))
            .collect::<Result<Vec<_>, _>>()?;
        if values.len() != 5 || values.iter().any(|v| !v.is_finite()) {
            return Err("invalid Donea controls".into());
        }
        // HM_READ_ALE_GRID defaults zero velocity scales to one and gamma to 100.
        let gamma = if values[1] == 0. { 100. } else { values[1] };
        let scale = std::array::from_fn(|i| {
            if values[i + 2] == 0. {
                1.
            } else {
                values[i + 2]
            }
        });
        Ok(Self {
            node_ids,
            reference,
            neighbors: neighbors
                .into_iter()
                .map(|n| n.into_iter().collect())
                .collect(),
            stationary,
            follow,
            material_fixed,
            alpha: values[0],
            gamma,
            scale,
        })
    }

    /// Applies the original material constraints to nodal velocity.
    ///
    /// # Errors
    /// Rejects missing nodes and nonfinite velocities.
    pub fn constrain_material(&self, velocity: &mut [[f64; 3]]) -> Result<(), String> {
        self.validate(velocity)?;
        for (v, mask) in velocity.iter_mut().zip(&self.material_fixed) {
            for d in 0..3 {
                if mask[d] {
                    v[d] = 0.;
                }
            }
        }
        Ok(())
    }

    fn validate(&self, state: &[[f64; 3]]) -> Result<(), String> {
        if state.len() != self.node_ids.len() || state.iter().flatten().any(|v| !v.is_finite()) {
            return Err("incomplete or nonfinite grid state".into());
        }
        Ok(())
    }

    /// Computes Donea mesh velocity and enforces original ALE boundary conditions.
    ///
    /// `position` is the current mesh, `previous` its preceding grid velocity.
    /// Material velocity is mutable because ALEWDX stops radial motion when a
    /// node would cross the symmetry axis. All coordinates remain spatial XYZ.
    ///
    /// # Errors
    /// Rejects invalid timesteps, incomplete states, and collapsed mesh edges.
    pub fn velocity(
        &self,
        position: &[[f64; 3]],
        previous: &[[f64; 3]],
        material: &mut [[f64; 3]],
        dt: f64,
    ) -> Result<Vec<[f64; 3]>, String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid grid timestep".into());
        }
        self.validate(position)?;
        self.validate(previous)?;
        self.validate(material)?;
        let mut result = vec![[0.; 3]; position.len()];
        for (i, adjacent) in self.neighbors.iter().enumerate() {
            let count = adjacent.len() as f64;
            let mut length = 0.;
            let mut restoring = [0.; 3];
            for &j in adjacent {
                let distance = (0..3)
                    .map(|d| (position[j][d] - position[i][d]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance <= 1e-20 || !distance.is_finite() {
                    return Err("collapsed Donea edge".into());
                }
                length += distance;
                for (d, r) in restoring.iter_mut().enumerate() {
                    *r += ((position[j][d] - self.reference[j][d])
                        - (position[i][d] - self.reference[i][d]))
                        / distance;
                    result[i][d] += previous[j][d] / count;
                }
            }
            for (d, r) in restoring.iter().enumerate() {
                result[i][d] += self.alpha * length * r / (count * count * dt);
                if material[i][d] != 0. {
                    result[i][d] = self.scale[d]
                        * material[i][d]
                        * (result[i][d] / material[i][d]).clamp(1. - self.gamma, 1. + self.gamma);
                }
            }
        }
        // ALEWDX calls stationary BCS2V before following BCS3V.
        for (i, w) in result.iter_mut().enumerate() {
            for (d, value) in w.iter_mut().enumerate() {
                if self.stationary[i][d] {
                    *value = 0.;
                }
                if self.follow[i][d] {
                    *value = material[i][d];
                }
            }
            if position[i][1] + dt * w[1] < 0. {
                w[1] = 0.;
                material[i][1] = 0.;
            }
        }
        self.validate(&result)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_grid_preserves_distinct_material_and_mesh_constraints() {
        let model = Model::original().unwrap();
        let grid = Grid::new(&model).unwrap();
        let mut v: Vec<_> = grid
            .node_ids
            .iter()
            .map(|id| model.initial_velocity[id])
            .collect();
        grid.constrain_material(&mut v).unwrap();
        let w = grid
            .velocity(&grid.reference, &v, &mut v.clone(), 0.001)
            .unwrap();
        for b in &model.grid_boundaries {
            for id in &b.nodes {
                let i = grid.node_ids.binary_search(id).unwrap();
                for d in 0..3 {
                    if b.rotation[d] {
                        assert_eq!(w[i][d], v[i][d]);
                    } else if b.translation[d] {
                        assert_eq!(w[i][d], 0.);
                    }
                }
            }
        }
        // Each 5x50 quad component has 306 nodes and 555 unique edges.
        assert_eq!(grid.neighbors.iter().map(Vec::len).sum::<usize>(), 2220);
        assert!(w.iter().flatten().all(|v| v.is_finite()));
    }

    fn chain() -> Grid {
        Grid {
            node_ids: vec![1, 2, 3],
            reference: vec![[0., 1., 0.], [0., 2., 0.], [0., 3., 0.]],
            neighbors: vec![vec![1], vec![0, 2], vec![1]],
            stationary: vec![[false; 3]; 3],
            follow: vec![[false; 3]; 3],
            material_fixed: vec![[false; 3]; 3],
            alpha: 0.05,
            gamma: 1.,
            scale: [1.; 3],
        }
    }

    #[test]
    fn previous_velocity_and_displacement_drive_grid_motion() {
        let g = chain();
        let mut x = g.reference.clone();
        x[1][1] += 0.2;
        let old = vec![[0., 0., 2.], [0., 0., 99.], [0., 0., 4.]];
        let w = g.velocity(&x, &old, &mut vec![[0.; 3]; 3], 0.1).unwrap();
        assert_eq!(w[1][2], 3.); // Previous edge-neighbor velocities, not material velocity.
        // Center restoring term = .05*(1.2+.8)/(.1*4)*(-.2/1.2-.2/.8).
        assert!((w[1][1] + 5. / 48.).abs() < 1e-14);
    }

    #[test]
    fn axis_crossing_stops_grid_and_material_radial_motion() {
        let g = chain();
        let old = vec![[0., -20., 0.]; 3];
        let mut v = old.clone();
        let w = g.velocity(&g.reference, &old, &mut v, 1.).unwrap();
        assert!(w.iter().all(|v| v[1] == 0.));
        assert!(v.iter().all(|v| v[1] == 0.));
        assert!(g.velocity(&g.reference, &old, &mut v, 0.).is_err());
    }
}
