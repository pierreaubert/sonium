//! Complete original322-shell state and global assembly on all786 declared nodes.
//!
//! Assembly starts from virgin physical histories. Every element advances from
//! current native positions and velocities; no source response is consumed.

// Rust guideline compliant 2026-10-09
use super::{material, model, shell, tube};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
#[derive(Debug, Clone)]
pub(crate) struct System {
    pub(crate) node_ids: Vec<i64>,
    pub(crate) element_ids: Vec<i64>,
    pub(crate) states: Vec<shell::State>,
    corners: Vec<[usize; 4]>,
    material: material::Material,
    pub(super) pool: Option<Arc<rayon::ThreadPool>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_elements_preserve_serial_assembly_and_evolving_work_exactly() {
        let model = model::Model::original().unwrap();
        let mut parallel = System::virgin(&model).unwrap();
        parallel.pool = Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        ));
        let mut serial = parallel.clone();
        serial.pool = None;
        let velocity = parallel
            .node_ids
            .iter()
            .map(|id| std::array::from_fn(|d| 100. * ((*id as f64) * (d + 1) as f64 * 0.013).sin()))
            .collect::<Vec<[f64; 6]>>();
        for epoch in 0..12 {
            let positions = parallel
                .node_ids
                .iter()
                .zip(&velocity)
                .map(|(id, v)| {
                    std::array::from_fn(|d| {
                        model.nodes[id].position[d] + epoch as f64 * 1e-7 * v[d]
                    })
                })
                .collect::<Vec<[f64; 3]>>();
            let a = parallel.advance(&positions, &velocity, 1e-7).unwrap();
            let b = serial.advance(&positions, &velocity, 1e-7).unwrap();
            assert_eq!(a.resisting, b.resisting);
            assert_eq!(a.stiffness, b.stiffness);
            assert_eq!(a.energy, b.energy);
            assert_eq!(a.damping_work, b.damping_work);
            assert_eq!(a.plastic_work, b.plastic_work);
        }
    }
}
#[derive(Debug)]
pub(crate) struct Assembly {
    /// Positive resisting forces/moments in the complete declared node order.
    pub(crate) resisting: Vec<[f64; 6]>,
    pub(crate) stiffness: Vec<[f64; 2]>,
    pub(crate) energy: [f64; 2],
    pub(crate) damping_work: f64,
    pub(crate) plastic_work: f64,
    pub(crate) evaluated_shells: usize,
}
impl System {
    /// Initializes every physical shell from the admitted original model.
    ///
    /// # Errors
    /// Rejects incomplete declared nodes/elements, invalid physical corners or
    /// nonpositive section thickness.
    pub(crate) fn virgin(model: &model::Model) -> Result<Self, String> {
        if model.nodes.len() != 786 || model.shells.len() != 322 {
            return Err("incomplete original shell-system scope".into());
        }
        let node_ids = model.nodes.keys().copied().collect::<Vec<_>>();
        let slots = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let mut element_ids = Vec::new();
        let mut seen = BTreeSet::new();
        let mut corners = Vec::new();
        let mut states = Vec::new();
        for q in &model.shells {
            if !seen.insert(q.id) {
                return Err("duplicate original physical shell".into());
            }
            let mut indices = [0; 4];
            for (slot, node) in indices.iter_mut().zip(q.nodes) {
                *slot = *slots.get(&node).ok_or("missing physical shell node")?;
            }
            element_ids.push(q.id);
            corners.push(indices);
            states.push(shell::State::virgin(model.thickness)?);
        }
        // A dedicated pool bounds scheduling overhead on high-core-count hosts.
        // The serial setting remains available for reproducible timing checks.
        let threads = std::env::var("MINIQA_AUTO_SELECTION_THREADS")
            .map_or(Ok(4), |s| s.parse::<usize>().map_err(|e| e.to_string()))?;
        if !(1..=32).contains(&threads) {
            return Err("auto-selection shell threads must be1..32".into());
        }
        let pool = if threads == 1 {
            None
        } else {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| e.to_string())?,
            ))
        };
        Ok(Self {
            node_ids,
            element_ids,
            states,
            corners,
            material: material::Material::original(model),
            pool,
        })
    }
    /// Advances all shells and assembles their physical resisting loads transactionally.
    ///
    /// # Errors
    /// Rejects missing/nonfinite declared nodal data, invalid element evolution,
    /// nonfinite assembly or incomplete original state coverage. Prior histories
    /// remain unchanged if any element fails.
    pub(crate) fn advance(
        &mut self,
        positions: &[[f64; 3]],
        velocities: &[[f64; 6]],
        dt: f64,
    ) -> Result<Assembly, String> {
        if positions.len() != self.node_ids.len()
            || velocities.len() != self.node_ids.len()
            || self.states.len() != 322
            || self.corners.len() != 322
            || self.element_ids.len() != 322
            || positions
                .iter()
                .flatten()
                .chain(velocities.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("incomplete or nonfinite original shell nodal/state coverage".into());
        }
        let mut next = Vec::with_capacity(322);
        let mut resisting = vec![[0.; 6]; self.node_ids.len()];
        let mut stiffness = vec![[0.; 2]; self.node_ids.len()];
        let mut energy = [0.; 2];
        let mut damping_work = 0.;
        let mut plastic_work = 0.;
        let evaluate = |index: usize| -> Result<_, String> {
            let old = &self.states[index];
            let corners = &self.corners[index];
            let id = self.element_ids[index];
            let frame = tube::frame::Frame::new(corners.map(|n| positions[n]))?;
            let k = tube::mass_scaling::stiffness(frame.local, frame.area, old.section.thickness)?;
            let result = shell::advance(
                old,
                self.material,
                shell::Increment {
                    corners: corners.map(|n| positions[n]),
                    velocity: std::array::from_fn(|i| velocities[corners[i / 6]][i % 6]),
                    dt,
                },
            )
            .map_err(|e| format!("original shell{id}: {e}"))?;
            if result.area <= 0.
                || result
                    .rates
                    .iter()
                    .chain([result.yield_stress].iter())
                    .chain(&result.plastic_factor)
                    .any(|v| !v.is_finite())
            {
                return Err(format!(
                    "nonfinite original shell{id} section/kinematic output"
                ));
            }
            Ok((result, k))
        };
        // Indexed collection preserves physical element order. Only independent
        // element calculations run concurrently; nodal sums retain serial FP order.
        let updates = if let Some(pool) = &self.pool {
            pool.install(|| {
                (0..self.states.len())
                    .into_par_iter()
                    .map(evaluate)
                    .collect::<Vec<_>>()
            })
        } else {
            (0..self.states.len()).map(evaluate).collect::<Vec<_>>()
        };
        for (update, corners) in updates.into_iter().zip(&self.corners) {
            let (result, k) = update?;
            for (i, node) in corners.iter().enumerate() {
                for d in 0..6 {
                    resisting[*node][d] += result.force[6 * i + d];
                }
                for d in 0..2 {
                    stiffness[*node][d] += k[i][d];
                }
            }
            for (total, value) in energy.iter_mut().zip(result.state.energy()) {
                *total += value;
            }
            damping_work += result.state.stabilization.damping_work;
            plastic_work += result.state.plastic_work;
            next.push(result.state);
        }
        if resisting
            .iter()
            .flatten()
            .chain(stiffness.iter().flatten())
            .chain(energy.iter())
            .chain([damping_work, plastic_work].iter())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite original full-shell assembly".into());
        }
        let evaluated_shells = next.len();
        self.states = next;
        Ok(Assembly {
            resisting,
            stiffness,
            energy,
            damping_work,
            plastic_work,
            evaluated_shells,
        })
    }
}
