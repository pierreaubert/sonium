//! Original seven-spring frame, constitutive evolution, and global acting loads.
//!
//! Initialization accepts native positions after physical interface setup.
//! No reference response enters the production update or global assembly.

// Rust guideline compliant 2026-10-09
use super::{frame, loads, model, spring};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct State {
    pub(crate) constitutive: spring::State,
    pub(crate) y: [f64; 3],
    pub(crate) error: [f64; 3],
}
#[derive(Debug)]
pub(crate) struct Step {
    pub(crate) state: State,
    pub(crate) loads: loads::Loads,
}
/// Advances the complete physical spring from its prior state and current motion.
///
/// # Errors
/// Rejects nonfinite motion, negative timesteps, and invalid element evolution.
pub(crate) fn advance(
    law: &spring::Law,
    old: &State,
    nodes: [[f64; 3]; 2],
    velocity: [[f64; 6]; 2],
    dt: f64,
) -> Result<Step, String> {
    let translation = velocity.map(|v| [v[0], v[1], v[2]]);
    let angular = velocity.map(|v| [v[3], v[4], v[5]]);
    let f = frame::advance(frame::Increment {
        previous_y: old.y,
        previous_error: old.error,
        nodes,
        velocity: translation,
        angular,
        dt,
    })?;
    let next = law.advance(
        &old.constitutive,
        spring::Increment {
            half_frame: f.half,
            angular,
            velocity: translation,
            length: f.length,
            half_length: f.half_length,
            dt,
        },
    )?;
    // R4CUM3 assembles rupture-epoch forces before the next inactive update.
    let loads = loads::loads(loads::Input {
        frame: f.full,
        length: f.length,
        resultants: next.force,
    })?;
    Ok(Step {
        state: State {
            constitutive: next,
            y: f.y,
            error: f.error,
        },
        loads,
    })
}
#[derive(Debug, Clone)]
pub(crate) struct System {
    pub(crate) node_ids: Vec<i64>,
    pub(crate) element_ids: Vec<i64>,
    pub(crate) states: Vec<State>,
    ends: Vec<[usize; 2]>,
    law: spring::Law,
    stiffness: [f64; 6],
}
#[derive(Debug)]
pub(crate) struct Assembly {
    /// Physical acting forces and moments; shell resisting loads are subtracted.
    pub(crate) acting: Vec<[f64; 6]>,
    pub(crate) stiffness: Vec<[f64; 2]>,
    pub(crate) energy: f64,
    pub(crate) inactive_springs: usize,
    pub(crate) evaluated_springs: usize,
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
impl System {
    /// Initializes all original springs at native interface-adjusted positions.
    ///
    /// The original Iskew=0 spring axes use the global Y direction projected
    /// perpendicular to each chord, as in starter R4BUF3.
    ///
    /// # Errors
    /// Rejects incomplete, duplicate, nonfinite, degenerate, or unsupported models.
    pub(crate) fn virgin(model: &model::Model, positions: &[[f64; 3]]) -> Result<Self, String> {
        if model.nodes.len() != 786
            || positions.len() != 786
            || model.springs.len() != 7
            || positions.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("incomplete or nonfinite original spring-system scope".into());
        }
        let law = spring::Law::original(model)?;
        let node_ids = model.nodes.keys().copied().collect::<Vec<_>>();
        let slots = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let mut seen = BTreeSet::new();
        let mut element_ids = Vec::with_capacity(7);
        let mut ends = Vec::with_capacity(7);
        let mut states = Vec::with_capacity(7);
        for q in &model.springs {
            if !seen.insert(q.id) {
                return Err("duplicate original physical spring".into());
            }
            let mut indices = [0; 2];
            for (slot, id) in indices.iter_mut().zip(q.nodes) {
                *slot = *slots.get(&id).ok_or("missing physical spring node")?;
            }
            let chord =
                std::array::from_fn(|d| positions[indices[1]][d] - positions[indices[0]][d]);
            let size = length(chord);
            let transverse = cross(chord, [0., 1., 0.]);
            let mut y = cross(transverse, chord);
            let norm = length(y);
            // This original deck has seven nonzero near-X chords, never the
            // starter's ambiguous-axis fallback. Reject unsupported geometry.
            if !size.is_finite() || size <= 1e-15 || !norm.is_finite() || norm <= 1e-15 {
                return Err("degenerate original spring initialization".into());
            }
            y = y.map(|v| v / norm);
            states.push(State {
                constitutive: spring::State::virgin(size)?,
                y,
                error: [0.; 3],
            });
            ends.push(indices);
            element_ids.push(q.id);
        }
        Ok(Self {
            node_ids,
            element_ids,
            states,
            ends,
            law,
            stiffness: std::array::from_fn(|i| model.spring_property[1 + 3 * i][0]),
        })
    }
    /// Advances every spring and commits histories after complete finite assembly.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite nodal data, invalid state coverage, or any
    /// failed element; prior histories remain unchanged on error.
    pub(crate) fn advance(
        &mut self,
        positions: &[[f64; 3]],
        velocities: &[[f64; 6]],
        dt: f64,
    ) -> Result<Assembly, String> {
        if positions.len() != self.node_ids.len()
            || velocities.len() != self.node_ids.len()
            || self.states.len() != 7
            || self.ends.len() != 7
            || self.element_ids.len() != 7
            || positions
                .iter()
                .flatten()
                .chain(velocities.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("incomplete or nonfinite original spring nodal/state coverage".into());
        }
        let mut next = Vec::with_capacity(7);
        let mut acting = vec![[0.; 6]; self.node_ids.len()];
        let mut stiffness = vec![[0.; 2]; self.node_ids.len()];
        let mut energy = 0.;
        let mut inactive_springs = 0;
        for ((old, ends), id) in self.states.iter().zip(&self.ends).zip(&self.element_ids) {
            let result = advance(
                &self.law,
                old,
                ends.map(|n| positions[n]),
                ends.map(|n| velocities[n]),
                dt,
            )
            .map_err(|e| format!("original spring{id}: {e}"))?;
            for (i, n) in ends.iter().enumerate() {
                for d in 0..3 {
                    acting[*n][d] += result.loads.force[i][d];
                    acting[*n][3 + d] += result.loads.moment[i][d];
                }
                if result.state.constitutive.active == 1. {
                    // R4DEF3/R2LEN3: all original envelope slope factors are1,
                    // and all damping coefficients vanish. Both ends receive
                    // the largest translational and rotational bounds.
                    let chord = std::array::from_fn::<_, 3, _>(|d| {
                        positions[ends[1]][d] - positions[ends[0]][d]
                    });
                    let length = length(chord);
                    stiffness[*n][0] += self.stiffness[..3].iter().copied().fold(0., f64::max);
                    stiffness[*n][1] += self.stiffness[3..].iter().copied().fold(0., f64::max)
                        + self.stiffness[1].max(self.stiffness[2]) * length * length;
                }
            }
            energy += result.state.constitutive.energy;
            inactive_springs += usize::from(result.state.constitutive.active == 0.);
            next.push(result.state);
        }
        if !energy.is_finite() || acting.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite original spring assembly".into());
        }
        self.states = next;
        Ok(Assembly {
            acting,
            stiffness,
            energy,
            inactive_springs,
            evaluated_springs: 7,
        })
    }
}
