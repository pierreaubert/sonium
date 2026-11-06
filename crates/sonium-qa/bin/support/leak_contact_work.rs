//! Independent finite-gap contact work on actual constrained node drifts.
//!
//! Radial spring integration, damping, geometry/search changes and source energy
//! rounding remain explicit. Geometry defects are numerical, not dissipation.
//! Deactivation and singular frozen-coordinate crossings fail closed.

// Rust guideline compliant 2026-10-09
use super::native::Coupled;
use std::collections::{BTreeMap, BTreeSet};
type Vector = [f64; 3];
type Key = (i64, i64);
fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
/// Evaluates the independently integrated radial force potential.
fn potential(k: f64, gap: f64, overlap: f64) -> Result<f64, String> {
    if [k, gap, overlap].iter().any(|v| !v.is_finite()) || k < 0. || gap <= 0. || overlap >= gap {
        return Err("invalid or singular finite-gap work coordinate".into());
    }
    let x = overlap.max(0.) / gap;
    let integral = if x < 0.25 {
        // Integrated geometric force series avoids cancellation at tiny overlap.
        let mut power = x * x;
        let mut sum = power / 2.;
        let mut exponent = 3.;
        loop {
            power *= x;
            let next = sum + power / exponent;
            if next == sum {
                break sum;
            }
            sum = next;
            exponent += 1.;
        }
    } else {
        -x - (-x).ln_1p()
    };
    Ok(0.5 * k * gap * gap * integral)
}
fn elastic(k: f64, gap: f64, u: f64) -> f64 {
    0.5 * k * gap * u / (gap - u)
}
fn damping(k: f64, gap: f64, u: f64, mass: f64, vn: f64) -> f64 {
    let remaining = gap - u;
    let stiffness = 0.5 * k * gap / remaining;
    let mut square = 2. * stiffness * mass;
    if vn < 0. {
        square /= remaining / gap;
    }
    (0.05 * square.sqrt() + 0.4_f64.powi(2) * 2. * mass * (-vn).max(0.) / remaining) * vn
}
#[derive(Debug)]
struct Pair {
    nodes: Vec<i64>,
    weights: Vec<f64>,
    forces: Vec<Vector>,
    normal: Vector,
    stiffness: f64,
    gap: f64,
    overlap: f64,
    elastic: f64,
    damping: f64,
    energy: f64,
    source_energy: f64,
    damping_power: f64,
}
impl Pair {
    fn check(&self) -> Result<(), String> {
        let scale = self.elastic.abs().max(self.damping.abs()).max(1.);
        if (self.energy - self.source_energy).abs() > 2e-12 * self.energy.abs().max(1.) {
            return Err("source contact energy disagrees with independent force primitive".into());
        }
        for (&weight, force) in self.weights.iter().zip(&self.forces) {
            for (&n, &f) in self.normal.iter().zip(force) {
                if !f.is_finite()
                    || (f - weight * n * (self.elastic - self.damping)).abs() > 2e-12 * scale
                {
                    return Err(
                        "contact force disagrees with independent elastic/damping split".into(),
                    );
                }
            }
        }
        Ok(())
    }
}
#[derive(Debug)]
pub(crate) struct Snapshot {
    positions: BTreeMap<i64, Vector>,
    pairs: [BTreeMap<Key, Pair>; 2],
}
impl Snapshot {
    /// Captures original active pairs without mutating contact search or motion.
    ///
    /// # Errors
    /// Rejects incomplete contacts, deactivation, singular potentials or force/energy mismatches.
    pub(crate) fn capture(state: &Coupled) -> Result<Self, String> {
        let m = &state.mechanics;
        let c7 = m
            .face_contact
            .as_ref()
            .ok_or("missing original TYPE7 contact")?;
        let c11 = m
            .edge_contact
            .as_ref()
            .ok_or("missing original TYPE11 contact")?;
        if !c7.inactive.is_empty() || !c11.inactive.is_empty() {
            return Err("contact deactivation energy remains unsupported by this ledger".into());
        }
        let mut result = Self {
            positions: m
                .nodes
                .iter()
                .map(|(&id, n)| (id, n.state.position))
                .collect(),
            pairs: std::array::from_fn(|_| BTreeMap::new()),
        };
        let loads7 = m.face_loads.as_ref().ok_or("missing TYPE7 pair loads")?;
        for &(secondary, index) in &loads7.pairs {
            let f = c7.faces.get(index).ok_or("missing original contact face")?;
            let input = super::native::mechanics::type7::pair::Input {
                master: f.nodes.map(|id| m.nodes[&id].state.position),
                master_velocity: f.nodes.map(|id| m.nodes[&id].state.velocity),
                secondary: m.nodes[&secondary].state.position,
                secondary_velocity: m.nodes[&secondary].state.velocity,
                secondary_mass: m.nodes[&secondary].parameters.mass,
                pair_stiffness: f.stiffness,
                gap: c7.gap,
                dt: m.previous_dt,
                triangle: f.triangle,
            };
            let r = super::native::mechanics::type7::pair::evaluate(input)?
                .ok_or("missing active TYPE7 pair")?;
            let d = damping(
                f.stiffness,
                c7.gap,
                r.overlap,
                input.secondary_mass,
                r.interpolation_normal_velocity,
            );
            let p = Pair {
                nodes: std::iter::once(secondary).chain(f.nodes).collect(),
                weights: std::iter::once(1.).chain(r.weights.map(|w| -w)).collect(),
                forces: std::iter::once(r.secondary_force)
                    .chain(r.master_forces)
                    .collect(),
                normal: r.normal,
                stiffness: f.stiffness,
                gap: c7.gap,
                overlap: r.overlap,
                elastic: elastic(f.stiffness, c7.gap, r.overlap),
                damping: d,
                energy: potential(f.stiffness, c7.gap, r.overlap)?,
                source_energy: r.elastic_energy,
                damping_power: d * r.interpolation_normal_velocity,
            };
            p.check()?;
            result.pairs[0].insert((secondary, index as i64), p);
        }
        let loads11 = m.edge_loads.as_ref().ok_or("missing TYPE11 pair loads")?;
        for &(secondary, index) in &loads11.pairs {
            let a = c11.edges.get(secondary).ok_or("missing secondary edge")?;
            let b = c11.edges.get(index).ok_or("missing main edge")?;
            let input = super::native::mechanics::type11::pair::Input {
                secondary: a.nodes.map(|id| m.nodes[&id].state.position),
                main: b.nodes.map(|id| m.nodes[&id].state.position),
                secondary_velocity: a.nodes.map(|id| m.nodes[&id].state.velocity),
                main_velocity: b.nodes.map(|id| m.nodes[&id].state.velocity),
                secondary_mass: a.nodes.map(|id| m.nodes[&id].parameters.mass),
                main_mass: b.nodes.map(|id| m.nodes[&id].parameters.mass),
                secondary_stiffness: a.stiffness,
                main_stiffness: b.stiffness,
                gap: c11.gap,
                dt: if m.previous_dt > 0. {
                    m.previous_dt
                } else {
                    1.
                },
            };
            let r = super::native::mechanics::type11::pair::evaluate(input)?;
            let k = a.stiffness * b.stiffness / (a.stiffness + b.stiffness).max(1e-20);
            let w = r.geometry.weights;
            let velocity: Vector = std::array::from_fn(|i| {
                w[0] * input.secondary_velocity[0][i] + w[1] * input.secondary_velocity[1][i]
                    - w[2] * input.main_velocity[0][i]
                    - w[3] * input.main_velocity[1][i]
            });
            let vn = dot(r.normal, velocity);
            let mass = (w[0] * input.secondary_mass[0] + w[1] * input.secondary_mass[1])
                .min(w[2] * input.main_mass[0] + w[3] * input.main_mass[1]);
            let e = elastic(k, r.force_gap, r.overlap);
            let d = damping(k, r.force_gap, r.overlap, mass, vn).min(e);
            let p = Pair {
                nodes: a.nodes.into_iter().chain(b.nodes).collect(),
                weights: vec![w[0], w[1], -w[2], -w[3]],
                forces: r.forces.to_vec(),
                normal: r.normal,
                stiffness: k,
                gap: r.force_gap,
                overlap: r.overlap,
                elastic: e,
                damping: d,
                energy: potential(k, r.force_gap, r.overlap)?,
                source_energy: r.elastic_energy,
                damping_power: d * vn,
            };
            p.check()?;
            result.pairs[1].insert((secondary as i64, index as i64), p);
        }
        for (family, expected, count) in [
            (0, loads7.elastic_energy, loads7.active_pairs),
            (1, loads11.elastic_energy, loads11.active_pairs),
        ] {
            let energy = result.pairs[family]
                .values()
                .map(|p| p.source_energy)
                .sum::<f64>();
            if result.pairs[family].len() != count
                || !energy.is_finite()
                || (energy - expected).abs() > 2e-12 * expected.abs().max(1.)
            {
                return Err(
                    "complete contact pair-energy coverage disagrees with original assembly".into(),
                );
            }
        }
        Ok(result)
    }
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Family {
    pub(crate) pair_drifts: usize,
    pub(crate) activated_pairs: usize,
    pub(crate) exited_pairs: usize,
    pub(crate) applied_work: f64,
    pub(crate) source_energy_change: f64,
    pub(crate) damping_work: f64,
    pub(crate) sampled_physical_damping: f64,
    pub(crate) damping_sampling_defect: f64,
    pub(crate) radial_time_quadrature_defect: f64,
    pub(crate) geometry_search_energy_change: f64,
    pub(crate) source_energy_rounding_change: f64,
    pub(crate) component_closure: f64,
    pub(crate) worst_local_scaled_closure: f64,
    pub(crate) force_times_velocity_work: f64,
    pub(crate) coordinate_drift_rounding_work: f64,
}
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Ledger {
    pub(crate) steps: usize,
    pub(crate) families: [Family; 2],
}
impl Ledger {
    /// Accounts for all old/new contact pairs on the completed actual node drift.
    ///
    /// # Errors
    /// Rejects contact deactivation, singular frozen-coordinate updates or nonclosing local work.
    pub(crate) fn advance(mut self, old: Snapshot, next: &Coupled) -> Result<Self, String> {
        let new = Snapshot::capture(next)?;
        for family in 0..2 {
            let keys: BTreeSet<_> = old.pairs[family]
                .keys()
                .chain(new.pairs[family].keys())
                .copied()
                .collect();
            let total = &mut self.families[family];
            for key in keys {
                let before = old.pairs[family].get(&key);
                let after = new.pairs[family].get(&key);
                let new_energy = after.map_or(0., |p| p.energy);
                let new_source = after.map_or(0., |p| p.source_energy);
                let old_source = before.map_or(0., |p| p.source_energy);
                let old_energy = before.map_or(0., |p| p.energy);
                let mut applied = 0.;
                let mut damping_work = 0.;
                let mut quadrature = 0.;
                let mut physical = 0.;
                let mut frozen = 0.;
                if let Some(p) = before {
                    let mut relative = [0.; 3];
                    for ((&node, &w), &force) in p.nodes.iter().zip(&p.weights).zip(&p.forces) {
                        let position = new
                            .positions
                            .get(&node)
                            .ok_or("missing new contact drift node")?;
                        let old_position = old
                            .positions
                            .get(&node)
                            .ok_or("missing old contact drift node")?;
                        let drift = sub(*position, *old_position);
                        for i in 0..3 {
                            relative[i] += w * drift[i];
                        }
                        applied += dot(force, drift);
                        let ideal = next.mechanics.nodes[&node]
                            .state
                            .velocity
                            .map(|v| v * next.mechanics.previous_dt);
                        total.force_times_velocity_work += dot(force, ideal);
                        total.coordinate_drift_rounding_work += dot(force, sub(drift, ideal));
                    }
                    let radial = dot(p.normal, relative);
                    frozen = potential(p.stiffness, p.gap, p.overlap - radial)?;
                    quadrature = p.elastic * radial + frozen - p.energy;
                    damping_work = -p.damping * radial;
                    physical = p.damping_power * next.mechanics.previous_dt;
                    total.pair_drifts += 1;
                } else {
                    total.activated_pairs += 1;
                }
                if after.is_none() {
                    total.exited_pairs += 1;
                }
                let geometry = new_energy - frozen;
                let rounding = (new_source - new_energy) - (old_source - old_energy);
                let source_change = new_source - old_source;
                let closure =
                    applied + source_change - damping_work - quadrature - geometry - rounding;
                let scale = [
                    applied.abs(),
                    source_change.abs(),
                    damping_work.abs(),
                    quadrature.abs(),
                    geometry.abs(),
                ]
                .into_iter()
                .fold(1_f64, f64::max);
                if !closure.is_finite() || closure.abs() / scale > 1e-10 {
                    return Err("independent finite contact-drift components do not close".into());
                }
                total.applied_work += applied;
                total.source_energy_change += source_change;
                total.damping_work += damping_work;
                total.sampled_physical_damping += physical;
                total.damping_sampling_defect += damping_work + physical;
                total.radial_time_quadrature_defect += quadrature;
                total.geometry_search_energy_change += geometry;
                total.source_energy_rounding_change += rounding;
                total.component_closure += closure;
                total.worst_local_scaled_closure =
                    total.worst_local_scaled_closure.max(closure.abs() / scale);
            }
            if [
                total.applied_work,
                total.source_energy_change,
                total.damping_work,
                total.sampled_physical_damping,
                total.damping_sampling_defect,
                total.radial_time_quadrature_defect,
                total.geometry_search_energy_change,
                total.source_energy_rounding_change,
                total.component_closure,
                total.worst_local_scaled_closure,
                total.force_times_velocity_work,
                total.coordinate_drift_rounding_work,
            ]
            .iter()
            .any(|v| !v.is_finite())
            {
                return Err("nonfinite contact-drift work ledger".into());
            }
        }
        self.steps += 1;
        Ok(self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radial_potential_matches_independent_high_precision_constants_and_tiny_overlap() {
        assert!((potential(3., 2., 0.1).unwrap() - 0.007759766325303202).abs() < 2e-17);
        for u in [1e-12, 1e-30] {
            assert!((potential(3., 2., u).unwrap() / (0.75 * u * u) - 1.).abs() < 1e-12);
        }
        assert_eq!(potential(3., 2., -0.1).unwrap(), 0.);
        assert!(potential(3., 2., 2.).is_err());
        assert!(potential(3., 2., f64::NAN).is_err());
    }
}
