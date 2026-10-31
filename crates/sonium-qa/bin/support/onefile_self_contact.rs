//! Full original TYPE7 node-to-shell self-contact force assembly.
//!
//! Uses a conservative expanded-box search, retaining every nearby pair except
//! nodes belonging to the face itself. The original starter reports no initial
//! impacts. Gap=1.5 is the shell-thickness default confirmed by the starter.

// Rust guideline compliant 2026-02-21
use super::State;
use serde::Serialize;
use sonium_fem::physics::solid::contact::{
    gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
};
use std::collections::BTreeMap;

#[derive(Debug, Default, PartialEq)]
pub struct ContactAccounting {
    pub active_pairs: usize,
    pub elastic_energy: f64,
    pub normal_dissipation: f64,
    pub interpolation_power_defect: f64,
    pub geometric_power_defect: f64,
}

/// Diagnostic time integrals; numerical defects are not physical dissipation.
#[derive(Debug, Default, Serialize)]
pub struct ContactWork {
    pub normal_dissipation: f64,
    pub interpolation_defect: f64,
    pub geometric_defect: f64,
    #[serde(skip)]
    previous_power: [f64; 3],
}

impl ContactWork {
    /// Integrates sampled powers over the preceding motion with the trapezoidal rule.
    ///
    /// # Errors
    /// Rejects nonfinite power, negative dissipation or invalid elapsed time.
    pub fn record(&mut self, report: &ContactAccounting, elapsed: f64) -> Result<(), String> {
        let power = [
            report.normal_dissipation,
            report.interpolation_power_defect,
            report.geometric_power_defect,
        ];
        if !elapsed.is_finite()
            || elapsed < 0.
            || power.iter().any(|x| !x.is_finite())
            || power[0] < 0.
        {
            return Err("invalid onefile contact-work sample".into());
        }
        let increment: [f64; 3] =
            std::array::from_fn(|i| 0.5 * elapsed * (self.previous_power[i] + power[i]));
        self.normal_dissipation += increment[0];
        self.interpolation_defect += increment[1];
        self.geometric_defect += increment[2];
        self.previous_power = power;
        Ok(())
    }
}

impl State {
    /// Adds the original frictionless TYPE7 self-contact forces to a nodal map.
    ///
    /// Reports penalty energy and power defects separately; none is silently
    /// treated as physical dissipation. Force assembly does not advance time.
    ///
    /// # Errors
    /// Rejects incomplete maps, nonfinite kinematics, or invalid contact geometry.
    /// A failed cycle must be abandoned because earlier pair forces remain added.
    pub fn add_self_contact(
        &self,
        force: &mut BTreeMap<usize, [f64; 6]>,
    ) -> Result<ContactAccounting, String> {
        self.contact_forces::<true>(force)
    }

    fn contact_forces<const INDEXED: bool>(
        &self,
        force: &mut BTreeMap<usize, [f64; 6]>,
    ) -> Result<ContactAccounting, String> {
        if force.keys().ne(self.model.nodes.keys())
            || force
                .values()
                .flatten()
                .chain(self.position.values().flatten())
                .chain(self.velocity.values().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("invalid onefile self-contact state".into());
        }
        // I7STI3: STFAC=1, shell stiffness=t*E, STFN=1. I7FOR3 uses
        // half this pair stiffness. IVIS2=0 selects VISCA=1e-4.
        let gap = 1.5;
        let stiffness = 1.5 * 199355.;
        let damping = GapContactDamping {
            normal_ratio: 0.05,
            quadratic_ratio: 1e-4,
            tangential_ratio: 0.,
            friction: 0.,
        };
        let mut accounting = ContactAccounting::default();
        // Conservative x-range indexing avoids scanning all 833 nodes for
        // every face. Retain original candidate order for identical sums.
        let mut indexed: Vec<_> = self.model.node_groups[&6]
            .iter()
            .enumerate()
            .map(|(order, &node)| (order, node, self.position[&node]))
            .collect();
        indexed.sort_by(|a, b| a.2[0].total_cmp(&b.2[0]));
        let mut candidates: Vec<&(usize, usize, [f64; 3])> = Vec::new();
        for q in &self.model.quads {
            let master = q.nodes.map(|n| self.position[&n]);
            let velocity = q
                .nodes
                .map(|n| std::array::from_fn(|d| self.velocity[&n][d]));
            let lo: [f64; 3] = std::array::from_fn(|d| {
                master.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min) - gap
            });
            let hi: [f64; 3] = std::array::from_fn(|d| {
                master
                    .iter()
                    .map(|p| p[d])
                    .fold(f64::NEG_INFINITY, f64::max)
                    + gap
            });
            candidates.clear();
            let begin = indexed.partition_point(|entry| entry.2[0] < lo[0]);
            let end = indexed.partition_point(|entry| entry.2[0] <= hi[0]);
            if INDEXED {
                candidates.extend(
                    indexed[begin..end]
                        .iter()
                        .filter(|entry| (1..3).all(|d| entry.2[d] >= lo[d] && entry.2[d] <= hi[d])),
                );
            } else {
                // Exhaustive oracle retained for full-mesh differential tests.
                candidates.extend(
                    indexed
                        .iter()
                        .filter(|entry| (0..3).all(|d| entry.2[d] >= lo[d] && entry.2[d] <= hi[d])),
                );
            }
            candidates.sort_unstable_by_key(|entry| entry.0);
            for &&(_, n, p) in &candidates {
                if q.nodes.contains(&n) {
                    continue;
                }
                let Some(response) = quad_gap_response(
                    master,
                    velocity,
                    p,
                    std::array::from_fn(|d| self.velocity[&n][d]),
                    self.acceleration_mass[&n][0],
                    stiffness,
                    gap,
                    damping,
                )?
                else {
                    continue;
                };
                accounting.active_pairs += 1;
                accounting.elastic_energy += response.response.elastic.energy;
                accounting.normal_dissipation += response.response.normal_dissipation;
                accounting.interpolation_power_defect += response.interpolation_power_defect;
                accounting.geometric_power_defect += response.geometric_power_defect;
                for d in 0..3 {
                    force.get_mut(&n).unwrap()[d] += response.secondary_force[d];
                    for (slot, &node) in q.nodes.iter().enumerate() {
                        force.get_mut(&node).unwrap()[d] += response.master_forces[slot][d];
                    }
                }
            }
        }
        Ok(accounting)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indexed_search_matches_exhaustive_full_mesh_contact_forces_exactly() {
        let mut s = State::original().unwrap();
        for offset in [0.75, 1.5, 1.5000001] {
            s.position.insert(849, [5., 80. + offset, 5.]);
            s.velocity.insert(849, [0.3, -1., 0.2, 0., 0., 0.]);
            let mut indexed: BTreeMap<_, _> = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
            let mut exhaustive = indexed.clone();
            let a = s.contact_forces::<true>(&mut indexed).unwrap();
            let b = s.contact_forces::<false>(&mut exhaustive).unwrap();
            assert_eq!(a, b);
            assert_eq!(indexed, exhaustive);
        }
    }
    #[test]
    fn contact_work_integrates_linear_power_without_hiding_signed_defects() {
        let mut work = ContactWork::default();
        for (t, elapsed) in [(0., 0.), (0.2, 0.2), (0.5, 0.3)] {
            let report = ContactAccounting {
                normal_dissipation: 2. * t,
                interpolation_power_defect: -4. * t,
                geometric_power_defect: 6. * t,
                ..Default::default()
            };
            work.record(&report, elapsed).unwrap();
        }
        assert!((work.normal_dissipation - 0.25).abs() < 1e-14);
        assert!((work.interpolation_defect + 0.5).abs() < 1e-14);
        assert!((work.geometric_defect - 0.75).abs() < 1e-14);
        assert!(work.record(&ContactAccounting::default(), -0.1).is_err());
    }
    #[test]
    fn original_full_surface_has_no_initial_impacts() {
        let s = State::original().unwrap();
        assert_eq!(s.model.node_groups[&6].len(), 833);
        let mut f = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let c = s.add_self_contact(&mut f).unwrap();
        assert_eq!(c.active_pairs, 0);
        assert_eq!(c.elastic_energy, 0.);
        assert!(f.values().flatten().all(|&x| x == 0.));
    }

    #[test]
    fn active_pair_balances_nodal_force_and_opposes_approach() {
        let mut s = State::original().unwrap();
        // Isolate one original face for this assembly invariant; the separate
        // admission test above always uses all 768 faces and 833 candidates.
        s.model.quads.truncate(1);
        s.position.insert(849, [5., 80.75, 5.]);
        s.velocity.insert(849, [0., -1., 0., 0., 0., 0.]);
        let mut f = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let c = s.add_self_contact(&mut f).unwrap();
        assert_eq!(c.active_pairs, 1);
        assert!(c.elastic_energy > 0. && c.normal_dissipation > 0.);
        assert!(f[&849][1] > 0.);
        for d in 0..3 {
            assert!(f.values().map(|v| v[d]).sum::<f64>().abs() < 1e-9);
        }
        let power: f64 = f
            .iter()
            .map(|(n, f)| (0..3).map(|d| f[d] * s.velocity[n][d]).sum::<f64>())
            .sum();
        assert!(power < 0.);
        assert!(c.interpolation_power_defect.abs() < 1e-9);
        assert!(c.geometric_power_defect.abs() < 1e-9);
    }
}
