//! Full original TYPE7 node-to-shell self-contact force assembly.
//!
//! Uses a conservative expanded-box search, retaining every nearby pair except
//! nodes belonging to the face itself. The original starter reports no initial
//! impacts. Gap=1.5 is the shell-thickness default confirmed by the starter.

// Rust guideline compliant 2026-02-21
use super::{NodeFields, State};
use serde::Serialize;
use sonium_fem::physics::solid::contact::{
    gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
};

// The stored drift velocity is at t_n-h/2. The preceding constrained
// acceleration predicts v(t_n) with O(h^2) error for smooth motion.
fn predict_velocity(stored: f64, previous_acceleration: f64, elapsed: f64) -> f64 {
    stored + 0.5 * elapsed * previous_acceleration
}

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
    fn contact_velocity(&self, node: usize) -> [f64; 3] {
        std::array::from_fn(|d| {
            let stored = self.velocity[&node][d];
            if self.centered_contact_damping {
                if self.model.fixed_dofs.contains(&(node, d)) {
                    0.
                } else {
                    predict_velocity(
                        stored,
                        self.previous_acceleration[&node][d],
                        self.contact_velocity_elapsed,
                    )
                }
            } else {
                stored
            }
        })
    }
    /// I7FOR3's IVIS2=0 quadratic coefficient, `ZEP4 = FOUR/TEN`.
    pub const TYPE7_QUADRATIC_DAMPING_RATIO: f64 = 0.4;

    /// Adds the original frictionless TYPE7 self-contact forces to a nodal map.
    ///
    /// Reports penalty energy and power defects separately; none is silently
    /// treated as physical dissipation. Force assembly does not advance time.
    ///
    /// # Errors
    /// Rejects incomplete maps, nonfinite kinematics, or invalid contact geometry.
    /// A failed cycle must be abandoned because earlier pair forces remain added.
    pub fn add_self_contact(&self, force: &mut NodeFields<6>) -> Result<ContactAccounting, String> {
        self.contact_forces::<true>(force)
    }

    fn contact_forces<const INDEXED: bool>(
        &self,
        force: &mut NodeFields<6>,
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
        // half this pair stiffness. IVIS2=0 selects VISCA=ZEP4=0.4;
        // the source constant is four tenths, not 10 to the power -4.
        let gap = 1.5;
        let stiffness = 1.5 * 199355.;
        let damping = GapContactDamping {
            normal_ratio: 0.05,
            quadratic_ratio: Self::TYPE7_QUADRATIC_DAMPING_RATIO,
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
            let velocity = q.nodes.map(|n| self.contact_velocity(n));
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
                    self.contact_velocity(n),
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
    fn current_time_contact_predictor_restores_second_order_on_smooth_contact() {
        // Manufactured motion stays in closed, frictionless TYPE7 contact.
        // The existing source-controlled kernel supplies its nonlinear force;
        // known external forcing makes y(t)=0.8-0.02*sin(t) the exact solution.
        // This tests time integration, independently of full-case references.
        fn error(dt: f64, centered: bool) -> f64 {
            let master = [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]];
            let damping = GapContactDamping {
                normal_ratio: 0.05,
                quadratic_ratio: 0.4,
                tangential_ratio: 0.,
                friction: 0.,
            };
            let force = |y: f64, v: f64| {
                quad_gap_response(
                    master,
                    [[0.; 3]; 4],
                    [0.5, y, 0.5],
                    [0., v, 0.],
                    1.,
                    1.,
                    1.,
                    damping,
                )
                .unwrap()
                .unwrap()
                .secondary_force[1]
            };
            let (mut y, mut stored, mut previous_a) = (0.8, -0.02, 0.);
            let steps = (1. / dt).round() as usize;
            let mut worst = 0_f64;
            for n in 0..=steps {
                let time = n as f64 * dt;
                let exact_y = 0.8 - 0.02 * time.sin();
                let exact_v = -0.02 * time.cos();
                let elapsed = if n == 0 { 0. } else { dt };
                let velocity = if centered {
                    predict_velocity(stored, previous_a, elapsed)
                } else {
                    stored
                };
                let a = force(y, velocity) - force(exact_y, exact_v) + 0.02 * time.sin();
                let observed = stored + 0.5 * elapsed * a;
                worst = worst
                    .max((y - exact_y).abs())
                    .max((observed - exact_v).abs());
                if n == steps {
                    break;
                }
                stored += 0.5 * (dt + elapsed) * a;
                y += dt * stored;
                previous_a = a;
            }
            worst
        }
        let lagged = [0.05, 0.025, 0.0125].map(|dt| error(dt, false));
        let predicted = [0.05, 0.025, 0.0125].map(|dt| error(dt, true));
        println!(
            "CONTACT_PREDICTOR_ORDER: {}",
            serde_json::json!({"verified":false,
            "scope":"smooth manufactured TYPE7 integration-order control, not full-case qualification",
            "timesteps":[0.05,0.025,0.0125],"lagged_errors":lagged,"predicted_errors":predicted,
            "lagged_refinement_ratios":[lagged[0]/lagged[1],lagged[1]/lagged[2]],
            "predicted_refinement_ratios":[predicted[0]/predicted[1],predicted[1]/predicted[2]]})
        );
        for errors in [lagged, predicted] {
            assert!(errors.iter().all(|v| v.is_finite() && *v > 0.));
        }
        for pair in predicted.windows(2) {
            assert!(pair[0] / pair[1] > 3.5, "predicted errors: {predicted:?}");
        }
        assert!(lagged[1] / lagged[2] < 2.5, "lagged errors: {lagged:?}");
        assert!(
            predicted[2] < lagged[2],
            "predicted {predicted:?}, lagged {lagged:?}"
        );
    }

    #[test]
    fn contact_prediction_preserves_stored_drift_velocity_and_default_behavior() {
        let mut state = State::original().unwrap();
        let node = 849;
        state.velocity.get_mut(&node).unwrap()[1] = -1.;
        state.previous_acceleration.get_mut(&node).unwrap()[1] = 2.;
        state.contact_velocity_elapsed = 0.1;
        assert_eq!(state.contact_velocity(node), [0., -1., 0.]);
        state.centered_contact_damping = true;
        assert_eq!(state.contact_velocity(node), [0., -0.9, 0.]);
        assert_eq!(state.velocity[&node], [0., -1., 0., 0., 0., 0.]);
        state.contact_velocity_elapsed = 0.;
        assert_eq!(state.contact_velocity(node), [0., -1., 0.]);
    }

    #[test]
    fn current_time_contact_prediction_respects_fixed_supports() {
        let mut state = State::original().unwrap();
        state.centered_contact_damping = true;
        state.contact_velocity_elapsed = 0.1;
        let (node, d) = *state.model.fixed_dofs.iter().find(|(_, d)| *d < 3).unwrap();
        state.previous_acceleration.get_mut(&node).unwrap()[d] = 2.;
        assert_eq!(state.contact_velocity(node)[d], 0.);
    }

    #[test]
    fn original_contact_caller_matches_compiled_source_damping_controls() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/onefile_rad/type7_damping_source_reference.json"
        ))
        .unwrap();
        assert_eq!(
            State::TYPE7_QUADRATIC_DAMPING_RATIO,
            reference["source_quadratic_ratio"].as_f64().unwrap()
        );
        for (control, centered) in reference["controls"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|control| [false, true].map(|centered| (control, centered)))
        {
            let mut state = State::original().unwrap();
            state.centered_contact_damping = centered;
            let nodes = state.model.quads[0].nodes;
            state.model.quads.truncate(1);
            for (_, velocity) in state.velocity.iter_mut() {
                *velocity = [0.; 6];
            }
            let p = &control["input"];
            let secondary: [f64; 3] = serde_json::from_value(p["secondary"].clone()).unwrap();
            let velocity: [f64; 3] =
                serde_json::from_value(p["secondary_velocity"].clone()).unwrap();
            state.position.insert(849, secondary);
            state
                .velocity
                .insert(849, [velocity[0], velocity[1], velocity[2], 0., 0., 0.]);
            if centered {
                // The independently compiled source sees the same instantaneous
                // velocity after prediction from a known staggered input.
                state.contact_velocity_elapsed = 0.1;
                state.previous_acceleration.get_mut(&849).unwrap()[1] = 2.;
                state.velocity.get_mut(&849).unwrap()[1] -= 0.1;
            }
            assert_eq!(
                state.acceleration_mass[&849][0],
                p["secondary_mass"].as_f64().unwrap()
            );
            let mut force = state
                .model
                .nodes
                .keys()
                .map(|&node| (node, [0.; 6]))
                .collect();
            let report = state.add_self_contact(&mut force).unwrap();
            assert_eq!(report.active_pairs, 1);
            let expected: [f64; 3] =
                serde_json::from_value(control["source_force"].clone()).unwrap();
            let masters: [[f64; 3]; 4] =
                serde_json::from_value(control["source_master_forces"].clone()).unwrap();
            for d in 0..3 {
                assert!((force[&849][d] - expected[d]).abs() <= 1e-11 * (1. + expected[d].abs()));
                for (i, node) in nodes.into_iter().enumerate() {
                    assert!(
                        (force[&node][d] - masters[i][d]).abs()
                            <= 1e-11 * (1. + masters[i][d].abs())
                    );
                }
            }
            let expected = control["source_normal_dissipation"].as_f64().unwrap();
            assert!((report.normal_dissipation - expected).abs() <= 1e-11 * (1. + expected.abs()));
        }
    }

    #[test]
    fn indexed_search_matches_exhaustive_full_mesh_contact_forces_exactly() {
        let mut s = State::original().unwrap();
        for offset in [0.75, 1.5, 1.5000001] {
            s.position.insert(849, [5., 80. + offset, 5.]);
            s.velocity.insert(849, [0.3, -1., 0.2, 0., 0., 0.]);
            let mut indexed: NodeFields<6> = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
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
