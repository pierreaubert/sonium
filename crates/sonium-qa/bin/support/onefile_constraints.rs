//! Original fixed supports and translation-only rigid-body constraint operations.
//!
//! Master 851 has only its x translation free. All 33 slave nodes, including
//! the 16 without shell mass, follow that translation. The moving wall master
//! 850 remains independent. Contact reactions must be assembled before reduction.

// Rust guideline compliant 2026-02-21
use super::State;
use std::collections::BTreeMap;

impl State {
    /// Corrects slave accelerations after all walls, following translation-only RGBODV.
    ///
    /// Keeps the current velocities intact. The subsequent DT12 velocity update
    /// makes every slave match the rigid master's predictor, including slaves
    /// whose velocities were modified by a stationary wall.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite accelerations or a nonpositive velocity interval.
    pub fn correct_rigid_acceleration(
        &self,
        acceleration: &mut BTreeMap<usize, [f64; 6]>,
        velocity_dt: f64,
    ) -> Result<(), String> {
        if !velocity_dt.is_finite()
            || velocity_dt <= 0.
            || acceleration.keys().ne(self.model.nodes.keys())
            || acceleration
                .values()
                .flatten()
                .chain(self.velocity.values().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("invalid post-wall rigid correction".into());
        }
        let target = self.velocity[&851][0] + velocity_dt * acceleration[&851][0];
        for node in &self.model.node_groups[&9] {
            let a = acceleration.get_mut(node).unwrap();
            for (d, component) in a.iter_mut().enumerate() {
                *component =
                    (if d == 0 { target } else { 0. } - self.velocity[node][d]) / velocity_dt;
            }
        }
        Ok(())
    }

    /// Enforces the original fixed and rigid kinematic constraints.
    ///
    /// # Errors
    /// Rejects nonfinite native positions or velocities before mutation.
    pub fn project_constraints(&mut self) -> Result<(), String> {
        if self
            .position
            .values()
            .flatten()
            .chain(self.velocity.values().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite onefile kinematics".into());
        }
        for &(node, d) in &self.model.fixed_dofs {
            self.velocity.get_mut(&node).unwrap()[d] = 0.;
            if d < 3 {
                self.position.get_mut(&node).unwrap()[d] = self.model.nodes[&node][d];
            }
        }
        let displacement = self.position[&851][0] - self.model.nodes[&851][0];
        let speed = self.velocity[&851][0];
        for node in &self.model.node_groups[&9] {
            let mut position = self.model.nodes[node];
            position[0] += displacement;
            self.position.insert(*node, position);
            self.velocity.insert(*node, [speed, 0., 0., 0., 0., 0.]);
        }
        Ok(())
    }

    /// Reduces assembled forces and lifts accelerations through the rigid constraint.
    ///
    /// Slave forces contribute to the master generalized x force before division
    /// by the aggregated mass. No slave mass or force is counted twice. Fixed
    /// accelerations vanish; full nodal force input remains available for reactions.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite force maps or nonfinite accelerations.
    pub fn constrained_acceleration(
        &self,
        force: &BTreeMap<usize, [f64; 6]>,
    ) -> Result<BTreeMap<usize, [f64; 6]>, String> {
        if force.keys().ne(self.model.nodes.keys())
            || force.values().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid onefile assembled force".into());
        }
        let mut acceleration: BTreeMap<_, _> =
            self.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        for &(node, d) in &self.independent_dofs {
            acceleration.get_mut(&node).unwrap()[d] =
                force[&node][d] / self.acceleration_mass[&node][d];
        }
        let total = force[&851][0]
            + self.model.node_groups[&9]
                .iter()
                .map(|n| force[n][0])
                .sum::<f64>();
        let rigid_acceleration = total / self.rigid_mass;
        acceleration.get_mut(&851).unwrap()[0] = rigid_acceleration;
        for node in &self.model.node_groups[&9] {
            acceleration.get_mut(node).unwrap()[0] = rigid_acceleration;
        }
        if acceleration.values().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite onefile constrained acceleration".into());
        }
        Ok(acceleration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn post_wall_correction_preserves_velocity_until_the_centered_update() {
        let mut s = State::original().unwrap();
        s.velocity.get_mut(&851).unwrap()[0] = 3.;
        let slave = s.model.node_groups[&9][0];
        s.velocity.insert(slave, [-2., 1., 0., 4., 0., 0.]);
        let before = s.velocity.clone();
        let mut a: BTreeMap<_, _> = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        a.get_mut(&851).unwrap()[0] = 2.;
        s.correct_rigid_acceleration(&mut a, 0.1).unwrap();
        assert_eq!(s.velocity, before);
        for n in &s.model.node_groups[&9] {
            for d in 0..6 {
                let predicted = s.velocity[n][d] + 0.1 * a[n][d];
                assert!((predicted - if d == 0 { 3.2 } else { 0. }).abs() < 1e-14);
            }
        }
    }
    #[test]
    fn original_rigid_translation_preserves_every_slave_offset_and_fixed_support() {
        let mut s = State::original().unwrap();
        s.position.get_mut(&851).unwrap()[0] += 2.;
        s.velocity.get_mut(&851).unwrap()[0] = 3.;
        s.velocity.get_mut(&851).unwrap()[1] = 9.;
        s.project_constraints().unwrap();
        for node in &s.model.node_groups[&9] {
            assert_eq!(
                s.position[node],
                [
                    s.model.nodes[node][0] + 2.,
                    s.model.nodes[node][1],
                    s.model.nodes[node][2]
                ]
            );
            assert_eq!(s.velocity[node], [3., 0., 0., 0., 0., 0.]);
        }
        assert_eq!(s.velocity[&850], [10., 0., 0., 0., 0., 0.]);
        for &(n, d) in &s.model.fixed_dofs {
            assert_eq!(s.velocity[&n][d], 0.);
        }
    }

    #[test]
    fn reduced_force_preserves_virtual_work_including_zero_mass_rigid_slaves() {
        let mut s = State::original().unwrap();
        for &(n, d) in &s.independent_dofs {
            s.velocity.get_mut(&n).unwrap()[d] = (n as f64 + 3. * d as f64) * 1e-4;
        }
        s.project_constraints().unwrap();
        let f: BTreeMap<_, _> = s
            .model
            .nodes
            .keys()
            .map(|&n| {
                (
                    n,
                    std::array::from_fn(|d| (n as f64 + 7. * d as f64) * 0.01),
                )
            })
            .collect();
        let a = s.constrained_acceleration(&f).unwrap();
        let full = f
            .iter()
            .map(|(n, f)| f.iter().zip(s.velocity[n]).map(|(f, v)| f * v).sum::<f64>())
            .sum::<f64>();
        let reduced = s
            .independent_dofs
            .iter()
            .map(|&(n, d)| s.acceleration_mass[&n][d] * a[&n][d] * s.velocity[&n][d])
            .sum::<f64>();
        assert!((full - reduced).abs() < 1e-12 * full.abs());
        for node in &s.model.node_groups[&9] {
            assert_eq!(a[node], a[&851]);
        }
        for &(n, d) in &s.model.fixed_dofs {
            assert_eq!(a[&n][d], 0.);
        }
    }
}
