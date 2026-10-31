//! Finite-rotation planar springs with axial and shear constitutive histories.
//!
//! Shear increments integrate current length times chord rotation minus mean
//! nodal rotation. Local transverse direction and angles are clockwise from
//! the chord. The shear force supplies equal nodal couples, preserving angular
//! momentum. Optional bending resists relative nodal rotation. Torsion and
//! out-of-plane modes are not included. Refine timesteps for shear and work.

// Rust guideline compliant 2026-02-21

use super::{TabulatedSpring, TabulatedSpringState};

/// A planar beam-spring with axial and shear response.
#[derive(Debug, Clone)]
pub struct PlanarSpringBeam {
    axial: TabulatedSpring,
    shear: TabulatedSpring,
    bending: Option<TabulatedSpring>,
}

/// History for one planar beam-spring element.
#[derive(Debug, Clone)]
pub struct PlanarSpringBeamState {
    reference_length: f64,
    previous_chord: [f64; 2],
    previous_angles: [f64; 2],
    shear_deformation: f64,
    axial: TabulatedSpringState,
    shear: TabulatedSpringState,
    bending: TabulatedSpringState,
}

/// Current element forces, local deformations and absorbed work.
#[derive(Debug, Clone, Copy)]
pub struct PlanarSpringBeamResponse {
    /// Cartesian forces acting on the two nodes.
    pub forces: [[f64; 2]; 2],
    /// Nodal couples, positive clockwise.
    pub moments: [f64; 2],
    /// Local axial and transverse force resultants.
    pub resultants: [f64; 2],
    /// Axial extension and accumulated shear displacement.
    pub deformations: [f64; 2],
    /// Bending moment conjugate to the second minus first clockwise rotation.
    pub bending_moment: f64,
    /// Cumulative constitutive work, including hysteretic dissipation.
    pub work: f64,
}

fn chord(nodes: [[f64; 2]; 2]) -> [f64; 2] {
    assert!(nodes.iter().flatten().all(|x| x.is_finite()));
    let chord = [nodes[1][0] - nodes[0][0], nodes[1][1] - nodes[0][1]];
    let length = chord[0].hypot(chord[1]);
    assert!(length.is_finite() && length > 0.0);
    chord
}

impl PlanarSpringBeamState {
    /// Creates a stress-free state with zero nodal rotations.
    ///
    /// # Panics
    /// Panics for nonfinite coordinates or zero/nonfinite node separation.
    pub fn new(reference_nodes: [[f64; 2]; 2]) -> Self {
        let previous_chord = chord(reference_nodes);
        Self {
            reference_length: previous_chord[0].hypot(previous_chord[1]),
            previous_chord,
            previous_angles: [0.0; 2],
            shear_deformation: 0.0,
            axial: TabulatedSpringState::default(),
            shear: TabulatedSpringState::default(),
            bending: TabulatedSpringState::default(),
        }
    }
}

impl PlanarSpringBeam {
    /// Creates an element with independent axial and shear constitutive laws.
    pub fn new(axial: TabulatedSpring, shear: TabulatedSpring) -> Self {
        Self {
            axial,
            shear,
            bending: None,
        }
    }

    /// Adds an independent law resisting relative nodal rotation.
    #[must_use]
    pub fn with_bending(mut self, bending: TabulatedSpring) -> Self {
        self.bending = Some(bending);
        self
    }

    /// Advances to new nodal coordinates and clockwise rotations in radians.
    ///
    /// Chord rotation increments use the shortest signed angle; the caller must
    /// resolve rotations with less than pi per step. The mean-length midpoint
    /// rule is second-order for smooth motion. Constitutive reversals can lower
    /// the observed order, so always verify timestep convergence.
    ///
    /// # Panics
    /// Panics for invalid geometry or angles, or invalid constitutive input.
    pub fn advance(
        &self,
        state: &mut PlanarSpringBeamState,
        nodes: [[f64; 2]; 2],
        angles: [f64; 2],
    ) -> PlanarSpringBeamResponse {
        assert!(angles.iter().all(|x| x.is_finite()));
        let current = chord(nodes);
        let previous = state.previous_chord;
        let length = current[0].hypot(current[1]);
        let old_length = previous[0].hypot(previous[1]);
        let rotation = (previous[1] * current[0] - previous[0] * current[1])
            .atan2(previous[0] * current[0] + previous[1] * current[1]);
        let nodal_rotation =
            0.5 * ((angles[0] - state.previous_angles[0]) + (angles[1] - state.previous_angles[1]));
        state.shear_deformation += 0.5 * (length + old_length) * (rotation - nodal_rotation);
        let axial = length - state.reference_length;
        let force = self.axial.advance(&mut state.axial, axial);
        let shear = self
            .shear
            .advance(&mut state.shear, state.shear_deformation);
        let direction = current.map(|v| v / length);
        let transverse = [direction[1], -direction[0]];
        let first = std::array::from_fn(|i| force * direction[i] + shear * transverse[i]);
        let bending_moment = self.bending.as_ref().map_or(0.0, |law| {
            law.advance(&mut state.bending, angles[1] - angles[0])
        });
        state.previous_chord = current;
        state.previous_angles = angles;
        PlanarSpringBeamResponse {
            forces: [first, first.map(|v| -v)],
            moments: [
                0.5 * length * shear + bending_moment,
                0.5 * length * shear - bending_moment,
            ],
            resultants: [force, shear],
            deformations: [axial, state.shear_deformation],
            bending_moment,
            work: state.axial.work() + state.shear.work() + state.bending.work(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::solid::{beam::SpringHardening, plasticity::funct::Funct1D};

    fn beam() -> PlanarSpringBeam {
        let law = TabulatedSpring::new(
            100.0,
            Funct1D::new(vec![-10.0, 10.0], vec![-1000.0, 1000.0]).unwrap(),
            SpringHardening::Elastic,
        );
        PlanarSpringBeam::new(law.clone(), law)
    }

    #[test]
    fn rigid_rotation_and_translation_produce_no_strain_or_work() {
        let model = beam();
        let mut state = PlanarSpringBeamState::new([[0.0, 0.0], [0.0, 1.0]]);
        for step in 1..=100 {
            let theta = step as f64 * 0.1;
            let result = model.advance(
                &mut state,
                [[5.0, 2.0], [5.0 + theta.sin(), 2.0 + theta.cos()]],
                [theta; 2],
            );
            assert!(result.resultants.iter().all(|x| x.abs() < 1e-10));
            assert!(result.work.abs() < 1e-10);
        }
    }

    #[test]
    fn shear_forces_and_couples_balance_total_moment() {
        let model = beam();
        let mut state = PlanarSpringBeamState::new([[0.0, 0.0], [0.0, 1.0]]);
        let result = model.advance(&mut state, [[0.0, 0.0], [0.2, 1.0]], [0.0, 0.0]);
        let force_moment = 0.2 * result.forces[1][1] - result.forces[1][0];
        assert!((force_moment - result.moments.iter().sum::<f64>()).abs() < 1e-10);
        for i in 0..2 {
            assert!((result.forces[0][i] + result.forces[1][i]).abs() < 1e-10);
        }
        assert!(result.work > 0.0);
    }

    #[test]
    fn pure_relative_rotation_has_equal_opposite_bending_moments() {
        let bending = TabulatedSpring::new(
            1000.0,
            Funct1D::new(vec![-1.0, 1.0], vec![-1000.0, 1000.0]).unwrap(),
            SpringHardening::Elastic,
        );
        let model = beam().with_bending(bending);
        let nodes = [[0.0, 0.0], [1.0, 0.0]];
        let mut state = PlanarSpringBeamState::new(nodes);
        // Equal opposite rotations leave mean rotation (and shear) zero.
        let result = model.advance(&mut state, nodes, [-0.1, 0.1]);
        assert!(
            result
                .forces
                .iter()
                .flatten()
                .all(|force| force.abs() < 1e-12)
        );
        assert_eq!(result.moments, [200.0, -200.0]);
        assert!((result.work - 20.0).abs() < 1e-12);
    }
}
