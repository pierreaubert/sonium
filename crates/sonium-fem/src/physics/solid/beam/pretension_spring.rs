//! Linear pretension spring with irreversible locking on unloading.
//!
//! The activated spring shortens along its pretension envelope until motion
//! reverses or the available slide is exhausted. Subsequent motion follows the
//! locked stiffness. Sensor scheduling and nodal dynamics belong to the caller.

// Rust guideline compliant 2026-02-21

/// Activated axial pretension law with TYPE32 `Ilock=2` behavior.
#[derive(Debug, Clone, Copy)]
pub struct PretensionSpring {
    locked_stiffness: f64,
    sliding_stiffness: f64,
    pretension: f64,
}

/// History of an activated pretension spring.
#[derive(Debug, Clone, Copy)]
pub struct PretensionSpringState {
    deformation: f64,
    force: f64,
    energy: f64,
    locked: bool,
}

impl PretensionSpring {
    /// Creates a linear pretension envelope and its locked stiffness.
    ///
    /// Positive force denotes tension and negative deformation denotes shortening.
    /// Activation occurs at zero deformation. This law accepts resolved physical
    /// parameters, rather than the mutually dependent fields of a TYPE32 card.
    ///
    /// # Panics
    ///
    /// Panics unless both stiffnesses are finite and positive, locked stiffness
    /// is at least sliding stiffness, and pretension is finite and nonnegative.
    #[must_use]
    pub fn new(locked_stiffness: f64, sliding_stiffness: f64, pretension: f64) -> Self {
        assert!(locked_stiffness.is_finite() && locked_stiffness > 0.0);
        assert!(sliding_stiffness.is_finite() && sliding_stiffness > 0.0);
        assert!(locked_stiffness >= sliding_stiffness);
        assert!(pretension.is_finite() && pretension >= 0.0);
        Self {
            locked_stiffness,
            sliding_stiffness,
            pretension,
        }
    }

    /// Activates the spring at its undeformed position.
    ///
    /// Initial stored energy is the area under the linear pretension envelope.
    #[must_use]
    pub fn activate(&self) -> PretensionSpringState {
        PretensionSpringState {
            deformation: 0.0,
            force: self.pretension,
            energy: 0.5 * self.pretension.powi(2) / self.sliding_stiffness,
            locked: self.pretension == 0.0,
        }
    }

    /// Advances force and work along a piecewise linear deformation increment.
    ///
    /// An increment crossing the end of the slide is split at zero force,
    /// preserving work without requiring the timestep to hit that event.
    ///
    /// # Panics
    ///
    /// Panics for nonfinite deformation.
    pub fn advance(&self, state: &mut PretensionSpringState, deformation: f64) {
        assert!(deformation.is_finite());
        let delta = deformation - state.deformation;
        if !state.locked && delta > 0.0 {
            state.locked = true;
        }
        if !state.locked {
            let end_slide = -self.pretension / self.sliding_stiffness;
            if deformation < end_slide {
                state.energy += 0.5 * state.force * (end_slide - state.deformation);
                state.deformation = end_slide;
                state.force = 0.0;
                state.locked = true;
            }
        }
        let stiffness = if state.locked {
            self.locked_stiffness
        } else {
            self.sliding_stiffness
        };
        let delta = deformation - state.deformation;
        let force = state.force + stiffness * delta;
        state.energy += 0.5 * (state.force + force) * delta;
        state.deformation = deformation;
        state.force = force;
    }
}

impl PretensionSpringState {
    /// Returns tensile force.
    #[must_use]
    pub fn force(&self) -> f64 {
        self.force
    }

    /// Returns initial stored energy plus integrated mechanical work.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Reports whether the spring has irreversibly locked.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.locked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_type32_locks_on_first_reversal() {
        let spring = PretensionSpring::new(100_000.0, 100.0, 100.0);
        let mut state = spring.activate();
        spring.advance(&mut state, -0.2);
        assert!(!state.is_locked());
        assert!((state.force() - 80.0).abs() < 1e-10);
        assert!((state.energy() - 32.0).abs() < 1e-10);
        spring.advance(&mut state, -0.1);
        assert!(state.is_locked());
        assert!((state.force() - 10_080.0).abs() < 1e-10);
        assert!((state.energy() - 540.0).abs() < 1e-10);
        spring.advance(&mut state, -0.3);
        assert!((state.force() + 9_920.0).abs() < 1e-10);
        spring.advance(&mut state, -0.2);
        assert!((state.energy() - 32.0).abs() < 1e-9);
    }

    #[test]
    fn crossing_end_of_slide_preserves_work() {
        let spring = PretensionSpring::new(100_000.0, 100.0, 100.0);
        let mut one_step = spring.activate();
        spring.advance(&mut one_step, -1.2);
        let mut split = spring.activate();
        spring.advance(&mut split, -1.0);
        spring.advance(&mut split, -1.2);
        assert!(one_step.is_locked());
        assert!((one_step.force() + 20_000.0).abs() < 1e-8);
        assert!((one_step.energy() - 2_000.0).abs() < 1e-8);
        assert!((one_step.energy() - split.energy()).abs() < 1e-10);
    }
}
