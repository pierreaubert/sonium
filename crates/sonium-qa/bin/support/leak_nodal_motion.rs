//! Selected 3D ACCELE/BCS10/VELOCITY/DEPLA nodal kick and drift.

// Rust guideline compliant 2026-02-21
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) translation_fixed: bool,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct State {
    pub(crate) position: [f64; 3],
    pub(crate) displacement: [f64; 3],
    pub(crate) velocity: [f64; 3],
    pub(crate) angular: [f64; 3],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    /// Total applied force/moment after subtracting the internal resistance.
    pub(crate) force: [f64; 6],
    pub(crate) previous_dt: f64,
    pub(crate) dt: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) state: State,
    /// Constrained acceleration before VELOCITY clears the acceleration arrays.
    pub(crate) acceleration: [f64; 6],
    /// Support force on the node; retained separately from the applied force.
    pub(crate) reaction: [f64; 6],
    /// Impulse from clearing a preexisting velocity at a fixed translation.
    pub(crate) velocity_projection_impulse: [f64; 3],
    pub(crate) wall: super::wall::Projection,
}
impl State {
    /// Evaluates the original positive-mass free-rotation nodal update.
    ///
    /// Uses the reciprocal multiplication in ACCELE and the staggered
    /// HALF*(DT1+DT2) velocity interval from RESOL. Global fixed translations
    /// clear both acceleration and velocity before the kick. DEPLA increments
    /// displacement and position independently with the updated velocity.
    ///
    /// # Errors
    /// Rejects invalid masses, timesteps, nonfinite input or overflowing output.
    pub(crate) fn advance(self, p: Parameters, step: Step) -> Result<Response, String> {
        self.advance_with_wall(p, step, None)
    }
    /// Applies optional fixed-plane projection between boundary conditions and kick.
    ///
    /// # Errors
    /// Rejects invalid inputs or overflowing nodal/wall observations.
    pub(crate) fn advance_with_wall(
        self,
        p: Parameters,
        step: Step,
        wall: Option<&super::wall::PlaneWall>,
    ) -> Result<Response, String> {
        if [p.mass, p.inertia, step.dt]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !step.previous_dt.is_finite()
            || step.previous_dt < 0.
            || self
                .position
                .iter()
                .chain(&self.displacement)
                .chain(&self.velocity)
                .chain(&self.angular)
                .chain(&step.force)
                .any(|v| !v.is_finite())
        {
            return Err("invalid original nodal motion input".into());
        }
        let inverse_mass = 1. / p.mass;
        let inverse_inertia = 1. / p.inertia;
        let velocity_dt = 0.5 * (step.previous_dt + step.dt);
        let mut acceleration = std::array::from_fn(|i| {
            step.force[i] * if i < 3 { inverse_mass } else { inverse_inertia }
        });
        let mut reaction = [0.; 6];
        let mut velocity_projection_impulse = [0.; 3];
        let mut state = self;
        if p.translation_fixed {
            for i in 0..3 {
                acceleration[i] = 0.;
                state.velocity[i] = 0.;
                reaction[i] = -step.force[i];
                velocity_projection_impulse[i] = -p.mass * self.velocity[i];
            }
        }
        let wall = match wall {
            Some(wall) => wall.project(
                state.position,
                &mut state.velocity,
                &mut acceleration,
                p.mass,
                step.previous_dt,
                step.dt,
            ),
            None => super::wall::Projection::default(),
        };
        for i in 0..3 {
            state.velocity[i] += velocity_dt * acceleration[i];
            state.angular[i] += velocity_dt * acceleration[i + 3];
            let drift = step.dt * state.velocity[i];
            state.displacement[i] += drift;
            state.position[i] += drift;
        }
        if !inverse_mass.is_finite()
            || !inverse_inertia.is_finite()
            || !velocity_dt.is_finite()
            || !wall.reported_work.is_finite()
            || !wall.kinetic_loss.is_finite()
            || wall.node_impulse.iter().any(|v| !v.is_finite())
            || state
                .position
                .iter()
                .chain(&state.displacement)
                .chain(&state.velocity)
                .chain(&state.angular)
                .chain(&acceleration)
                .chain(&reaction)
                .chain(&velocity_projection_impulse)
                .any(|v| !v.is_finite())
        {
            return Err("overflowing original nodal motion response".into());
        }
        Ok(Response {
            state,
            acceleration,
            reaction,
            velocity_projection_impulse,
            wall,
        })
    }
}
