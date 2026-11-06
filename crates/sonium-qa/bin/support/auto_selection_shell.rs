//! Complete original QEPH shell element evolution and global resisting loads.
//!
//! Current physical corners and velocities drive the native frame, finite-step
//! correction, projection, material, stabilization and force transpose. Source
//! checkpoint states are consumed only by the separate operator validation.

// Rust guideline compliant 2026-10-09
use super::{material, tube};
#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct State {
    pub(crate) section: material::State,
    pub(crate) stabilization: tube::stabilization::State,
    pub(crate) plastic_work: f64,
}
impl State {
    /// Initializes all physical section and stabilization histories to zero.
    ///
    /// # Errors
    /// Rejects nonpositive or nonfinite physical thickness.
    pub(crate) fn virgin(thickness: f64) -> Result<Self, String> {
        Ok(Self {
            section: material::State::new(thickness)?,
            stabilization: Default::default(),
            plastic_work: 0.,
        })
    }
    pub(crate) fn energy(&self) -> [f64; 2] {
        std::array::from_fn(|i| self.section.energy[i] + self.stabilization.internal_work[i])
    }
}
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Increment {
    pub(crate) corners: [[f64; 3]; 4],
    /// Global translations/angular velocities, six components per corner.
    pub(crate) velocity: [f64; 24],
    pub(crate) dt: f64,
}
#[derive(Debug)]
pub(crate) struct Update {
    pub(crate) state: State,
    /// Positive global resisting loads, before nodal force accumulation.
    pub(crate) force: [f64; 24],
    pub(crate) area: f64,
    pub(crate) rates: [f64; 25],
    pub(crate) yield_stress: f64,
    pub(crate) plastic_factor: [f64; 2],
}
/// Composes every original shell stage without mutating the prior element.
///
/// # Errors
/// Rejects invalid geometry/kinematics, failed section/stabilization updates,
/// nonfinite work or decreasing material plastic history.
pub(crate) fn advance(
    old: &State,
    law: material::Material,
    input: Increment,
) -> Result<Update, String> {
    if !old.plastic_work.is_finite() || old.plastic_work < 0. {
        return Err("invalid original shell plastic work".into());
    }
    let frame = tube::frame::Frame::new(input.corners)?;
    let local = frame.local_dofs(input.velocity);
    let corrected = tube::step::correct(frame.local, local, input.dt)?;
    let op = tube::kinematics::Operators::new(frame.local)?;
    let rates = op.rates(corrected)?;
    let thickness = old.section.thickness;
    let update = material::advance(
        &old.section,
        law,
        material::Increment {
            area: frame.area,
            thickness,
            dt: input.dt,
            membrane: std::array::from_fn(|i| rates[i] * input.dt),
            curvature: std::array::from_fn(|i| rates[5 + i] * input.dt),
            shear: [rates[4] * input.dt, rates[3] * input.dt],
        },
    )?;
    let mut next = old.clone();
    next.section = update.state;
    let a11 = law.young / (1. - law.poisson * law.poisson);
    let stabilization = tube::stabilization::Stabilization::with_parameters(
        frame.local,
        tube::stabilization::Parameters {
            // Source THK0 is the physical thickness entering the material call.
            thickness,
            a11,
            a12: law.poisson * a11,
            shear: law.young / (2. * (1. + law.poisson)),
            density: law.density,
            damping: 0.015000000000000003,
        },
    )?;
    let hourglass = stabilization.advance(
        &mut next.stabilization,
        tube::stabilization::Increment {
            rate: std::array::from_fn(|i| rates[8 + i]),
            dt: input.dt,
            membrane: std::array::from_fn(|i| next.section.force[i]),
            bending: next.section.moment,
            yield_stress: update.yield_stress,
            plastic_factor: update.plastic_factor,
            active: true,
        },
    )?;
    let mut generalized = [0.; 25];
    for i in 0..3 {
        generalized[i] = frame.area * thickness * next.section.force[i];
        generalized[5 + i] = frame.area * thickness * thickness * next.section.moment[i];
    }
    generalized[3] = frame.area * thickness * next.section.force[4];
    generalized[4] = frame.area * thickness * next.section.force[3];
    for i in 0..6 {
        generalized[8 + i] = hourglass.elastic[i] + hourglass.damping[i];
    }
    let force = frame.global_dofs(op.forces(generalized)?);
    // MULAWC's original LAW2 plastic-work ledger uses the trapezoidal
    // plane-stress Von Mises value and physical section integration widths.
    let equivalent =
        |s: [f64; 5]| (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[2] * s[2]).sqrt();
    for ((old, new), weight) in old
        .section
        .points
        .iter()
        .zip(next.section.points)
        .zip([0.125, 0.25, 0.25, 0.25, 0.125])
    {
        let plastic = new.plastic - old.plastic;
        if plastic < 0. {
            return Err("decreasing original shell plastic strain".into());
        }
        next.plastic_work += 0.5
            * (equivalent(old.stress) + equivalent(new.stress))
            * plastic
            * (weight * thickness)
            * frame.area;
    }
    if force
        .iter()
        .chain(next.energy().iter())
        .chain([next.plastic_work].iter())
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite complete original QEPH element".into());
    }
    Ok(Update {
        state: next,
        force,
        area: frame.area,
        rates,
        yield_stress: update.yield_stress,
        plastic_factor: update.plastic_factor,
    })
}
