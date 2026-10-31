//! TYPE25 isotropic incremental friction for the default IFQ=10 branch.
//!
//! Matches I25FOR3 with ALPHA=1, INCONV=1 and double precision. History uses
//! the main-side force convention; the secondary receives its negative.
//! Search, history rollover, thermal coupling and orthotropic friction are
//! caller responsibilities.

// Rust guideline compliant 2026-02-21
/// Inputs for one active nonadhesive contact candidate.
#[derive(Debug, Clone, Copy)]
pub struct FrictionInput {
    /// Offset-adjusted penetration; zero skips force and history updates.
    pub penetration: f64,
    pub normal: [f64; 3],
    pub relative_velocity: [f64; 3],
    /// Normal force including normal damping, before adding friction.
    pub normal_force: [f64; 3],
    /// STIF0 before history reduction or the normal spring's half factor.
    pub candidate_stiffness: f64,
    pub coefficient: f64,
    /// DT12 used for the tangential spring increment.
    pub velocity_dt: f64,
    /// DT1 used for the source's contact-work diagnostic.
    pub dt: f64,
}

/// Tangential force and signed source work for one candidate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrictionResponse {
    /// Main-side tangential force, also stored in current history.
    pub main_force: [f64; 3],
    /// DT1 times relative velocity dotted with main force; not pure dissipation.
    pub source_work: f64,
}

/// Updates current friction history using the frozen previous-cycle force.
///
/// Projection onto the current tangent plane occurs after adding the spring
/// increment, including projection of the previous force. The Coulomb bound
/// uses the magnitude of the supplied normal force, including damping.
/// `source_work` can be negative during unloading; it is never clamped.
/// An exactly zero normal from canceling edge bisectors is valid. With its
/// corresponding zero normal force, Coulomb capping yields zero friction.
///
/// # Errors
/// Rejects nonfinite inputs, nonunit nonzero normals, negative penetration, stiffness
/// or coefficient, nonpositive timesteps, and overflow. Errors leave current
/// history unchanged.
pub fn evaluate_friction(
    input: FrictionInput,
    previous: [f64; 3],
    current: &mut [f64; 3],
) -> Result<FrictionResponse, &'static str> {
    if [
        input.penetration,
        input.candidate_stiffness,
        input.coefficient,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v < 0.)
        || [input.dt, input.velocity_dt]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        || input
            .normal
            .iter()
            .chain(&input.relative_velocity)
            .chain(&input.normal_force)
            .chain(&previous)
            .chain(current.iter())
            .any(|v| !v.is_finite())
    {
        return Err("invalid TYPE25 friction input");
    }
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if input.normal != [0.; 3] && (dot(input.normal, input.normal) - 1.).abs() > 1e-10 {
        return Err("TYPE25 friction normal must be unit length or exactly zero");
    }
    if input.penetration == 0. {
        return Ok(FrictionResponse::default());
    }
    let mut trial = std::array::from_fn(|i| {
        previous[i] + input.candidate_stiffness * input.relative_velocity[i] * input.velocity_dt
    });
    let normal_component = dot(trial, input.normal);
    for (i, force) in trial.iter_mut().enumerate() {
        *force -= normal_component * input.normal[i];
    }
    let trial_squared = dot(trial, trial).max(1e-30);
    let normal_squared = dot(input.normal_force, input.normal_force);
    if !trial_squared.is_finite()
        || !normal_squared.is_finite()
        || trial.iter().any(|x| !x.is_finite())
    {
        return Err("TYPE25 friction force overflow");
    }
    let scale = (input.coefficient * (normal_squared / trial_squared).sqrt()).min(1.);
    let force = trial.map(|v| v * scale);
    let source_work = input.dt * dot(input.relative_velocity, force);
    if force.iter().any(|v| !v.is_finite()) || !source_work.is_finite() {
        return Err("TYPE25 friction work overflow");
    }
    *current = force;
    Ok(FrictionResponse {
        main_force: force,
        source_work,
    })
}
