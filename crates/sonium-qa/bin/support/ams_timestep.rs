//! Selected-shell CDT3 mass increments and timestep limits.
//!
//! Implements IDTMINS=2, JSMS nonzero with no separate shell deletion control.
//! Callers must compute STI and MSC from native shell geometry and forces.
//! This helper does not supply those quantities or evolve contact state.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy)]
pub(crate) struct Element {
    pub(crate) stiffness: f64,
    pub(crate) mass: f64,
    pub(crate) increment: f64,
    pub(crate) off: f64,
    pub(crate) void: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    pub(crate) increment: f64,
    pub(crate) timestep: Option<f64>,
}

/// Computes the retained AMS increment and eligible shell timestep.
///
/// `mass` is source MSC, not total element mass. Negative OFFG (`void`)
/// or zero OFF skips the element without changing its increment. OFFG zero
/// remains eligible. A positive fractional OFF is not a stiffness multiplier
/// in this branch; STI already contains the processed shell contribution.
///
/// # Errors
/// Rejects nonfinite or nonphysical inputs and arithmetic overflow/underflow.
/// The immutable input remains unchanged on failure.
pub(crate) fn update(element: Element, target: f64, factor: f64) -> Result<Step, String> {
    let Element {
        stiffness,
        mass,
        increment,
        off,
        void,
    } = element;
    if [stiffness, mass, increment, off, void, target, factor]
        .iter()
        .any(|x| !x.is_finite())
        || stiffness < 0.
        || mass <= 0.
        || increment < 0.
        || !(0. ..=1.).contains(&off)
        || target <= 0.
        || factor <= 0.
    {
        return Err("invalid selected-shell AMS input".into());
    }
    if void < 0. || off == 0. {
        return Ok(Step {
            increment,
            timestep: None,
        });
    }
    let ratio = target / factor;
    let required = ratio.powi(2) * stiffness - 2. * mass;
    // Check before max: f64::max would otherwise hide a NaN in required.
    if !required.is_finite() {
        return Err("overflow in selected-shell AMS increment".into());
    }
    let increment = increment.max(required);
    // CDT3 uses source EM20, even for exactly zero stiffness.
    let timestep = factor * ((2. * mass + increment) / stiffness.max(1e-20)).sqrt();
    if !timestep.is_finite() || timestep <= 0. {
        return Err("invalid selected-shell AMS timestep".into());
    }
    Ok(Step {
        increment,
        timestep: Some(timestep),
    })
}
