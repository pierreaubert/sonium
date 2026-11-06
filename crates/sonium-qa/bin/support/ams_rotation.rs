//! Selected-node rotational inertia scaling from original DTNODAMS.
//!
//! Physical rotational inertia remains separate from nonlocal translational
//! mass. This kernel implements the selected-node, single-owner reporting path.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy)]
pub(crate) struct Node {
    pub(crate) inertia: f64,
    pub(crate) stiffness: f64,
    pub(crate) relative_added: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    pub(crate) inertia: f64,
    pub(crate) relative_added: f64,
    pub(crate) added: f64,
    pub(crate) timestep: f64,
}

/// Retains inertia or increases it to the original selected AMS target.
///
/// DTNODAMS compares `factor * sqrt(2 * inertia / stiffness)` with the
/// target. A triggered update includes source ONEP00001 and reports exactly
/// the target timestep; unloading never removes previously added inertia.
/// The caller supplies independently assembled nodal rotational stiffness.
///
/// # Errors
/// Rejects nonfinite inputs, nonpositive inertia/stiffness/time controls,
/// negative accumulated reporting ratios, and arithmetic overflow/underflow.
pub(crate) fn update(node: Node, target: f64, factor: f64) -> Result<Step, String> {
    if [
        node.inertia,
        node.stiffness,
        node.relative_added,
        target,
        factor,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || node.inertia <= 0.
        || node.stiffness <= 0.
        || node.relative_added < 0.
        || target <= 0.
        || factor <= 0.
    {
        return Err("invalid selected rotational AMS input".into());
    }
    let timestep = factor * (2. * node.inertia / node.stiffness).sqrt();
    if !timestep.is_finite() || timestep <= 0. {
        return Err("invalid selected rotational AMS timestep".into());
    }
    if timestep >= target {
        return Ok(Step {
            inertia: node.inertia,
            relative_added: node.relative_added,
            added: 0.,
            timestep,
        });
    }
    let ratio = target / factor;
    // DTNODAMS uses ONE + EM05 after the two sequential timestep products.
    let required = 0.5 * node.stiffness * ratio * ratio * (1. + 1e-5);
    let relative_added = required * (1. + node.relative_added) / node.inertia - 1.;
    let added = required - node.inertia;
    if !required.is_finite()
        || !relative_added.is_finite()
        || !added.is_finite()
        || required <= 0.
        || relative_added < 0.
        || added < 0.
    {
        return Err("overflow or underflow in selected rotational AMS update".into());
    }
    Ok(Step {
        inertia: required.max(node.inertia),
        relative_added,
        added,
        timestep: target,
    })
}
