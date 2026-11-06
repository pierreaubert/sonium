//! Local TYPE7 contact inertia from evolving elastic and damping coefficients.
//!
//! Implements I7SMS2 for positive physical secondary nodes. Geometry, contact
//! forces, selection, and shape weights must come from native contact evolution.
//! Remote-node/MPI table lookup remains outside this local operator.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy)]
pub(crate) struct Contact {
    pub(crate) selected: i32,
    pub(crate) tangent: f64,
    pub(crate) elastic: f64,
    pub(crate) damping: f64,
    pub(crate) friction: f64,
    pub(crate) weights: [f64; 4],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) target: f64,
    pub(crate) factor: f64,
    pub(crate) interface_target: f64,
    pub(crate) interface_factor: f64,
    pub(crate) override_target: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    pub(crate) increments: [Option<f64>; 4],
    pub(crate) timestep: Option<f64>,
}

/// Computes contact mass contributions for native nonlocal AMS assembly.
///
/// A positive selection uses the global AMS target and factor. A negative
/// selection uses interface controls, with a positive per-interface override.
/// Zero selection or tangent skips the contact. Each nonzero shape weight
/// contributes its absolute value, including a retained zero-mass entry.
/// This calculation also runs under global AMS with IDTMINS_INT zero.
///
/// # Errors
/// Rejects nonfinite coefficients, negative stiffness/damping, invalid time
/// controls, and overflow or underflow. Inputs are never mutated.
pub(crate) fn update(contact: Contact, controls: Controls) -> Result<Step, String> {
    let values = [
        contact.tangent,
        contact.elastic,
        contact.damping,
        contact.friction,
        controls.target,
        controls.factor,
        controls.interface_target,
        controls.interface_factor,
        controls.override_target,
    ];
    if values
        .iter()
        .chain(contact.weights.iter())
        .any(|x| !x.is_finite())
        || values.iter().any(|&x| x < 0.)
    {
        return Err("invalid local AMS contact coefficients or controls".into());
    }
    if contact.selected == 0 || contact.tangent == 0. {
        return Ok(Step {
            increments: [None; 4],
            timestep: None,
        });
    }
    let (target, factor) = if contact.selected > 0 {
        (controls.target, controls.factor)
    } else {
        (
            if controls.override_target > 0. {
                controls.override_target
            } else {
                controls.interface_target
            },
            controls.interface_factor,
        )
    };
    if target <= 0. || factor <= 0. {
        return Err("invalid selected AMS contact timestep or factor".into());
    }
    let ratio = target / factor;
    let elastic_damping = ratio * (ratio * contact.elastic + contact.damping);
    let friction = ratio * contact.friction;
    if ratio <= 0. || !ratio.is_finite() || !elastic_damping.is_finite() || !friction.is_finite() {
        return Err("overflow or underflow in local AMS contact inertia".into());
    }
    // Source HALF applies after the normal/friction maximum, before scattering.
    let mass = 0.5 * elastic_damping.max(friction);
    let increments = contact
        .weights
        .map(|w| if w == 0. { None } else { Some(w.abs() * mass) });
    if increments.iter().flatten().any(|v| !v.is_finite()) {
        return Err("overflow in local AMS contact shape-weight scatter".into());
    }
    Ok(Step {
        increments,
        timestep: Some(target),
    })
}
