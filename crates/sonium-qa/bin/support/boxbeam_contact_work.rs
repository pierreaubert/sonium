//! Independent TYPE7 potential, damping, and spatial power defects for BOXBEAM.
//!
//! The nearest fan distance defines the finite-gap potential, while TYPE7
//! blends fan normals and changes interpolation weights after calculating
//! relative velocity. These two spatial defects remain signed and separate
//! from positive damping. No global energy residual defines any term.

// Rust guideline compliant 2026-10-09
use super::native::{
    State,
    contact::{
        Assembly,
        pair::{Input, Response},
    },
};
use sonium_fem::physics::solid::contact::{
    gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
};

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Rates {
    pub(crate) potential: f64,
    pub(crate) potential_rate: f64,
    pub(crate) damping: f64,
    pub(crate) geometric: f64,
    pub(crate) interpolation: f64,
    pub(crate) nodal_power: f64,
    pub(crate) source_potential_difference: f64,
    pub(crate) force_error: f64,
    pub(crate) coordinate_force_allowance: f64,
    pub(crate) force_roundoff_ratio: f64,
    pub(crate) arithmetic_power: f64,
    pub(crate) power_identity_error: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Evaluates independent contact power and checks the actual native pair forces.
///
/// The library differentiates the nearest-fan potential geometrically. The
/// original force operator remains unchanged. Its cancellation-prone reported
/// potential is retained as a separate difference from the stable potential.
///
/// # Errors
/// Rejects triangles, deactivated/closed pairs, nonfinite data, separated
/// geometry, force disagreement, or overflowing powers.
pub(crate) fn evaluate(input: Input, original: &Response) -> Result<Rates, String> {
    if input.triangle || original.deactivate_secondary || !input.dt.is_finite() || input.dt < 0. {
        return Err("BOXBEAM contact-work requires an active ordinary quad pair".into());
    }
    let actual = quad_gap_response(
        input.master,
        input.master_velocity,
        input.secondary,
        input.secondary_velocity,
        input.secondary_mass,
        input.pair_stiffness,
        input.gap,
        GapContactDamping {
            normal_ratio: 0.05,
            quadratic_ratio: 0.4,
            tangential_ratio: 0.,
            friction: 0.,
        },
    )?
    .ok_or("independent BOXBEAM contact-work pair is separated")?;
    // Two differently ordered fan projections lose absolute coordinate
    // precision before subtracting the gap. A fixed relative force check
    // fails for weak contact at large coordinates (the retained cycle4180
    // replay has a1.22e-15 overlap difference). Propagate coordinate rounding
    // through the local elastic/damped tangent. The128-operation allowance
    // is a conservative first-order diagnostic, not an accuracy certificate.
    // Keep the original component error and signed arithmetic power visible.
    let position_scale = input
        .master
        .iter()
        .flatten()
        .chain(input.secondary.iter())
        .map(|v| v.abs())
        .fold(1_f64, f64::max);
    let tangent = actual.response.elastic.tangent
        + if input.dt > 0. {
            actual.response.normal_damping_coefficient / input.dt
        } else {
            0.
        };
    let coordinate_force_allowance = 128. * f64::EPSILON * position_scale * tangent;
    if !coordinate_force_allowance.is_finite() {
        return Err("overflow in BOXBEAM coordinate-rounding force allowance".into());
    }
    let mut error = 0_f64;
    let mut roundoff_ratio = 0_f64;
    for (a, b) in actual
        .secondary_force
        .iter()
        .chain(actual.master_forces.iter().flatten())
        .zip(
            original
                .secondary_force
                .iter()
                .chain(original.master_forces.iter().flatten()),
        )
    {
        if !b.is_finite() {
            return Err("nonfinite actual BOXBEAM contact force".into());
        }
        error = error.max((a - b).abs() / a.abs().max(b.abs()).max(1.));
        roundoff_ratio = roundoff_ratio.max(
            (a - b).abs() / (1e-10 * a.abs().max(b.abs()).max(1.) + coordinate_force_allowance),
        );
    }
    // Independent formulas use different arithmetic; this is an operator
    // verification bound, not a relaxed full-history or convergence budget.
    if roundoff_ratio > 1. {
        return Err(format!(
            "independent BOXBEAM contact-work force differs:{error};forensic:{}",
            serde_json::json!({"input":{"master":input.master,"master_velocity":input.master_velocity,
                "secondary":input.secondary,"secondary_velocity":input.secondary_velocity,
                "secondary_mass":input.secondary_mass,"pair_stiffness":input.pair_stiffness,
                "gap":input.gap,"dt":input.dt,"triangle":input.triangle},
                "independent":{"secondary_force":actual.secondary_force,"master_forces":actual.master_forces,
                    "weights":actual.master_weights,"normal_force":actual.response.normal_force,"overlap":actual.overlap},
                "native":{"secondary_force":original.secondary_force,"master_forces":original.master_forces,
                    "weights":original.weights,"normal":original.normal,"overlap":original.overlap}})
        ));
    }
    let independent_power = dot(actual.secondary_force, input.secondary_velocity)
        + actual
            .master_forces
            .iter()
            .zip(input.master_velocity)
            .map(|(&f, v)| dot(f, v))
            .sum::<f64>();
    let nodal_power = dot(original.secondary_force, input.secondary_velocity)
        + original
            .master_forces
            .iter()
            .zip(input.master_velocity)
            .map(|(&f, v)| dot(f, v))
            .sum::<f64>();
    let arithmetic_power = nodal_power - independent_power;
    let result = Rates {
        potential: actual.response.elastic.energy,
        potential_rate: actual.elastic_energy_rate,
        damping: actual.response.normal_dissipation,
        geometric: actual.geometric_power_defect,
        interpolation: actual.interpolation_power_defect,
        nodal_power,
        source_potential_difference: original.elastic_energy - actual.response.elastic.energy,
        force_error: error,
        coordinate_force_allowance,
        force_roundoff_ratio: roundoff_ratio,
        arithmetic_power,
        power_identity_error: actual.elastic_energy_rate
            + nodal_power
            + actual.response.normal_dissipation
            - actual.geometric_power_defect
            - actual.interpolation_power_defect
            - arithmetic_power,
    };
    if [
        result.potential,
        result.potential_rate,
        result.damping,
        result.geometric,
        result.interpolation,
        result.nodal_power,
        result.source_potential_difference,
        result.power_identity_error,
        result.arithmetic_power,
        result.force_roundoff_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err("nonfinite independent BOXBEAM contact work".into());
    }
    Ok(result)
}

/// Sums independent contact-work rates from native physical geometry and topology.
///
/// # Errors
/// Rejects missing physical topology/state, unsupported pairs, or any failed
/// independent pair check. No source trajectories or work histories are read.
pub(crate) fn at_epoch(state: &State, contact: &Assembly) -> Result<Rates, String> {
    let mut sum = Rates::default();
    for p in &contact.pairs {
        let surface = state
            .contact
            .surfaces
            .get(&p.interface)
            .ok_or("unknown contact-work interface")?;
        let stiffness = surface
            .masters
            .iter()
            .find(|(nodes, _)| nodes == &p.masters)
            .ok_or("unknown contact-work master face")?
            .1;
        if p.masters.iter().chain([&p.secondary]).any(|n| {
            !state.position.contains_key(n)
                || !state.velocity.contains_key(n)
                || !state.shells.model.nodes.contains_key(n)
        }) {
            return Err("missing physical BOXBEAM contact-work node".into());
        }
        let r = evaluate(
            Input {
                master: p.masters.map(|n| state.position[&n]),
                master_velocity: p
                    .masters
                    .map(|n| std::array::from_fn(|d| state.velocity[&n][d])),
                secondary: state.position[&p.secondary],
                secondary_velocity: std::array::from_fn(|d| state.velocity[&p.secondary][d]),
                secondary_mass: state.shells.model.nodes[&p.secondary].mass,
                pair_stiffness: stiffness,
                gap: surface.gap,
                dt: state.previous_dt,
                triangle: false,
            },
            &p.response,
        )
        .map_err(|error| {
            format!(
                "BOXBEAM contact-work cycle{} time{} interface{} secondary{} masters{:?}:{error}",
                state.cycle, state.time, p.interface, p.secondary, p.masters
            )
        })?;
        sum.potential += r.potential;
        sum.potential_rate += r.potential_rate;
        sum.damping += r.damping;
        sum.geometric += r.geometric;
        sum.interpolation += r.interpolation;
        sum.nodal_power += r.nodal_power;
        sum.source_potential_difference += r.source_potential_difference;
        sum.force_error = sum.force_error.max(r.force_error);
        sum.coordinate_force_allowance = sum
            .coordinate_force_allowance
            .max(r.coordinate_force_allowance);
        sum.force_roundoff_ratio = sum.force_roundoff_ratio.max(r.force_roundoff_ratio);
        sum.arithmetic_power += r.arithmetic_power;
        sum.power_identity_error += r.power_identity_error;
    }
    if [
        sum.potential,
        sum.potential_rate,
        sum.damping,
        sum.geometric,
        sum.interpolation,
        sum.nodal_power,
        sum.source_potential_difference,
        sum.power_identity_error,
        sum.arithmetic_power,
        sum.force_roundoff_ratio,
        sum.coordinate_force_allowance,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err("overflow in independent BOXBEAM contact-work assembly".into());
    }
    Ok(sum)
}
