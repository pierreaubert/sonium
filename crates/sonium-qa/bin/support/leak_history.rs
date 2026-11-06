//! Original LEAK global, airbag, and vent history observations.

// Rust guideline compliant 2026-10-09
use super::native::Coupled;
use std::collections::BTreeMap;

/// Observes all 36 physical channels at the current force epoch.
///
/// ECRIT centers the staggered velocity after acceleration constraints and wall
/// projection. HIST2's global balance is a reported observable, not a physical
/// work certificate. Global INOUT counters describe mesh inlet/outlet boundaries,
/// which this closed shell model lacks; gas injection has its own airbag history.
///
/// # Errors
/// Rejects invalid geometry, nodal projections, or nonfinite observations.
pub(crate) fn observe(state: &Coupled, dt: f64) -> Result<BTreeMap<String, f64>, String> {
    let geometry = state.pressure_loads()?;
    let (flow, area) = state.original_porous_flow()?;
    let preview = state.nodal_epoch(&geometry, dt)?;
    let mut mass = 0.;
    let mut kinetic = 0.;
    let mut rotation = 0.;
    let mut momentum = [0.; 3];
    let mut wall_work = state.mechanics.wall_reported_work;
    for (&id, response) in &preview {
        let node = &state.mechanics.nodes[&id];
        mass += node.parameters.mass;
        wall_work += response.wall.reported_work;
        for (axis, total) in momentum.iter_mut().enumerate() {
            // Undo only the new half interval: ECRIT keeps the old half interval.
            let v = response.state.velocity[axis] - 0.5 * dt * response.acceleration[axis];
            let r = response.state.angular[axis] - 0.5 * dt * response.acceleration[axis + 3];
            kinetic += 0.5 * node.parameters.mass * v * v;
            rotation += 0.5 * node.parameters.inertia * r * r;
            *total += node.parameters.mass * v;
        }
    }
    let internal =
        state.mechanics.initial_shell_energy + state.mechanics.shell_loads.material_caller_work;
    let hourglass = state.mechanics.shell_loads.hourglass_work;
    let contact = state
        .mechanics
        .edge_loads
        .as_ref()
        .map_or(0., |r| r.elastic_energy)
        + state
            .mechanics
            .face_loads
            .as_ref()
            .map_or(0., |r| r.elastic_energy);
    let external = state.gas.state.reported_work + wall_work;
    let mut channels = BTreeMap::new();
    for (name, value) in [
        ("MASS", mass),
        ("INTERNAL ENERGY", internal),
        ("KINETIC ENERGY", kinetic),
        ("ROTATION ENERGY", rotation),
        ("EXTERNAL WORK", external),
        ("HOURGLASS ENERGY", hourglass),
        ("CONTACT ENERGY", contact),
        ("ELASTIC CONTACT ENERGY", contact),
        ("X-MOMENTUM", momentum[0]),
        ("Y-MOMENTUM", momentum[1]),
        ("Z-MOMENTUM", momentum[2]),
        (
            "NO NAME",
            internal + kinetic + rotation + contact + hourglass - external,
        ),
    ] {
        channels.insert(name.to_string(), value);
    }
    // No mass scaling, springs, plasticity, or mesh inlet/outlet boundaries.
    // IVIS2=0 leaves source normal damping out of ECONTD; friction is zero.
    for name in [
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "SPRING ENERGY",
        "PLASTIC WORK",
        "INLET MASS",
        "OUTLET MASS",
        "INLET ENERGY",
        "OUTLET ENERGY",
        "DAMPING CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
    ] {
        channels.insert(name.to_string(), 0.);
    }
    // AIRBAGB1 FSAV1:9 and HIST2/BUFMONV's five RBAGHOL16:20 fields.
    for (i, value) in [
        state.gas.state.mass,
        geometry.volume,
        state.gas.state.pressure,
        geometry.area,
        state.gas.state.temperature,
        area[0] + area[1],
        flow.velocity,
        0.,
        0.,
    ]
    .into_iter()
    .enumerate()
    {
        channels.insert(format!("Airbags 1 DAB ~{}", i + 1), value);
    }
    for (i, value) in [
        area[0],
        area[1],
        flow.velocity,
        state.vent_mass,
        state.vent_nominal_enthalpy,
    ]
    .into_iter()
    .enumerate()
    {
        channels.insert(format!("VENT Airbags 1000000001 DAB 1 ~{}", i + 1), value);
    }
    if channels.len() != 36 || channels.values().any(|v| !v.is_finite()) {
        return Err("invalid original LEAK history observation".into());
    }
    Ok(channels)
}
