//! Selected frictionless TYPE11 closest-edge geometry and finite-gap force response.
//!
//! Matches INACTI=0,IGSTI=5,IVIS2=0 for an admitted pair. Search, original
//! edge construction, initial exclusions, and committing requested edge
//! deactivations remain caller responsibilities. This operator does not qualify LEAK_MAT.

// Rust guideline compliant 2026-02-21
use serde::Deserialize;

type Vector = [f64; 3];
#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Input {
    pub(crate) secondary: [Vector; 2],
    pub(crate) main: [Vector; 2],
    pub(crate) secondary_velocity: [Vector; 2],
    pub(crate) main_velocity: [Vector; 2],
    pub(crate) secondary_mass: [f64; 2],
    pub(crate) main_mass: [f64; 2],
    pub(crate) secondary_stiffness: f64,
    pub(crate) main_stiffness: f64,
    pub(crate) gap: f64,
    /// Completed drift interval DT1 used by the source damping tangent.
    pub(crate) dt: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub(crate) weights: [f64; 4],
    pub(crate) delta: Vector,
    pub(crate) penetration_squared: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) geometry: Geometry,
    pub(crate) active: bool,
    /// Requests permanent removal of the secondary edge, matching NEWFRONT=-1.
    pub(crate) deactivate_secondary: bool,
    pub(crate) normal: Vector,
    pub(crate) overlap: f64,
    pub(crate) force_gap: f64,
    pub(crate) tangent: f64,
    /// Source FNI is negative in compression; nodal forces carry their own signs.
    pub(crate) signed_normal_force: f64,
    pub(crate) elastic_energy: f64,
    pub(crate) kinematic_dt: f64,
    /// Forces on secondary1,secondary2,main1,main2 in that order.
    pub(crate) forces: [Vector; 4],
    pub(crate) normal_dissipation: f64,
    pub(crate) elastic_energy_rate: f64,
}
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn geometry(input: Input) -> Geometry {
    let s = sub(input.secondary[1], input.secondary[0]);
    let m = sub(input.main[1], input.main[0]);
    let between = sub(input.main[1], input.secondary[1]);
    let mut ss = dot(s, s);
    let mut mm = dot(m, m);
    let sm = -dot(s, m);
    let sa = dot(s, between);
    let mb = -dot(m, between);
    // I11DST3 uses sequential clamping and absolute denominator floors,
    // including point-like and parallel edges. Preserve its operation order.
    let determinant = (mm * ss - sm * sm).max(1e-20);
    let mut h1m = (sa * sm - mb * ss) / determinant;
    ss = ss.max(1e-20);
    mm = mm.max(1e-20);
    h1m = h1m.clamp(0., 1.);
    let h1s = (-(sa + h1m * sm) / ss).clamp(0., 1.);
    h1m = (-(mb + h1s * sm) / mm).clamp(0., 1.);
    let weights = [h1s, 1. - h1s, h1m, 1. - h1m];
    let delta = std::array::from_fn(|i| {
        weights[0] * input.secondary[0][i] + weights[1] * input.secondary[1][i]
            - weights[2] * input.main[0][i]
            - weights[3] * input.main[1][i]
    });
    // The source subtracts each squared component separately from GAP2.
    let penetration_squared =
        (input.gap * input.gap - delta[0] * delta[0] - delta[1] * delta[1] - delta[2] * delta[2])
            .max(0.);
    Geometry {
        weights,
        delta,
        penetration_squared,
    }
}

/// Evaluates the selected TYPE11 geometry, force, energy, and explicit tangent.
///
/// Unlike TYPE7, this branch clamps opening damping to prevent tensile force.
/// The geometric gap remains full-size while the force law uses ZEP9*gap.
///
/// # Errors
/// Rejects nonfinite inputs, invalid masses/stiffness/gap/time, and overflow.
pub(crate) fn evaluate(input: Input) -> Result<Response, String> {
    if input
        .secondary
        .iter()
        .flatten()
        .chain(input.main.iter().flatten())
        .chain(input.secondary_velocity.iter().flatten())
        .chain(input.main_velocity.iter().flatten())
        .chain(input.secondary_mass.iter())
        .chain(input.main_mass.iter())
        .any(|x| !x.is_finite())
        || input
            .secondary_mass
            .iter()
            .chain(input.main_mass.iter())
            .any(|&m| m < 0.)
        || [
            input.secondary_stiffness,
            input.main_stiffness,
            input.gap,
            input.dt,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.)
    {
        return Err("invalid selected TYPE11 pair input".into());
    }
    let pair_stiffness = (input.secondary_stiffness * input.main_stiffness
        / (input.secondary_stiffness + input.main_stiffness).max(1e-20))
    .clamp(0., 1e30);
    let g = geometry(input);
    // Inactive fast path: with zero penetration `evaluate_admitted` returns
    // the constant response below after revalidating geometry and inputs
    // (inputs were validated above). Any suspect geometry falls through to
    // the full path so error behavior is identical.
    if g.penetration_squared == 0.
        && g.weights
            .iter()
            .chain(g.delta.iter())
            .all(|v| v.is_finite())
        && g.weights.iter().all(|&w| (0. ..=1.).contains(&w))
        && (g.weights[0] + g.weights[1] - 1.).abs() <= 2e-14
        && (g.weights[2] + g.weights[3] - 1.).abs() <= 2e-14
        && pair_stiffness.is_finite()
    {
        return Ok(Response {
            geometry: g,
            active: false,
            deactivate_secondary: false,
            normal: g.delta,
            overlap: 0.,
            force_gap: input.gap,
            tangent: pair_stiffness,
            signed_normal_force: 0.,
            elastic_energy: 0.,
            kinematic_dt: 1e20,
            forces: [[0.; 3]; 4],
            normal_dissipation: 0.,
            elastic_energy_rate: 0.,
        });
    }
    evaluate_admitted(
        g,
        pair_stiffness,
        input.gap,
        input.dt,
        [
            input.secondary_velocity[0],
            input.secondary_velocity[1],
            input.main_velocity[0],
            input.main_velocity[1],
        ],
        [
            input.secondary_mass[0],
            input.secondary_mass[1],
            input.main_mass[0],
            input.main_mass[1],
        ],
    )
}

/// Evaluates a source-admitted closest-edge geometry and assembled pair stiffness.
///
/// This entry point also audits runtime force inputs independently of candidate search.
///
/// # Errors
/// Rejects invalid geometry, weights, masses, parameters, or overflowing observations.
pub(crate) fn evaluate_admitted(
    g: Geometry,
    pair_stiffness: f64,
    gap: f64,
    dt: f64,
    velocity: [Vector; 4],
    mass: [f64; 4],
) -> Result<Response, String> {
    if g.weights
        .iter()
        .chain(g.delta.iter())
        .chain(velocity.iter().flatten())
        .chain(mass.iter())
        .any(|v| !v.is_finite())
        || g.weights.iter().any(|&w| !(0. ..=1.).contains(&w))
        || (g.weights[0] + g.weights[1] - 1.).abs() > 2e-14
        || (g.weights[2] + g.weights[3] - 1.).abs() > 2e-14
        || mass.iter().any(|&m| m < 0.)
        || !g.penetration_squared.is_finite()
        || g.penetration_squared < 0.
        || !pair_stiffness.is_finite()
        || pair_stiffness < 0.
        || [gap, dt].iter().any(|&v| !v.is_finite() || v <= 0.)
    {
        return Err("invalid admitted TYPE11 pair geometry/parameters".into());
    }
    let mut r = Response {
        geometry: g,
        active: false,
        deactivate_secondary: false,
        normal: g.delta,
        overlap: 0.,
        force_gap: gap,
        tangent: pair_stiffness,
        signed_normal_force: 0.,
        elastic_energy: 0.,
        kinematic_dt: 1e20,
        forces: [[0.; 3]; 4],
        normal_dissipation: 0.,
        elastic_energy_rate: 0.,
    };
    if g.penetration_squared > 0. && pair_stiffness > 0. {
        r.active = true;
        let distance = dot(g.delta, g.delta).sqrt();
        r.overlap = (gap - distance).max(0.);
        let inverse = 1. / distance.max(1e-30);
        r.normal = g.delta.map(|x| x * inverse);
        // I11FOR3 applies ZEP9 only after computing the original penetration.
        r.force_gap = 0.9 * gap;
        let remaining = r.force_gap - r.overlap;
        let relative: Vector = std::array::from_fn(|i| {
            g.weights[0] * velocity[0][i] + g.weights[1] * velocity[1][i]
                - g.weights[2] * velocity[2][i]
                - g.weights[3] * velocity[3][i]
        });
        let vn = dot(r.normal, relative);
        let factor = r.force_gap / remaining.max(1e-10);
        let inverse_factor = 1. / factor;
        // I11FOR3 computes FAC before the deactivation test. A failing
        // explicit pair clears STIF and PENE and removes the secondary edge.
        let pair_stiffness = if remaining / r.force_gap < 1e-10 {
            r.deactivate_secondary = true;
            r.overlap = 0.;
            0.
        } else {
            pair_stiffness
        };
        let remaining = r.force_gap - r.overlap;
        r.elastic_energy = 0.5
            * pair_stiffness
            * r.force_gap.powi(2)
            * (inverse_factor - 1. - inverse_factor.ln());
        let stiffness = 0.5 * pair_stiffness * factor;
        let elastic_force = -stiffness * r.overlap;
        let secondary_mass = mass[0] * g.weights[0] + mass[1] * g.weights[1];
        let main_mass = mass[2] * g.weights[2] + mass[3] * g.weights[3];
        let mass = secondary_mass.min(main_mass);
        let mut viscous_square = 2. * stiffness * mass;
        if vn < 0. {
            viscous_square /= (remaining / r.force_gap).max(1e-10);
        }
        let viscous = viscous_square.sqrt();
        let coefficient = (stiffness / stiffness.max(1e-30))
            * (0.05 * viscous + 0.4_f64.powi(2) * 2. * mass * (-vn).max(0.) / remaining.max(1e-10));
        r.tangent = stiffness * r.force_gap / remaining.max(1e-10) + coefficient * (1. / dt);
        let damping_force = (coefficient * vn).min(-elastic_force);
        r.signed_normal_force = elastic_force + damping_force;
        r.normal_dissipation = damping_force * vn;
        r.elastic_energy_rate = elastic_force * vn;
        r.kinematic_dt = 0.5 * remaining / (-vn).max(1e-30);
        let main_force = r.normal.map(|v| v * r.signed_normal_force);
        for (slot, force) in r.forces.iter_mut().enumerate() {
            *force = main_force.map(|v| {
                if slot < 2 {
                    -v * g.weights[slot]
                } else {
                    v * g.weights[slot]
                }
            });
        }
    }
    if r.geometry
        .weights
        .iter()
        .chain(r.geometry.delta.iter())
        .chain(r.normal.iter())
        .chain(r.forces.iter().flatten())
        .chain(
            [
                r.geometry.penetration_squared,
                r.overlap,
                r.force_gap,
                r.tangent,
                r.signed_normal_force,
                r.elastic_energy,
                r.kinematic_dt,
                r.normal_dissipation,
                r.elastic_energy_rate,
            ]
            .iter(),
        )
        .any(|v| !v.is_finite())
    {
        return Err("overflowing selected TYPE11 pair response".into());
    }
    Ok(r)
}
