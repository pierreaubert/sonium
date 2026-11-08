//! Independent material/frame and hourglass work over one completed shell drift.
//!
//! Material work is compared with actual restoring-force work through the
//! linear strain/force duality. Changing convected geometry, finite CDEFO3
//! strain corrections and coordinate-rounding drift differences are retained
//! separately. Hourglass work uses mean elastic modal forces plus current
//! viscous forces; its frame, viscous-time and drift terms remain separate.
//! No term is defined from the global energy residual.

// Rust guideline compliant 2026-10-09
use super::native::shells::{self, Element, Frame, hourglass, material, model};

type Field = [[f64; 6]; 4];

#[derive(Debug)]
pub(crate) struct Input<'a> {
    #[allow(
        dead_code,
        reason = "Frame-reuse drivers pass evaluated frames instead of corners."
    )]
    pub(crate) old_corners: [[f64; 3]; 4],
    #[allow(
        dead_code,
        reason = "Frame-reuse drivers pass evaluated frames instead of corners."
    )]
    pub(crate) corners: [[f64; 3]; 4],
    pub(crate) old_velocity: Field,
    pub(crate) velocity: Field,
    pub(crate) drift: Field,
    pub(crate) old: &'a Element,
    pub(crate) new: &'a Element,
    pub(crate) quad: &'a model::Quad,
    pub(crate) material: &'a model::Material,
    pub(crate) dt: f64,
}

#[derive(Debug, Default, serde::Serialize)]
pub(crate) struct Report {
    pub(crate) internal_increment: f64,
    pub(crate) material_restoring_work: f64,
    pub(crate) material_frame: f64,
    pub(crate) material_finite: f64,
    pub(crate) material_drift: f64,
    pub(crate) material_balance: f64,
    pub(crate) hourglass_physical_work: f64,
    pub(crate) hourglass_viscous_work: f64,
    pub(crate) hourglass_restoring_work: f64,
    pub(crate) hourglass_frame: f64,
    pub(crate) hourglass_time: f64,
    pub(crate) hourglass_drift: f64,
    pub(crate) hourglass_endpoint: f64,
    pub(crate) hourglass_balance: f64,
    pub(crate) reported_hourglass_balance: f64,
    pub(crate) new_force: Field,
}

fn project(frame: &Frame, v: Field) -> Field {
    v.map(|v| {
        std::array::from_fn(|d| {
            let a = frame.axes[d % 3];
            let k = 3 * (d / 3);
            a[0] * v[k] + a[1] * v[k + 1] + a[2] * v[k + 2]
        })
    })
}

// Independently tabulated linear work-conjugate increments. The input is
// displacement,so there is no timestep factor and no nonlinear correction.
fn linear(frame: &Frame, drift: Field, t: f64) -> material::Increment {
    let v = project(frame, drift);
    let [px1, px2] = frame.px;
    let [py1, py2] = frame.py;
    let a: [f64; 6] = std::array::from_fn(|d| v[0][d] - v[2][d]);
    let b: [f64; 6] = std::array::from_fn(|d| v[1][d] - v[3][d]);
    let rx = v.iter().map(|v| v[3]).sum::<f64>();
    let ry = v.iter().map(|v| v[4]).sum::<f64>();
    material::Increment {
        area: frame.area,
        thickness: t,
        membrane: [
            px1 * a[0] + px2 * b[0],
            py1 * a[1] + py2 * b[1],
            py1 * a[0] + py2 * b[0] + px1 * a[1] + px2 * b[1],
        ]
        .map(|v| v / frame.area),
        curvature: [
            px1 * a[4] + px2 * b[4],
            -py1 * a[3] - py2 * b[3],
            py1 * a[4] + py2 * b[4] - px1 * a[3] - px2 * b[3],
        ]
        .map(|v| v / frame.area),
        shear: [
            py1 * a[2] + py2 * b[2] - rx * (0.25 * frame.area),
            px1 * a[2] + px2 * b[2] + ry * (0.25 * frame.area),
        ]
        .map(|v| v / frame.area),
    }
}

fn generalized(state: &material::State, e: &material::Increment) -> f64 {
    let t = e.thickness;
    e.area
        * (t * ((0..3).map(|d| state.force[d] * e.membrane[d]).sum::<f64>()
            + (0..2).map(|d| state.force[3 + d] * e.shear[d]).sum::<f64>())
            + t * t
                * (0..3)
                    .map(|d| state.moment[d] * e.curvature[d])
                    .sum::<f64>())
}

fn contract(force: &Field, drift: &Field) -> f64 {
    force
        .iter()
        .flatten()
        .zip(drift.iter().flatten())
        .map(|(a, b)| a * b)
        .sum()
}
fn combine(a: &Field, b: &Field, scale: f64) -> Field {
    std::array::from_fn(|n| std::array::from_fn(|d| a[n][d] + scale * b[n][d]))
}

fn instantaneous(
    frame: &Frame,
    velocity: Field,
    history: [f64; 5],
    m: &model::Material,
    t: f64,
) -> Result<[[f64; 4]; 5], String> {
    Ok(hourglass::evaluate(
        hourglass::Parameters {
            density: m.density,
            thickness: t,
            young: m.young,
            poisson: m.poisson,
            area: frame.area,
            px1: frame.px[0],
            px2: frame.px[1],
            py1: frame.py[0],
            py2: frame.py[1],
            vhx: frame.checkerboard[0],
            vhy: frame.checkerboard[1],
            dt: 0.,
            // Original CCOEF3/CHVIS3 processed controls,independently source-validated.
            hm: 0.01,
            hf: 0.01,
            hr: 0.01,
            sound: (m.young / m.density).sqrt(),
            a11: m.young / (1. - m.poisson * m.poisson),
            alpe: 1.,
            viscosity: 1.,
            off: 1.,
            helas: 0.5,
            hvisc: 0.5,
            hvlin: 0.,
            stiffness: 0.,
            shf: 5. / 6.,
        },
        2,
        &project(frame, velocity),
        history,
    )?
    .forces)
}

fn elastic(frame: &Frame, history: [f64; 5]) -> [[f64; 4]; 5] {
    let [px1, px2] = frame.px;
    let [py1, py2] = frame.py;
    let [vhx, vhy] = frame.checkerboard;
    let gamma = [
        1. - px1 * vhx - py1 * vhy,
        -1. - px2 * vhx - py2 * vhy,
        1. + px1 * vhx + py1 * vhy,
    ];
    let mut result = [[0.; 4]; 5];
    // Last two rotational modes are purely viscous;their old history is not
    // an elastic generalized force. Balance the fourth translational corner.
    for (mode, force) in result.iter_mut().take(3).enumerate() {
        for n in 0..3 {
            force[n] = history[mode] * gamma[n];
        }
        force[3] = -force[0] - force[1] - force[2];
    }
    result
}

/// Checks material and hourglass work with separately derived local defects.
///
/// `drift` contains actual completed global translations and rotations. Current
/// incoming velocity times `dt` is retained separately to expose floating-point
/// coordinate subtraction. Old velocity is the preceding force-epoch input.
///
/// # Errors
/// Rejects invalid/unsupported shell state,nonfinite geometry/kinematics,
/// collapsed frames,invalid instantaneous hourglass response,or overflowing work.
#[allow(
    dead_code,
    reason = "The shell-work driver evaluates from corners; work audits reuse frames."
)]
pub(crate) fn evaluate(input: Input<'_>) -> Result<Report, String> {
    if !input.dt.is_finite()
        || input.dt <= 0.
        || input
            .velocity
            .iter()
            .flatten()
            .chain(input.old_velocity.iter().flatten())
            .chain(input.drift.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err("invalid BOXBEAM shell-work drift".into());
    }
    let old_frame = Frame::new(input.old_corners)?;
    let frame = Frame::new(input.corners)?;
    evaluate_with_frames(input, &old_frame, &frame)
}

/// Checks shell work with frames the caller already evaluated from the
/// same old/current corners carried by `input`.
///
/// # Errors
/// Same failures as [`evaluate`], apart from frame construction itself.
pub(crate) fn evaluate_with_frames(
    input: Input<'_>,
    old_frame: &Frame,
    frame: &Frame,
) -> Result<Report, String> {
    let i = input;
    if !i.dt.is_finite()
        || i.dt <= 0.
        || i.velocity
            .iter()
            .flatten()
            .chain(i.old_velocity.iter().flatten())
            .chain(i.drift.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err("invalid BOXBEAM shell-work drift".into());
    }
    let t = i.quad.geometry.thickness;
    let zero = material::State::new(t)?;
    let integrated = i.velocity.map(|v| v.map(|v| i.dt * v));
    let delta = combine(&integrated, &i.drift, -1.);
    let lin = linear(frame, i.drift, t);
    let old_lin = linear(old_frame, i.drift, t);
    let arithmetic = linear(frame, delta, t);
    let local = project(frame, i.velocity);
    let v13 = local[0][2] - local[2][2];
    let v24 = local[1][2] - local[3][2];
    let [px1, px2] = frame.px;
    let [py1, py2] = frame.py;
    let floor = |x: f64| x.abs().max(1e-20).copysign(x);
    let ax = 0.25 * i.dt * (v13 - v24) * (v13 - v24) / floor(py2 + py1);
    let by = 0.25 * i.dt * (v13 + v24) * (v13 + v24) / floor(px2 - px1);
    let correction = [
        (px2 - px1) * ax,
        (py1 + py2) * by,
        (py2 - py1) * ax + (px1 + px2) * by,
    ]
    .map(|v| v * i.dt / frame.area);
    let old_material = shells::forces(old_frame, &i.old.material, &[[0.; 4]; 5], t);
    let new_material = shells::forces(frame, &i.new.material, &[[0.; 4]; 5], t);
    let old_elastic = shells::forces(old_frame, &zero, &elastic(old_frame, i.old.hourglass), t);
    let transported = shells::forces(frame, &zero, &elastic(frame, i.old.hourglass), t);
    let new_elastic = shells::forces(frame, &zero, &elastic(frame, i.new.hourglass), t);
    let old_hg = shells::forces(
        old_frame,
        &zero,
        &instantaneous(old_frame, i.old_velocity, i.old.hourglass, i.material, t)?,
        t,
    );
    let new_hg = shells::forces(
        frame,
        &zero,
        &instantaneous(frame, i.velocity, i.new.hourglass, i.material, t)?,
        t,
    );
    let old_viscous = combine(&old_hg, &old_elastic, -1.);
    let new_viscous = combine(&new_hg, &new_elastic, -1.);
    let mean = combine(&transported, &new_elastic, 1.).map(|v| v.map(|v| 0.5 * v));
    let physical = combine(&mean, &new_viscous, 1.);
    let mut r = Report {
        internal_increment: i.new.material.energy.iter().sum::<f64>()
            - i.old.material.energy.iter().sum::<f64>(),
        material_restoring_work: 0.5
            * contract(&combine(&old_material, &new_material, 1.), &i.drift),
        material_frame: 0.5
            * (generalized(&i.old.material, &lin) - generalized(&i.old.material, &old_lin)),
        material_finite: 0.5
            * frame.area
            * t
            * (0..3)
                .map(|d| (i.old.material.force[d] + i.new.material.force[d]) * correction[d])
                .sum::<f64>(),
        material_drift: 0.5
            * (generalized(&i.old.material, &arithmetic)
                + generalized(&i.new.material, &arithmetic)),
        hourglass_physical_work: contract(&physical, &integrated),
        hourglass_viscous_work: contract(&new_viscous, &integrated),
        hourglass_restoring_work: 0.5 * contract(&combine(&old_hg, &new_hg, 1.), &i.drift),
        hourglass_frame: 0.5 * contract(&combine(&transported, &old_elastic, -1.), &i.drift),
        hourglass_time: 0.5 * contract(&combine(&new_viscous, &old_viscous, -1.), &i.drift),
        hourglass_drift: contract(&physical, &delta),
        hourglass_endpoint: 0.5 * contract(&combine(&new_elastic, &transported, -1.), &integrated),
        new_force: combine(&new_material, &new_hg, 1.),
        ..Report::default()
    };
    r.material_balance = r.internal_increment
        - r.material_restoring_work
        - r.material_frame
        - r.material_finite
        - r.material_drift;
    r.hourglass_balance = r.hourglass_physical_work
        - r.hourglass_restoring_work
        - r.hourglass_frame
        - r.hourglass_time
        - r.hourglass_drift;
    r.reported_hourglass_balance = i.new.hourglass_work
        - i.old.hourglass_work
        - r.hourglass_physical_work
        - r.hourglass_endpoint;
    if [
        r.internal_increment,
        r.material_restoring_work,
        r.material_frame,
        r.material_finite,
        r.material_drift,
        r.material_balance,
        r.hourglass_physical_work,
        r.hourglass_viscous_work,
        r.hourglass_restoring_work,
        r.hourglass_frame,
        r.hourglass_time,
        r.hourglass_drift,
        r.hourglass_endpoint,
        r.hourglass_balance,
        r.reported_hourglass_balance,
    ]
    .iter()
    .chain(r.new_force.iter().flatten())
    .any(|v| !v.is_finite())
    {
        return Err("nonfinite BOXBEAM shell-work result".into());
    }
    Ok(r)
}
