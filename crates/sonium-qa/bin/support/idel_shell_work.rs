//! Independent shell virtual work and signed source integration defects for IDEL.
//!
//! Material work uses section-resultant/strain duality. Frame changes and the
//! nonlinear velocity correction are evaluated separately. Hourglass work uses
//! modal forces, corrected velocities and physical nodal-force quadrature.
//! No component is defined from the global energy residual.

// Rust guideline compliant 2026-10-09
use crate::native::{
    State, Step,
    shells::{Element, material, model::quad},
};
#[path = "tr3_geometry.rs"]
mod triangle;
use std::collections::BTreeMap;
type Vector = [f64; 3];
type Field<const N: usize> = [[f64; 6]; N];
const THICKNESS: f64 = 3.; // Original hash-admitted constant physical section.

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Report {
    pub(crate) material_increment: f64,
    pub(crate) material_restoring: f64,
    pub(crate) material_frame: f64,
    pub(crate) material_finite: f64,
    pub(crate) material_identity: f64,
    pub(crate) hourglass_increment: f64,
    pub(crate) hourglass_restoring: f64,
    pub(crate) hourglass_kinematic: f64,
    pub(crate) hourglass_time: f64,
    pub(crate) hourglass_identity: f64,
}
impl Report {
    pub(crate) fn add(&mut self, r: Self) {
        self.material_increment += r.material_increment;
        self.material_restoring += r.material_restoring;
        self.material_frame += r.material_frame;
        self.material_finite += r.material_finite;
        self.material_identity += r.material_identity;
        self.hourglass_increment += r.hourglass_increment;
        self.hourglass_restoring += r.hourglass_restoring;
        self.hourglass_kinematic += r.hourglass_kinematic;
        self.hourglass_time += r.hourglass_time;
        self.hourglass_identity += r.hourglass_identity;
    }
}
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn project<const N: usize>(frame: [Vector; 3], v: Field<N>) -> Field<N> {
    v.map(|v| {
        std::array::from_fn(|i| dot(frame[i % 3], std::array::from_fn(|d| v[d + 3 * (i / 3)])))
    })
}
fn generalized(s: &material::ThreePoint, e: [f64; 8], area: f64) -> f64 {
    area * (THICKNESS * (0..5).map(|i| s.force[i] * e[i]).sum::<f64>()
        + THICKNESS * THICKNESS * (0..3).map(|i| s.moment[i] * e[5 + i]).sum::<f64>())
}
fn contract<const N: usize>(force: &[f64], drift: &Field<N>) -> f64 {
    force
        .iter()
        .zip(drift.iter().flatten())
        .map(|(a, b)| a * b)
        .sum()
}
// Linear virtual strains are tabulated directly from the material-force B
// matrix, independently of CDEFO3's warped/nonlinear velocity corrections.
fn quad_linear(g: &quad::Geometry, drift: Field<4>) -> [f64; 8] {
    let v = project(g.frame, drift);
    let [px1, px2, py1, py2] = g.coefficient;
    let a: [f64; 6] = std::array::from_fn(|i| v[0][i] - v[2][i]);
    let b: [f64; 6] = std::array::from_fn(|i| v[1][i] - v[3][i]);
    let rx = v.iter().map(|v| v[3]).sum::<f64>();
    let ry = v.iter().map(|v| v[4]).sum::<f64>();
    [
        px1 * a[0] + px2 * b[0],
        py1 * a[1] + py2 * b[1],
        py1 * a[0] + py2 * b[0] + px1 * a[1] + px2 * b[1],
        py1 * a[2] + py2 * b[2] - 0.25 * g.area * rx,
        px1 * a[2] + px2 * b[2] + 0.25 * g.area * ry,
        px1 * a[4] + px2 * b[4],
        -py1 * a[3] - py2 * b[3],
        py1 * a[4] + py2 * b[4] - px1 * a[3] - px2 * b[3],
    ]
    .map(|e| e / g.area)
}
fn material_terms(
    old: &Element,
    new: &Element,
    old_linear: [f64; 8],
    linear: [f64; 8],
    increment: [f64; 8],
    areas: [f64; 2],
    restoring: f64,
) -> Report {
    let [old_area, area] = areas;
    let finite = std::array::from_fn(|i| increment[i] - linear[i]);
    let material_frame = 0.5
        * (generalized(&old.material, linear, area)
            - generalized(&old.material, old_linear, old_area));
    let material_finite =
        0.5 * (generalized(&old.material, finite, area) + generalized(&new.material, finite, area));
    let material_increment =
        new.material.energy.iter().sum::<f64>() - old.material.energy.iter().sum::<f64>();
    Report {
        material_increment,
        material_restoring: restoring,
        material_frame,
        material_finite,
        material_identity: material_increment - restoring - material_frame - material_finite,
        ..Report::default()
    }
}
fn hg_loads(g: &quad::Geometry, q: [f64; 5]) -> quad::HourglassLoads {
    let [px1, px2, py1, py2] = g.coefficient;
    let [hx, hy] = g.hourglass;
    let gamma = [
        1. - px1 * hx - py1 * hy,
        -1. - px2 * hx - py2 * hy,
        1. + px1 * hx + py1 * hy,
        -1. + px2 * hx + py2 * hy,
    ];
    let force = std::array::from_fn(|axis| std::array::from_fn(|node| q[axis] * gamma[node]));
    quad::HourglassLoads {
        force,
        moment: [[q[3], -q[3], q[3], -q[3]], [q[4], -q[4], q[4], -q[4]]],
    }
}
fn quad_work(
    old: &Element,
    new: &Element,
    corners: [Vector; 4],
    old_corners: [Vector; 4],
    v: Field<4>,
    dt: f64,
) -> Result<Report, String> {
    let g = quad::Geometry::from_current(corners)?;
    let before = quad::Geometry::from_current(old_corners)?;
    let drift = v.map(|v| v.map(|x| x * dt));
    let zero = || quad::HourglassLoads {
        force: [[0.; 3]; 3],
        moment: [[0.; 4]; 2],
    };
    let f0 = before.multilayer_force(old.material.force, old.material.moment, THICKNESS, zero())?;
    let f1 = g.multilayer_force(new.material.force, new.material.moment, THICKNESS, zero())?;
    let restoring = 0.5 * (contract(&f0, &drift) + contract(&f1, &drift));
    let k = g.stabilized_kinematics(
        v.map(|v| [v[0], v[1], v[2]]),
        v.map(|v| [v[3], v[4], v[5]]),
        dt,
    )?;
    let increment = k.raw.map(|x| x * dt / g.area);
    let mut report = material_terms(
        old,
        new,
        quad_linear(&before, drift),
        quad_linear(&g, drift),
        increment,
        [before.area, g.area],
        restoring,
    );
    let f0 = before.multilayer_force(
        [0.; 5],
        [0.; 3],
        THICKNESS,
        hg_loads(&before, old.hourglass),
    )?;
    let f1 = g.multilayer_force([0.; 5], [0.; 3], THICKNESS, hg_loads(&g, new.hourglass))?;
    let old_work = contract(&f0, &drift);
    let new_work = contract(&f1, &drift);
    let [px1, px2, py1, py2] = g.coefficient;
    let [hx, hy] = g.hourglass;
    let gamma = [
        1. - px1 * hx - py1 * hy,
        -1. - px2 * hx - py2 * hy,
        1. + px1 * hx + py1 * hy,
        -1. + px2 * hx + py2 * hy,
    ];
    let modal = dt
        * ((0..3)
            .map(|i| new.hourglass[i] * (0..4).map(|n| k.velocity[i][n] * gamma[n]).sum::<f64>())
            .sum::<f64>()
            + (0..2)
                .map(|i| {
                    new.hourglass[3 + i]
                        * (k.rotation[i][0] - k.rotation[i][1] + k.rotation[i][2]
                            - k.rotation[i][3])
                })
                .sum::<f64>());
    report.hourglass_increment = new.hourglass_work - old.hourglass_work;
    report.hourglass_restoring = 0.5 * (old_work + new_work);
    report.hourglass_kinematic = modal - new_work;
    report.hourglass_time = 0.5 * (new_work - old_work);
    report.hourglass_identity = report.hourglass_increment
        - report.hourglass_restoring
        - report.hourglass_kinematic
        - report.hourglass_time;
    Ok(report)
}
fn triangle_work(
    old: &Element,
    new: &Element,
    corners: [Vector; 3],
    old_corners: [Vector; 3],
    v: Field<3>,
    dt: f64,
) -> Result<Report, String> {
    let g = triangle::Geometry::from_current(corners)?;
    let before = triangle::Geometry::from_current(old_corners)?;
    let drift = v.map(|v| v.map(|x| x * dt));
    let f0 = before.internal_force(old.material.force, old.material.moment, THICKNESS)?;
    let f1 = g.internal_force(new.material.force, new.material.moment, THICKNESS)?;
    let restoring = 0.5 * (contract(&f0, &drift) + contract(&f1, &drift));
    let linear = |g: &triangle::Geometry| -> Result<[f64; 8], String> {
        Ok(g.kinematics(
            drift.map(|v| [v[0], v[1], v[2]]),
            drift.map(|v| [v[3], v[4], v[5]]),
            0.,
        )?
        .raw
        .map(|x| x / g.area))
    };
    let k = g.kinematics(
        v.map(|v| [v[0], v[1], v[2]]),
        v.map(|v| [v[3], v[4], v[5]]),
        dt,
    )?;
    Ok(material_terms(
        old,
        new,
        linear(&before)?,
        linear(&g)?,
        k.raw.map(|x| x * dt / g.area),
        [before.area, g.area],
        restoring,
    ))
}

/// Checks each shell over the completed physical drift at this force epoch.
///
/// # Errors
/// Rejects missing/nonfinite physical state, changed shell coverage, invalid
/// geometry, or overflowing independently evaluated local work.
pub(crate) fn at_epoch(
    state: &State,
    step: &Step,
    previous: &BTreeMap<usize, Vector>,
) -> Result<Report, String> {
    if state.previous_dt <= 0.
        || state.position.keys().ne(state.shells.model.nodes.keys())
        || state.shells.elements.len() != 358
        || previous.keys().ne(state.position.keys())
        || state.velocity.keys().ne(state.position.keys())
        || step.shells.elements.keys().ne(state.shells.elements.keys())
        || previous
            .values()
            .flatten()
            .chain(state.velocity.values().flatten())
            .any(|x| !x.is_finite())
    {
        return Err("invalid original IDEL shell-work drift".into());
    }
    let mut sum = Report::default();
    for q in &state.shells.model.quads {
        sum.add(quad_work(
            &state.shells.elements[&q.id],
            &step.shells.elements[&q.id],
            q.nodes.map(|id| state.position[&id]),
            q.nodes.map(|id| previous[&id]),
            q.nodes.map(|id| state.velocity[&id]),
            state.previous_dt,
        )?);
    }
    for t in &state.shells.model.triangles {
        sum.add(triangle_work(
            &state.shells.elements[&t.id],
            &step.shells.elements[&t.id],
            t.nodes.map(|id| state.position[&id]),
            t.nodes.map(|id| previous[&id]),
            t.nodes.map(|id| state.velocity[&id]),
            state.previous_dt,
        )?);
    }
    if [
        sum.material_increment,
        sum.material_restoring,
        sum.material_frame,
        sum.material_finite,
        sum.material_identity,
        sum.hourglass_increment,
        sum.hourglass_restoring,
        sum.hourglass_kinematic,
        sum.hourglass_time,
        sum.hourglass_identity,
    ]
    .iter()
    .any(|x| !x.is_finite())
    {
        return Err("overflowing independent IDEL shell work".into());
    }
    Ok(sum)
}
