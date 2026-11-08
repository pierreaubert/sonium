//! Full original BOXBEAM shell kinematics, constitutive histories, and force assembly.
//!
//! Evaluates all 897 shells from physical positions and six-component velocities.
//! Contact, AMS acceleration, constraints, integration and observation are separate.
//! No source trajectories, strains, or matrix coefficients are read during evolution.

// Rust guideline compliant 2026-10-09
#[path = "boxbeam_hourglass.rs"]
pub(crate) mod hourglass;
#[path = "boxbeam_material.rs"]
pub(crate) mod material;
#[expect(
    dead_code,
    reason = "The transient driver also consumes constraints and contact groups."
)]
#[path = "boxbeam_model.rs"]
pub(crate) mod model;
#[path = "ams_timestep.rs"]
mod timestep;
use rayon::prelude::*;
use std::collections::BTreeMap;

// Measured full-model controls favor four shell workers; mass solves retain
// their original caller pool and all global reductions remain ordered.
const DEFAULT_SHELL_WORKERS: usize = 4;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) dt: f64,
    pub(crate) target: f64,
    pub(crate) factor: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Element {
    pub(crate) material: material::State,
    pub(crate) hourglass: [f64; 5],
    pub(crate) hourglass_work: f64,
    pub(crate) mass_increment: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Frame {
    pub(crate) axes: [[f64; 3]; 3],
    pub(crate) px: [f64; 2],
    pub(crate) py: [f64; 2],
    pub(crate) area: f64,
    pub(crate) checkerboard: [f64; 2],
}
#[derive(Debug, Clone)]
pub(crate) struct Response {
    pub(crate) element: Element,
    pub(crate) frame: Frame,
    pub(crate) increment: material::Increment,
    /// Positive restoring forces in global coordinates, before nodal subtraction.
    pub(crate) force: [[f64; 6]; 4],
    pub(crate) stiffness: [f64; 2],
    pub(crate) timestep: f64,
}
#[derive(Debug)]
pub(crate) struct State {
    pub(crate) model: model::Model,
    pub(crate) elements: BTreeMap<i64, Element>,
    pub(crate) pool: Option<rayon::ThreadPool>,
    // Sorted-ID slot caches aligned with model node/quad iteration order.
    node_ids: Vec<i64>,
    quad_ids: Vec<i64>,
    quad_node_slots: Vec<[usize; 4]>,
}
#[derive(Debug)]
pub(crate) struct Assembly {
    pub(crate) elements: BTreeMap<i64, Element>,
    /// Internal nodal force, with restoring forces subtracted as in CUPDT3.
    pub(crate) force: BTreeMap<i64, [f64; 6]>,
    pub(crate) stiffness: BTreeMap<i64, [f64; 2]>,
    pub(crate) timestep: f64,
    /// Element frames in ascending quad-ID order, as evaluated this step.
    pub(crate) frames: Vec<Frame>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(v: [f64; 3]) -> Result<[f64; 3], String> {
    let length = dot(v, v).sqrt();
    if !length.is_finite() || length <= 0. {
        return Err("collapsed BOXBEAM shell frame".into());
    }
    Ok(v.map(|x| x / length))
}
impl Frame {
    /// Computes the original V4 axes and current CDERI3 geometry.
    ///
    /// # Errors
    /// Rejects nonfinite corners, collapsed axes, or overflowing geometry.
    pub(crate) fn new(corners: [[f64; 3]; 4]) -> Result<Self, String> {
        if corners.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite BOXBEAM corner".into());
        }
        // CNVEC3 ISHFRAM2: a*|b|^2+b×(a×b), rather than the V5 bisector.
        let a =
            std::array::from_fn(|d| corners[1][d] - corners[0][d] + corners[2][d] - corners[3][d]);
        let b =
            std::array::from_fn(|d| corners[2][d] - corners[1][d] + corners[3][d] - corners[0][d]);
        let normal = cross(a, b);
        let correction = cross(b, normal);
        let b2 = dot(b, b);
        let ex = normalize(std::array::from_fn(|d| a[d] * b2 + correction[d]))?;
        let ez = normalize(normal)?;
        let ey = normalize(cross(ez, ex))?;
        // CDERI3 projects differences relative to corner1. Centering first
        // changes cancellation on the long, thin original beam.
        let local: [[f64; 2]; 4] = corners.map(|p| {
            let d = std::array::from_fn(|k| p[k] - corners[0][k]);
            [dot(ex, d), dot(ey, d)]
        });
        let px = [0.5 * (local[1][1] - local[3][1]), 0.5 * local[2][1]];
        let py = [0.5 * (local[3][0] - local[1][0]), -0.5 * local[2][0]];
        let raw_area = 2. * (py[1] * px[0] - py[0] * px[1]);
        if !raw_area.is_finite() {
            return Err("overflow in BOXBEAM shell area".into());
        }
        // Original CDERI3 EM20 floor remains active for very small areas.
        let area = raw_area.max(1e-20);
        let checkerboard = [
            (-local[1][0] + local[2][0] - local[3][0]) / area,
            (-local[1][1] + local[2][1] - local[3][1]) / area,
        ];
        if checkerboard.iter().any(|v| !v.is_finite()) {
            return Err("overflow in BOXBEAM hourglass geometry".into());
        }
        Ok(Self {
            axes: [ex, ey, ez],
            px,
            py,
            area,
            checkerboard,
        })
    }
    /// Projects global translational and rotational speeds into the shell frame.
    fn local_velocity(&self, velocity: [[f64; 6]; 4]) -> [[f64; 6]; 4] {
        velocity.map(|v| {
            std::array::from_fn(|d| {
                dot(
                    self.axes[d % 3],
                    std::array::from_fn(|k| v[3 * (d / 3) + k]),
                )
            })
        })
    }
    fn strains(&self, velocity: &[[f64; 6]; 4], dt: f64, thickness: f64) -> material::Increment {
        let [px1, px2] = self.px;
        let [py1, py2] = self.py;
        let vz13 = velocity[0][2] - velocity[2][2];
        let vz24 = velocity[1][2] - velocity[3][2];
        let floor = |x: f64| x.abs().max(1e-20).copysign(x);
        let ax = 0.25 * dt * (vz13 - vz24) * (vz13 - vz24) / floor(py2 + py1);
        let by = 0.25 * dt * (vz13 + vz24) * (vz13 + vz24) / floor(px2 - px1);
        let vx13 = velocity[0][0] - velocity[2][0] - ax;
        let vx24 = velocity[1][0] - velocity[3][0] + ax;
        let vy13 = velocity[0][1] - velocity[2][1] + by;
        let vy24 = velocity[1][1] - velocity[3][1] + by;
        let rx13 = velocity[0][3] - velocity[2][3];
        let rx24 = velocity[1][3] - velocity[3][3];
        let ry13 = velocity[0][4] - velocity[2][4];
        let ry24 = velocity[1][4] - velocity[3][4];
        let rx = velocity[0][3] + velocity[1][3] + velocity[2][3] + velocity[3][3];
        let ry = velocity[0][4] + velocity[1][4] + velocity[2][4] + velocity[3][4];
        let factor = dt / self.area;
        material::Increment {
            area: self.area,
            thickness,
            membrane: [
                px1 * vx13 + px2 * vx24,
                py1 * vy13 + py2 * vy24,
                py1 * vx13 + py2 * vx24 + px1 * vy13 + px2 * vy24,
            ]
            .map(|x| x * factor),
            curvature: [
                px1 * ry13 + px2 * ry24,
                -py1 * rx13 - py2 * rx24,
                py1 * ry13 + py2 * ry24 - (px1 * rx13 + px2 * rx24),
            ]
            .map(|x| x * factor),
            shear: [
                py1 * vz13 + py2 * vz24 - rx * (0.25 * self.area),
                px1 * vz13 + px2 * vz24 + ry * (0.25 * self.area),
            ]
            .map(|x| x * factor),
        }
    }
}

/// Evaluates one complete original shell operation from physical nodal data.
///
/// # Errors
/// Rejects invalid inputs, degenerate frames, unsupported material evolution,
/// or nonfinite output. No prior state is mutated on failure.
pub(crate) fn element(
    corners: [[f64; 3]; 4],
    velocity: [[f64; 6]; 4],
    quad: &model::Quad,
    material: &model::Material,
    old: &Element,
    controls: Controls,
) -> Result<Response, String> {
    if !controls.dt.is_finite()
        || controls.dt < 0.
        || velocity.iter().flatten().any(|v| !v.is_finite())
        || !old.hourglass_work.is_finite()
    {
        return Err("invalid BOXBEAM shell step".into());
    }
    let frame = Frame::new(corners)?;
    let local = frame.local_velocity(velocity);
    let t = quad.geometry.thickness;
    let increment = frame.strains(&local, controls.dt, t);
    let updated = material::advance(
        &old.material,
        material::Material {
            young: material.young,
            poisson: material.poisson,
            hardening: material.hardening,
        },
        increment,
    )?;
    // These are the original processed multilayer IHBE1 defaults. Source
    // CCOEF3/CHVIS3 controls verify Hr=.01, SHF=5/6, HELAS=HVISC=.5, HVLIN=0.
    let hg = hourglass::evaluate(
        hourglass::Parameters {
            density: material.density,
            thickness: t,
            young: material.young,
            poisson: material.poisson,
            area: frame.area,
            px1: frame.px[0],
            px2: frame.px[1],
            py1: frame.py[0],
            py2: frame.py[1],
            vhx: frame.checkerboard[0],
            vhy: frame.checkerboard[1],
            dt: controls.dt,
            hm: 0.01,
            hf: 0.01,
            hr: 0.01,
            sound: (material.young / material.density).sqrt(),
            a11: material.young / (1. - material.poisson * material.poisson),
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
        &local,
        old.hourglass,
    )?;
    let step = timestep::update(
        timestep::Element {
            stiffness: hg.stiffness[0],
            mass: quad.geometry.lumped_masses(material.density)[0],
            increment: old.mass_increment,
            off: 1.,
            void: 1.,
        },
        controls.target,
        controls.factor,
    )?;
    let force = forces(&frame, &updated, &hg.forces, t);
    let hourglass_work = old.hourglass_work + hg.work;
    if !hourglass_work.is_finite() || force.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite BOXBEAM shell force/work".into());
    }
    Ok(Response {
        element: Element {
            material: updated,
            hourglass: hg.history,
            hourglass_work,
            mass_increment: step.increment,
        },
        frame,
        increment,
        force,
        stiffness: hg.stiffness,
        timestep: step
            .timestep
            .ok_or("active BOXBEAM shell lost its timestep")?,
    })
}

/// Projects material resultants and local hourglass forces into global restoring forces.
pub(crate) fn forces(
    frame: &Frame,
    state: &material::State,
    hg: &[[f64; 4]; 5],
    t: f64,
) -> [[f64; 6]; 4] {
    let [px1, px2] = frame.px;
    let [py1, py2] = frame.py;
    let f = state.force.map(|f| f * t);
    let m = state.moment.map(|m| m * (t * t));
    let mut result = [[0.; 6]; 4];
    let base = [
        [
            f[0] * px1 + f[2] * py1,
            f[1] * py1 + f[2] * px1,
            f[4] * px1 + f[3] * py1,
        ],
        [
            f[0] * px2 + f[2] * py2,
            f[1] * py2 + f[2] * px2,
            f[4] * px2 + f[3] * py2,
        ],
    ];
    for n in 0..3 {
        let local = std::array::from_fn::<_, 3, _>(|d| {
            if n < 2 {
                base[n][d] + hg[d][n]
            } else {
                hg[d][n] - base[0][d]
            }
        });
        for d in 0..3 {
            result[n][d] = frame.axes[0][d] * local[0]
                + frame.axes[1][d] * local[1]
                + frame.axes[2][d] * local[2];
        }
    }
    // Plain CFINT3 balances the fourth global force after frame projection.
    for d in 0..3 {
        result[3][d] = -result[0][d] - result[1][d] - result[2][d];
    }
    let m4 = (f[3] * frame.area) * 0.25;
    let m5 = (f[4] * frame.area) * 0.25;
    for (n, slot) in result.iter_mut().enumerate() {
        let (px, py) = if n % 2 == 0 { (px1, py1) } else { (px2, py2) };
        let bx = -m[1] * py - m[2] * px;
        let by = m[0] * px + m[2] * py;
        let mx = if n < 2 {
            bx - m4 + hg[3][n]
        } else {
            -bx - m4 + hg[3][n]
        };
        let my = if n < 2 {
            by + m5 + hg[4][n]
        } else {
            -by + m5 + hg[4][n]
        };
        for d in 0..3 {
            slot[3 + d] = frame.axes[0][d] * mx + frame.axes[1][d] * my;
        }
    }
    result
}

impl State {
    /// Initializes all original shells from the unchanged physical input.
    ///
    /// # Errors
    /// Rejects changed physical input or invalid geometry/material initialization.
    pub(crate) fn original() -> Result<Self, String> {
        let model = model::Model::original()?;
        let mut elements = BTreeMap::new();
        for (&id, q) in &model.quads {
            elements.insert(
                id,
                Element {
                    material: material::State::new(q.geometry.thickness)?,
                    hourglass: [0.; 5],
                    hourglass_work: 0.,
                    mass_increment: 0.,
                },
            );
        }
        let threads =
            std::env::var("MINIQA_BOXBEAM_THREADS").map_or(Ok(DEFAULT_SHELL_WORKERS), |value| {
                value
                    .parse::<usize>()
                    .map_err(|_| "invalid BOXBEAM worker count")
            })?;
        if !(1..=8).contains(&threads) {
            return Err("BOXBEAM worker count must be between 1 and 8".into());
        }
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let node_ids: Vec<i64> = model.nodes.keys().copied().collect();
        let quad_ids: Vec<i64> = model.quads.keys().copied().collect();
        let mut quad_node_slots = Vec::with_capacity(model.quads.len());
        for q in model.quads.values() {
            let mut slots = [0usize; 4];
            for (slot, node) in slots.iter_mut().zip(q.nodes) {
                *slot = node_ids
                    .binary_search(&node)
                    .map_err(|_| "unknown BOXBEAM assembly node".to_string())?;
            }
            quad_node_slots.push(slots);
        }
        Ok(Self {
            model,
            elements,
            pool,
            node_ids,
            quad_ids,
            quad_node_slots,
        })
    }
    /// Evaluates every shell and scatters global internal forces atomically.
    ///
    /// # Errors
    /// Rejects incomplete nodal/element state or any invalid element response.
    /// Callers commit `Assembly.elements` only after all coupled operations succeed.
    pub(crate) fn evaluate(
        &self,
        positions: &BTreeMap<i64, [f64; 3]>,
        velocity: &BTreeMap<i64, [f64; 6]>,
        controls: Controls,
    ) -> Result<Assembly, String> {
        if positions.keys().ne(self.model.nodes.keys())
            || velocity.keys().ne(self.model.nodes.keys())
            || self.elements.keys().ne(self.model.quads.keys())
        {
            return Err("incomplete original BOXBEAM shell state".into());
        }
        // Flat slot arrays share the validated ascending node order; every
        // scatter below visits quads, corners, and components in map order.
        let position: Vec<[f64; 3]> = positions.values().copied().collect();
        let velocity: Vec<[f64; 6]> = velocity.values().copied().collect();
        let old: Vec<&Element> = self.elements.values().collect();
        let mut force = vec![[0.; 6]; self.node_ids.len()];
        let mut elements: Vec<Element> = Vec::with_capacity(self.quad_ids.len());
        let mut stiffness: Vec<[f64; 2]> = Vec::with_capacity(self.quad_ids.len());
        let mut frames: Vec<Frame> = Vec::with_capacity(self.quad_ids.len());
        let mut timestep = f64::MAX;
        let evaluate = |index: usize, q: &model::Quad| {
            let slots = self.quad_node_slots[index];
            element(
                slots.map(|s| position[s]),
                slots.map(|s| velocity[s]),
                q,
                &self.model.material,
                old[index],
                controls,
            )
        };
        // Indexed collection preserves the source element and error order.
        // Scatter and all floating-point reductions stay serial below.
        let mut parallel = self.pool.as_ref().map(|pool| {
            let quads = self.model.quads.values().collect::<Vec<_>>();
            pool.install(|| {
                quads
                    .par_iter()
                    .enumerate()
                    .map(|(index, q)| evaluate(index, q))
                    .collect::<Vec<_>>()
            })
            .into_iter()
        });
        for (index, q) in self.model.quads.values().enumerate() {
            let out = if let Some(results) = &mut parallel {
                results
                    .next()
                    .expect("one response per original BOXBEAM shell")?
            } else {
                evaluate(index, q)?
            };
            for (slot, load) in self.quad_node_slots[index].iter().zip(out.force) {
                let sum = &mut force[*slot];
                for d in 0..6 {
                    sum[d] -= load[d];
                }
            }
            timestep = timestep.min(out.timestep);
            stiffness.push(out.stiffness);
            elements.push(out.element);
            frames.push(out.frame);
        }
        if force.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite BOXBEAM assembled force".into());
        }
        Ok(Assembly {
            elements: self.quad_ids.iter().copied().zip(elements).collect(),
            force: self.node_ids.iter().copied().zip(force).collect(),
            stiffness: self.quad_ids.iter().copied().zip(stiffness).collect(),
            timestep,
            frames,
        })
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;

    #[test]
    fn independent_workers_preserve_evolving_elements_and_scatter_order() {
        let mut serial = State::original().unwrap();
        serial.pool = None;
        let mut parallel = State::original().unwrap();
        parallel.pool = Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        let velocity: BTreeMap<_, _> = serial
            .model
            .nodes
            .keys()
            .map(|&id| {
                (
                    id,
                    std::array::from_fn(|d| 2. * ((id as f64) * (d + 1) as f64 * 0.013).sin()),
                )
            })
            .collect();
        for epoch in 0..12 {
            let positions = serial
                .model
                .nodes
                .iter()
                .map(|(&id, node)| {
                    (
                        id,
                        std::array::from_fn(|d| {
                            node.position[d] + epoch as f64 * 1e-6 * velocity[&id][d]
                        }),
                    )
                })
                .collect();
            let controls = Controls {
                dt: 1e-6,
                target: 1.46484375e-6,
                factor: 0.67,
            };
            let a = serial.evaluate(&positions, &velocity, controls).unwrap();
            let b = parallel.evaluate(&positions, &velocity, controls).unwrap();
            assert_eq!(a.force, b.force, "force scatter differs at epoch{epoch}");
            assert_eq!(
                a.stiffness, b.stiffness,
                "stiffness differs at epoch{epoch}"
            );
            assert_eq!(a.timestep, b.timestep, "time bound differs at epoch{epoch}");
            assert_eq!(
                format!("{:?}", a.elements),
                format!("{:?}", b.elements),
                "constitutive or hourglass history differs at epoch{epoch}"
            );
            serial.elements = a.elements;
            parallel.elements = b.elements;
        }
        let mut positions: BTreeMap<_, _> = serial
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        for id in serial.model.quads.values().next().unwrap().nodes {
            positions.insert(id, [0.; 3]);
        }
        let controls = Controls {
            dt: 1e-6,
            target: 1.46484375e-6,
            factor: 0.67,
        };
        assert_eq!(
            serial
                .evaluate(&positions, &velocity, controls)
                .unwrap_err(),
            parallel
                .evaluate(&positions, &velocity, controls)
                .unwrap_err(),
            "parallel workers must preserve the first original element error"
        );
    }
}
