//! Independent original IDEL quadrilateral/TR3 shell histories and force assembly.
//!
//! Evolves all350 IHBE2 quads and8 IDRIL0 triangles from physical nodal motion.
//! Rigid plate dynamics, interfaces, numerical mass scaling and histories are
//! separate coupled-driver responsibilities. No source trajectory drives evolution.

// Rust guideline compliant 2026-10-09
#[path = "tr3_drilling.rs"]
mod drilling;
#[path = "chsti_hourglass.rs"]
mod hourglass;
#[path = "boxbeam_material.rs"]
pub(crate) mod material;
#[path = "idel_model.rs"]
pub(crate) mod model;
#[path = "boxbeam_plastic.rs"]
mod plastic;
use model::quad;
#[path = "cforc_timestep.rs"]
mod timestep;
#[path = "tr3_geometry.rs"]
mod triangle;
use sonium_fem::physics::solid::shell::fabric_mass::FabricShellMass;
use std::collections::BTreeMap;

// Original, hash-admitted physical shell material and section controls.
const THICKNESS: f64 = 3.;
const DENSITY: f64 = 3e-10;
const YOUNG: f64 = 10.;
const POISSON: f64 = 0.35;

#[derive(Debug, Clone)]
pub(crate) struct Element {
    pub(crate) material: material::ThreePoint,
    pub(crate) strain: [f64; 8],
    pub(crate) hourglass: [f64; 5],
    pub(crate) hourglass_work: f64,
    pub(crate) drilling: drilling::State,
    pub(crate) plastic_work: f64,
}
#[derive(Debug)]
pub(crate) struct State {
    pub(crate) model: model::Model,
    pub(crate) elements: BTreeMap<usize, Element>,
    corner_mass: BTreeMap<usize, f64>,
}
#[derive(Debug)]
pub(crate) struct Assembly {
    pub(crate) elements: BTreeMap<usize, Element>,
    /// Positive global restoring forces and moments, before nodal subtraction.
    pub(crate) force: BTreeMap<usize, [f64; 6]>,
    /// Scalar translation/rotation stiffnesses available for the coupled controller.
    pub(crate) stiffness: BTreeMap<usize, [f64; 2]>,
    pub(crate) minimum_dt: f64,
    pub(crate) internal_energy: f64,
    pub(crate) hourglass_energy: f64,
    pub(crate) plastic_work: f64,
}
fn virgin() -> Result<Element, String> {
    Ok(Element {
        material: material::ThreePoint::new(THICKNESS)?,
        strain: [0.; 8],
        hourglass: [0.; 5],
        hourglass_work: 0.,
        drilling: drilling::State::default(),
        plastic_work: 0.,
    })
}
fn section(old: &Element, increment: [f64; 8], area: f64) -> Result<material::ThreePoint, String> {
    material::advance_three(
        &old.material,
        material::Material {
            young: YOUNG,
            poisson: POISSON,
            hardening: [0.1, 0.2, 1.],
        },
        material::Increment {
            area,
            thickness: THICKNESS,
            membrane: std::array::from_fn(|i| increment[i]),
            curvature: std::array::from_fn(|i| increment[5 + i]),
            shear: [increment[3], increment[4]],
        },
    )
}
impl State {
    /// Initializes virgin material, hourglass and drilling histories from original cards.
    ///
    /// # Errors
    /// Rejects changed physical inputs, invalid geometry or incomplete shell coverage.
    pub(crate) fn original() -> Result<Self, String> {
        let model = model::Model::original()?;
        let mut elements = BTreeMap::new();
        let mut corner_mass = BTreeMap::new();
        for q in &model.quads {
            let g = quad::Geometry::from_current(q.nodes.map(|id| model.nodes[&id].position))?;
            elements.insert(q.id, virgin()?);
            corner_mass.insert(q.id, g.area * THICKNESS * DENSITY * 0.25);
        }
        for t in &model.triangles {
            let m = FabricShellMass::triangle(
                t.nodes.map(|id| model.nodes[&id].position),
                DENSITY,
                THICKNESS,
            )?;
            elements.insert(t.id, virgin()?);
            corner_mass.insert(t.id, m.mass.into_iter().fold(f64::INFINITY, f64::min));
        }
        if elements.len() != 358 {
            return Err("incomplete original IDEL shells".into());
        }
        Ok(Self {
            model,
            elements,
            corner_mass,
        })
    }

    /// Evaluates all original shell forces and candidate histories atomically.
    ///
    /// Uses current active OFF1 geometry, processed NPT3/IPLA0/ITHK0 and zero
    /// material viscosity. The caller commits returned histories only after the
    /// entire coupled drift succeeds. The timestep is a material stability bound;
    /// contact and original CST/DEL controls remain coupled-driver duties.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite motion, invalid timestep or any failing element.
    pub(crate) fn evaluate(
        &self,
        position: &BTreeMap<usize, [f64; 3]>,
        velocity: &BTreeMap<usize, [f64; 6]>,
        dt: f64,
        factor: f64,
    ) -> Result<Assembly, String> {
        if position.keys().ne(self.model.nodes.keys())
            || velocity.keys().ne(self.model.nodes.keys())
            || !dt.is_finite()
            || dt < 0.
            || !factor.is_finite()
            || factor <= 0.
            || position
                .values()
                .flatten()
                .chain(velocity.values().flatten())
                .any(|v| !v.is_finite())
            || self.elements.len() != 358
        {
            return Err("invalid/incomplete original IDEL shell motion".into());
        }
        let mut out = Assembly {
            elements: BTreeMap::new(),
            force: position.keys().map(|&id| (id, [0.; 6])).collect(),
            stiffness: position.keys().map(|&id| (id, [0.; 2])).collect(),
            minimum_dt: f64::INFINITY,
            internal_energy: 0.,
            hourglass_energy: 0.,
            plastic_work: 0.,
        };
        let wave = (YOUNG / DENSITY).sqrt();
        let a11 = YOUNG / (1. - POISSON * POISSON);
        for q in &self.model.quads {
            let old = self
                .elements
                .get(&q.id)
                .ok_or("missing IDEL quad history")?;
            let g = quad::Geometry::from_current(q.nodes.map(|id| position[&id]))?;
            let v = q.nodes.map(|id| std::array::from_fn(|i| velocity[&id][i]));
            let r = q
                .nodes
                .map(|id| std::array::from_fn(|i| velocity[&id][3 + i]));
            let k = g.stabilized_kinematics(v, r, dt)?;
            let strain = g.strains(&k, old.strain, dt)?;
            let material = section(old, strain.increment, g.area)?;
            let [px1, px2, py1, py2] = g.coefficient;
            // Runtime caller flags select CHSTI3 (IHBE2), not CHVIS3.
            // SIGEPS02C averages each point's prior-plastic yield stress with
            // equal weights, independently of section quadrature weights.
            let yield_stress = old.material.points.iter().fold(0., |sum, p| {
                let flow = if p.plastic == 0. {
                    0.1
                } else {
                    0.1 + 0.2 * p.plastic.ln().exp()
                };
                sum + flow.min(1e31) / 3.
            });
            let hg = hourglass::evaluate(
                hourglass::Parameters {
                    density: DENSITY,
                    thickness: THICKNESS,
                    young: YOUNG,
                    poisson: POISSON,
                    area: g.area,
                    px1,
                    px2,
                    py1,
                    py2,
                    vhx: g.hourglass[0],
                    vhy: g.hourglass[1],
                    dt,
                    hm: 0.5,
                    hf: 0.5,
                    hr: 0.5,
                    sound: wave,
                    a11,
                    alpe: 1.,
                    viscosity: 1.,
                    off: 1.,
                    yield_stress,
                    stiffness: 0.,
                    shf: 5. / 6.,
                },
                &std::array::from_fn(|node| {
                    [
                        k.velocity[0][node],
                        k.velocity[1][node],
                        k.velocity[2][node],
                        k.rotation[0][node],
                        k.rotation[1][node],
                        0.,
                    ]
                }),
                old.hourglass,
            )?;
            let plastic_work = plastic::advance_three(
                old.plastic_work,
                &old.material.points,
                &material.points,
                g.area,
                THICKNESS,
            )?;
            out.plastic_work += plastic_work;
            let force = g.multilayer_force(
                material.force,
                material.moment,
                THICKNESS,
                quad::HourglassLoads {
                    force: std::array::from_fn(|axis| {
                        std::array::from_fn(|node| hg.forces[axis][node])
                    }),
                    moment: [hg.forces[3], hg.forces[4]],
                },
            )?;
            // Original element-time control uses CDLEN3/CDT3's analytic
            // length branch. The isolated CHSTI3 nodal bound is not the
            // element timestep and CDT3 overwrites its scalar stiffness.
            let stability = timestep::Parameters {
                local: g.local,
                area: g.area,
                thickness: THICKNESS,
                processed_young: YOUNG,
                sound_speed: wave,
                damping: 0.,
                membrane_hourglass: 0.5,
                flexural_hourglass: 0.5,
                factor,
            }
            .evaluate()?;
            for (slot, id) in q.nodes.iter().enumerate() {
                let f = out.force.get_mut(id).ok_or("missing IDEL assembly node")?;
                for i in 0..6 {
                    f[i] += force[6 * slot + i];
                }
                let s = out
                    .stiffness
                    .get_mut(id)
                    .ok_or("missing IDEL stiffness node")?;
                for i in 0..2 {
                    s[i] += [
                        stability.translation_stiffness,
                        stability.rotation_stiffness,
                    ][i];
                }
            }
            out.minimum_dt = out.minimum_dt.min(stability.dt);
            let hourglass_work = old.hourglass_work + hg.work;
            out.internal_energy += material.energy.iter().sum::<f64>();
            out.hourglass_energy += hourglass_work;
            out.elements.insert(
                q.id,
                Element {
                    material,
                    strain: strain.total,
                    hourglass: hg.history,
                    hourglass_work,
                    drilling: old.drilling,
                    plastic_work,
                },
            );
        }
        for t in &self.model.triangles {
            let old = self
                .elements
                .get(&t.id)
                .ok_or("missing IDEL triangle history")?;
            let g = triangle::Geometry::from_current(t.nodes.map(|id| position[&id]))?;
            let v = t.nodes.map(|id| std::array::from_fn(|i| velocity[&id][i]));
            let angular = t
                .nodes
                .map(|id| std::array::from_fn(|i| velocity[&id][3 + i]));
            let k = g.kinematics(v, angular, dt)?;
            let strain = g.strains(&k, old.strain, dt)?;
            let material = section(old, strain.increment, g.area)?;
            let plastic_work = plastic::advance_three(
                old.plastic_work,
                &old.material.points,
                &material.points,
                g.area,
                THICKNESS,
            )?;
            out.plastic_work += plastic_work;
            // Actual C3FORC3 IPARG(41) is IDRIL0 for all eight original
            // triangles. ISH3N2 does not imply that drilling is active.
            // Keep its virgin history without adding stabilization loads/work.
            let force = g.internal_force(material.force, material.moment, THICKNESS)?;
            // The original ordinary C3DT3 material bound has zero DM. The
            // coupled driver can further restrict it using nodal/contact limits.
            let limit = factor * g.characteristic_length / wave;
            let stiffness = 0.81 * 0.81 * g.area * THICKNESS * a11
                / (g.characteristic_length * g.characteristic_length);
            out.minimum_dt = out.minimum_dt.min(limit);
            for (slot, id) in t.nodes.iter().enumerate() {
                let f = out.force.get_mut(id).ok_or("missing IDEL triangle node")?;
                for i in 0..6 {
                    f[i] += force[6 * slot + i];
                }
                out.stiffness
                    .get_mut(id)
                    .ok_or("missing IDEL triangle stiffness")?[0] += stiffness;
            }
            out.internal_energy += material.energy.iter().sum::<f64>();
            out.elements.insert(
                t.id,
                Element {
                    material,
                    strain: strain.total,
                    hourglass: old.hourglass,
                    hourglass_work: old.hourglass_work,
                    drilling: old.drilling,
                    plastic_work,
                },
            );
        }
        if !out.minimum_dt.is_finite()
            || out.minimum_dt <= 0.
            || !out.internal_energy.is_finite()
            || !out.hourglass_energy.is_finite()
            || !out.plastic_work.is_finite()
            || out
                .force
                .values()
                .flatten()
                .chain(out.stiffness.values().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("overflowing original IDEL shell assembly".into());
        }
        Ok(out)
    }
}
