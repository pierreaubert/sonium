//! All original LAW19 shell histories and deterministic nodal load assembly.
//!
//! Retains forces at constrained nodes for later reaction accounting. This is
//! the mechanical shell stage; nodal integration, pressure and contact are external.

// Rust guideline compliant 2026-02-21
#[path = "leak_initial_mass.rs"]
pub(crate) mod initial;
#[path = "leak_fabric19_ordinary_quad.rs"]
mod quad;
#[path = "leak_fabric19_tr3.rs"]
mod tr3;
#[path = "tr3_timestep.rs"]
mod triangle_timestep;

#[path = "leak_shell_work_terms.rs"]
pub(crate) mod work_terms;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Motion {
    pub(crate) position: [f64; 3],
    pub(crate) velocity: [f64; 3],
    pub(crate) angular: [f64; 3],
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NodalLoad {
    /// Internal resistance, six entries per node; subtract from the external load.
    pub(crate) force: [f64; 6],
    pub(crate) translation_stiffness: f64,
    pub(crate) rotation_stiffness: f64,
}
#[derive(Debug, Clone)]
enum Shell {
    Quad(Box<quad::Fabric19OrdinaryQuad>),
    Tr3(Box<tr3::Fabric19Tr3>),
}
#[derive(Debug, Clone)]
struct Element {
    nodes: Vec<i64>,
    // Corner slots into the sorted node order (triangle padding repeats 2).
    slots: [usize; 4],
    shell: Shell,
    thickness: f64,
    numerical: initial::NumericalParameters,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limit {
    pub(crate) dt: f64,
    pub(crate) translation_stiffness: f64,
    pub(crate) rotation_stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Response {
    pub(crate) nodes: BTreeMap<i64, NodalLoad>,
    pub(crate) limits: BTreeMap<i64, Limit>,
    pub(crate) minimum_dt: f64,
    pub(crate) material_caller_work: f64,
    pub(crate) hourglass_work: f64,
    pub(crate) work_terms: Option<work_terms::Terms>,
}
#[derive(Debug, Clone)]
pub(crate) struct ShellAssembly {
    elements: BTreeMap<i64, Element>,
    element_order: Vec<i64>,
    // (element position, node slot, corner) in starter group order.
    scatter_order: Arc<[(usize, usize, usize)]>,
    node_ids: Vec<i64>,
    pub(crate) initial_energy: f64,
    audit_work: bool,
}
impl ShellAssembly {
    /// Enables passive element work contractions on subsequent updates.
    pub(crate) fn enable_work_audit(&mut self) {
        self.audit_work = true;
    }
    /// Constructs every selected quad and triangle from independently initialized state.
    ///
    /// # Errors
    /// Rejects inconsistent formulation/geometry, connectivity, or invalid shell parameters.
    pub(crate) fn new(state: &initial::InitialState) -> Result<Self, String> {
        let node_slots: BTreeMap<_, _> = state
            .nodes
            .keys()
            .enumerate()
            .map(|(slot, &id)| (id, slot))
            .collect();
        let mut elements = BTreeMap::new();
        let mut initial_energy = 0.;
        for &id in &state.element_order {
            let e = state
                .elements
                .get(&id)
                .ok_or("missing ordered original shell")?;
            if e.nodes.iter().any(|id| !state.nodes.contains_key(id)) {
                return Err(format!("unknown shell connectivity {id}"));
            }
            let p = e.numerical;
            // Initial zero-state speed is the same tensile speed used by the source.
            let c = (p.young / p.density).sqrt();
            let shell = match (e.formulation, e.geometry, e.nodes.len()) {
                (
                    initial::ShellFormulation::OrdinaryQuad4,
                    initial::ReferenceGeometry::Quad(g),
                    4,
                ) => {
                    let shell = quad::Fabric19OrdinaryQuad::new(
                        g,
                        e.preload,
                        quad::Parameters {
                            law: e.law,
                            direction: e.direction,
                            membrane_damping: p.damping,
                            hourglass: quad::hourglass::Parameters {
                                density: p.density,
                                young: p.young,
                                thickness: e.thickness,
                                sound_speed: c,
                                membrane_coefficient: p.membrane_hourglass,
                                flexural_coefficient: p.flexural_hourglass,
                                // Observed original GEO17=0 and MHVIS3 HELAS/HVISC=.5.
                                v_shape_coefficient: 0.,
                                hvisc: 0.5,
                                helas: 0.5,
                            },
                        },
                    )?;
                    initial_energy += shell.initial_energy();
                    Shell::Quad(Box::new(shell))
                }
                (initial::ShellFormulation::Tr3, initial::ReferenceGeometry::Tr3(g), 3) => {
                    let shell = tr3::Fabric19Tr3::new(
                        g,
                        e.preload,
                        tr3::Parameters {
                            law: e.law,
                            direction: e.direction,
                            thickness: e.thickness,
                            density: p.density,
                            damping: p.damping,
                        },
                    )?;
                    initial_energy += shell.initial_energy();
                    Shell::Tr3(Box::new(shell))
                }
                _ => return Err(format!("inconsistent original shell formulation {id}")),
            };
            elements.insert(
                id,
                Element {
                    slots: std::array::from_fn(|i| {
                        node_slots[&e.nodes[i.min(e.nodes.len() - 1)]]
                    }),
                    nodes: e.nodes.clone(),
                    shell,
                    thickness: e.thickness,
                    numerical: p,
                },
            );
        }
        if !initial_energy.is_finite() || elements.is_empty() || state.nodes.is_empty() {
            return Err("invalid shell assembly initialization".into());
        }
        let positions: BTreeMap<_, _> = state
            .element_order
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let scatter_order = state
            .scatter_order
            .iter()
            .map(|&(id, corner)| {
                (
                    positions[&id],
                    node_slots[&state.elements[&id].nodes[corner]],
                    corner,
                )
            })
            .collect::<Vec<_>>()
            .into();
        Ok(Self {
            elements,
            element_order: state.element_order.clone(),
            scatter_order,
            node_ids: state.nodes.keys().copied().collect(),
            initial_energy,
            audit_work: false,
        })
    }

    /// Copies quad material states for independent source diagnostics.
    pub(crate) fn quad_material_states(
        &self,
    ) -> BTreeMap<i64, sonium_fem::physics::solid::plasticity::fabric19::Fabric19State> {
        self.elements
            .iter()
            .filter_map(|(&id, e)| match &e.shell {
                Shell::Quad(shell) => Some((id, shell.material_state())),
                Shell::Tr3(_) => None,
            })
            .collect()
    }

    /// Updates every shell and scatters internal loads and scalar stiffnesses atomically.
    ///
    /// Every input node must be present exactly once. Shared-node contributions
    /// accumulate in computed starter group order, including fixed translations.
    /// Reported material-caller and hourglass work remain separate from preload.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite motion, invalid shell updates or overflowing sums.
    /// No element history is committed unless the entire assembly succeeds.
    pub(crate) fn advance(
        &mut self,
        motion: &BTreeMap<i64, Motion>,
        dt: f64,
        time: f64,
        reference_start: f64,
    ) -> Result<Response, String> {
        if motion.keys().copied().ne(self.node_ids.iter().copied())
            || motion.values().any(|m| {
                m.position
                    .iter()
                    .chain(&m.velocity)
                    .chain(&m.angular)
                    .any(|x| !x.is_finite())
            })
        {
            return Err("incomplete or nonfinite shell nodal motion".into());
        }
        // Motion keys were checked against `node_ids`, so values are already
        // in sorted node-slot order; scatter accumulates into flat slots.
        let flat_motion: Vec<Motion> = motion.values().copied().collect();
        let mut pending = self.elements.clone();
        let mut elemental_loads: Vec<([f64; 24], Limit)> = Vec::with_capacity(pending.len());
        let mut flat_loads = vec![NodalLoad::default(); self.node_ids.len()];
        let mut out = Response {
            nodes: BTreeMap::new(),
            limits: BTreeMap::new(),
            minimum_dt: f64::INFINITY,
            material_caller_work: 0.,
            hourglass_work: 0.,
            work_terms: self.audit_work.then(work_terms::Terms::default),
        };
        for &id in &self.element_order {
            let e = pending
                .get_mut(&id)
                .ok_or("missing ordered pending shell")?;
            let (force, limit, work, hg) = match &mut e.shell {
                Shell::Quad(shell) => {
                    let m: [Motion; 4] = std::array::from_fn(|i| flat_motion[e.slots[i]]);
                    let r = shell.advance(quad::VelocityStep {
                        corners: m.map(|v| v.position),
                        velocity: m.map(|v| v.velocity),
                        angular: m.map(|v| v.angular),
                        dt,
                        time,
                        reference_start,
                    })?;
                    if let Some(terms) = &mut out.work_terms {
                        let material_force = r.geometry.internal_force(
                            r.shell_stress,
                            [0.; 3],
                            e.thickness,
                            quad::kernel::HourglassLoads {
                                force: [[0.; 3]; 3],
                                moment: [[0.; 4]; 2],
                            },
                        )?;
                        let hourglass_force = r.geometry.internal_force(
                            [0.; 5],
                            [0.; 3],
                            e.thickness,
                            quad::kernel::HourglassLoads {
                                force: std::array::from_fn(|a| {
                                    std::array::from_fn(|n| r.hourglass.force[a][n])
                                }),
                                moment: r.hourglass.moment,
                            },
                        )?;
                        terms.add(work_terms::Terms::evaluate(work_terms::Input {
                            old_stress: r.old_shell_stress,
                            stress: r.shell_stress,
                            increment: std::array::from_fn(|i| r.strain.increment[i]),
                            volume: r.geometry.area * e.thickness,
                            dt,
                            velocity: &m.map(|v| v.velocity),
                            angular: &m.map(|v| v.angular),
                            force: &r.force,
                            material_force: &material_force,
                            hourglass_force: &hourglass_force,
                            material_reported: r.reported_work_increment,
                            hourglass_reported: r.hourglass.work_increment,
                        })?);
                    }
                    (
                        r.force,
                        Limit {
                            dt: r.timestep.dt,
                            translation_stiffness: r.timestep.translation_stiffness,
                            rotation_stiffness: r.timestep.rotation_stiffness,
                        },
                        r.reported_work,
                        r.hourglass.reported_work,
                    )
                }
                Shell::Tr3(shell) => {
                    let m: [Motion; 3] = std::array::from_fn(|i| flat_motion[e.slots[i]]);
                    let r = shell.advance(tr3::VelocityStep {
                        corners: m.map(|v| v.position),
                        velocity: m.map(|v| v.velocity),
                        angular: m.map(|v| v.angular),
                        dt,
                        time,
                        reference_start,
                    })?;
                    if let Some(terms) = &mut out.work_terms {
                        let material_force =
                            r.geometry
                                .internal_force(r.shell_stress, [0.; 3], e.thickness)?;
                        let hourglass_force = [0.; 18];
                        terms.add(work_terms::Terms::evaluate(work_terms::Input {
                            old_stress: r.old_shell_stress,
                            stress: r.shell_stress,
                            increment: std::array::from_fn(|i| r.strain.increment[i]),
                            volume: r.geometry.area * e.thickness,
                            dt,
                            velocity: &m.map(|v| v.velocity),
                            angular: &m.map(|v| v.angular),
                            force: &r.force,
                            material_force: &material_force,
                            hourglass_force: &hourglass_force,
                            material_reported: r.reported_work_increment,
                            hourglass_reported: 0.,
                        })?);
                    }
                    let t = triangle_timestep::Parameters {
                        length: r.geometry.characteristic_length,
                        area: r.geometry.area,
                        thickness: e.thickness,
                        damping: e.numerical.damping,
                        sound_speed: r.sound_speed,
                        a11: e.numerical.a11,
                        factor: triangle_timestep::ORIGINAL_FACTOR,
                    }
                    .evaluate()?;
                    // Zero padding past the 18 triangle entries is never scattered.
                    let mut force = [0.; 24];
                    force[..18].copy_from_slice(&r.force);
                    (
                        force,
                        Limit {
                            dt: t.dt,
                            translation_stiffness: t.translation_stiffness,
                            rotation_stiffness: t.rotation_stiffness,
                        },
                        r.reported_work,
                        0.,
                    )
                }
            };
            elemental_loads.push((force, limit));
            out.minimum_dt = out.minimum_dt.min(limit.dt);
            out.limits.insert(id, limit);
            out.material_caller_work += work;
            out.hourglass_work += hg;
        }
        for &(element, slot, corner) in self.scatter_order.iter() {
            let (force, limit) = &elemental_loads[element];
            let n = flat_loads
                .get_mut(slot)
                .ok_or("unknown ordered shell scatter node")?;
            for (sum, value) in n.force.iter_mut().zip(&force[6 * corner..6 * corner + 6]) {
                *sum += value;
            }
            n.translation_stiffness += limit.translation_stiffness;
            n.rotation_stiffness += limit.rotation_stiffness;
        }
        out.nodes = self.node_ids.iter().copied().zip(flat_loads).collect();
        if !out.minimum_dt.is_finite()
            || !out.material_caller_work.is_finite()
            || !out.hourglass_work.is_finite()
            || out.nodes.values().any(|n| {
                n.force
                    .iter()
                    .chain([&n.translation_stiffness, &n.rotation_stiffness])
                    .any(|v| !v.is_finite())
            })
        {
            return Err("overflowing shell assembly response".into());
        }
        self.elements = pending;
        Ok(out)
    }
}
