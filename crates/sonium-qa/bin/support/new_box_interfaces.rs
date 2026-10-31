//! Full-surface TYPE7 force assembly and independent work accounting.

// Rust guideline compliant 2026-02-21
use super::{
    Model,
    conditions::Contact,
    contact::{self, FrictionState, PairInput},
    search::{self, Search},
};
use std::collections::{BTreeMap, BTreeSet};
type Point = [f64; 3];
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub struct Interface {
    pub definition: Contact,
    search: Search,
    facet_stiffness: Vec<f64>,
    node_stiffness: BTreeMap<usize, f64>,
    mass: BTreeMap<usize, f64>,
    history: BTreeMap<(usize, usize), FrictionState>,
}
#[derive(Debug, serde::Serialize)]
pub struct Assembly {
    pub force: BTreeMap<usize, Point>,
    pub secondary_force: Point,
    pub secondary_normal_force: Point,
    pub pairs: usize,
    pub normal_energy: f64,
    pub tangent_energy: f64,
    pub normal_dissipation: f64,
    pub friction_plastic_work: f64,
    pub tangent_work: f64,
    pub tangent_work_defect: f64,
    pub interpolation_power_defect: f64,
}

impl Model {
    /// Initializes all original interfaces with geometry-derived contact stiffnesses.
    ///
    /// # Errors
    /// Rejects incomplete models, missing facet elements, and invalid geometry.
    pub fn interfaces(&self) -> Result<Vec<Interface>, String> {
        let bricks = self.brick_system()?;
        let mass = self.mass_properties()?.nodal_mass;
        let bulk = bricks.material.initial_modulus / 3.;
        let mut volume = BTreeMap::<usize, f64>::new();
        let mut nodal_volume = BTreeMap::<usize, f64>::new();
        for e in &bricks.elements {
            volume.insert(e.id, e.geometry.volume);
            for n in e.nodes {
                *nodal_volume.entry(n).or_default() += e.geometry.volume / 8.;
            }
        }
        let mut stiffness: BTreeMap<_, _> = nodal_volume
            .iter()
            .map(|(&n, &v)| (n, bulk * (2. * v).cbrt()))
            .collect();
        // Every original shell uses the same steel material and thickness.
        let young: f64 = super::number(
            self.cards["/MAT/PLAS_JOHNS/4"][2]
                .split_whitespace()
                .next()
                .ok_or("missing steel modulus")?,
        )?;
        let thickness: f64 = super::number(
            self.cards["/PROP/SHELL/4"][3]
                .split_whitespace()
                .nth(2)
                .ok_or("missing shell thickness")?,
        )?;
        let shell_stiffness = young * thickness;
        for n in self
            .shells
            .iter()
            .chain(&self.triangles)
            .flat_map(|e| e.nodes.iter())
            .collect::<BTreeSet<_>>()
        {
            *stiffness.entry(*n).or_default() += shell_stiffness;
        }
        let shells = self
            .shells
            .iter()
            .chain(&self.triangles)
            .map(|e| e.id)
            .collect::<BTreeSet<_>>();
        let mut result = Vec::new();
        for definition in self.conditions()?.contacts {
            let mut facet_stiffness = Vec::new();
            for f in &definition.facets {
                let k = if let Some(&v) = volume.get(&f.element) {
                    let p: Vec<_> = f.nodes.iter().map(|n| self.nodes[n]).collect();
                    let normal = cross(sub(p[2], p[0]), sub(p[3], p[1]));
                    let area2 = dot(normal, normal) / 4.;
                    bulk * area2 / v
                } else if shells.contains(&f.element) {
                    shell_stiffness
                } else {
                    return Err("missing facet owner".into());
                };
                if !k.is_finite() || k <= 0. {
                    return Err("invalid facet stiffness".into());
                }
                facet_stiffness.push(k);
            }
            let search = Search::new(&definition, &self.nodes)?;
            result.push(Interface {
                definition,
                search,
                facet_stiffness,
                node_stiffness: stiffness.clone(),
                mass: mass.clone(),
                history: BTreeMap::new(),
            });
        }
        Ok(result)
    }
}
impl Interface {
    /// Refits contact search, updates friction, and assembles equal-and-opposite forces.
    ///
    /// # Errors
    /// Rejects missing fields, closed gaps, and invalid pair response inputs.
    pub fn assemble(
        &mut self,
        x: &BTreeMap<usize, Point>,
        velocity: &BTreeMap<usize, Point>,
        dt: f64,
    ) -> Result<Assembly, String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid contact interval".into());
        }
        let pairs = self.search.pairs(&self.definition, x)?;
        let mut output = Assembly {
            force: BTreeMap::new(),
            secondary_force: [0.; 3],
            secondary_normal_force: [0.; 3],
            pairs: pairs.len(),
            normal_energy: 0.,
            tangent_energy: 0.,
            normal_dissipation: 0.,
            friction_plastic_work: 0.,
            tangent_work: 0.,
            tangent_work_defect: 0.,
            interpolation_power_defect: 0.,
        };
        let mut active = BTreeSet::new();
        for pair in pairs {
            let key = (pair.secondary, pair.facet);
            active.insert(key);
            let facet = &self.definition.facets[pair.facet];
            let geometry =
                search::geometry(facet, x[&pair.secondary], x, self.definition.minimum_gap)?;
            let vs = *velocity
                .get(&pair.secondary)
                .ok_or("missing secondary velocity")?;
            let vm = facet
                .nodes
                .iter()
                .map(|n| velocity.get(n).copied().ok_or("missing main velocity"))
                .collect::<Result<Vec<_>, _>>()?;
            let relative = std::array::from_fn(|d| {
                vs[d]
                    - vm.iter()
                        .zip(&geometry.velocity_weights)
                        .map(|(v, w)| v[d] * w)
                        .sum::<f64>()
            });
            let result = contact::response(
                PairInput {
                    normal: geometry.normal,
                    relative_velocity: relative,
                    secondary_mass: self.mass[&pair.secondary],
                    master_stiffness: self.facet_stiffness[pair.facet],
                    secondary_stiffness: *self
                        .node_stiffness
                        .get(&pair.secondary)
                        .ok_or("missing secondary stiffness")?,
                    gap: self.definition.minimum_gap,
                    overlap: geometry.overlap,
                    friction: self.definition.friction,
                    formulation: self.definition.formulation,
                    friction_dt: dt,
                },
                self.history.entry(key).or_default(),
            )?;
            let secondary = output.force.entry(pair.secondary).or_default();
            for (d, f) in result.force.iter().enumerate() {
                secondary[d] += f;
                output.secondary_force[d] += f;
                output.secondary_normal_force[d] += result.normal_force * geometry.normal[d];
            }
            let mut nodal_power = dot(result.force, vs);
            for ((n, w), v) in facet.nodes.iter().zip(&geometry.force_weights).zip(vm) {
                let f = result.force.map(|f| -w * f);
                let node = output.force.entry(*n).or_default();
                for d in 0..3 {
                    node[d] += f[d];
                }
                nodal_power += dot(f, v);
            }
            output.normal_energy += result.normal_energy;
            output.tangent_energy += result.tangent_energy;
            output.normal_dissipation += result.normal_dissipation;
            output.friction_plastic_work += result.friction_plastic_work;
            output.tangent_work += result.tangent_work;
            output.tangent_work_defect += result.tangent_work_defect;
            output.interpolation_power_defect += nodal_power - dot(result.force, relative);
        }
        // Track stored tangential energy discarded when a pair separates.
        for (&(node, facet), state) in &self.history {
            if !active.contains(&(node, facet)) {
                let k = self.facet_stiffness[facet].min(self.node_stiffness[&node]);
                output.tangent_work_defect += dot(state.force, state.force) / (2. * k);
            }
        }
        self.history.retain(|key, _| active.contains(key));
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn original_interfaces_assemble_zero_without_dropping_surfaces() {
        let model = Model::original(Case::Brick).unwrap();
        let mut interfaces = model.interfaces().unwrap();
        let zero = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        for interface in &mut interfaces {
            let result = interface.assemble(&model.nodes, &zero, 0.000025).unwrap();
            assert_eq!(result.pairs, 0);
            assert!(result.force.is_empty());
            assert_eq!(result.normal_energy, 0.);
        }
        assert_eq!(interfaces[0].facet_stiffness.len(), 16800);
        assert!((interfaces[0].facet_stiffness[0] - 1. / 60.).abs() < 1e-14);
        assert_eq!(interfaces[1].facet_stiffness[0], 1260.);
    }
    #[test]
    fn penetrating_foam_wall_forces_balance_and_friction_opposes_motion() {
        let model = Model::original(Case::Brick).unwrap();
        let mut interfaces = model.interfaces().unwrap();
        let wall = &mut interfaces[2];
        let mut x = model.nodes.clone();
        let node = *wall
            .definition
            .secondary
            .iter()
            .find(|n| model.nodes[n][1] == 0.)
            .unwrap();
        x.get_mut(&node).unwrap()[1] -= 0.1;
        let mut velocity: BTreeMap<_, _> = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        velocity.get_mut(&node).unwrap()[0] = 1.;
        let result = wall.assemble(&x, &velocity, 0.000025).unwrap();
        assert_eq!(result.pairs, 1);
        assert!(result.force[&node][1] > 0. && result.force[&node][0] < 0.);
        for d in 0..3 {
            assert!(result.force.values().map(|f| f[d]).sum::<f64>().abs() < 1e-14);
        }
        assert!(result.normal_energy > 0. && result.friction_plastic_work > 0.);
        assert!(result.interpolation_power_defect.abs() < 1e-14);
    }
}
