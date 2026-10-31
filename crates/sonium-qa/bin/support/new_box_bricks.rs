//! Full-mesh one-point small-strain LAW70 brick assembly.

// Rust guideline compliant 2026-02-21
use super::{
    Model,
    material::{Foam, FoamState},
};
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::BTreeMap;

pub struct Brick {
    pub id: usize,
    pub nodes: [usize; 8],
    pub geometry: HexExplicitGeom,
    pub material: FoamState,
    pub filtered_rate: f64,
    pub strain: [f64; 6],
    pub stress: [f64; 6],
    pub internal_work: f64,
    pub hourglass_work: f64,
}

pub struct Bricks {
    pub elements: Vec<Brick>,
    pub material: Foam,
    pub density: f64,
}

fn strain(geometry: &HexExplicitGeom, values: [[f64; 3]; 8]) -> [f64; 6] {
    let gradient: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..8).map(|n| values[n][i] * geometry.grad_b[n][j]).sum())
    });
    [
        gradient[0][0],
        gradient[1][1],
        gradient[2][2],
        gradient[0][1] + gradient[1][0],
        gradient[1][2] + gradient[2][1],
        gradient[2][0] + gradient[0][2],
    ]
}

impl Model {
    /// Initializes every original foam brick with its own constitutive state.
    ///
    /// # Errors
    /// Rejects geometry outside the original rectangular small-strain formulation.
    pub fn brick_system(&self) -> Result<Bricks, String> {
        let material = self.foam()?;
        let density = super::number(&self.cards["/MAT/LAW70/1"][1])?;
        let mut elements = Vec::new();
        for element in &self.bricks {
            let nodes: [usize; 8] = element
                .nodes
                .clone()
                .try_into()
                .map_err(|_| "invalid brick connectivity")?;
            let geometry =
                HexExplicitGeom::new(nodes.map(|n| self.nodes[&n])).map_err(|e| e.to_string())?;
            // Iframe=1 is a signed permutation of global axes for these
            // rectangular original bricks; no evolving rotation is discarded.
            for axis in 0..3 {
                let mut values: Vec<_> = geometry.coords.iter().map(|p| p[axis]).collect();
                values.sort_by(f64::total_cmp);
                values.dedup();
                if values.len() != 2 {
                    return Err("nonrectangular original foam brick".into());
                }
            }
            elements.push(Brick {
                id: element.id,
                nodes,
                geometry,
                material: material.initial_state(),
                filtered_rate: 0.,
                strain: [0.; 6],
                stress: [0.; 6],
                internal_work: 0.,
                hourglass_work: 0.,
            });
        }
        Ok(Bricks {
            elements,
            material,
            density,
        })
    }
}

impl Bricks {
    /// Advances all constitutive states and assembles resisting nodal forces.
    ///
    /// Displacements are measured from the original small-strain coordinates.
    /// Velocity and displacement must cover every node. Work uses trapezoidal
    /// stress integration and explicit dissipative hourglass power.
    ///
    /// # Errors
    /// Rejects missing/nonfinite fields, invalid time steps, and constitutive errors.
    pub fn update(
        &mut self,
        displacement: &BTreeMap<usize, [f64; 3]>,
        velocity: &BTreeMap<usize, [f64; 3]>,
        dt: f64,
    ) -> Result<BTreeMap<usize, [f64; 3]>, String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid brick time step".into());
        }
        for e in &self.elements {
            for n in e.nodes {
                for field in [displacement, velocity] {
                    if field
                        .get(&n)
                        .is_none_or(|v| v.iter().any(|x| !x.is_finite()))
                    {
                        return Err("missing or nonfinite brick field".into());
                    }
                }
            }
        }
        let mut force = BTreeMap::<usize, [f64; 3]>::new();
        for e in &mut self.elements {
            let current = strain(&e.geometry, e.nodes.map(|n| displacement[&n]));
            let rate = strain(&e.geometry, e.nodes.map(|n| velocity[&n]));
            let norm = (rate[..3].iter().map(|x| x * x).sum::<f64>()
                + 0.5 * rate[3..].iter().map(|x| x * x).sum::<f64>())
            .sqrt();
            // Original ISRATE=1, FCUT=.1: forward one-pole rate filter.
            let alpha = (2. * std::f64::consts::PI * 0.1 * dt).min(1.);
            e.filtered_rate += alpha * (norm - e.filtered_rate);
            let stress = self
                .material
                .update(&mut e.material, current, e.filtered_rate)?;
            e.internal_work += 0.5
                * e.geometry.volume
                * (0..6)
                    .map(|i| (e.stress[i] + stress[i]) * (current[i] - e.strain[i]))
                    .sum::<f64>();
            let tensor = [
                [stress[0], stress[3], stress[5]],
                [stress[3], stress[1], stress[4]],
                [stress[5], stress[4], stress[2]],
            ];
            for (i, n) in e.nodes.into_iter().enumerate() {
                let f = force.entry(n).or_default();
                for axis in 0..3 {
                    f[axis] += e.geometry.volume
                        * (0..3)
                            .map(|j| tensor[axis][j] * e.geometry.grad_b[i][j])
                            .sum::<f64>();
                }
            }
            let sound = (e.material.modulus / self.density).sqrt();
            // SHVIS3, ISMSTR=1: h=.1, caq=h/4, linear+quadratic
            // viscosity; LAW70 has zero default bulk-viscosity coefficients.
            let caq = 0.025;
            let base = caq * self.density * e.geometry.volume.powf(2. / 3.);
            let patterns = [
                [1., -1., 1., -1., 1., -1., 1., -1.],
                [1., 1., -1., -1., -1., -1., 1., 1.],
                [1., -1., -1., 1., -1., 1., 1., -1.],
                [1., -1., 1., -1., -1., 1., -1., 1.],
            ];
            for pattern in patterns {
                for axis in 0..3 {
                    let modal: f64 = (0..8)
                        .map(|i| pattern[i] * velocity[&e.nodes[i]][axis])
                        .sum();
                    let resistance = base * modal * (sound + caq * 100. * modal.abs());
                    e.hourglass_work += dt * resistance * modal;
                    for (i, n) in e.nodes.into_iter().enumerate() {
                        force.entry(n).or_default()[axis] += pattern[i] * resistance;
                    }
                }
            }
            e.strain = current;
            e.stress = stress;
        }
        Ok(force)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn every_original_brick_is_evolved_at_rest() {
        let model = Model::original(Case::Brick).unwrap();
        let mut bricks = model.brick_system().unwrap();
        let zero = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        let force = bricks.update(&zero, &zero, 0.000025).unwrap();
        assert_eq!(bricks.elements.len(), 2800);
        assert_eq!(force.len(), model.groups[&28].len());
        assert!(force.values().flatten().all(|&x| x == 0.));
        assert!(
            bricks
                .elements
                .iter()
                .all(|e| e.internal_work == 0. && e.hourglass_work == 0.)
        );
    }
    #[test]
    fn affine_compression_has_balanced_force_and_no_hourglass() {
        let model = Model::original(Case::Brick).unwrap();
        let mut bricks = model.brick_system().unwrap();
        let displacement = model
            .nodes
            .iter()
            .map(|(&n, p)| (n, [-0.01 * p[0], 0., 0.]))
            .collect();
        let velocity = model
            .nodes
            .iter()
            .map(|(&n, p)| (n, [-p[0], 0., 0.]))
            .collect();
        let force = bricks.update(&displacement, &velocity, 0.01).unwrap();
        let sum: [f64; 3] = std::array::from_fn(|i| force.values().map(|v| v[i]).sum());
        assert!(sum.iter().all(|x| x.abs() < 1e-12));
        assert!(
            bricks
                .elements
                .iter()
                .all(|e| (e.strain[0] + 0.01).abs() < 1e-14
                    && e.hourglass_work < 1e-20
                    && e.internal_work > 0.)
        );
        assert!(force.values().any(|f| f[0].abs() > 1e-8));
    }
    #[test]
    fn hourglass_mode_dissipates_without_centroid_strain() {
        let model = Model::original(Case::Brick).unwrap();
        let mut bricks = model.brick_system().unwrap();
        bricks.elements.truncate(1);
        let zero = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        let mut velocity: BTreeMap<_, _> = model.nodes.keys().map(|&n| (n, [0.; 3])).collect();
        let pattern = [1., -1., 1., -1., 1., -1., 1., -1.];
        for (n, p) in bricks.elements[0].nodes.into_iter().zip(pattern) {
            velocity.get_mut(&n).unwrap()[0] = p;
        }
        let force = bricks.update(&zero, &velocity, 0.001).unwrap();
        let power: f64 = force.iter().map(|(n, f)| f[0] * velocity[n][0]).sum();
        assert!(power > 0.);
        assert!((bricks.elements[0].hourglass_work - 0.001 * power).abs() < 1e-14);
        assert!(bricks.elements[0].filtered_rate < 1e-14);
    }
}
