//! Geometry-derived mass properties for the full NEW_BOX fixtures.

// Rust guideline compliant 2026-02-21
use super::{Model, number};
use std::collections::BTreeMap;

type Point = [f64; 3];
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Debug, serde::Serialize)]
pub struct MassProperties {
    pub nodal_mass: BTreeMap<usize, f64>,
    pub nodal_rotational_inertia: BTreeMap<usize, f64>,
    pub part_mass: BTreeMap<usize, f64>,
    pub total_mass: f64,
    pub center: Point,
    pub rigid_mass: f64,
    pub rigid_center: Point,
    /// Full rigid inertia, including the shell nodal rotational inertia.
    pub rigid_inertia: [[f64; 3]; 3],
}

fn hex_volume(p: [Point; 8]) -> Result<f64, String> {
    let signs = [
        [-1., -1., -1.],
        [1., -1., -1.],
        [1., 1., -1.],
        [-1., 1., -1.],
        [-1., -1., 1.],
        [1., -1., 1.],
        [1., 1., 1.],
        [-1., 1., 1.],
    ];
    let g = 1. / 3_f64.sqrt();
    let mut volume = 0.;
    for x in [-g, g] {
        for y in [-g, g] {
            for z in [-g, g] {
                let q = [x, y, z];
                let mut j = [[0.; 3]; 3];
                for (p, s) in p.iter().zip(signs) {
                    for a in 0..3 {
                        let b = (a + 1) % 3;
                        let c = (a + 2) % 3;
                        let derivative = s[a] * (1. + s[b] * q[b]) * (1. + s[c] * q[c]) / 8.;
                        for i in 0..3 {
                            j[a][i] += derivative * p[i];
                        }
                    }
                }
                let det = dot(j[0], cross(j[1], j[2]));
                if det <= 0. || !det.is_finite() {
                    return Err("nonpositive brick Jacobian".into());
                }
                volume += det;
            }
        }
    }
    Ok(volume)
}

impl Model {
    /// Assembles mass from every original element and the rigid-body added mass.
    ///
    /// # Errors
    /// Rejects inverted elements, invalid material data, or unresolved rigid nodes.
    pub fn mass_properties(&self) -> Result<MassProperties, String> {
        let foam_density: f64 = number(&self.cards["/MAT/LAW70/1"][1])?;
        let steel_density: f64 = number(
            self.cards["/MAT/PLAS_JOHNS/4"][1]
                .split_whitespace()
                .next()
                .ok_or("missing steel density")?,
        )?;
        let thickness: f64 = number(
            self.cards["/PROP/SHELL/4"][3]
                .split_whitespace()
                .nth(2)
                .ok_or("missing shell thickness")?,
        )?;
        if [foam_density, steel_density, thickness]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("invalid mass data".into());
        }
        let mut nodal_mass: BTreeMap<_, _> = self.nodes.keys().map(|&n| (n, 0.)).collect();
        let mut nodal_rotational_inertia = nodal_mass.clone();
        let mut part_mass = BTreeMap::<usize, f64>::new();
        for element in &self.bricks {
            let p: [Point; 8] = element
                .nodes
                .iter()
                .map(|n| self.nodes[n])
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| "invalid brick")?;
            let mass = foam_density * hex_volume(p)?;
            *part_mass.entry(element.part).or_default() += mass;
            for n in &element.nodes {
                *nodal_mass.get_mut(n).ok_or("missing mass node")? += mass / 8.;
            }
        }
        for element in self.shells.iter().chain(&self.triangles) {
            let p: Vec<_> = element.nodes.iter().map(|n| self.nodes[n]).collect();
            let normal = if p.len() == 4 {
                cross(sub(p[2], p[0]), sub(p[3], p[1]))
            } else {
                cross(sub(p[1], p[0]), sub(p[2], p[0]))
            };
            let area = dot(normal, normal).sqrt() / 2.;
            if area <= 0. || !area.is_finite() {
                return Err("degenerate shell".into());
            }
            let mass = steel_density * thickness * area;
            // ISHELL=24 uses area/12; the triangle compatibility term is area/4.5.
            let inertia =
                mass * (area / if p.len() == 4 { 12. } else { 4.5 } + thickness * thickness / 12.);
            *part_mass.entry(element.part).or_default() += mass;
            for (index, n) in element.nodes.iter().enumerate() {
                // C3INMAS distributes triangular mass and inertia by corner
                // angle/pi; quadrilateral shells use equal quarter shares.
                let weight = if p.len() == 3 {
                    let a = sub(p[(index + 1) % 3], p[index]);
                    let b = sub(p[(index + 2) % 3], p[index]);
                    (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt())
                        .clamp(-1., 1.)
                        .acos()
                        / std::f64::consts::PI
                } else {
                    0.25
                };
                *nodal_mass.get_mut(n).ok_or("missing mass node")? += mass * weight;
                *nodal_rotational_inertia
                    .get_mut(n)
                    .ok_or("missing inertia node")? += inertia * weight;
            }
        }
        let rigid = &self.cards["/RBODY/1"][1];
        let primary: usize = number(&rigid[..10])?;
        let added: f64 = number(&rigid[40..60])?;
        let group: usize = number(&rigid[60..70])?;
        *nodal_mass
            .get_mut(&primary)
            .ok_or("missing rigid primary")? += added;
        let mut members = self
            .groups
            .get(&group)
            .ok_or("missing rigid group")?
            .clone();
        members.insert(primary);
        let total_mass: f64 = nodal_mass.values().sum();
        let center = std::array::from_fn(|i| {
            nodal_mass
                .iter()
                .map(|(n, m)| m * self.nodes[n][i])
                .sum::<f64>()
                / total_mass
        });
        let rigid_mass: f64 = members.iter().map(|n| nodal_mass[n]).sum();
        let rigid_center = std::array::from_fn(|i| {
            members
                .iter()
                .map(|n| nodal_mass[n] * self.nodes[n][i])
                .sum::<f64>()
                / rigid_mass
        });
        let mut rigid_inertia = [[0.; 3]; 3];
        for n in members {
            let r = sub(self.nodes[&n], rigid_center);
            for i in 0..3 {
                for j in 0..3 {
                    rigid_inertia[i][j] +=
                        nodal_mass[&n] * ((if i == j { dot(r, r) } else { 0. }) - r[i] * r[j]);
                    if i == j {
                        rigid_inertia[i][j] += nodal_rotational_inertia[&n];
                    }
                }
            }
        }
        Ok(MassProperties {
            nodal_mass,
            nodal_rotational_inertia,
            part_mass,
            total_mass,
            center,
            rigid_mass,
            rigid_center,
            rigid_inertia,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn complete_geometry_matches_starter_total_mass() {
        for case in [Case::Brick, Case::Shell] {
            let mass = Model::original(case).unwrap().mass_properties().unwrap();
            assert!((mass.total_mass - 7.163986484582).abs() < 1e-10);
            assert!((mass.part_mass[&4] - 0.0175).abs() < 1e-12);
            assert!((mass.part_mass[&10] - 1.6116).abs() < 1e-12);
            assert!((mass.rigid_mass - 5.534886484582).abs() < 1e-10);
            // The starter prints the rigid center to five decimal places.
            for (actual, expected) in mass
                .rigid_center
                .into_iter()
                .zip([49.82071, 85.00055, 35.10389])
            {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }
    #[test]
    fn mass_center_and_full_inertia_match_starter() {
        let mass = Model::original(Case::Brick)
            .unwrap()
            .mass_properties()
            .unwrap();
        for (actual, expected) in
            mass.center
                .into_iter()
                .zip([49.86147694093, 65.50742119592, 35.08026522206])
        {
            assert!(
                (actual - expected).abs() < 1e-10,
                "center {actual} != {expected}"
            );
        }
        // Bounds reflect the seven significant digits printed by the starter.
        for (i, expected) in [322.9010, 322.9165, 322.9050].into_iter().enumerate() {
            assert!((mass.rigid_inertia[i][i] - expected).abs() < 5e-5);
        }
        for ((i, j), expected) in [
            ((0, 1), -0.001920243),
            ((1, 2), -0.0007565581),
            ((2, 0), 0.01364646),
        ] {
            assert!(
                (mass.rigid_inertia[i][j] - expected).abs() < 5e-9,
                "inertia {} != {expected}",
                mass.rigid_inertia[i][j]
            );
        }
    }

    #[test]
    fn volume_quadrature_rejects_inversion() {
        let p = [
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ];
        assert!((hex_volume(p).unwrap() - 1.).abs() < 1e-14);
        assert!(hex_volume(p.map(|v| [-v[0], v[1], v[2]])).is_err());
    }
}
