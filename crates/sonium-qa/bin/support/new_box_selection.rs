//! Geometric element selection from the original NEW_BOX cards.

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
fn unit(a: Point) -> Result<Point, String> {
    let length = dot(a, a).sqrt();
    if length <= 0. || !length.is_finite() {
        return Err("degenerate box frame".into());
    }
    Ok(a.map(|v| v / length))
}
fn point(s: &str) -> Result<Point, String> {
    s.split_whitespace()
        .map(number)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "invalid box point".into())
}

enum Region {
    Rectangle {
        a: Point,
        b: Point,
        axes: [Point; 3],
    },
    Sphere {
        center: Point,
        diameter: f64,
    },
    Cylinder {
        a: Point,
        b: Point,
        diameter: f64,
    },
}
impl Region {
    fn contains(&self, p: Point) -> bool {
        match *self {
            Self::Rectangle { a, b, axes } => axes.into_iter().all(|axis| {
                let u = dot(a, axis);
                let v = dot(b, axis);
                let x = dot(p, axis);
                x >= u.min(v) && x <= u.max(v)
            }),
            Self::Sphere { center, diameter } => {
                4. * dot(sub(p, center), sub(p, center)) <= diameter * diameter
            }
            Self::Cylinder { a, b, diameter } => {
                let axis = sub(b, a);
                let length2 = dot(axis, axis);
                let offset = sub(p, a);
                let t = dot(offset, axis) / length2;
                let radial = std::array::from_fn(|i| offset[i] - t * axis[i]);
                (0. ..=1.).contains(&t) && 4. * dot(radial, radial) <= diameter * diameter
            }
        }
    }
}

impl Model {
    /// Resolves the original rectangular, spherical, and cylindrical element groups.
    ///
    /// # Errors
    /// Rejects unsupported box definitions and missing node or frame references.
    pub fn box_groups(&self) -> Result<BTreeMap<usize, Vec<usize>>, String> {
        let mut regions = BTreeMap::new();
        for (key, rows) in self.cards.iter().filter(|(k, _)| k.starts_with("/BOX/")) {
            let fields: Vec<_> = key.split('/').collect();
            let id = number::<usize>(fields[3])?;
            let v: Vec<_> = rows[1].split_whitespace().collect();
            let region = match fields[2] {
                "RECTA" => {
                    let n1 = number::<usize>(v[0])?;
                    let n2 = number::<usize>(v[1])?;
                    // Node-defined corners already use global model units. The
                    // optional card unit applies only to coordinate fields.
                    let a = *self.nodes.get(&n1).ok_or("missing box corner")?;
                    let b = *self.nodes.get(&n2).ok_or("missing box corner")?;
                    let skew = number::<usize>(v[2])?;
                    let axes = if skew == 0 {
                        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
                    } else {
                        let frame = self
                            .cards
                            .get(&format!("/SKEW/FIX/{skew}"))
                            .ok_or("missing box frame")?;
                        let y = point(&frame[1])?;
                        let z = point(&frame[2])?;
                        let x = cross(y, z);
                        [unit(x)?, unit(cross(z, x))?, unit(z)?]
                    };
                    Region::Rectangle { a, b, axes }
                }
                "SPHER" => {
                    let node = number::<usize>(v[0])?;
                    let center = if node == 0 {
                        point(&rows[2])?
                    } else {
                        *self.nodes.get(&node).ok_or("missing sphere center")?
                    };
                    Region::Sphere {
                        center,
                        diameter: number(v[1])?,
                    }
                }
                "CYLIN" => {
                    if number::<usize>(v[0])? != 0 || number::<usize>(v[1])? != 0 {
                        return Err("unexpected cylinder node definition".into());
                    }
                    Region::Cylinder {
                        a: point(&rows[2])?,
                        b: point(&rows[3])?,
                        diameter: number(v[2])?,
                    }
                }
                _ => return Err("unsupported box shape".into()),
            };
            if regions.insert(id, region).is_some() {
                return Err("duplicate box identity".into());
            }
        }
        let mut groups = BTreeMap::new();
        for (key, rows) in &self.cards {
            if !key.starts_with("/GRBRIC/") && !key.starts_with("/GRSHEL/") {
                continue;
            }
            let fields: Vec<_> = key.split('/').collect();
            let id = number(fields[3])?;
            let box_id =
                number::<usize>(rows[1].split_whitespace().next().ok_or("missing box ID")?)?;
            let region = regions.get(&box_id).ok_or("missing selection box")?;
            let any = match fields[2] {
                "BOX" => false,
                "BOX2" => true,
                _ => return Err("unsupported selection mode".into()),
            };
            let elements = if fields[1] == "GRBRIC" {
                &self.bricks
            } else {
                &self.shells
            };
            let selected = elements
                .iter()
                .filter(|e| {
                    let mut inside = e.nodes.iter().map(|n| region.contains(self.nodes[n]));
                    if any {
                        inside.any(|v| v)
                    } else {
                        inside.all(|v| v)
                    }
                })
                .map(|e| e.id)
                .collect();
            groups.insert(id, selected);
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn brick_selections_match_current_starter_ids() {
        let groups = Model::original(Case::Brick).unwrap().box_groups().unwrap();
        assert_eq!(groups[&1001], vec![246]);
        assert_eq!(groups[&1002], (241..=248).collect::<Vec<_>>());
        // Current OpenCourant keeps node-defined corners in model units.
        // The archived report selected 21 here; the retained fresh starter
        // report selects 8. Do not scale node coordinates by the card unit.
        assert_eq!(groups[&1003], (241..=248).collect::<Vec<_>>());
    }
    #[test]
    fn shell_selections_match_original_starter_ids() {
        let groups = Model::original(Case::Shell).unwrap().box_groups().unwrap();
        assert_eq!(groups[&1001], (2813..=4240).collect::<Vec<_>>());
        let expected = vec![
            3046, 3058, 3066, 3082, 3097, 3109, 3119, 3138, 3145, 3165, 3176, 3195, 3219, 3237,
            3825, 3846, 3867, 3889, 3907, 3919, 3924, 3947, 3965, 3980, 3999, 4019, 4030,
        ];
        assert_eq!(groups[&1002], expected);
        assert_eq!(groups[&1003], expected);
    }
}
