//! Conservative full-surface contact search for the original NEW_BOX interfaces.

// Rust guideline compliant 2026-02-21
use super::conditions::{Contact, Facet};
use std::collections::BTreeMap;

type Point = [f64; 3];
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

#[derive(Debug, Clone, Copy)]
struct Bounds {
    lo: Point,
    hi: Point,
}
impl Bounds {
    fn facet(f: &Facet, x: &BTreeMap<usize, Point>) -> Result<Self, String> {
        let mut b = Self {
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
        };
        for n in &f.nodes {
            let p = x.get(n).ok_or("missing contact coordinate")?;
            if p.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite contact coordinate".into());
            }
            for (i, &v) in p.iter().enumerate() {
                b.lo[i] = b.lo[i].min(v);
                b.hi[i] = b.hi[i].max(v);
            }
        }
        Ok(b)
    }
    fn union(self, b: Self) -> Self {
        Self {
            lo: std::array::from_fn(|i| self.lo[i].min(b.lo[i])),
            hi: std::array::from_fn(|i| self.hi[i].max(b.hi[i])),
        }
    }
    fn distance2(self, p: Point) -> f64 {
        (0..3)
            .map(|i| (self.lo[i] - p[i]).max(p[i] - self.hi[i]).max(0.).powi(2))
            .sum()
    }
}
struct Branch {
    bounds: Bounds,
    children: Option<[usize; 2]>,
    facets: Vec<usize>,
}
pub struct Search {
    branches: Vec<Branch>,
    root: usize,
}

#[derive(Debug, serde::Serialize)]
pub struct Pair {
    pub secondary: usize,
    pub facet: usize,
    pub distance: f64,
    pub closest: Point,
}

fn build(ids: &mut [usize], boxes: &[Bounds], branches: &mut Vec<Branch>) -> usize {
    let bounds = ids
        .iter()
        .skip(1)
        .fold(boxes[ids[0]], |a, &i| a.union(boxes[i]));
    let index = branches.len();
    branches.push(Branch {
        bounds,
        children: None,
        facets: Vec::new(),
    });
    if ids.len() <= 8 {
        branches[index].facets = ids.to_vec();
    } else {
        let axis = (0..3)
            .max_by(|&a, &b| {
                (bounds.hi[a] - bounds.lo[a]).total_cmp(&(bounds.hi[b] - bounds.lo[b]))
            })
            .unwrap_or(0);
        ids.sort_by(|&a, &b| {
            (boxes[a].lo[axis] + boxes[a].hi[axis])
                .total_cmp(&(boxes[b].lo[axis] + boxes[b].hi[axis]))
        });
        let middle = ids.len() / 2;
        let (a, b) = ids.split_at_mut(middle);
        let children = [build(a, boxes, branches), build(b, boxes, branches)];
        branches[index].children = Some(children);
    }
    index
}

// Closest point on a closed triangle, including vertex and edge regions.
fn closest(p: Point, a: Point, b: Point, c: Point) -> Result<Point, String> {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let determinant = dot(ab, ab) * dot(ac, ac) - dot(ab, ac).powi(2);
    if determinant <= 0. {
        return Err("degenerate contact triangle".into());
    }
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0. && d2 <= 0. {
        return Ok(a);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0. && d4 <= d3 {
        return Ok(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let v = d1 / (d1 - d3);
        return Ok(std::array::from_fn(|i| a[i] + v * ab[i]));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0. && d5 <= d6 {
        return Ok(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let w = d2 / (d2 - d6);
        return Ok(std::array::from_fn(|i| a[i] + w * ac[i]));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 >= d3 && d5 >= d6 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Ok(std::array::from_fn(|i| b[i] + w * (c[i] - b[i])));
    }
    let sum = va + vb + vc;
    let v = vb / sum;
    let w = vc / sum;
    Ok(std::array::from_fn(|i| a[i] + v * ab[i] + w * ac[i]))
}

fn face_closest(f: &Facet, p: Point, x: &BTreeMap<usize, Point>) -> Result<Point, String> {
    let vertices = f.nodes.iter().map(|n| x[n]).collect::<Vec<_>>();
    if vertices.len() == 3 {
        return closest(p, vertices[0], vertices[1], vertices[2]);
    }
    if vertices.len() != 4 {
        return Err("unsupported contact facet".into());
    }
    let center = std::array::from_fn(|i| vertices.iter().map(|p| p[i] / 4.).sum());
    let mut best = [0.; 3];
    let mut distance = f64::INFINITY;
    for i in 0..4 {
        let q = closest(p, center, vertices[i], vertices[(i + 1) % 4])?;
        let d = dot(sub(p, q), sub(p, q));
        if d < distance {
            distance = d;
            best = q;
        }
    }
    Ok(best)
}

/// Geometry needed to distribute a TYPE7 pair response.
pub struct Geometry {
    pub normal: Point,
    pub overlap: f64,
    pub velocity_weights: Vec<f64>,
    pub force_weights: Vec<f64>,
}

/// Blends the original quad fan and applies its hourglass force-weight correction.
///
/// # Errors
/// Rejects degenerate triangles, complete closure, and separated pairs.
pub fn geometry(
    f: &Facet,
    p: Point,
    x: &BTreeMap<usize, Point>,
    gap: f64,
) -> Result<Geometry, String> {
    let v = f.nodes.iter().map(|n| x[n]).collect::<Vec<_>>();
    let mut weights = vec![0.; v.len()];
    let mut normal = [0.; 3];
    let mut overlap = 0_f64;
    let center = std::array::from_fn(|i| v.iter().map(|p| p[i] / v.len() as f64).sum());
    let count = if v.len() == 3 { 1 } else { 4 };
    for i in 0..count {
        let j = (i + 1) % 4;
        let [a, b, c] = if v.len() == 3 {
            [v[0], v[1], v[2]]
        } else {
            [center, v[i], v[j]]
        };
        let q = closest(p, a, b, c)?;
        let delta = sub(p, q);
        let distance = dot(delta, delta).sqrt();
        if distance == 0. {
            return Err("complete contact gap closure".into());
        }
        let penetration = (gap - distance).max(0.);
        overlap = overlap.max(penetration);
        let ab = sub(b, a);
        let ac = sub(c, a);
        let aq = sub(q, a);
        let aa = dot(ab, ab);
        let bb = dot(ac, ac);
        let cc = dot(ab, ac);
        let det = aa * bb - cc * cc;
        let w1 = (bb * dot(aq, ab) - cc * dot(aq, ac)) / det;
        let w2 = (aa * dot(aq, ac) - cc * dot(aq, ab)) / det;
        let bary = [1. - w1 - w2, w1, w2];
        if v.len() == 3 {
            for k in 0..3 {
                weights[k] += penetration * bary[k];
            }
        } else {
            for w in &mut weights {
                *w += 0.25 * penetration * bary[0];
            }
            weights[i] += penetration * bary[1];
            weights[j] += penetration * bary[2];
        }
        for k in 0..3 {
            normal[k] += penetration * delta[k] / distance;
        }
    }
    let length = dot(normal, normal).sqrt();
    let sum: f64 = weights.iter().sum();
    if length <= 0. || sum <= 0. {
        return Err("separated or ambiguous contact normal".into());
    }
    normal = normal.map(|n| n / length);
    for w in &mut weights {
        *w /= sum;
    }
    let velocity_weights = weights.clone();
    if weights.len() == 4 {
        let correction = (-0.25 * (weights[0] - weights[1] + weights[2] - weights[3]))
            .min(weights[1])
            .min(weights[3])
            .max(-weights[0])
            .max(-weights[2]);
        weights[0] += correction;
        weights[1] -= correction;
        weights[2] += correction;
        weights[3] -= correction;
    }
    Ok(Geometry {
        normal,
        overlap,
        velocity_weights,
        force_weights: weights,
    })
}

impl Search {
    /// Builds a bounding hierarchy containing every contact facet.
    ///
    /// # Errors
    /// Rejects empty surfaces and missing or nonfinite coordinates.
    pub fn new(contact: &Contact, x: &BTreeMap<usize, Point>) -> Result<Self, String> {
        if contact.facets.is_empty() {
            return Err("empty contact surface".into());
        }
        let boxes = contact
            .facets
            .iter()
            .map(|f| Bounds::facet(f, x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut branches = Vec::new();
        let mut ids = (0..boxes.len()).collect::<Vec<_>>();
        let root = build(&mut ids, &boxes, &mut branches);
        Ok(Self { branches, root })
    }

    /// Refits every bound to current coordinates and reports all penetrating pairs.
    ///
    /// Both sides of every original facet remain eligible. The result is
    /// geometric evidence; penalty forces and friction history are separate.
    ///
    /// # Errors
    /// Rejects invalid coordinates, gaps, facet topology, and degenerate triangles.
    pub fn pairs(
        &mut self,
        contact: &Contact,
        x: &BTreeMap<usize, Point>,
    ) -> Result<Vec<Pair>, String> {
        if !contact.minimum_gap.is_finite() || contact.minimum_gap <= 0. {
            return Err("invalid contact gap".into());
        }
        for branch in self.branches.iter_mut().rev() {
            if branch.children.is_none() {
                let mut iter = branch.facets.iter();
                let first = *iter.next().ok_or("empty contact leaf")?;
                branch.bounds = Bounds::facet(&contact.facets[first], x)?;
                for &i in iter {
                    branch.bounds = branch.bounds.union(Bounds::facet(&contact.facets[i], x)?);
                }
            }
        }
        for i in (0..self.branches.len()).rev() {
            if let Some([a, b]) = self.branches[i].children {
                self.branches[i].bounds = self.branches[a].bounds.union(self.branches[b].bounds);
            }
        }
        let mut result = Vec::new();
        let gap2 = contact.minimum_gap.powi(2);
        for &secondary in &contact.secondary {
            let p = *x.get(&secondary).ok_or("missing secondary node")?;
            if p.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite secondary node".into());
            }
            let mut stack = vec![self.root];
            while let Some(index) = stack.pop() {
                let branch = &self.branches[index];
                if branch.bounds.distance2(p) >= gap2 {
                    continue;
                }
                if let Some(children) = branch.children {
                    stack.extend(children);
                    continue;
                }
                for &facet in &branch.facets {
                    let f = &contact.facets[facet];
                    if f.nodes.contains(&secondary) {
                        continue;
                    }
                    let closest = face_closest(f, p, x)?;
                    let distance = dot(sub(p, closest), sub(p, closest)).sqrt();
                    if distance < contact.minimum_gap {
                        result.push(Pair {
                            secondary,
                            facet,
                            distance,
                            closest,
                        });
                    }
                }
            }
        }
        result.sort_by_key(|p| (p.secondary, p.facet));
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Case, Model};
    use super::*;
    #[test]
    fn complete_original_surfaces_are_initially_separated() {
        let model = Model::original(Case::Brick).unwrap();
        for contact in model.conditions().unwrap().contacts {
            let mut search = Search::new(&contact, &model.nodes).unwrap();
            assert!(search.pairs(&contact, &model.nodes).unwrap().is_empty());
        }
    }
    #[test]
    fn refit_detects_sphere_motion_and_agrees_with_exhaustive_search() {
        let model = Model::original(Case::Brick).unwrap();
        let mut contacts = model.conditions().unwrap().contacts;
        let contact = &mut contacts[0];
        // Use all facets and the lowest original sphere node as a probe.
        let n = *contact
            .secondary
            .iter()
            .min_by(|a, b| model.nodes[a][1].total_cmp(&model.nodes[b][1]))
            .unwrap();
        contact.secondary = std::collections::BTreeSet::from([n]);
        let mut search = Search::new(contact, &model.nodes).unwrap();
        let mut x = model.nodes.clone();
        x.get_mut(&n).unwrap()[1] -= 4.5;
        let pairs = search.pairs(contact, &x).unwrap();
        let p = x[&n];
        let expected = contact
            .facets
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                let q = face_closest(f, p, &x).unwrap();
                (dot(sub(p, q), sub(p, q)).sqrt() < contact.minimum_gap).then_some(i)
            })
            .collect::<Vec<_>>();
        assert!(!expected.is_empty());
        assert_eq!(pairs.iter().map(|p| p.facet).collect::<Vec<_>>(), expected);
    }
    #[test]
    fn triangle_projection_includes_edges_and_corners() {
        let [a, b, c] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        assert_eq!(closest([-1., -1., 1.], a, b, c).unwrap(), a);
        assert_eq!(
            closest([0.25, 0.25, 1.], a, b, c).unwrap(),
            [0.25, 0.25, 0.]
        );
        assert_eq!(closest([1., 1., 0.], a, b, c).unwrap(), [0.5, 0.5, 0.]);
    }
}
