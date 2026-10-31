//! Connectivity-based contact boundaries of irreversibly eroding volume meshes.
//!
//! Coincident faces with different node connectivity remain distinct. Geometry,
//! failure criteria, contact search and forces belong to the caller.

// Rust guideline compliant 2026-02-21
use std::collections::{BTreeMap, BTreeSet};

/// An outward-oriented face owned by one volume element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementFace {
    pub element: usize,
    pub nodes: Vec<usize>,
}

/// Tracks exposed faces as elements are irreversibly removed.
#[derive(Debug, Clone)]
pub struct ErodingSurface {
    groups: BTreeMap<Vec<usize>, Vec<ElementFace>>,
    elements: BTreeSet<usize>,
    active: BTreeSet<usize>,
}

impl ErodingSurface {
    /// Registers all oriented element faces, including initially internal faces.
    ///
    /// Matching uses node identities, never geometric proximity. Shared faces
    /// require opposite winding. Each element must supply its complete boundary.
    ///
    /// # Errors
    /// Rejects non-triangular/non-quadrilateral faces, repeated nodes, repeated
    /// owners, inconsistent shared winding and nonmanifold face ownership.
    pub fn new(faces: impl IntoIterator<Item = ElementFace>) -> Result<Self, &'static str> {
        let mut groups: BTreeMap<Vec<usize>, Vec<ElementFace>> = BTreeMap::new();
        let mut elements = BTreeSet::new();
        for face in faces {
            if !(3..=4).contains(&face.nodes.len()) {
                return Err("erosion faces must have three or four nodes");
            }
            let mut key = face.nodes.clone();
            key.sort_unstable();
            if key.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err("erosion face repeats a node");
            }
            let group = groups.entry(key).or_default();
            if group.len() >= 2 {
                return Err("nonmanifold erosion face");
            }
            if let Some(other) = group.first() {
                if other.element == face.element {
                    return Err("element repeats an erosion face");
                }
                let n = face.nodes.len();
                if !(0..n)
                    .any(|shift| (0..n).all(|i| face.nodes[i] == other.nodes[(shift + n - i) % n]))
                {
                    return Err("shared erosion faces have inconsistent winding");
                }
            }
            elements.insert(face.element);
            group.push(face);
        }
        Ok(Self {
            groups,
            active: elements.clone(),
            elements,
        })
    }

    /// Removes a batch of failed elements and returns the newly removed count.
    ///
    /// Repeated removals are idempotent. Validation precedes mutation, so an
    /// unknown element leaves the entire batch unapplied.
    ///
    /// # Errors
    /// Rejects IDs absent from the registered volume mesh.
    pub fn erode(&mut self, elements: &[usize]) -> Result<usize, &'static str> {
        if elements.iter().any(|id| !self.elements.contains(id)) {
            return Err("unknown eroding element");
        }
        Ok(elements.iter().filter(|id| self.active.remove(id)).count())
    }

    /// Iterates current exposed faces with their surviving owner's orientation.
    ///
    /// Faces with two surviving owners are internal; faces with no surviving
    /// owner disappear. Newly exposed internal faces retain their original IDs.
    pub fn exposed_faces(&self) -> impl Iterator<Item = &ElementFace> {
        self.groups.values().filter_map(|group| {
            let mut owners = group
                .iter()
                .filter(|face| self.active.contains(&face.element));
            let face = owners.next()?;
            owners.next().is_none().then_some(face)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(element: usize, nodes: &[usize]) -> ElementFace {
        ElementFace {
            element,
            nodes: nodes.to_vec(),
        }
    }

    #[test]
    fn failed_neighbor_exposes_survivor_and_final_removal_clears_boundary() {
        let mut surface = ErodingSurface::new([
            face(1, &[1, 2, 3]),
            face(2, &[3, 2, 1]),
            face(1, &[1, 4, 2]),
            face(1, &[2, 4, 3]),
            face(1, &[3, 4, 1]),
            face(2, &[1, 2, 5]),
            face(2, &[2, 3, 5]),
            face(2, &[3, 1, 5]),
        ])
        .unwrap();
        assert_eq!(surface.exposed_faces().count(), 6);
        assert_eq!(surface.erode(&[1, 1]).unwrap(), 1);
        let boundary: Vec<_> = surface.exposed_faces().cloned().collect();
        assert_eq!(boundary.len(), 4);
        assert!(boundary.contains(&face(2, &[3, 2, 1])));
        assert!(boundary.iter().all(|f| f.element == 2));
        assert_eq!(surface.erode(&[1]).unwrap(), 0);
        assert_eq!(surface.erode(&[2]).unwrap(), 1);
        assert_eq!(surface.exposed_faces().count(), 0);
    }

    #[test]
    fn invalid_batch_is_atomic() {
        let mut surface = ErodingSurface::new([face(1, &[0, 1, 2])]).unwrap();
        assert!(surface.erode(&[1, 99]).is_err());
        assert_eq!(surface.exposed_faces().count(), 1);
    }

    #[test]
    fn opposite_diagonal_splits_remain_distinct() {
        let surface = ErodingSurface::new([
            face(1, &[0, 1, 2]),
            face(2, &[0, 2, 3]),
            face(3, &[1, 0, 3]),
            face(4, &[1, 3, 2]),
        ])
        .unwrap();
        assert_eq!(surface.exposed_faces().count(), 4);
    }

    #[test]
    fn invalid_shared_topology_is_rejected() {
        assert!(ErodingSurface::new([face(1, &[0, 0, 1])]).is_err());
        assert!(ErodingSurface::new([face(1, &[0, 1, 2]), face(2, &[1, 2, 0])]).is_err());
        assert!(
            ErodingSurface::new([
                face(1, &[0, 1, 2]),
                face(2, &[2, 1, 0]),
                face(3, &[0, 2, 1]),
            ])
            .is_err()
        );
    }
}
