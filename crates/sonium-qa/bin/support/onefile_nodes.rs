//! Contiguous nodal fields for the fixed, consecutively numbered onefile mesh.

// Rust guideline compliant 2026-02-21
use std::ops::Index;

/// Stores immutable node IDs and mutable values in ascending node order.
///
/// Lookup is direct; iteration preserves the former ordered-map summation order.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeFields<const N: usize>(Vec<(usize, [f64; N])>);

impl<const N: usize> NodeFields<N> {
    /// Builds fields with consecutive IDs starting at one.
    ///
    /// # Errors
    /// Rejects empty input, missing IDs and reordered or duplicate IDs.
    pub fn from_ordered(
        input: impl IntoIterator<Item = (usize, [f64; N])>,
    ) -> Result<Self, String> {
        let nodes: Vec<_> = input.into_iter().collect();
        if nodes.is_empty()
            || nodes
                .iter()
                .enumerate()
                .any(|(i, (node, _))| *node != i + 1)
        {
            return Err("onefile nodal fields require consecutive IDs starting at one".into());
        }
        Ok(Self(nodes))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&usize, &[f64; N])> {
        self.0.iter().map(|(node, value)| (node, value))
    }

    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&usize, &mut [f64; N])> {
        self.0.iter_mut().map(|(node, value)| (&*node, value))
    }

    pub fn values(&self) -> impl ExactSizeIterator<Item = &[f64; N]> {
        self.0.iter().map(|(_, value)| value)
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &usize> {
        self.0.iter().map(|(node, _)| node)
    }

    pub fn get(&self, node: &usize) -> Option<&[f64; N]> {
        self.0.get(node.checked_sub(1)?).map(|(_, value)| value)
    }

    #[cfg(test)]
    pub fn values_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f64; N]> {
        self.0.iter_mut().map(|(_, value)| value)
    }

    pub fn get_mut(&mut self, node: &usize) -> Option<&mut [f64; N]> {
        self.0.get_mut(node.checked_sub(1)?).map(|(_, value)| value)
    }

    /// Replaces an existing node's value without changing mesh topology.
    ///
    /// # Panics
    /// Panics if the node does not belong to the fixed mesh.
    pub fn insert(&mut self, node: usize, value: [f64; N]) {
        *self
            .get_mut(&node)
            .expect("node outside fixed onefile mesh") = value;
    }
}

impl<const N: usize> FromIterator<(usize, [f64; N])> for NodeFields<N> {
    fn from_iter<T: IntoIterator<Item = (usize, [f64; N])>>(input: T) -> Self {
        Self::from_ordered(input).expect("fixed onefile topology must retain ordered node IDs")
    }
}

impl<const N: usize> Index<&usize> for NodeFields<N> {
    type Output = [f64; N];

    fn index(&self, node: &usize) -> &Self::Output {
        &self.0[node.checked_sub(1).expect("node IDs start at one")].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_topology_changes_and_keeps_ordered_map_arithmetic() {
        for ids in [vec![], vec![0], vec![2], vec![1, 1], vec![2, 1], vec![1, 3]] {
            assert!(NodeFields::from_ordered(ids.into_iter().map(|n| (n, [0.]))).is_err());
        }
        let mut fields = NodeFields::from_ordered([(1, [1e16]), (2, [-1e16]), (3, [1.])]).unwrap();
        assert_eq!(fields.values().map(|v| v[0]).sum::<f64>(), 1.);
        fields.insert(2, [2.]);
        assert_eq!(fields[&2], [2.]);
        assert!(fields.get_mut(&0).is_none());
        assert!(fields.get_mut(&4).is_none());
        for (&node, value) in fields.iter_mut() {
            value[0] = node as f64;
        }
        assert_eq!(
            fields.values().copied().collect::<Vec<_>>(),
            vec![[1.], [2.], [3.]]
        );
    }
}
