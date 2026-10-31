//! Nodal volume projection for large-strain four-node tetrahedra.
//!
//! Implements the single-material Lagrangian S4LAGSFEM/S4VOLN_M volume
//! operation. Callers partition incompatible materials before construction.
//! Small-strain switching, ALE and strain-rate correction are separate.

// Rust guideline compliant 2026-02-21

/// Fixed tetrahedral connectivity and reference volumes for nodal projection.
#[derive(Debug, Clone)]
pub struct TetVolumeSmoothing {
    nodes: usize,
    connectivity: Vec<[usize; 4]>,
    reference: Vec<f64>,
}

impl TetVolumeSmoothing {
    /// Validates a single-material tetrahedral projection domain.
    ///
    /// Node indices are zero-based and need not all participate. Element
    /// ordering is preserved for all subsequent volume and activity arrays.
    ///
    /// # Errors
    /// Rejects mismatched lengths, repeated or out-of-range nodes, and
    /// nonpositive or nonfinite reference volumes.
    pub fn new(
        nodes: usize,
        connectivity: Vec<[usize; 4]>,
        reference: Vec<f64>,
    ) -> Result<Self, &'static str> {
        if connectivity.len() != reference.len()
            || reference.iter().any(|v| !v.is_finite() || *v <= 0.)
            || connectivity.iter().any(|tet| {
                tet.iter()
                    .enumerate()
                    .any(|(i, n)| *n >= nodes || tet[..i].contains(n))
            })
        {
            return Err("invalid tetrahedral volume projection domain");
        }
        Ok(Self {
            nodes,
            connectivity,
            reference,
        })
    }

    /// Projects current element volumes through reference-weighted nodal ratios.
    ///
    /// A positive activity participates fully, including during failure fading.
    /// Zero activity excludes the element from both sums and produces `None`.
    /// Current volumes of excluded elements are not evaluated. The returned
    /// volumes are constitutive volumes; geometric gradients remain separate.
    ///
    /// # Errors
    /// Rejects mismatched arrays, activity outside `[0,1]`, nonpositive active
    /// volumes, and nonfinite inputs or intermediate projection results.
    pub fn project(
        &self,
        current: &[f64],
        activity: &[f64],
    ) -> Result<Vec<Option<f64>>, &'static str> {
        if current.len() != self.reference.len()
            || activity.len() != current.len()
            || activity
                .iter()
                .any(|a| !a.is_finite() || !(0. ..=1.).contains(a))
        {
            return Err("invalid tetrahedral volume projection arrays");
        }
        let mut numerator = vec![0.; self.nodes];
        let mut denominator = vec![0.; self.nodes];
        for (i, tet) in self.connectivity.iter().enumerate() {
            if activity[i] == 0. {
                continue;
            }
            if !current[i].is_finite() || current[i] <= 0. {
                return Err("invalid active tetrahedral volume");
            }
            for &node in tet {
                numerator[node] += current[i];
                denominator[node] += self.reference[i];
            }
        }
        for (ratio, reference) in numerator.iter_mut().zip(denominator) {
            if !ratio.is_finite() || !reference.is_finite() {
                return Err("overflow in nodal volume sum");
            }
            if reference > 0. {
                *ratio /= reference;
            }
            if !ratio.is_finite() {
                return Err("overflow in nodal volume ratio");
            }
        }
        self.connectivity
            .iter()
            .enumerate()
            .map(|(i, tet)| {
                if activity[i] == 0. {
                    return Ok(None);
                }
                let volume =
                    0.25 * self.reference[i] * tet.iter().map(|&n| numerator[n]).sum::<f64>();
                if !volume.is_finite() || volume <= 0. {
                    return Err("invalid smoothed tetrahedral volume");
                }
                Ok(Some(volume))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_reference_volumes_use_ratio_of_sums() {
        let p = TetVolumeSmoothing::new(5, vec![[0, 1, 2, 3], [0, 1, 2, 4]], vec![1., 3.]).unwrap();
        // Shared nodes have J=(2+3)/(1+3)=1.25, unique nodes 2 and 1.
        let v = p.project(&[2., 3.], &[1., 0.8]).unwrap();
        assert_eq!(v, vec![Some(1.4375), Some(3.5625)]);
        assert_eq!(v.into_iter().flatten().sum::<f64>(), 5.);
        assert_eq!(
            p.project(&[2., f64::NAN], &[1., 0.]).unwrap(),
            vec![Some(2.), None]
        );
        assert_eq!(
            p.project(&[f64::NAN; 2], &[0.; 2]).unwrap(),
            vec![None, None]
        );
    }

    #[test]
    fn affine_dilation_is_preserved_and_invalid_inputs_fail() {
        let p = TetVolumeSmoothing::new(5, vec![[0, 1, 2, 3], [0, 1, 2, 4]], vec![1., 3.]).unwrap();
        assert_eq!(
            p.project(&[2., 6.], &[1.; 2]).unwrap(),
            vec![Some(2.), Some(6.)]
        );
        assert!(p.project(&[0., 3.], &[1.; 2]).is_err());
        assert!(p.project(&[1., 3.], &[1., 2.]).is_err());
        assert!(TetVolumeSmoothing::new(4, vec![[0, 1, 2, 2]], vec![1.]).is_err());
    }
}
