//! Conservative scalar ALE convection on the original axisymmetric QUAD mesh.
//!
//! AFLUX2 uses edge-average relative velocity and edge-average radius; ACONV2
//! applies centered/upwind face transport to extensive cell quantities. This
//! module evaluates each internal face once, enforcing equal opposite transfers.
//! It does not supply the remaining momentum/SUPG or constitutive evolution.

// Rust guideline compliant 2026-02-21
use super::native::Model;
use std::collections::BTreeMap;

#[derive(Debug)]
struct Face {
    nodes: [usize; 2],
    left: usize,
    right: Option<usize>,
}

#[derive(Debug)]
pub struct Transport {
    pub node_ids: Vec<usize>,
    pub element_ids: Vec<usize>,
    cells: Vec<[usize; 4]>,
    faces: Vec<Face>,
}

impl Transport {
    /// Builds oriented faces without merging the two disconnected material meshes.
    ///
    /// # Errors
    /// Rejects missing nodes, repeated elements, nonmanifold or misoriented faces.
    pub fn new(model: &Model) -> Result<Self, String> {
        let node_ids: Vec<_> = model.nodes.keys().copied().collect();
        let index: BTreeMap<_, _> = node_ids.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        let mut cells = Vec::new();
        let mut faces: Vec<Face> = Vec::new();
        let mut face_index = BTreeMap::new();
        let mut element_index = BTreeMap::new();
        for (c, quad) in model.elements.iter().enumerate() {
            if element_index.insert(quad.id, c).is_some() {
                return Err("duplicate transport element".into());
            }
            let mut cell = [0; 4];
            for (i, n) in quad.nodes.iter().enumerate() {
                cell[i] = *index.get(n).ok_or("missing transport node")?;
            }
            for e in 0..4 {
                let edge = [cell[e], cell[(e + 1) % 4]];
                let key = (edge[0].min(edge[1]), edge[0].max(edge[1]));
                if let Some(&f) = face_index.get(&key) {
                    let face: &mut Face = &mut faces[f];
                    if face.right.is_some() || face.nodes != [edge[1], edge[0]] {
                        return Err("nonmanifold or misoriented transport face".into());
                    }
                    face.right = Some(c);
                } else {
                    face_index.insert(key, faces.len());
                    faces.push(Face {
                        nodes: edge,
                        left: c,
                        right: None,
                    });
                }
            }
            cells.push(cell);
        }
        Ok(Self {
            node_ids,
            element_ids: model.elements.iter().map(|e| e.id).collect(),
            cells,
            faces,
        })
    }

    fn validate_nodes(&self, values: &[[f64; 3]]) -> Result<(), String> {
        if values.len() != self.node_ids.len() || values.iter().flatten().any(|x| !x.is_finite()) {
            return Err("invalid transport nodal field".into());
        }
        Ok(())
    }

    /// Integrates positive cell volume per radian at the current mesh coordinates.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates, negative radius, inverted or collapsed cells.
    pub fn volumes(&self, positions: &[[f64; 3]]) -> Result<Vec<f64>, String> {
        self.validate_nodes(positions)?;
        if positions.iter().any(|p| p[1] < 0.) {
            return Err("negative transport radius".into());
        }
        self.cells
            .iter()
            .map(|cell| {
                let volume: f64 = (0..4)
                    .map(|e| {
                        let a = positions[cell[e]];
                        let b = positions[cell[(e + 1) % 4]];
                        (a[1] + b[1]) * (a[1] * b[2] - b[1] * a[2]) / 6.
                    })
                    .sum();
                if volume.is_finite() && volume > 0. {
                    Ok(volume)
                } else {
                    Err("inverted or collapsed ring cell".into())
                }
            })
            .collect()
    }

    /// Computes outward face volume rates from material velocity minus grid velocity.
    ///
    /// Original `/ALE/MAT` boundary reduction is zero: exterior faces are closed.
    /// Rates are per radian, with positive sign from the left cell to the right.
    ///
    /// # Errors
    /// Rejects invalid nodal data and inverted geometry.
    pub fn fluxes(
        &self,
        positions: &[[f64; 3]],
        material: &[[f64; 3]],
        grid: &[[f64; 3]],
    ) -> Result<Vec<f64>, String> {
        self.volumes(positions)?;
        self.validate_nodes(material)?;
        self.validate_nodes(grid)?;
        let fluxes: Vec<_> = self
            .faces
            .iter()
            .map(|face| {
                if face.right.is_none() {
                    return 0.;
                }
                let [i, j] = face.nodes;
                let a = positions[i];
                let b = positions[j];
                let radial = 0.5 * (material[i][1] - grid[i][1] + material[j][1] - grid[j][1]);
                let axial = 0.5 * (material[i][2] - grid[i][2] + material[j][2] - grid[j][2]);
                0.5 * (a[1] + b[1]) * (radial * (b[2] - a[2]) - axial * (b[1] - a[1]))
            })
            .collect();
        if fluxes.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite face flux".into());
        }
        Ok(fluxes)
    }

    /// Applies AREZO2 to an intensive material history on the moving mesh.
    ///
    /// `frozen` supplies neighbor values sampled before this transport stage;
    /// `current` can include the local constitutive increment. Unlike extensive
    /// convection, constant intensive states remain unchanged under nonzero flux.
    ///
    /// # Errors
    /// Rejects inconsistent fields, nonpositive volumes, and invalid fluxes.
    pub fn rezone(
        &self,
        current: &[f64],
        frozen: &[f64],
        volumes: &[f64],
        fluxes: &[f64],
        dt: f64,
        upwind: f64,
    ) -> Result<Vec<f64>, String> {
        if current.len() != self.cells.len()
            || frozen.len() != self.cells.len()
            || volumes.len() != self.cells.len()
            || fluxes.len() != self.faces.len()
            || !dt.is_finite()
            || dt <= 0.
            || !(0. ..=1.).contains(&upwind)
            || current
                .iter()
                .chain(frozen)
                .chain(volumes)
                .chain(fluxes)
                .any(|v| !v.is_finite())
            || volumes.iter().any(|v| *v <= 0.)
        {
            return Err("invalid material rezoning state".into());
        }
        let mut next = current.to_vec();
        for (face, &f) in self.faces.iter().zip(fluxes) {
            if let Some(right) = face.right {
                let left = face.left;
                let difference = frozen[left] - frozen[right];
                next[left] += 0.5 * dt * (f - upwind * f.abs()) * difference / volumes[left];
                next[right] += 0.5 * dt * (f + upwind * f.abs()) * difference / volumes[right];
            } else if f != 0. {
                return Err("nonzero closed rezoning boundary flux".into());
            }
        }
        if next.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite rezoned material state".into());
        }
        Ok(next)
    }

    /// Advances extensive cell quantities using a frozen intensive scalar field.
    ///
    /// `density` is quantity per current cell volume, not necessarily mass density.
    /// The original HM_READ_UPWIND sets scalar upwinding to one; coefficient one
    /// gives donor-cell transport. Positivity is the caller's timestep/material
    /// obligation: no clipping silently changes the conserved total.
    ///
    /// # Errors
    /// Rejects invalid sizes, coefficients, time steps, or nonfinite output.
    pub fn advance(
        &self,
        quantity: &[f64],
        density: &[f64],
        fluxes: &[f64],
        dt: f64,
        upwind: f64,
    ) -> Result<Vec<f64>, String> {
        if quantity.len() != self.cells.len()
            || density.len() != self.cells.len()
            || fluxes.len() != self.faces.len()
            || !dt.is_finite()
            || dt <= 0.
            || !(0. ..=1.).contains(&upwind)
            || quantity
                .iter()
                .chain(density)
                .chain(fluxes)
                .any(|v| !v.is_finite())
        {
            return Err("invalid scalar transport state".into());
        }
        let mut next = quantity.to_vec();
        for (face, &flux) in self.faces.iter().zip(fluxes) {
            if let Some(right) = face.right {
                let left = face.left;
                let transfer = 0.5
                    * dt
                    * (flux * (density[left] + density[right])
                        + upwind * flux.abs() * (density[left] - density[right]));
                next[left] -= transfer;
                next[right] += transfer;
            } else if flux != 0. {
                return Err("nonzero closed-boundary flux".into());
            }
        }
        if next.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite transported quantity".into());
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_original_mesh_conserves_signed_and_positive_extensive_fields() {
        let model = Model::original().unwrap();
        let transport = Transport::new(&model).unwrap();
        let x: Vec<_> = transport
            .node_ids
            .iter()
            .map(|id| model.nodes[id])
            .collect();
        let volume = transport.volumes(&x).unwrap();
        for (v, e) in volume.iter().zip(&model.elements) {
            assert!((v - e.volume).abs() < 1e-15);
        }
        let v: Vec<_> = x.iter().map(|p| [0., 0.03 * p[1], -0.02 * p[2]]).collect();
        let w = vec![[0.; 3]; x.len()];
        let flux = transport.fluxes(&x, &v, &w).unwrap();
        assert_eq!(
            transport.faces.iter().filter(|f| f.right.is_some()).count(),
            890
        );
        assert_eq!(
            transport.faces.iter().filter(|f| f.right.is_none()).count(),
            220
        );
        for upwind in [0., 1.] {
            for offset in [-0.25, 8.93] {
                let density: Vec<_> = (0..volume.len())
                    .map(|i| offset + 0.001 * i as f64)
                    .collect();
                let quantity: Vec<_> = volume.iter().zip(&density).map(|(v, d)| v * d).collect();
                let next = transport
                    .advance(&quantity, &density, &flux, 0.001, upwind)
                    .unwrap();
                assert!((next.iter().sum::<f64>() - quantity.iter().sum::<f64>()).abs() < 1e-13);
                // The disconnected LAW49 and LAW4 meshes must each conserve separately.
                for part in [4, 5] {
                    let change: f64 = model
                        .elements
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.part == part)
                        .map(|(i, _)| next[i] - quantity[i])
                        .sum();
                    assert!(change.abs() < 1e-14);
                }
            }
        }
        assert!(
            transport
                .fluxes(&x, &v, &v)
                .unwrap()
                .iter()
                .all(|f| *f == 0.)
        );
    }

    #[test]
    fn centered_and_upwind_transfer_match_analytic_values() {
        let t = Transport {
            node_ids: vec![1, 2],
            element_ids: vec![1, 2],
            cells: vec![[0; 4]; 2],
            faces: vec![Face {
                nodes: [0, 1],
                left: 0,
                right: Some(1),
            }],
        };
        let rezoned = t
            .rezone(&[2., 4.], &[2., 4.], &[1., 2.], &[3.], 0.1, 0.)
            .unwrap();
        assert!((rezoned[0] - 1.7).abs() < 1e-14);
        assert!((rezoned[1] - 3.85).abs() < 1e-14);
        let donor_rezoned = t
            .rezone(&[2., 4.], &[2., 4.], &[1., 2.], &[3.], 0.1, 1.)
            .unwrap();
        assert_eq!(donor_rezoned[0], 2.);
        assert!((donor_rezoned[1] - 3.7).abs() < 1e-14);
        // Positive flux 3 transfers centered density (2+4)/2 for dt .1.
        let next = t.advance(&[20., 40.], &[2., 4.], &[3.], 0.1, 0.).unwrap();
        assert!((next[0] - 19.1).abs() < 1e-14);
        assert!((next[1] - 40.9).abs() < 1e-14);
        let donor = t.advance(&[20., 40.], &[2., 4.], &[3.], 0.1, 1.).unwrap();
        assert!((donor[0] - 19.4).abs() < 1e-14);
        let reverse = t.advance(&[20., 40.], &[2., 4.], &[-3.], 0.1, 1.).unwrap();
        assert!((reverse[0] - 21.2).abs() < 1e-14);
    }

    #[test]
    fn radial_flux_integrates_cylindrical_face_area() {
        let m = Model::original().unwrap();
        let t = Transport::new(&m).unwrap();
        let x: Vec<_> = t.node_ids.iter().map(|id| m.nodes[id]).collect();
        let v = vec![[0., 2., 0.]; x.len()];
        let w = vec![[0.; 3]; x.len()];
        let flux = t.fluxes(&x, &v, &w).unwrap();
        let mut checked = 0;
        for (face, value) in t.faces.iter().zip(flux) {
            let a = x[face.nodes[0]];
            let b = x[face.nodes[1]];
            if face.right.is_some() && (a[1] - b[1]).abs() < 1e-12 && a[1] > 0. {
                // Constant-r cylindrical side has per-radian area r * dz.
                assert!((value - 2. * a[1] * (b[2] - a[2])).abs() < 1e-13);
                checked += 1;
            }
        }
        assert!(checked > 100);
    }

    #[test]
    fn invalid_geometry_and_transport_state_are_rejected() {
        let m = Model::original().unwrap();
        let t = Transport::new(&m).unwrap();
        let mut x: Vec<_> = t.node_ids.iter().map(|id| m.nodes[id]).collect();
        for p in &mut x {
            p[2] = -p[2];
        }
        assert!(t.volumes(&x).is_err());
        assert!(t.advance(&[], &[], &[], 1., 0.).is_err());
    }
}
