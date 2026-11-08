//! Original monitored-volume surface geometry and uniform pressure loads.
//!
//! Uses current coordinates, oriented volume contributions and the source's
//! six-bin summation. Reference shell area remains separate from gas geometry.

// Rust guideline compliant 2026-10-09
use sonium_qa::rad_parse::{CardKind, ElemType, RadDeck, TypedCard};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SixFloat {
    pub(crate) bins: [f64; 6],
}
impl SixFloat {
    /// Adds a finite contribution using the original SUM_6_FLOAT decomposition.
    ///
    /// # Errors
    /// Rejects nonfinite input or overflowing bins without changing the sum.
    pub(crate) fn push(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err("invalid monitored-volume sum input".into());
        }
        // PARIT.F carries 26 bits and separates consecutive masks by 27 bits.
        const MASKS: [f64; 6] = [
            f64::from_bits(((1023 + 89) as u64) << 52),
            f64::from_bits(((1023 + 62) as u64) << 52),
            f64::from_bits(((1023 + 35) as u64) << 52),
            f64::from_bits(((1023 + 8) as u64) << 52),
            f64::from_bits(((1023 - 19) as u64) << 52),
            f64::from_bits(((1023 - 46) as u64) << 52),
        ];
        let mut bins = self.bins;
        let mut remainder = value;
        for (bin, mask) in bins.iter_mut().zip(MASKS) {
            let shifted = remainder + mask;
            let part = shifted - mask;
            remainder -= part;
            *bin += part;
        }
        if bins.iter().any(|v| !v.is_finite()) {
            return Err("overflowing monitored-volume sum".into());
        }
        self.bins = bins;
        Ok(())
    }
    pub(crate) fn total(self) -> f64 {
        self.bins.into_iter().sum()
    }
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct FaceResponse {
    pub(crate) normal: [f64; 3],
    pub(crate) area: f64,
    pub(crate) volume: f64,
    /// Uniform nodal force, in source node order; the fourth triangle slot is zero.
    pub(crate) force: [[f64; 3]; 4],
}
/// Evaluates a triangle or quad using the unchanged monitored-volume conventions.
///
/// # Errors
/// Rejects invalid arity, nonfinite values, degenerate normals or overflowing loads.
pub(crate) fn face(
    corners: &[[f64; 3]],
    pressure: f64,
    viscous_pressure: f64,
    external_pressure: f64,
) -> Result<FaceResponse, String> {
    face_mode(
        corners,
        pressure,
        viscous_pressure,
        external_pressure,
        false,
    )
}

fn face_mode(
    corners: &[[f64; 3]],
    pressure: f64,
    viscous_pressure: f64,
    external_pressure: f64,
    reproducible: bool,
) -> Result<FaceResponse, String> {
    if !matches!(corners.len(), 3 | 4)
        || corners
            .iter()
            .flatten()
            .chain([&pressure, &viscous_pressure, &external_pressure])
            .any(|v| !v.is_finite())
    {
        return Err("invalid airbag face input".into());
    }
    let fourth = if corners.len() == 4 {
        corners[3]
    } else {
        corners[2]
    };
    // GET_VOLUME_AREA uses the first edge's midpoint, including on warped quads.
    let center: [f64; 3] = std::array::from_fn(|i| 0.5 * (corners[0][i] + corners[1][i]));
    let a: [f64; 3] = std::array::from_fn(|i| corners[2][i] - corners[0][i]);
    let b: [f64; 3] = std::array::from_fn(|i| fourth[i] - corners[1][i]);
    let normal = [
        0.5 * (a[1] * b[2] - b[1] * a[2]),
        0.5 * (a[2] * b[0] - b[2] * a[0]),
        0.5 * (a[0] * b[1] - b[0] * a[1]),
    ];
    let area = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let volume =
        (1. / 3.) * (normal[0] * center[0] + normal[1] * center[1] + normal[2] * center[2]);
    let dp = viscous_pressure + pressure - external_pressure;
    let nodal = if corners.len() == 4 {
        dp * 0.25
    } else if reproducible {
        // Active original VOLPREP multiplies by THIRD; VOLPRE divides by 3.
        dp * (1. / 3.)
    } else {
        dp / 3.
    };
    let force = std::array::from_fn(|i| {
        if i < corners.len() {
            normal.map(|v| nodal * v)
        } else {
            [0.; 3]
        }
    });
    if !area.is_finite()
        || area <= 0.
        || !volume.is_finite()
        || force.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("degenerate or overflowing airbag face".into());
    }
    Ok(FaceResponse {
        normal,
        area,
        volume,
        force,
    })
}
#[derive(Debug, Clone)]
pub(crate) struct Surface {
    pub(crate) faces: BTreeMap<i64, Vec<i64>>,
    /// Selected surface order: external-ID quadrilaterals followed by triangles.
    pub(crate) starter_order: Vec<i64>,
    reproducible: bool,
    // Flat evaluate indexes: sorted node IDs and, per `starter_order` face,
    // each corner's slot in that order (triangle padding repeats corner 2).
    node_order: Vec<i64>,
    face_corners: Vec<[usize; 4]>,
}
#[derive(Debug)]
pub(crate) struct Response {
    pub(crate) faces: BTreeMap<i64, FaceResponse>,
    pub(crate) forces: BTreeMap<i64, [f64; 6]>,
    pub(crate) area: f64,
    pub(crate) volume: f64,
}
impl Surface {
    /// Admits a closed, consistently oriented original shell surface.
    ///
    /// # Errors
    /// Rejects repeated corners, unsupported faces, boundaries or mismatched edge orientation.
    /// Open-surface filling belongs to another original branch.
    pub(crate) fn new(faces: BTreeMap<i64, Vec<i64>>) -> Result<Self, String> {
        let mut edges: BTreeMap<(i64, i64), (usize, i32)> = BTreeMap::new();
        let mut nodes = BTreeSet::new();
        for ids in faces.values() {
            if !matches!(ids.len(), 3 | 4)
                || ids.iter().copied().collect::<BTreeSet<_>>().len() != ids.len()
            {
                return Err("unsupported airbag surface face".into());
            }
            nodes.extend(ids);
            for (&a, &b) in ids.iter().zip(ids.iter().cycle().skip(1)).take(ids.len()) {
                let (key, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
                let e = edges.entry(key).or_default();
                e.0 += 1;
                e.1 += sign;
            }
        }
        if faces.is_empty() || edges.values().any(|e| *e != (2, 0)) {
            return Err("airbag surface is open or inconsistently oriented".into());
        }
        let starter_order: Vec<_> = faces.keys().copied().collect();
        let node_order: Vec<_> = nodes.iter().copied().collect();
        let mut surface = Self {
            faces,
            starter_order,
            reproducible: false,
            node_order,
            face_corners: Vec::new(),
        };
        surface.rebuild_corners();
        Ok(surface)
    }

    fn rebuild_corners(&mut self) {
        let index: BTreeMap<_, _> = self
            .node_order
            .iter()
            .enumerate()
            .map(|(slot, &id)| (id, slot))
            .collect();
        self.face_corners = self
            .starter_order
            .iter()
            .map(|id| {
                let ids = &self.faces[id];
                std::array::from_fn(|i| index[&ids[i.min(ids.len() - 1)]])
            })
            .collect();
    }
    /// Resolves a SURF/PART card to its original shell and triangle connectivity.
    ///
    /// # Errors
    /// Rejects missing/duplicate cards or parts and an unsupported/nonclosed surface.
    pub(crate) fn from_part_surface(deck: &RadDeck, id: i64) -> Result<Self, String> {
        let cards: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::SurfPart && c.id == Some(id))
            .collect();
        if cards.len() != 1 {
            return Err("missing or ambiguous airbag part surface".into());
        }
        let ids: Vec<i64> = cards[0]
            .fields
            .iter()
            .flatten()
            .map(|v| {
                v.parse()
                    .map_err(|_| "invalid airbag surface part".to_string())
            })
            .collect::<Result<_, _>>()?;
        let parts: BTreeSet<_> = ids.iter().copied().collect();
        if parts.len() != ids.len() || parts.is_empty() {
            return Err("invalid airbag surface part list".into());
        }
        let mut found = BTreeSet::new();
        let mut faces = BTreeMap::new();
        let mut quads = Vec::new();
        let mut triangles = Vec::new();
        for c in &deck.cards {
            if let Some(TypedCard::Elems(block)) = &c.typed
                && let Some(part) = c.id.filter(|id| parts.contains(id))
            {
                if !matches!(block.etype, ElemType::Shell | ElemType::Tri) {
                    return Err("unsupported airbag part element type".into());
                }
                found.insert(part);
                for e in &block.elems {
                    if faces.insert(e.id, e.nodes.clone()).is_some() {
                        return Err("duplicate airbag surface element".into());
                    }
                    if block.etype == ElemType::Shell {
                        quads.push(e.id);
                    } else {
                        triangles.push(e.id);
                    }
                }
            }
        }
        if found != parts {
            return Err("missing airbag surface part elements".into());
        }
        let mut surface = Self::new(faces)?;
        // Original W_PON/ASSPAR4 skyline contributions are sorted by external
        // element ID within quads and triangles, regardless of runtime groups.
        quads.sort_unstable();
        triangles.sort_unstable();
        quads.extend(triangles);
        surface.starter_order = quads;
        surface.reproducible = true;
        surface.rebuild_corners();
        Ok(surface)
    }

    /// Sorted surface node IDs aligning `evaluate_positions` input slots.
    pub(crate) fn node_order(&self) -> &[i64] {
        &self.node_order
    }

    /// Computes current surface geometry and scatters uniform pressure forces.
    ///
    /// # Errors
    /// Rejects missing/nonfinite coordinates, degenerate faces or nonpositive signed volume.
    pub(crate) fn evaluate(
        &self,
        positions: &BTreeMap<i64, [f64; 3]>,
        pressure: f64,
        viscous_pressure: f64,
        external_pressure: f64,
    ) -> Result<Response, String> {
        // Resolve positions once into flat slots; face loop, six-bin order
        // and per-node scatter order are unchanged from the map version.
        let mut flat = Vec::with_capacity(self.node_order.len());
        for &id in &self.node_order {
            flat.push(
                positions
                    .get(&id)
                    .copied()
                    .ok_or_else(|| format!("missing airbag surface node{id}"))?,
            );
        }
        self.evaluate_positions(&flat, pressure, viscous_pressure, external_pressure)
    }

    /// Computes geometry/loads from positions already in `node_order` slots.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite coordinates, degenerate faces or nonpositive signed volume.
    pub(crate) fn evaluate_positions(
        &self,
        flat: &[[f64; 3]],
        pressure: f64,
        viscous_pressure: f64,
        external_pressure: f64,
    ) -> Result<Response, String> {
        if flat.len() != self.node_order.len() {
            return Err("incomplete airbag surface positions".into());
        }
        let mut faces = BTreeMap::new();
        let mut flat_forces = vec![[0.; 6]; self.node_order.len()];
        let mut area = SixFloat::default();
        let mut volume = SixFloat::default();
        for (face_index, &id) in self.starter_order.iter().enumerate() {
            let ids = &self.faces[&id];
            let slots = self.face_corners[face_index];
            let corners: [[f64; 3]; 4] = std::array::from_fn(|i| flat[slots[i]]);
            let r = face_mode(
                &corners[..ids.len()],
                pressure,
                viscous_pressure,
                external_pressure,
                self.reproducible,
            )?;
            area.push(r.area)?;
            volume.push(r.volume)?;
            for (corner, f) in r.force.into_iter().take(ids.len()).enumerate() {
                let n = &mut flat_forces[slots[corner]];
                for (sum, value) in n.iter_mut().zip(f) {
                    *sum += value;
                }
            }
            faces.insert(id, r);
        }
        let forces: BTreeMap<_, _> = self
            .node_order
            .iter()
            .copied()
            .zip(flat_forces)
            .collect();
        let area = area.total();
        let volume = volume.total();
        if !area.is_finite()
            || !volume.is_finite()
            || volume <= 0.
            || forces.values().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid airbag surface totals".into());
        }
        Ok(Response {
            faces,
            forces,
            area,
            volume,
        })
    }
}
