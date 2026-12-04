//! Original ACTIV TYPE3/TYPE5 contact topology and initial segment stiffnesses.
//!
//! Search, contact force updates and work integration are not implemented here.

// Rust guideline compliant 2026-02-21
use super::model::Model;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, serde::Serialize)]
pub struct Segment {
    pub id: usize,
    pub original_nodes: [usize; 2],
    /// INORI2 ordering, with the normal pointing away from the owning quad.
    pub nodes: [usize; 2],
    pub quad: usize,
    pub area: f64,
    pub stiffness: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct Surface {
    pub id: usize,
    pub segments: Vec<Segment>,
    /// I3STI2 sums half of each incident segment stiffness at its endpoints.
    pub nodal_stiffness: BTreeMap<usize, f64>,
}
#[derive(Debug, serde::Serialize)]
pub struct Interface {
    pub id: usize,
    pub kind: usize,
    pub stiffness_scale: f64,
    pub friction: f64,
    pub gap: f64,
    pub start: f64,
    pub stop: f64,
    pub secondary_nodes: Vec<usize>,
    /// TYPE3 evaluates this surface in the reciprocal pass; TYPE5 has nodes only.
    pub secondary_surface: Option<Surface>,
    pub main_surface: Surface,
}
fn values<T: std::str::FromStr>(row: &str) -> Result<Vec<T>, String> {
    row.split_whitespace()
        .map(|s| s.parse().map_err(|_| format!("invalid contact field {s}")))
        .collect()
}
fn surface_rows(model: &Model, id: usize) -> Result<Vec<[usize; 3]>, String> {
    model
        .cards
        .get(&format!("/SURF/SEG/{id}"))
        .ok_or("missing ACTIV surface")?
        .iter()
        .skip(1)
        .map(|row| {
            let v = values::<usize>(row)?;
            v.try_into().map_err(|_| "invalid ACTIV segment row".into())
        })
        .collect()
}
fn surface_nodes(model: &Model, id: usize) -> Result<Vec<usize>, String> {
    Ok(surface_rows(model, id)?
        .iter()
        .flat_map(|s| [s[1], s[2]])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}
fn node_group(model: &Model, id: usize) -> Result<Vec<usize>, String> {
    // Node and surface IDs have distinct namespaces, including original ID 14.
    if let Some(rows) = model.cards.get(&format!("/GRNOD/SURF/{id}")) {
        if rows.len() != 2 {
            return Err("unsupported contact surface-node group".into());
        }
        let ids = values::<usize>(&rows[1])?;
        if ids.len() != 1 {
            return Err("unsupported contact surface-node group".into());
        }
        return surface_nodes(model, ids[0]);
    }
    let rows = model
        .cards
        .get(&format!("/GRNOD/NODE/{id}"))
        .ok_or("missing contact node group")?;
    let nodes = rows
        .iter()
        .skip(1)
        .map(|r| values::<usize>(r))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<BTreeSet<_>>();
    if nodes.iter().any(|n| !model.nodes.contains_key(n)) {
        return Err("unknown contact group node".into());
    }
    Ok(nodes.into_iter().collect())
}
fn surface(model: &Model, id: usize, scale: f64) -> Result<Surface, String> {
    let mut segments = Vec::new();
    let mut ids = BTreeSet::new();
    let mut nodal_stiffness = BTreeMap::new();
    for [sid, n1, n2] in surface_rows(model, id)? {
        if n1 == n2 || !ids.insert(sid) {
            return Err("invalid contact segment identity".into());
        }
        let original_nodes = [n1, n2];
        let owners = model
            .quads
            .iter()
            .filter(|q| {
                (0..4).any(|i| {
                    let edge = [q.nodes[i], q.nodes[(i + 1) % 4]];
                    edge == original_nodes || edge == [n2, n1]
                })
            })
            .collect::<Vec<_>>();
        if owners.len() != 1 {
            return Err("contact segment must have one original owning quad".into());
        }
        let quad = owners[0];
        let a = model.nodes.get(&n1).ok_or("missing contact endpoint")?;
        let b = model.nodes.get(&n2).ok_or("missing contact endpoint")?;
        let x = quad.nodes.map(|n| model.nodes[&n]);
        let centroid: [f64; 2] =
            std::array::from_fn(|d| 0.25 * x.iter().map(|p| p[d + 1]).sum::<f64>());
        let dot = (b[2] - a[2]) * (centroid[0] - a[1]) + (a[1] - b[1]) * (centroid[1] - a[2]);
        let nodes = if dot >= 0. { [n2, n1] } else { original_nodes };
        // INARE2's Gram determinant is the original stiffness area convention.
        let fs: [f64; 2] =
            std::array::from_fn(|d| -x[0][d + 1] + x[1][d + 1] + x[2][d + 1] - x[3][d + 1]);
        let ft: [f64; 2] =
            std::array::from_fn(|d| -x[0][d + 1] - x[1][d + 1] + x[2][d + 1] + x[3][d + 1]);
        let e = fs[0] * fs[0] + fs[1] * fs[1];
        let f = fs[0] * ft[0] + fs[1] * ft[1];
        let g = ft[0] * ft[0] + ft[1] * ft[1];
        let area = ((e * g - f * f) / 16.).sqrt();
        // HM_READ_MAT04 initially sets elastic bulk, but the subsequent
        // HM_READ_EOS_POLYNOMIAL overwrites PM(32) before I3STI2 uses it.
        let eos = super::eos::Eos::original(model, quad.part)?;
        let bulk = eos.coefficients[1] + eos.coefficients[4] * eos.initial_energy_density;
        let length_squared = (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2);
        let stiffness = scale * length_squared * bulk / area;
        if !area.is_finite() || area <= 0. || !stiffness.is_finite() || stiffness <= 0. {
            return Err("invalid original contact stiffness".into());
        }
        for n in nodes {
            *nodal_stiffness.entry(n).or_insert(0.) += 0.5 * stiffness;
        }
        segments.push(Segment {
            id: sid,
            original_nodes,
            nodes,
            quad: quad.id,
            area,
            stiffness,
        });
    }
    Ok(Surface {
        id,
        segments,
        nodal_stiffness,
    })
}

/// Loads all four original interfaces with oriented segment and node stiffnesses.
///
/// # Errors
/// Rejects unsupported controls, missing groups, ambiguous ownership or bad geometry.
pub fn original(model: &Model) -> Result<Vec<Interface>, String> {
    let mut result = Vec::new();
    for (id, kind) in [(1, 5), (2, 3), (3, 3), (4, 5)] {
        let rows = model
            .cards
            .get(&format!("/INTER/TYPE{kind}/{id}"))
            .ok_or("missing original contact")?;
        if rows.len() != if kind == 5 { 5 } else { 4 } {
            return Err("unsupported contact row count".into());
        }
        let ids = values::<usize>(&rows[1])?;
        if ids.len() != if kind == 5 { 4 } else { 3 } || ids[2..].iter().any(|v| *v != 0) {
            return Err("unsupported original contact deletion/bag controls".into());
        }
        let v = values::<f64>(&rows[2])?;
        if v.len() != 5 || !v[0].is_finite() || v[0] <= 0. || v[1..].iter().any(|v| *v != 0.) {
            return Err("unsupported original contact physical controls".into());
        }
        for row in &rows[3..] {
            if values::<f64>(row)?.iter().any(|v| *v != 0.) {
                return Err("unsupported original contact optional controls".into());
            }
        }
        let secondary_surface = if kind == 3 {
            Some(surface(model, ids[0], v[0])?)
        } else {
            None
        };
        let secondary_nodes = if kind == 3 {
            surface_nodes(model, ids[0])?
        } else {
            node_group(model, ids[0])?
        };
        let main_surface = surface(model, ids[1], v[0])?;
        result.push(Interface {
            id,
            kind,
            stiffness_scale: v[0],
            friction: 0.,
            gap: 0.,
            start: 0.,
            // HM_READ_INTER_TYPE03/05 convert TSTOP=0 to EP30.
            stop: 1e30,
            secondary_nodes,
            secondary_surface,
            main_surface,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn external_eos_overrides_elastic_contact_bulk() {
        let mut model = Model::original().unwrap();
        let baseline = original(&model).unwrap();
        // The material reader runs first, then the explicit EOS overrides its
        // PM(32). Changing only elastic E must not change contact stiffness.
        for part in 1..=3 {
            model
                .cards
                .get_mut(&format!("/MAT/HYD_JCOOK/{part}"))
                .unwrap()[2] = "100.0 0.25".into();
        }
        let changed = original(&model).unwrap();
        for (before, after) in baseline.iter().zip(&changed) {
            for (a, b) in before
                .main_surface
                .segments
                .iter()
                .zip(&after.main_surface.segments)
            {
                assert_eq!(a.stiffness, b.stiffness);
            }
            assert_eq!(
                before.main_surface.nodal_stiffness,
                after.main_surface.nodal_stiffness
            );
        }
    }
    #[test]
    fn all_interface_counts_and_reversed_projectile_edges_match_starter_report() {
        let model = Model::original().unwrap();
        let interfaces = original(&model).unwrap();
        for (i, counts) in interfaces.iter().zip([
            (172, 0, 15, 16),
            (31, 30, 15, 16),
            (46, 45, 30, 31),
            (93, 0, 25, 26),
        ]) {
            assert_eq!(
                (
                    i.secondary_nodes.len(),
                    i.secondary_surface.as_ref().map_or(0, |s| s.segments.len()),
                    i.main_surface.segments.len(),
                    i.main_surface.nodal_stiffness.len()
                ),
                counts
            );
            let reversed = i
                .main_surface
                .segments
                .iter()
                .filter(|s| s.nodes != s.original_nodes)
                .count();
            assert_eq!(reversed, if i.id <= 2 { 15 } else { 0 });
        }
        assert_eq!(interfaces[3].main_surface.id, 14);
        assert_eq!(node_group(&model, 14).unwrap(), [1014, 1019]);
        assert_ne!(interfaces[3].main_surface.nodal_stiffness.len(), 2);
    }
    #[test]
    fn all_contact_geometry_matches_original_orientation_and_area_routines() {
        let interfaces = original(&Model::original().unwrap()).unwrap();
        let reference:serde_json::Value=serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_geometry_reference.json")).unwrap();
        for record in reference["records"].as_array().unwrap() {
            let sid = record["surface"].as_u64().unwrap() as usize;
            let surface = interfaces
                .iter()
                .flat_map(|i| std::iter::once(&i.main_surface).chain(i.secondary_surface.iter()))
                .find(|s| s.id == sid)
                .unwrap();
            let segment = surface
                .segments
                .iter()
                .find(|s| s.id == record["segment"].as_u64().unwrap() as usize)
                .unwrap();
            assert_eq!(segment.quad, record["quad"].as_u64().unwrap() as usize);
            let nodes: [usize; 2] =
                serde_json::from_value(record["expected"]["nodes"].clone()).unwrap();
            assert_eq!(segment.nodes, nodes);
            let area = record["expected"]["area"].as_f64().unwrap();
            assert!((segment.area - area).abs() < 1e-14 + 1e-12 * area);
        }
    }
}
