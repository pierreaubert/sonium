//! Explicit rectangular cavity geometry and independent analytic volume accounting.
//!
//! Coordinates use the canonical product frame: x right, y up from the cabinet
//! bottom, z forward, exterior baffle z=0. Bounds describe the cavity before
//! solid exclusions and port hardware. Chamber `volume_m3` remains main air
//! volume excluding the complete outer tube envelope inside the cavity;
//! resolved fluid volume additionally includes each physical bore's air.
//! Nothing here certifies fluid connectivity, mesh quality or solved physics.

// Rust guideline compliant 2026-02-21

use crate::document::{DocumentError, SpeakerProduct};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Axis-aligned physical bounds in meters, independent of meshing policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorBox {
    /// Minimum x/y/z coordinates in the canonical product frame.
    pub min_m: [f64; 3],
    /// Maximum x/y/z coordinates in the canonical product frame.
    pub max_m: [f64; 3],
}

impl InteriorBox {
    fn valid(self) -> bool {
        (0..3).all(|i| {
            self.min_m[i].is_finite() && self.max_m[i].is_finite() && self.max_m[i] > self.min_m[i]
        }) && self.volume().is_finite()
            && self.volume() > 0.0
    }
    fn volume(self) -> f64 {
        (0..3).map(|i| self.max_m[i] - self.min_m[i]).product()
    }
    fn contains(self, other: Self) -> bool {
        (0..3).all(|i| self.min_m[i] <= other.min_m[i] && self.max_m[i] >= other.max_m[i])
    }
    fn intersection(self, other: Self) -> Option<Self> {
        let result = Self {
            min_m: std::array::from_fn(|i| self.min_m[i].max(other.min_m[i])),
            max_m: std::array::from_fn(|i| self.max_m[i].min(other.max_m[i])),
        };
        result.valid().then_some(result)
    }
}

/// Identified solid displacement, such as a back cup or chamber enclosure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChamberSolidBox {
    /// Stable identity within its chamber.
    pub id: String,
    /// Entire excluded solid/foreign-domain envelope, including its walls.
    pub bounds: InteriorBox,
}

/// Explicit cavity envelope and bounded nonoverlapping solid-box exclusions.
///
/// A nested midrange chamber is represented by its own fluid bounds and an
/// enclosing solid/foreign-domain exclusion in the woofer chamber. This is
/// parametric box geometry, not a claim to represent arbitrary braces or cups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChamberGeometry {
    /// Fluid envelope before subtracting the declared displacement geometry.
    pub bounds: InteriorBox,
    /// At most sixteen disjoint box exclusions; no hidden volume correction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub solid_exclusions: Vec<ChamberSolidBox>,
}

/// Independent analytic volume accounting for one explicitly described chamber.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChamberGeometryReport {
    /// Stable chamber identity.
    pub chamber_id: String,
    /// Gross rectangular envelope volume in cubic meters.
    pub gross_volume_m3: f64,
    /// Declared solid-box volume in cubic meters.
    pub excluded_solid_volume_m3: f64,
    /// Complete outer tube envelopes inside the cavity, in cubic meters.
    pub port_envelope_volume_m3: f64,
    /// Main cavity air volume, excluding the bores, in cubic meters.
    pub main_air_volume_m3: f64,
    /// Air in full physical port lengths, before end corrections, in cubic meters.
    pub bore_air_volume_m3: f64,
    /// Main cavity plus bore air volume in cubic meters.
    pub resolved_fluid_volume_m3: f64,
    /// Every driver rear source attached to this chamber.
    pub driver_ids: Vec<String>,
    /// Every distinct physical port, without a volume-equivalent replacement.
    pub port_ids: Vec<String>,
}

fn error(path: impl Into<String>, message: impl Into<String>) -> DocumentError {
    DocumentError {
        path: path.into(),
        message: message.into(),
    }
}

fn cylinder_intersects_box(
    center: [f64; 3],
    radius: f64,
    z_min: f64,
    z_max: f64,
    b: InteriorBox,
) -> bool {
    if z_min >= b.max_m[2] || z_max <= b.min_m[2] {
        return false;
    }
    let distance_sq: f64 = (0..2)
        .map(|i| (center[i] - center[i].clamp(b.min_m[i], b.max_m[i])).powi(2))
        .sum();
    distance_sq < radius * radius
}

/// Audit supplied geometry without inventing dimensions for unknown chambers.
///
/// Port mouths are bounded to the front baffle and straight +z-directed tubes.
/// Driver rear interfaces must explicitly lie on a box face, with an aligned
/// outward normal and an effective-area circle fitting the face. Main air
/// volume must match the canonical lumped volume to one part per million.
/// This is analytic geometry validation; meshing must still establish actual
/// fluid connectivity, aperture resolution and physical suitability.
///
/// # Errors
/// Rejects invalid bounds, cabinet escape, overlapping solids/fluid domains,
/// missing or intersecting interfaces, unresolved tube thickness, inconsistent
/// air volume, and geometry beyond sixteen chambers/solids or thirty-two ports.
/// Other product, circuit and study validation remains `ProjectDocument`'s job.
pub fn audit_chamber_geometry(
    product: &SpeakerProduct,
) -> Result<Vec<ChamberGeometryReport>, DocumentError> {
    let count = product
        .chambers
        .iter()
        .filter(|c| c.geometry.is_some())
        .count();
    if count == 0 {
        return Ok(Vec::new());
    }
    if product.chambers.len() > 16 || product.ports.len() > 32 || product.drivers.len() > 32 {
        return Err(error(
            "product.chambers.geometry",
            "geometry audit allows at most 16 chambers, 32 drivers and 32 ports",
        ));
    }
    let cabinet_bounds = if let Some(c) = &product.cabinet {
        let [w, h, d] = c.outer_size_m;
        let t = c.wall_thickness_m.unwrap_or(0.0);
        let b = InteriorBox {
            min_m: [-w / 2.0 + t, t, -d + t],
            max_m: [w / 2.0 - t, h - t, -t],
        };
        if !b.valid() || !t.is_finite() || t < 0.0 {
            return Err(error("cabinet", "invalid cabinet interior envelope"));
        }
        Some(b)
    } else {
        None
    };
    let mut reports = Vec::new();
    for chamber in &product.chambers {
        let Some(g) = &chamber.geometry else { continue };
        let path = format!("chamber.{}.geometry", chamber.id);
        if !g.bounds.valid() || g.solid_exclusions.len() > 16 {
            return Err(error(
                &path,
                "requires finite ordered bounds and at most sixteen solid exclusions",
            ));
        }
        if cabinet_bounds.is_some_and(|b| !b.contains(g.bounds)) {
            return Err(error(
                &path,
                "cavity escapes the cabinet interior or occupies its walls",
            ));
        }
        let mut ids = BTreeSet::new();
        for (i, solid) in g.solid_exclusions.iter().enumerate() {
            if solid.id.trim().is_empty()
                || !ids.insert(&solid.id)
                || !solid.bounds.valid()
                || !g.bounds.contains(solid.bounds)
            {
                return Err(error(
                    &path,
                    "solid exclusions need unique nonempty IDs and valid bounds contained in the cavity",
                ));
            }
            if g.solid_exclusions[..i]
                .iter()
                .any(|other| solid.bounds.intersection(other.bounds).is_some())
            {
                return Err(error(
                    &path,
                    "solid exclusions overlap; each displaced volume must be counted once",
                ));
            }
        }
        let excluded_solid_volume_m3: f64 =
            g.solid_exclusions.iter().map(|s| s.bounds.volume()).sum();
        let mut port_envelope_volume_m3 = 0.0;
        let mut bore_air_volume_m3 = 0.0;
        let mut port_ids = Vec::new();
        for port in product.ports.iter().filter(|p| p.chamber_id == chamber.id) {
            let pp = format!("port.{}", port.id);
            let center = port.position_m.ok_or_else(|| {
                error(
                    &pp,
                    "explicit cavity geometry requires a known exterior mouth position",
                )
            })?;
            let thickness = port.wall_thickness_m.ok_or_else(|| {
                error(
                    &pp,
                    "explicit cavity geometry requires physical tube-wall thickness",
                )
            })?;
            let outer = port.radius_m + thickness;
            let end = center[2] - port.length_m;
            if center.iter().any(|v| !v.is_finite())
                || !thickness.is_finite()
                || thickness <= 0.0
                || !outer.is_finite()
                || !port.radius_m.is_finite()
                || port.radius_m <= 0.0
                || !port.length_m.is_finite()
                || port.length_m <= 0.0
                || center[2].abs() > 1e-9
                || end <= g.bounds.min_m[2]
                || end >= g.bounds.max_m[2]
                || g.bounds.max_m[2] > center[2]
                || (0..2).any(|i| {
                    center[i] - outer < g.bounds.min_m[i] || center[i] + outer > g.bounds.max_m[i]
                })
            {
                return Err(error(
                    &pp,
                    "requires a straight front tube with its entire inner circular exit inside the cavity",
                ));
            }
            for solid in &g.solid_exclusions {
                if cylinder_intersects_box(center, outer, end, center[2], solid.bounds) {
                    return Err(error(
                        &pp,
                        format!("tube intersects excluded solid {}", solid.id),
                    ));
                }
            }
            for other in product.ports.iter().take_while(|p| p.id != port.id) {
                let (Some(other_center), Some(other_thickness)) =
                    (other.position_m, other.wall_thickness_m)
                else {
                    continue;
                };
                let distance = ((center[0] - other_center[0]).powi(2)
                    + (center[1] - other_center[1]).powi(2))
                .sqrt();
                if distance < outer + other.radius_m + other_thickness {
                    return Err(error(&pp, "physical tube envelopes overlap"));
                }
            }
            port_envelope_volume_m3 +=
                std::f64::consts::PI * outer.powi(2) * (g.bounds.max_m[2] - end);
            bore_air_volume_m3 += std::f64::consts::PI * port.radius_m.powi(2) * port.length_m;
            port_ids.push(port.id.clone());
        }
        let mut driver_ids = Vec::new();
        for driver in product
            .drivers
            .iter()
            .filter(|d| d.rear_chamber_id == chamber.id)
        {
            let dp = format!("driver.{}.rear_interface_position_m", driver.id);
            let p=driver.rear_interface_position_m.ok_or_else(||error(&dp,"explicit cavity geometry requires a rear interface; the radiation position is not substituted"))?;
            let axis=(0..3).find(|&i|(driver.normal[i].abs()-1.0).abs()<1e-8 && (0..3).filter(|&j|j!=i).all(|j|driver.normal[j].abs()<1e-8))
                .ok_or_else(||error(&dp,"rectangular cavity interfaces require an axis-aligned outward driver normal"))?;
            let radius = (driver.lumped.sd_m2 / std::f64::consts::PI).sqrt();
            let face = if driver.normal[axis] > 0.0 {
                g.bounds.max_m[axis]
            } else {
                g.bounds.min_m[axis]
            };
            if p.iter().any(|v| !v.is_finite())
                || !radius.is_finite()
                || radius <= 0.0
                || (p[axis] - face).abs() > 1e-9
                || (0..3)
                    .filter(|&i| i != axis)
                    .any(|i| p[i] - radius < g.bounds.min_m[i] || p[i] + radius > g.bounds.max_m[i])
            {
                return Err(error(
                    &dp,
                    "rear effective-area circle must fit its declared cavity face",
                ));
            }
            for solid in &g.solid_exclusions {
                if p[axis] >= solid.bounds.min_m[axis] && p[axis] <= solid.bounds.max_m[axis] {
                    let distance: f64 = (0..3)
                        .filter(|&i| i != axis)
                        .map(|i| {
                            (p[i] - p[i].clamp(solid.bounds.min_m[i], solid.bounds.max_m[i]))
                                .powi(2)
                        })
                        .sum();
                    if distance < radius * radius {
                        return Err(error(
                            &dp,
                            format!("rear interface intersects excluded solid {}", solid.id),
                        ));
                    }
                }
            }
            for other in product
                .drivers
                .iter()
                .take_while(|d| d.id != driver.id)
                .filter(|d| d.rear_chamber_id == chamber.id)
            {
                if let Some(q) = other.rear_interface_position_m
                    && (q[axis] - p[axis]).abs() < 1e-9
                {
                    let distance: f64 = (0..3)
                        .filter(|&i| i != axis)
                        .map(|i| (q[i] - p[i]).powi(2))
                        .sum();
                    let other_radius = (other.lumped.sd_m2 / std::f64::consts::PI).sqrt();
                    if distance < (radius + other_radius).powi(2) {
                        return Err(error(&dp, "rear driver interfaces overlap"));
                    }
                }
            }
            if axis == 2 {
                for port in product
                    .ports
                    .iter()
                    .filter(|port| port.chamber_id == chamber.id)
                {
                    if let (Some(center), Some(thickness)) =
                        (port.position_m, port.wall_thickness_m)
                    {
                        let distance = (p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2);
                        if p[2] >= center[2] - port.length_m
                            && p[2] <= center[2]
                            && distance < (radius + port.radius_m + thickness).powi(2)
                        {
                            return Err(error(
                                &dp,
                                format!("rear interface intersects port {}", port.id),
                            ));
                        }
                    }
                }
            }
            driver_ids.push(driver.id.clone());
        }
        let main_air_volume_m3 =
            g.bounds.volume() - excluded_solid_volume_m3 - port_envelope_volume_m3;
        let resolved_fluid_volume_m3 = main_air_volume_m3 + bore_air_volume_m3;
        if !main_air_volume_m3.is_finite()
            || main_air_volume_m3 <= 0.0
            || !resolved_fluid_volume_m3.is_finite()
            || !chamber.volume_m3.is_finite()
            || (main_air_volume_m3 - chamber.volume_m3).abs() > 1e-6 * main_air_volume_m3
        {
            return Err(error(
                &path,
                format!(
                    "main air volume must match volume_m3 within 1 ppm; geometry gives {main_air_volume_m3} m3 before adding bore air"
                ),
            ));
        }
        reports.push(ChamberGeometryReport {
            chamber_id: chamber.id.clone(),
            gross_volume_m3: g.bounds.volume(),
            excluded_solid_volume_m3,
            port_envelope_volume_m3,
            main_air_volume_m3,
            bore_air_volume_m3,
            resolved_fluid_volume_m3,
            driver_ids,
            port_ids,
        });
    }
    for (i, a) in product.chambers.iter().enumerate() {
        let Some(ag) = &a.geometry else { continue };
        for b in &product.chambers[..i] {
            let Some(bg) = &b.geometry else { continue };
            if let Some(overlap) = ag.bounds.intersection(bg.bounds)
                && !ag
                    .solid_exclusions
                    .iter()
                    .chain(&bg.solid_exclusions)
                    .any(|s| s.bounds.contains(overlap))
            {
                return Err(error(
                    "product.chambers.geometry",
                    format!(
                        "fluid envelope overlap between {} and {} requires complete coverage by one declared solid/foreign-domain exclusion",
                        a.id, b.id
                    ),
                ));
            }
        }
    }
    for port in &product.ports {
        if !product
            .chambers
            .iter()
            .any(|c| c.id == port.chamber_id && c.geometry.is_some())
        {
            continue;
        }
        let (Some(center), Some(thickness)) = (port.position_m, port.wall_thickness_m) else {
            continue;
        };
        let radius = port.radius_m + thickness;
        let end = center[2] - port.length_m;
        let tube_box = InteriorBox {
            min_m: [center[0] - radius, center[1] - radius, end],
            max_m: [center[0] + radius, center[1] + radius, center[2]],
        };
        for chamber in product.chambers.iter().filter(|c| c.id != port.chamber_id) {
            let Some(g) = &chamber.geometry else { continue };
            if cylinder_intersects_box(center, radius, end, center[2], g.bounds) {
                let Some(overlap) = tube_box.intersection(g.bounds) else {
                    continue;
                };
                if !g
                    .solid_exclusions
                    .iter()
                    .any(|s| s.bounds.contains(overlap))
                {
                    return Err(error(
                        format!("port.{}", port.id),
                        format!("tube traverses fluid in another chamber {}", chamber.id),
                    ));
                }
            }
        }
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Chamber, Driver, Port};
    use crate::legacy::UiDriver;

    fn product() -> SpeakerProduct {
        let bounds = InteriorBox {
            min_m: [-0.2, 0.025, -0.425],
            max_m: [0.2, 0.425, -0.025],
        };
        let ports: Vec<_> = [-0.08, 0.08]
            .into_iter()
            .enumerate()
            .map(|(i, x)| Port {
                id: format!("port-{i}"),
                chamber_id: "main".into(),
                position_m: Some([x, 0.1, 0.0]),
                radius_m: 0.03,
                length_m: 0.2,
                end_correction_m: 0.04,
                wall_thickness_m: Some(0.005),
            })
            .collect();
        let volume = bounds.volume() - 2.0 * std::f64::consts::PI * 0.035_f64.powi(2) * 0.175;
        SpeakerProduct {
            motors: Vec::new(),
            cabinet: None,
            drivers: Vec::new(),
            passive_circuit: None,
            ports,
            chambers: vec![Chamber {
                id: "main".into(),
                volume_m3: volume,
                geometry: Some(ChamberGeometry {
                    bounds,
                    solid_exclusions: Vec::new(),
                }),
            }],
        }
    }

    #[test]
    fn tube_envelopes_and_bore_air_are_counted_once_with_separate_identities() {
        let p = product();
        let reports = audit_chamber_geometry(&p).unwrap();
        let r = &reports[0];
        assert_eq!(r.port_ids, ["port-0", "port-1"]);
        assert!((r.gross_volume_m3 - 0.064).abs() < 1e-15);
        assert!((r.main_air_volume_m3 - p.chambers[0].volume_m3).abs() < 1e-15);
        // Tube intrusion ends at the inner front wall, while bore air includes
        // its real passage through that wall. No end correction is air volume.
        let wall_intrusion =
            2.0 * std::f64::consts::PI * (0.035_f64.powi(2) - 0.03_f64.powi(2)) * 0.175;
        let front_passage = 2.0 * std::f64::consts::PI * 0.03_f64.powi(2) * 0.025;
        assert!(
            (r.resolved_fluid_volume_m3 - (0.064 - wall_intrusion + front_passage)).abs() < 1e-15
        );
        let mut changed = p.clone();
        changed.ports[0].end_correction_m = 0.9;
        assert_eq!(audit_chamber_geometry(&changed).unwrap(), reports);
        let mut legacy = p;
        legacy.chambers[0].geometry = None;
        legacy.ports[0].wall_thickness_m = None;
        assert!(audit_chamber_geometry(&legacy).unwrap().is_empty());
    }

    #[test]
    fn nested_fluid_domain_requires_an_explicit_foreign_enclosure_exclusion() {
        let mut p = product();
        let enclosure = InteriorBox {
            min_m: [-0.08, 0.24, -0.2],
            max_m: [0.08, 0.4, -0.025],
        };
        let child = InteriorBox {
            min_m: [-0.06, 0.26, -0.18],
            max_m: [0.06, 0.38, -0.025],
        };
        p.chambers[0]
            .geometry
            .as_mut()
            .unwrap()
            .solid_exclusions
            .push(ChamberSolidBox {
                id: "child-enclosure".into(),
                bounds: enclosure,
            });
        p.chambers[0].volume_m3 -= enclosure.volume();
        p.chambers.push(Chamber {
            id: "child".into(),
            volume_m3: child.volume(),
            geometry: Some(ChamberGeometry {
                bounds: child,
                solid_exclusions: Vec::new(),
            }),
        });
        assert_eq!(audit_chamber_geometry(&p).unwrap().len(), 2);
        p.chambers[0]
            .geometry
            .as_mut()
            .unwrap()
            .solid_exclusions
            .clear();
        p.chambers[0].volume_m3 += enclosure.volume();
        assert!(
            audit_chamber_geometry(&p)
                .unwrap_err()
                .message
                .contains("overlap")
        );
    }

    #[test]
    fn unknown_rear_interfaces_invalid_volume_and_intersecting_tubes_are_errors() {
        let p = product();
        let mut bad = p.clone();
        bad.ports[1].position_m = bad.ports[0].position_m;
        assert!(
            audit_chamber_geometry(&bad)
                .unwrap_err()
                .message
                .contains("overlap")
        );
        let mut bad = p.clone();
        bad.ports[0].wall_thickness_m = None;
        assert!(
            audit_chamber_geometry(&bad)
                .unwrap_err()
                .message
                .contains("thickness")
        );
        let mut bad = p.clone();
        bad.ports[0].length_m = 0.425;
        assert!(
            audit_chamber_geometry(&bad)
                .unwrap_err()
                .message
                .contains("inner circular exit")
        );
        let mut bad = p.clone();
        let front = InteriorBox {
            min_m: [-0.12, 0.06, -0.024],
            max_m: [-0.04, 0.14, -0.001],
        };
        bad.chambers.push(Chamber {
            id: "front-foreign-fluid".into(),
            volume_m3: front.volume(),
            geometry: Some(ChamberGeometry {
                bounds: front,
                solid_exclusions: Vec::new(),
            }),
        });
        assert!(
            audit_chamber_geometry(&bad)
                .unwrap_err()
                .message
                .contains("traverses fluid")
        );
        let mut bad = p.clone();
        bad.chambers[0].volume_m3 *= 1.01;
        assert!(
            audit_chamber_geometry(&bad)
                .unwrap_err()
                .message
                .contains("1 ppm")
        );
        let mut bad = p.clone();
        bad.chambers[0].geometry.as_mut().unwrap().bounds.max_m[1] = f64::INFINITY;
        assert!(audit_chamber_geometry(&bad).is_err());
        let mut d = p;
        d.drivers.push(Driver {
            id: "driver".into(),
            position_m: Some([0.0, 0.22, 0.0]),
            rear_interface_position_m: None,
            normal: [0.0, 0.0, 1.0],
            rear_chamber_id: "main".into(),
            lumped: UiDriver {
                re_ohm: 6.0,
                le_h: 0.001,
                bl_t_m: 6.0,
                mms_kg: 0.01,
                cms_m_per_n: 0.001,
                rms_n_s_per_m: 1.0,
                sd_m2: std::f64::consts::PI * 0.02_f64.powi(2),
                xmax_m: 0.001,
            },
        });
        assert!(
            audit_chamber_geometry(&d)
                .unwrap_err()
                .message
                .contains("radiation position is not substituted")
        );
        d.drivers[0].rear_interface_position_m = Some([0.0, 0.22, -0.025]);
        assert_eq!(
            audit_chamber_geometry(&d).unwrap()[0].driver_ids,
            ["driver"]
        );
        d.drivers[0].rear_interface_position_m = Some([-0.08, 0.1, -0.025]);
        assert!(
            audit_chamber_geometry(&d)
                .unwrap_err()
                .message
                .contains("intersects port")
        );
    }
}
