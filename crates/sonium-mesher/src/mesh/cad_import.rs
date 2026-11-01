//! Mesh-exchange CAD import for named surface selections.
//!
//! The pure-Rust core never links a CAD kernel. This module accepts
//! triangulated exchange geometry (STL and OBJ) plus single-solid STEP
//! files within the supported subset of [`super::step`] (planar and
//! quadric B-rep faces, faceted B-rep, AP242 tessellations), scales by
//! an explicit caller-supplied factor — which for STEP must match the
//! file's declared length unit — assigns every triangle to one named
//! physical group, and reports manifoldness and defeaturing actions.
//! Unsupported STEP surfaces, curves, or assembly transforms fail
//! closed with a typed error instead of being approximated.
//!
//! [`import_surface_with_repair`] additionally runs the deterministic
//! repair pipeline real CAD tessellations need before a boundary solver
//! can trust them: vertex welding, degenerate/duplicate triangle removal,
//! unreferenced-vertex removal, and consistent outward orientation, each
//! counted in [`RepairReport`]. No repair is silent: every action that
//! changed the surface is reported, and `require_watertight` turns a
//! still-open surface into a typed error instead of a plausible mesh.

// Rust guideline compliant 2026-02-21

use super::types::{ElementType, Mesh, PhysicalGroupRegistry, Point};
use std::collections::{HashMap, HashSet};

/// Errors returned by mesh-exchange import.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CadImportError {
    /// The byte payload is not recognised STL or OBJ geometry.
    #[error("unrecognised mesh-exchange payload: expected STL or OBJ triangles")]
    UnrecognisedFormat,
    /// A vertex or index failed validation.
    #[error("invalid imported geometry: {0}")]
    InvalidGeometry(String),
    /// The explicit unit scale was not finite and positive.
    #[error("unit scale must be finite and positive, got {0}")]
    InvalidUnitScale(f64),
    /// The named selection could not be registered.
    #[error("invalid selection name: {0}")]
    InvalidSelection(String),
    /// The defeaturing threshold was not finite and non-negative.
    #[error("defeature area threshold must be finite and non-negative, got {0}")]
    InvalidDefeatureThreshold(f64),
    /// A repair option was not finite and non-negative where required.
    #[error("invalid repair option: {0}")]
    InvalidRepairOption(String),
    /// Watertightness was required but the repaired surface is still open.
    #[error(
        "surface is not watertight after repair: {boundary_edges} boundary edges, \
         {nonmanifold_edges} non-manifold edges"
    )]
    NotWatertight {
        /// Edges shared by exactly one triangle.
        boundary_edges: usize,
        /// Edges shared by more than two triangles.
        nonmanifold_edges: usize,
    },
    /// Self-intersection failure was required to be an error.
    #[error("surface self-intersects: {pairs} intersecting triangle pairs")]
    SelfIntersecting {
        /// Intersecting non-adjacent triangle pairs found.
        pairs: usize,
    },
    /// A STEP surface or curve kind is outside the supported subset.
    #[error("unsupported STEP geometry: {0}")]
    UnsupportedStepGeometry(String),
    /// The STEP length unit disagrees with the caller-supplied scale.
    #[error(
        "STEP file declares a length scale of {file_scale_m} m/unit but the caller passed \
         {caller_scale_m}; pass the file scale explicitly so no unit is guessed"
    )]
    StepUnitMismatch {
        /// Scale derived from the STEP file's length unit.
        file_scale_m: f64,
        /// Scale supplied by the caller.
        caller_scale_m: f64,
    },
}

/// How a small imported feature is handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefeatureOp {
    /// Drop triangles at or below the area threshold.
    Remove,
    /// Keep triangles and list them in the report.
    Flag,
    /// Keep triangles and mark them for mesh-around sizing.
    MeshAround,
}

/// One defeatured feature found during import.
#[derive(Debug, Clone, PartialEq)]
pub struct DefeaturedFeature {
    /// Triangle index in the imported ordering.
    pub triangle: usize,
    /// Triangle area in square metres after scaling.
    pub area_m2: f64,
    /// Handling applied to the feature.
    pub op: DefeatureOp,
}

/// Deterministic repair controls for [`import_surface_with_repair`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepairOptions {
    /// Vertex welding tolerance in metres (after unit scaling). Vertices
    /// within this distance of an earlier representative vertex are merged
    /// into it. `0.0` welds only bit-identical coordinates (with `-0.0`
    /// normalised to `0.0`). Clustering is representative-based, so a
    /// merged vertex is never more than this tolerance from the kept
    /// position; chains cannot creep.
    pub weld_tolerance_m: f64,
    /// Drop triangles that repeat a vertex (after welding) or whose area
    /// is at most `degenerate_area_m2`.
    pub remove_degenerate: bool,
    /// Area threshold in square metres for `remove_degenerate`.
    pub degenerate_area_m2: f64,
    /// Drop triangles whose sorted vertex triple was already seen.
    pub remove_duplicates: bool,
    /// Make winding consistent across manifold edges (breadth-first over
    /// edge-adjacent triangles) and, for a watertight surface, flip the
    /// whole surface when its signed volume is negative so normals point
    /// outward. Non-orientable conflicts are counted, not forced.
    pub unify_orientation: bool,
    /// Fail with [`CadImportError::NotWatertight`] when the final surface
    /// still has boundary or non-manifold edges.
    pub require_watertight: bool,
    /// Stitch T-junctions: a vertex lying in the interior of another
    /// triangle's edge splits every triangle sharing that edge, making
    /// non-conforming tessellations (fine front baffle against coarse
    /// side walls) conforming without moving any vertex.
    pub stitch_t_junctions: bool,
    /// Distance in metres within which a vertex counts as lying on an
    /// edge for T-junction stitching. `0.0` falls back to
    /// `weld_tolerance_m`, then to `1e-7` times the bounding-box
    /// diagonal; the effective value is reported.
    pub stitch_tolerance_m: f64,
    /// Fill boundary loops (holes) whose directed boundary edges form
    /// one simple cycle of at most `max_hole_edges` edges, by ear
    /// clipping in the loop's Newell plane. Loops that repeat a vertex
    /// or exceed the size cap are counted as unfilled, never guessed.
    pub fill_holes: bool,
    /// Largest boundary loop, in edges, that hole filling will close.
    pub max_hole_edges: usize,
    /// Count intersecting non-adjacent triangle pairs on the final
    /// surface (grid broad phase plus exact triangle tests).
    pub detect_self_intersections: bool,
    /// Fail with [`CadImportError::SelfIntersecting`] when detection
    /// finds at least one intersecting pair. Intersections are
    /// reported, never auto-removed: correct removal needs a boolean
    /// retriangulation this pipeline does not pretend to do.
    pub fail_on_self_intersection: bool,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            weld_tolerance_m: 0.0,
            remove_degenerate: true,
            degenerate_area_m2: 0.0,
            remove_duplicates: true,
            unify_orientation: true,
            require_watertight: false,
            stitch_t_junctions: true,
            stitch_tolerance_m: 0.0,
            fill_holes: false,
            max_hole_edges: 64,
            detect_self_intersections: true,
            fail_on_self_intersection: false,
        }
    }
}

/// What the repair pipeline changed, in the order the stages ran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepairReport {
    /// Vertices present before welding.
    pub vertices_before: usize,
    /// Vertices present after welding and unreferenced-vertex removal.
    pub vertices_after: usize,
    /// Welding tolerance actually used, in metres.
    pub weld_tolerance_m: f64,
    /// Degenerate triangles dropped by the repair stage.
    pub degenerate_removed: usize,
    /// Duplicate triangles dropped by the repair stage.
    pub duplicates_removed: usize,
    /// Triangles whose winding was flipped for consistent orientation.
    pub triangles_flipped: usize,
    /// Adjacency constraints no consistent winding could satisfy.
    pub orientation_conflicts: usize,
    /// True when the whole watertight surface was flipped to make its
    /// signed volume positive (outward normals).
    pub globally_reoriented: bool,
    /// Signed volume after repair for a watertight surface, in cubic
    /// metres; `None` for an open surface, where the value is meaningless.
    pub signed_volume_m3: Option<f64>,
    /// Axis-aligned bounding box minimum corner after repair, in metres.
    pub bounds_min_m: [f64; 3],
    /// Axis-aligned bounding box maximum corner after repair, in metres.
    pub bounds_max_m: [f64; 3],
    /// Triangles present before repair.
    pub triangles_before: usize,
    /// Triangles present after repair (before defeaturing).
    pub triangles_after: usize,
    /// T-junction vertices stitched into a shared edge.
    pub t_junctions_stitched: usize,
    /// Effective stitch tolerance used, in metres.
    pub stitch_tolerance_used_m: f64,
    /// Boundary loops closed by hole filling.
    pub holes_filled: usize,
    /// Triangles added by hole filling.
    pub hole_triangles_added: usize,
    /// Boundary loops left open (repeated vertex, oversized, or not
    /// triangulable as one simple polygon).
    pub holes_unfilled: usize,
    /// Intersecting non-adjacent triangle pairs on the final surface,
    /// when detection ran.
    pub self_intersecting_pairs: usize,
}

impl RepairReport {
    fn untouched(nodes: &[Point]) -> Self {
        let (bounds_min_m, bounds_max_m) = bounds(nodes);
        Self {
            vertices_before: nodes.len(),
            vertices_after: nodes.len(),
            weld_tolerance_m: 0.0,
            degenerate_removed: 0,
            duplicates_removed: 0,
            triangles_flipped: 0,
            orientation_conflicts: 0,
            globally_reoriented: false,
            signed_volume_m3: None,
            bounds_min_m,
            bounds_max_m,
            triangles_before: 0,
            triangles_after: 0,
            t_junctions_stitched: 0,
            stitch_tolerance_used_m: 0.0,
            holes_filled: 0,
            hole_triangles_added: 0,
            holes_unfilled: 0,
            self_intersecting_pairs: 0,
        }
    }

    /// Returns true when no stage changed the surface.
    #[must_use]
    pub fn is_unchanged(&self) -> bool {
        self.vertices_before == self.vertices_after
            && self.degenerate_removed == 0
            && self.duplicates_removed == 0
            && self.triangles_flipped == 0
            && !self.globally_reoriented
    }
}

fn bounds(nodes: &[Point]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in nodes {
        for (axis, value) in [point.x, point.y, point.z].into_iter().enumerate() {
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    if nodes.is_empty() {
        ([0.0; 3], [0.0; 3])
    } else {
        (min, max)
    }
}

/// Manifoldness and defeaturing evidence for an imported surface.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportReport {
    /// Triangles entering defeaturing (after the repair stage when
    /// repair ran; add `repair.degenerate_removed` and
    /// `repair.duplicates_removed` to recover the raw read count).
    pub triangles_read: usize,
    /// Triangles kept after defeaturing.
    pub triangles_kept: usize,
    /// Edges shared by exactly two triangles.
    pub manifold_edges: usize,
    /// Edges shared by exactly one triangle.
    pub boundary_edges: usize,
    /// Edges shared by more than two triangles.
    pub nonmanifold_edges: usize,
    /// Small features found at or below the defeature threshold.
    pub defeatured: Vec<DefeaturedFeature>,
    /// Repair actions applied before defeaturing (all zero on the
    /// no-repair [`import_surface`] path).
    pub repair: RepairReport,
}

impl ImportReport {
    /// Returns true when every edge is shared by exactly two triangles.
    #[must_use]
    pub fn is_watertight(&self) -> bool {
        self.boundary_edges == 0 && self.nonmanifold_edges == 0 && self.triangles_kept > 0
    }
}

/// A triangulated surface with one named selection.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedSurface {
    /// Scaled vertex positions in metres.
    pub nodes: Vec<Point>,
    /// Triangle vertex indices into `nodes`.
    pub triangles: Vec<[usize; 3]>,
    /// Named selections; the imported surface registers dimension 2.
    pub groups: PhysicalGroupRegistry,
    /// Manifoldness and defeaturing evidence.
    pub report: ImportReport,
}

/// Imports STL or OBJ bytes as a named surface selection.
///
/// `unit_scale_m` is the explicit metres-per-source-unit factor (for
/// example `0.001` for millimetre STL). It is required and validated;
/// no unit is ever guessed from the payload.
///
/// # Errors
///
/// Returns [`CadImportError`] for unrecognised payloads, non-finite or
/// out-of-range geometry, an invalid scale, or an invalid selection.
pub fn import_surface(
    bytes: &[u8],
    selection_name: &str,
    unit_scale_m: f64,
    defeature_op: DefeatureOp,
    defeature_area_m2: f64,
) -> Result<ImportedSurface, CadImportError> {
    if !unit_scale_m.is_finite() || unit_scale_m <= 0.0 {
        return Err(CadImportError::InvalidUnitScale(unit_scale_m));
    }
    if !defeature_area_m2.is_finite() || defeature_area_m2 < 0.0 {
        return Err(CadImportError::InvalidDefeatureThreshold(defeature_area_m2));
    }
    if selection_name.trim().is_empty() {
        return Err(CadImportError::InvalidSelection("empty name".to_owned()));
    }
    let (nodes, triangles) = parse_exchange(bytes, unit_scale_m)?;
    finish_import(
        nodes,
        triangles,
        selection_name,
        defeature_op,
        defeature_area_m2,
        None,
        false,
    )
}

/// Imports STL or OBJ bytes, then repairs the surface deterministically.
///
/// The scale contract matches [`import_surface`]. Repair runs before
/// defeaturing; `require_watertight` is judged on the final surface, so
/// defeaturing cannot silently re-open a surface the caller required to
/// be closed.
///
/// # Errors
///
/// Returns [`CadImportError`] for unrecognised or STEP payloads, invalid
/// scale/options, unrepairable geometry, or a still-open surface when
/// watertightness is required.
pub fn import_surface_with_repair(
    bytes: &[u8],
    selection_name: &str,
    unit_scale_m: f64,
    repair: &RepairOptions,
    defeature_op: DefeatureOp,
    defeature_area_m2: f64,
) -> Result<ImportedSurface, CadImportError> {
    if !unit_scale_m.is_finite() || unit_scale_m <= 0.0 {
        return Err(CadImportError::InvalidUnitScale(unit_scale_m));
    }
    if !defeature_area_m2.is_finite() || defeature_area_m2 < 0.0 {
        return Err(CadImportError::InvalidDefeatureThreshold(defeature_area_m2));
    }
    if selection_name.trim().is_empty() {
        return Err(CadImportError::InvalidSelection("empty name".to_owned()));
    }
    let (nodes, triangles) = parse_exchange(bytes, unit_scale_m)?;
    // Watertightness is enforced on the post-defeature surface in
    // `finish_import`; the repair stage itself must not reject early.
    let stage_options = RepairOptions {
        require_watertight: false,
        ..*repair
    };
    let repaired = repair_surface(nodes, triangles, &stage_options)?;
    finish_import(
        repaired.nodes,
        repaired.triangles,
        selection_name,
        defeature_op,
        defeature_area_m2,
        Some(repaired.report),
        repair.require_watertight,
    )
}

fn parse_exchange(
    bytes: &[u8],
    unit_scale_m: f64,
) -> Result<(Vec<Point>, Vec<[usize; 3]>), CadImportError> {
    if looks_like_step(bytes) {
        // STEP carries its own length unit; parse_step checks it
        // against the caller scale and returns metres directly.
        let (nodes, triangles, _report) = super::step::parse_step(bytes, unit_scale_m)?;
        return Ok((nodes, triangles));
    }
    if looks_like_obj(bytes) {
        parse_obj(bytes, unit_scale_m)
    } else {
        parse_stl(bytes, unit_scale_m)
    }
}

fn looks_like_step(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(1024)];
    let text = String::from_utf8_lossy(head);
    text.contains("ISO-10303")
}

/// A repaired triangulated surface plus its [`RepairReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepairedSurface {
    /// Repaired vertex positions in metres.
    pub nodes: Vec<Point>,
    /// Repaired triangle vertex indices into `nodes`.
    pub triangles: Vec<[usize; 3]>,
    /// What the repair stages changed.
    pub report: RepairReport,
}

/// Repairs a triangulated surface in metres and reports every change.
///
/// Stages, in order: vertex welding, degenerate removal, duplicate
/// removal, unreferenced-vertex removal, orientation unification, and
/// the watertight signed-volume orientation check. Vertex order and
/// triangle order are otherwise preserved, so reports stay diffable
/// against the imported ordering.
///
/// # Errors
///
/// Returns [`CadImportError`] for out-of-range indices, invalid options,
/// a surface emptied by repair, or a still-open surface when
/// `require_watertight` is set.
pub fn repair_surface(
    nodes: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    options: &RepairOptions,
) -> Result<RepairedSurface, CadImportError> {
    if !options.weld_tolerance_m.is_finite() || options.weld_tolerance_m < 0.0 {
        return Err(CadImportError::InvalidRepairOption(format!(
            "weld tolerance must be finite and non-negative, got {}",
            options.weld_tolerance_m
        )));
    }
    if !options.degenerate_area_m2.is_finite() || options.degenerate_area_m2 < 0.0 {
        return Err(CadImportError::InvalidRepairOption(format!(
            "degenerate area threshold must be finite and non-negative, got {}",
            options.degenerate_area_m2
        )));
    }
    if !options.stitch_tolerance_m.is_finite() || options.stitch_tolerance_m < 0.0 {
        return Err(CadImportError::InvalidRepairOption(format!(
            "stitch tolerance must be finite and non-negative, got {}",
            options.stitch_tolerance_m
        )));
    }
    for point in &nodes {
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            return Err(CadImportError::InvalidGeometry(
                "non-finite vertex".to_owned(),
            ));
        }
    }
    if triangles
        .iter()
        .flatten()
        .any(|&index| index >= nodes.len())
    {
        return Err(CadImportError::InvalidGeometry(
            "triangle index out of range".to_owned(),
        ));
    }
    let vertices_before = nodes.len();
    let triangles_before = triangles.len();

    let (mut nodes, remap) = weld_vertices(&nodes, options.weld_tolerance_m);
    let mut triangles: Vec<[usize; 3]> = triangles
        .iter()
        .map(|triangle| [remap[triangle[0]], remap[triangle[1]], remap[triangle[2]]])
        .collect();

    let mut stitch_tolerance_used_m = 0.0;
    let mut t_junctions_stitched = 0usize;
    if options.stitch_t_junctions && triangles.len() > 1 {
        let (min, max) = bounds(&nodes);
        let diagonal =
            ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2))
                .sqrt();
        stitch_tolerance_used_m = if options.stitch_tolerance_m > 0.0 {
            options.stitch_tolerance_m
        } else if options.weld_tolerance_m > 0.0 {
            options.weld_tolerance_m
        } else {
            diagonal * 1.0e-7
        };
        if stitch_tolerance_used_m > 0.0 {
            t_junctions_stitched =
                stitch_t_junctions(&nodes, &mut triangles, stitch_tolerance_used_m);
        }
    }

    let mut degenerate_removed = 0usize;
    if options.remove_degenerate {
        triangles.retain(|triangle| {
            let repeated = triangle[0] == triangle[1]
                || triangle[1] == triangle[2]
                || triangle[2] == triangle[0];
            let degenerate =
                repeated || triangle_area(&nodes, triangle) <= options.degenerate_area_m2;
            if degenerate {
                degenerate_removed += 1;
            }
            !degenerate
        });
    }

    let mut duplicates_removed = 0usize;
    if options.remove_duplicates {
        let mut seen: HashSet<[usize; 3]> = HashSet::with_capacity(triangles.len());
        triangles.retain(|triangle| {
            let mut key = *triangle;
            key.sort_unstable();
            if seen.insert(key) {
                true
            } else {
                duplicates_removed += 1;
                false
            }
        });
    }

    if triangles.is_empty() {
        return Err(CadImportError::InvalidGeometry(
            "repair removed every triangle".to_owned(),
        ));
    }

    // Drop unreferenced vertices and compact indices.
    let mut referenced = vec![false; nodes.len()];
    for triangle in &triangles {
        for &index in triangle {
            referenced[index] = true;
        }
    }
    let mut compact = vec![0usize; nodes.len()];
    let mut kept_nodes = Vec::with_capacity(nodes.len());
    for (index, point) in nodes.iter().enumerate() {
        if referenced[index] {
            compact[index] = kept_nodes.len();
            kept_nodes.push(*point);
        }
    }
    nodes = kept_nodes;
    for triangle in &mut triangles {
        for index in triangle.iter_mut() {
            *index = compact[*index];
        }
    }

    let mut triangles_flipped = 0usize;
    let mut orientation_conflicts = 0usize;
    if options.unify_orientation {
        let (flipped, conflicts) = unify_orientation(&mut triangles);
        triangles_flipped = flipped;
        orientation_conflicts = conflicts;
    }

    // Hole filling runs after orientation unification: the boundary
    // walk follows directed edges, which only form consistent cycles
    // once neighbouring windings agree.
    let mut holes_filled = 0usize;
    let mut hole_triangles_added = 0usize;
    let mut holes_unfilled = 0usize;
    if options.fill_holes {
        let filled = fill_boundary_loops(&nodes, &mut triangles, options.max_hole_edges);
        holes_filled = filled.0;
        hole_triangles_added = filled.1;
        holes_unfilled = filled.2;
    }

    let (_manifold, boundary_edges, nonmanifold_edges) = edge_counts(&triangles);
    let watertight = boundary_edges == 0 && nonmanifold_edges == 0;
    let mut globally_reoriented = false;
    let mut signed_volume_m3 = None;
    if watertight {
        let mut volume = signed_volume(&nodes, &triangles);
        if options.unify_orientation && volume < 0.0 {
            for triangle in &mut triangles {
                triangle.swap(1, 2);
            }
            globally_reoriented = true;
            volume = -volume;
        }
        signed_volume_m3 = Some(volume);
    }
    if options.require_watertight && !watertight {
        return Err(CadImportError::NotWatertight {
            boundary_edges,
            nonmanifold_edges,
        });
    }

    let self_intersecting_pairs = if options.detect_self_intersections {
        count_self_intersections(&nodes, &triangles)
    } else {
        0
    };
    if options.fail_on_self_intersection && self_intersecting_pairs > 0 {
        return Err(CadImportError::SelfIntersecting {
            pairs: self_intersecting_pairs,
        });
    }

    let (bounds_min_m, bounds_max_m) = bounds(&nodes);
    let report = RepairReport {
        vertices_before,
        vertices_after: nodes.len(),
        weld_tolerance_m: options.weld_tolerance_m,
        degenerate_removed,
        duplicates_removed,
        triangles_flipped,
        orientation_conflicts,
        globally_reoriented,
        signed_volume_m3,
        bounds_min_m,
        bounds_max_m,
        triangles_before,
        triangles_after: triangles.len(),
        t_junctions_stitched,
        stitch_tolerance_used_m,
        holes_filled,
        hole_triangles_added,
        holes_unfilled,
        self_intersecting_pairs,
    };
    Ok(RepairedSurface {
        nodes,
        triangles,
        report,
    })
}

fn signed_volume(nodes: &[Point], triangles: &[[usize; 3]]) -> f64 {
    let mut volume6 = 0.0f64;
    for triangle in triangles {
        let a = nodes[triangle[0]];
        let b = nodes[triangle[1]];
        let c = nodes[triangle[2]];
        volume6 += a.x * (b.y * c.z - b.z * c.y)
            + a.y * (b.z * c.x - b.x * c.z)
            + a.z * (b.x * c.y - b.y * c.x);
    }
    volume6 / 6.0
}

/// Merges vertices onto earlier representatives; returns representatives
/// plus the old-to-new index map.
fn weld_vertices(nodes: &[Point], tolerance_m: f64) -> (Vec<Point>, Vec<usize>) {
    let mut representatives: Vec<Point> = Vec::with_capacity(nodes.len());
    let mut remap = vec![0usize; nodes.len()];
    if tolerance_m == 0.0 {
        let mut exact: HashMap<(u64, u64, u64), usize> = HashMap::with_capacity(nodes.len());
        for (index, point) in nodes.iter().enumerate() {
            // `+ 0.0` collapses -0.0 onto 0.0 so bit keys agree.
            let key = (
                (point.x + 0.0).to_bits(),
                (point.y + 0.0).to_bits(),
                (point.z + 0.0).to_bits(),
            );
            let representative = *exact.entry(key).or_insert_with(|| {
                representatives.push(*point);
                representatives.len() - 1
            });
            remap[index] = representative;
        }
        return (representatives, remap);
    }
    let cell = tolerance_m;
    let cell_of = |point: &Point| -> (i64, i64, i64) {
        (
            (point.x / cell).floor() as i64,
            (point.y / cell).floor() as i64,
            (point.z / cell).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let tolerance2 = tolerance_m * tolerance_m;
    for (index, point) in nodes.iter().enumerate() {
        let (cx, cy, cz) = cell_of(point);
        let mut best: Option<usize> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(candidates) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &candidate in candidates {
                        let rep = representatives[candidate];
                        let dist2 = (rep.x - point.x).powi(2)
                            + (rep.y - point.y).powi(2)
                            + (rep.z - point.z).powi(2);
                        if dist2 <= tolerance2 {
                            best = Some(best.map_or(candidate, |current| current.min(candidate)));
                        }
                    }
                }
            }
        }
        let representative = match best {
            Some(candidate) => candidate,
            None => {
                let candidate = representatives.len();
                representatives.push(*point);
                grid.entry((cx, cy, cz)).or_default().push(candidate);
                candidate
            }
        };
        remap[index] = representative;
    }
    (representatives, remap)
}

/// Breadth-first winding unification across manifold edges.
///
/// Returns `(triangles_flipped, orientation_conflicts)`. A conflict is an
/// adjacency whose required flip contradicts an already-assigned flip
/// (a locally non-orientable or inconsistent neighbourhood); the first
/// assignment wins so the result stays deterministic.
fn unify_orientation(triangles: &mut [[usize; 3]]) -> (usize, usize) {
    // Undirected edge -> directed uses (triangle, from, to).
    type DirectedUse = (usize, usize, usize);
    let mut uses: HashMap<(usize, usize), Vec<DirectedUse>> = HashMap::new();
    for (triangle, vertices) in triangles.iter().enumerate() {
        for edge in 0..3 {
            let from = vertices[edge];
            let to = vertices[(edge + 1) % 3];
            let key = if from < to { (from, to) } else { (to, from) };
            uses.entry(key).or_default().push((triangle, from, to));
        }
    }
    // Adjacency: (neighbour, same_direction) over edges used exactly twice
    // by two different triangles.
    let mut adjacency: Vec<Vec<(usize, bool)>> = vec![Vec::new(); triangles.len()];
    for edge_uses in uses.values() {
        if edge_uses.len() != 2 || edge_uses[0].0 == edge_uses[1].0 {
            continue;
        }
        let same_direction = edge_uses[0].1 == edge_uses[1].1 && edge_uses[0].2 == edge_uses[1].2;
        adjacency[edge_uses[0].0].push((edge_uses[1].0, same_direction));
        adjacency[edge_uses[1].0].push((edge_uses[0].0, same_direction));
    }
    let mut flip: Vec<Option<bool>> = vec![None; triangles.len()];
    let mut conflicts = 0usize;
    for start in 0..triangles.len() {
        if flip[start].is_some() {
            continue;
        }
        flip[start] = Some(false);
        let mut stack = vec![start];
        while let Some(current) = stack.pop() {
            let current_flip = flip[current].unwrap_or(false);
            for &(neighbour, same_direction) in &adjacency[current] {
                // Consistent winding traverses a shared edge in opposite
                // directions, so equal directed edges demand opposite flips.
                let required = current_flip ^ same_direction;
                match flip[neighbour] {
                    None => {
                        flip[neighbour] = Some(required);
                        stack.push(neighbour);
                    }
                    Some(existing) if existing != required => conflicts += 1,
                    Some(_) => {}
                }
            }
        }
    }
    let mut flipped = 0usize;
    for (triangle, state) in triangles.iter_mut().zip(&flip) {
        if *state == Some(true) {
            triangle.swap(1, 2);
            flipped += 1;
        }
    }
    (flipped, conflicts)
}

impl ImportedSurface {
    /// Converts the imported surface to a mesher [`Mesh`].
    ///
    /// Every triangle becomes a surface element carrying marker `1`, the
    /// tag registered for the named selection at dimension 2, so
    /// `Mesh::cells_with_marker(1)` recovers the selection. The mesh
    /// dimension is 2 (its cells are triangles) while node coordinates
    /// keep their 3-D embedding, matching the house validator contract.
    #[must_use]
    pub fn to_mesh(&self) -> Mesh {
        let mut mesh = Mesh::new(2);
        for point in &self.nodes {
            mesh.add_node(*point);
        }
        for triangle in &self.triangles {
            mesh.add_element_with_marker(
                ElementType::Triangle,
                vec![triangle[0], triangle[1], triangle[2]],
                1,
            );
        }
        mesh.physical_groups.clone_from(&self.groups);
        mesh
    }
}

fn finish_import(
    nodes: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    selection_name: &str,
    defeature_op: DefeatureOp,
    defeature_area_m2: f64,
    repair: Option<RepairReport>,
    require_watertight: bool,
) -> Result<ImportedSurface, CadImportError> {
    if triangles.is_empty() {
        return Err(CadImportError::InvalidGeometry("no triangles".to_owned()));
    }
    for point in &nodes {
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            return Err(CadImportError::InvalidGeometry(
                "non-finite vertex".to_owned(),
            ));
        }
    }
    let mut groups = PhysicalGroupRegistry::default();
    groups
        .register(2, 1, selection_name.to_owned())
        .map_err(|error| CadImportError::InvalidSelection(error.to_string()))?;
    let mut kept = Vec::with_capacity(triangles.len());
    let mut defeatured = Vec::new();
    for (index, triangle) in triangles.iter().enumerate() {
        let area = triangle_area(&nodes, triangle);
        if area <= defeature_area_m2 {
            defeatured.push(DefeaturedFeature {
                triangle: index,
                area_m2: area,
                op: defeature_op,
            });
            if defeature_op == DefeatureOp::Remove {
                continue;
            }
        }
        kept.push(*triangle);
    }
    if kept.is_empty() {
        return Err(CadImportError::InvalidGeometry(
            "defeaturing removed every triangle".to_owned(),
        ));
    }
    let (manifold_edges, boundary_edges, nonmanifold_edges) = edge_counts(&kept);
    if require_watertight && (boundary_edges > 0 || nonmanifold_edges > 0) {
        return Err(CadImportError::NotWatertight {
            boundary_edges,
            nonmanifold_edges,
        });
    }
    let mut repair = repair.unwrap_or_else(|| RepairReport::untouched(&nodes));
    if boundary_edges > 0 || nonmanifold_edges > 0 {
        // Defeaturing can re-open a surface that repair had closed; the
        // volume of the final surface is then meaningless.
        repair.signed_volume_m3 = None;
    }
    let report = ImportReport {
        triangles_read: triangles.len(),
        triangles_kept: kept.len(),
        manifold_edges,
        boundary_edges,
        nonmanifold_edges,
        defeatured,
        repair,
    };
    Ok(ImportedSurface {
        nodes,
        triangles: kept,
        groups,
        report,
    })
}

fn triangle_area(nodes: &[Point], triangle: &[usize; 3]) -> f64 {
    let a = nodes[triangle[0]];
    let b = nodes[triangle[1]];
    let c = nodes[triangle[2]];
    let ux = b.x - a.x;
    let uy = b.y - a.y;
    let uz = b.z - a.z;
    let vx = c.x - a.x;
    let vy = c.y - a.y;
    let vz = c.z - a.z;
    let cx = uy * vz - uz * vy;
    let cy = uz * vx - ux * vz;
    let cz = ux * vy - uy * vx;
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

fn edge_counts(triangles: &[[usize; 3]]) -> (usize, usize, usize) {
    let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
    for triangle in triangles {
        for edge in 0..3 {
            let a = triangle[edge];
            let b = triangle[(edge + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut manifold = 0usize;
    let mut boundary = 0usize;
    let mut nonmanifold = 0usize;
    for count in counts.values() {
        match count {
            1 => boundary += 1,
            2 => manifold += 1,
            _ => nonmanifold += 1,
        }
    }
    (manifold, boundary, nonmanifold)
}

fn looks_like_obj(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(512)];
    let text = String::from_utf8_lossy(head);
    text.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("v ") || line.starts_with("f ")
    })
}

fn parse_obj(bytes: &[u8], scale: f64) -> Result<(Vec<Point>, Vec<[usize; 3]>), CadImportError> {
    let text = core::str::from_utf8(bytes)
        .map_err(|_| CadImportError::InvalidGeometry("OBJ payload is not UTF-8".to_owned()))?;
    let mut nodes: Vec<Point> = Vec::new();
    let mut triangles = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let fields: Vec<&str> = rest.split_whitespace().collect();
            if fields.len() < 3 {
                return Err(CadImportError::InvalidGeometry(
                    "OBJ vertex needs 3 fields".to_owned(),
                ));
            }
            let mut coords = [0.0f64; 3];
            for (slot, field) in coords.iter_mut().zip(fields.iter()) {
                *slot = field
                    .parse::<f64>()
                    .map_err(|_| CadImportError::InvalidGeometry("bad OBJ vertex".to_owned()))?
                    * scale;
            }
            nodes.push(Point {
                x: coords[0],
                y: coords[1],
                z: coords[2],
            });
        } else if let Some(rest) = line.strip_prefix("f ") {
            let fields: Vec<&str> = rest.split_whitespace().collect();
            if fields.len() < 3 {
                return Err(CadImportError::InvalidGeometry(
                    "OBJ face needs 3 fields".to_owned(),
                ));
            }
            let mut indices = Vec::with_capacity(fields.len());
            for field in fields {
                let head = field.split('/').next().unwrap_or_default();
                let raw = head
                    .parse::<i64>()
                    .map_err(|_| CadImportError::InvalidGeometry("bad OBJ index".to_owned()))?;
                let index = if raw > 0 {
                    (raw - 1) as usize
                } else if raw < 0 {
                    (nodes.len() as i64 + raw) as usize
                } else {
                    return Err(CadImportError::InvalidGeometry("OBJ index 0".to_owned()));
                };
                if index >= nodes.len() {
                    return Err(CadImportError::InvalidGeometry(
                        "OBJ index out of range".to_owned(),
                    ));
                }
                indices.push(index);
            }
            for fan in 1..indices.len() - 1 {
                triangles.push([indices[0], indices[fan], indices[fan + 1]]);
            }
        }
    }
    Ok((nodes, triangles))
}

fn parse_stl(bytes: &[u8], scale: f64) -> Result<(Vec<Point>, Vec<[usize; 3]>), CadImportError> {
    // Binary STL: 80-byte header, u32 count, then 50 bytes per facet.
    // The exact size equation decides: some CAD tools write binary files
    // whose header starts with `solid`, while an ASCII file would need
    // its bytes at offset 80 to coincidentally encode its own facet
    // count for the equation to hold.
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let expected_len = count.checked_mul(50).and_then(|n| n.checked_add(84));
        if count > 0 && expected_len == Some(bytes.len()) {
            let mut nodes = Vec::with_capacity(count * 3);
            let mut triangles = Vec::with_capacity(count);
            let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
            for facet in 0..count {
                let base = 84 + facet * 50 + 12;
                let mut tri = [0usize; 3];
                for (corner, slot) in tri.iter_mut().enumerate() {
                    let offset = base + corner * 12;
                    let mut coords = [0.0f64; 3];
                    for (axis, value) in coords.iter_mut().enumerate() {
                        let bits = u32::from_le_bytes([
                            bytes[offset + axis * 4],
                            bytes[offset + axis * 4 + 1],
                            bytes[offset + axis * 4 + 2],
                            bytes[offset + axis * 4 + 3],
                        ]);
                        *value = f64::from(f32::from_bits(bits)) * scale;
                    }
                    let key = (
                        coords[0].to_bits(),
                        coords[1].to_bits(),
                        coords[2].to_bits(),
                    );
                    let index = *weld.entry(key).or_insert_with(|| {
                        nodes.push(Point {
                            x: coords[0],
                            y: coords[1],
                            z: coords[2],
                        });
                        nodes.len() - 1
                    });
                    *slot = index;
                }
                triangles.push(tri);
            }
            return Ok((nodes, triangles));
        }
    }
    // ASCII STL fallback.
    let text = core::str::from_utf8(bytes).map_err(|_| CadImportError::UnrecognisedFormat)?;
    if !text.contains("facet") {
        return Err(CadImportError::UnrecognisedFormat);
    }
    let mut nodes: Vec<Point> = Vec::new();
    let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let mut triangles = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("vertex ") {
            let fields: Vec<&str> = rest.split_whitespace().collect();
            if fields.len() != 3 {
                return Err(CadImportError::InvalidGeometry("bad STL vertex".to_owned()));
            }
            let mut coords = [0.0f64; 3];
            for (slot, field) in coords.iter_mut().zip(fields.iter()) {
                *slot = field
                    .parse::<f64>()
                    .map_err(|_| CadImportError::InvalidGeometry("bad STL vertex".to_owned()))?
                    * scale;
            }
            let key = (
                coords[0].to_bits(),
                coords[1].to_bits(),
                coords[2].to_bits(),
            );
            let index = *weld.entry(key).or_insert_with(|| {
                nodes.push(Point {
                    x: coords[0],
                    y: coords[1],
                    z: coords[2],
                });
                nodes.len() - 1
            });
            current.push(index);
            if current.len() == 3 {
                triangles.push([current[0], current[1], current[2]]);
                current.clear();
            }
        }
    }
    if !current.is_empty() {
        return Err(CadImportError::InvalidGeometry(
            "ASCII STL ends inside a facet".to_owned(),
        ));
    }
    Ok((nodes, triangles))
}

// ---------------------------------------------------------------------------
// Repair stage helpers: T-junction stitching, hole filling, self-intersection
// ---------------------------------------------------------------------------

fn sub(a: Point, b: Point) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Splits triangles at vertices lying on their edges; returns stitches.
///
/// Candidates are collected once on the input mesh (sorted for
/// determinism), then applied edge by edge against the current
/// triangle list so a triangle with junctions on two edges is split
/// sequentially and stays conforming.
fn stitch_t_junctions(nodes: &[Point], triangles: &mut Vec<[usize; 3]>, tolerance_m: f64) -> usize {
    // Unique undirected edges of the input mesh.
    let mut edges: Vec<(usize, usize)> = Vec::new();
    {
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for triangle in triangles.iter() {
            for edge in 0..3 {
                let a = triangle[edge];
                let b = triangle[(edge + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                if seen.insert(key) {
                    edges.push(key);
                }
            }
        }
    }
    // Vertex grid for candidate lookup along each edge's AABB.
    let (min, max) = bounds(nodes);
    let diagonal = norm([max[0] - min[0], max[1] - min[1], max[2] - min[2]]);
    let cell = (diagonal / 256.0).max(tolerance_m);
    if cell <= 0.0 || !cell.is_finite() {
        return 0;
    }
    let cell_of = |point: &Point| -> (i64, i64, i64) {
        (
            ((point.x - min[0]) / cell).floor() as i64,
            ((point.y - min[1]) / cell).floor() as i64,
            ((point.z - min[2]) / cell).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (index, point) in nodes.iter().enumerate() {
        grid.entry(cell_of(point)).or_default().push(index);
    }

    // (a, b, vertex) with a < b, sorted by parameter along the edge.
    let mut stitches: Vec<(usize, usize, f64, usize)> = Vec::new();
    for &(a, b) in &edges {
        let pa = nodes[a];
        let pb = nodes[b];
        let ab = sub(pb, pa);
        let length2 = dot(ab, ab);
        if length2 <= 0.0 {
            continue;
        }
        let lo = cell_of(&Point {
            x: pa.x.min(pb.x) - tolerance_m,
            y: pa.y.min(pb.y) - tolerance_m,
            z: pa.z.min(pb.z) - tolerance_m,
        });
        let hi = cell_of(&Point {
            x: pa.x.max(pb.x) + tolerance_m,
            y: pa.y.max(pb.y) + tolerance_m,
            z: pa.z.max(pb.z) + tolerance_m,
        });
        let mut on_edge: Vec<(f64, usize)> = Vec::new();
        for cx in lo.0..=hi.0 {
            for cy in lo.1..=hi.1 {
                for cz in lo.2..=hi.2 {
                    let Some(candidates) = grid.get(&(cx, cy, cz)) else {
                        continue;
                    };
                    for &vertex in candidates {
                        if vertex == a || vertex == b {
                            continue;
                        }
                        let p = nodes[vertex];
                        let t = dot(sub(p, pa), ab) / length2;
                        if !(0.0..=1.0).contains(&t) {
                            continue;
                        }
                        let closest = [
                            pa.x + ab[0] * t - p.x,
                            pa.y + ab[1] * t - p.y,
                            pa.z + ab[2] * t - p.z,
                        ];
                        // Endpoints are welding's job, not stitching's.
                        if norm(closest) <= tolerance_m
                            && norm(sub(p, pa)) > tolerance_m
                            && norm(sub(p, pb)) > tolerance_m
                        {
                            on_edge.push((t, vertex));
                        }
                    }
                }
            }
        }
        on_edge.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        on_edge.dedup_by_key(|entry| entry.1);
        for (t, vertex) in on_edge {
            stitches.push((a, b, t, vertex));
        }
    }
    stitches.sort_by(|x, y| {
        x.0.cmp(&y.0)
            .then(x.1.cmp(&y.1))
            .then(x.2.total_cmp(&y.2))
            .then(x.3.cmp(&y.3))
    });

    // Group vertices per edge (already t-sorted) and split.
    let mut stitched = 0usize;
    let mut index = 0usize;
    while index < stitches.len() {
        let (a, b) = (stitches[index].0, stitches[index].1);
        let mut chain: Vec<usize> = vec![a];
        while index < stitches.len() && stitches[index].0 == a && stitches[index].1 == b {
            chain.push(stitches[index].3);
            index += 1;
        }
        chain.push(b);
        stitched += split_edge_chain(triangles, a, b, &chain);
    }
    stitched
}

/// Replaces every triangle using edge `a`-`b` by a fan through `chain`.
fn split_edge_chain(triangles: &mut Vec<[usize; 3]>, a: usize, b: usize, chain: &[usize]) -> usize {
    let mut kept = Vec::with_capacity(triangles.len());
    let mut added = 0usize;
    for triangle in triangles.drain(..) {
        // Locate the directed edge a->b or b->a in this triangle.
        let mut split: Option<(Vec<usize>, usize)> = None;
        for edge in 0..3 {
            let from = triangle[edge];
            let to = triangle[(edge + 1) % 3];
            let apex = triangle[(edge + 2) % 3];
            if from == a && to == b {
                split = Some((chain.to_vec(), apex));
                break;
            }
            if from == b && to == a {
                let mut reversed = chain.to_vec();
                reversed.reverse();
                split = Some((reversed, apex));
                break;
            }
        }
        match split {
            None => kept.push(triangle),
            Some((directed, apex)) => {
                for pair in directed.windows(2) {
                    kept.push([pair[0], pair[1], apex]);
                }
                added += 1;
            }
        }
    }
    *triangles = kept;
    added
}

/// Directed boundary edges `(from, to)` used by exactly one triangle.
fn boundary_directed_edges(triangles: &[[usize; 3]]) -> Vec<(usize, usize)> {
    let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
    for triangle in triangles {
        for edge in 0..3 {
            let a = triangle[edge];
            let b = triangle[(edge + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut directed = Vec::new();
    for triangle in triangles {
        for edge in 0..3 {
            let a = triangle[edge];
            let b = triangle[(edge + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            if counts[&key] == 1 {
                directed.push((a, b));
            }
        }
    }
    directed
}

/// Fills simple boundary loops; returns (filled, added, unfilled).
fn fill_boundary_loops(
    nodes: &[Point],
    triangles: &mut Vec<[usize; 3]>,
    max_hole_edges: usize,
) -> (usize, usize, usize) {
    let directed = boundary_directed_edges(triangles);
    if directed.is_empty() {
        return (0, 0, 0);
    }
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(from, to) in &directed {
        outgoing.entry(from).or_default().push(to);
    }
    let mut consumed: HashSet<(usize, usize)> = HashSet::new();
    let mut filled = 0usize;
    let mut added = 0usize;
    let mut unfilled = 0usize;
    for &(start_from, start_to) in &directed {
        if consumed.contains(&(start_from, start_to)) {
            continue;
        }
        // Walk the loop from this edge, consuming edges as we go. Any
        // branching or dead end makes the whole walk one unfilled loop.
        let mut loop_vertices = vec![start_from];
        let mut current = start_from;
        let mut valid = true;
        loop {
            let next = outgoing.get(&current).and_then(|targets| {
                targets
                    .iter()
                    .copied()
                    .find(|&to| !consumed.contains(&(current, to)))
            });
            let Some(next) = next else {
                valid = false;
                break;
            };
            consumed.insert((current, next));
            if next == start_from {
                break;
            }
            if outgoing
                .get(&current)
                .is_some_and(|targets| targets.len() > 1)
                || loop_vertices.contains(&next)
                || loop_vertices.len() > max_hole_edges.max(3)
            {
                valid = false;
            }
            loop_vertices.push(next);
            current = next;
            if loop_vertices.len() > directed.len() {
                valid = false;
                break;
            }
        }
        if !valid || loop_vertices.len() < 3 || loop_vertices.len() > max_hole_edges {
            unfilled += 1;
            continue;
        }
        // The fill must traverse every boundary edge opposite to the
        // existing triangle, so triangulate the reversed loop.
        let mut polygon: Vec<usize> = loop_vertices.iter().copied().rev().collect();
        polygon.rotate_left(1);
        match triangulate_loop_3d(nodes, &polygon) {
            Some(fill) => {
                added += fill.len();
                triangles.extend(fill);
                filled += 1;
            }
            None => unfilled += 1,
        }
    }
    (filled, added, unfilled)
}

/// Triangulates one simple (possibly non-planar) vertex loop by ear
/// clipping in its Newell plane. Returns `None` when the projection is
/// degenerate or no ear exists (self-intersecting loop).
pub(crate) fn triangulate_loop_3d(nodes: &[Point], polygon: &[usize]) -> Option<Vec<[usize; 3]>> {
    if polygon.len() < 3 {
        return None;
    }
    let mut normal = [0.0; 3];
    for i in 0..polygon.len() {
        let p = nodes[polygon[i]];
        let q = nodes[polygon[(i + 1) % polygon.len()]];
        normal[0] += (p.y - q.y) * (p.z + q.z);
        normal[1] += (p.z - q.z) * (p.x + q.x);
        normal[2] += (p.x - q.x) * (p.y + q.y);
    }
    let length = norm(normal);
    if length <= 0.0 || !length.is_finite() {
        return None;
    }
    let n = [normal[0] / length, normal[1] / length, normal[2] / length];
    let helper = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u_raw = cross(helper, n);
    let u_len = norm(u_raw);
    if u_len == 0.0 || !u_len.is_finite() {
        return None;
    }
    let u = [u_raw[0] / u_len, u_raw[1] / u_len, u_raw[2] / u_len];
    let v = cross(n, u);
    let origin = nodes[polygon[0]];
    let projected: Vec<[f64; 2]> = polygon
        .iter()
        .map(|&index| {
            let d = sub(nodes[index], origin);
            [dot(d, u), dot(d, v)]
        })
        .collect();
    let local = ear_clip_polygon(&projected)?;
    let mut out = Vec::with_capacity(local.len());
    for tri in local {
        let mapped = [polygon[tri[0]], polygon[tri[1]], polygon[tri[2]]];
        if triangle_area(nodes, &mapped) <= 0.0 {
            return None;
        }
        out.push(mapped);
    }
    Some(out)
}

/// Ear-clips one simple polygon; indices reference `points`.
///
/// Winding of the output matches the input winding. Returns `None`
/// for degenerate input (repeated points, zero area) or when no ear
/// can be found, which indicates a self-intersecting polygon.
pub(crate) fn ear_clip_polygon(points: &[[f64; 2]]) -> Option<Vec<[usize; 3]>> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    for i in 0..n {
        if points[i] == points[(i + 1) % n] {
            return None;
        }
        if !points[i][0].is_finite() || !points[i][1].is_finite() {
            return None;
        }
    }
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let signed_area2 = |order: &[usize]| -> f64 {
        let mut sum = 0.0;
        for i in 0..order.len() {
            let p = points[order[i]];
            let q = points[order[(i + 1) % order.len()]];
            sum += p[0] * q[1] - q[0] * p[1];
        }
        sum
    };
    let mut order: Vec<usize> = (0..n).collect();
    let area2 = signed_area2(&order);
    if area2 == 0.0 {
        return None;
    }
    let flipped = area2 < 0.0;
    if flipped {
        order.reverse();
    }

    // Remove collinear points first: they can never be ears, and a
    // chain of them (sampled arc points projected to a straight UV
    // edge) otherwise strands the clipper with a degenerate remnant.
    // They are reinserted below by splitting the triangle edge they
    // lie on, so shared boundary vertices stay conforming.
    let mut removed_collinear: Vec<usize> = Vec::new();
    let mut index = 0usize;
    while order.len() > 3 && index < order.len() {
        let m = order.len();
        let prev = points[order[(index + m - 1) % m]];
        let curr = points[order[index]];
        let next = points[order[(index + 1) % m]];
        let between = (curr[0] - prev[0]) * (curr[0] - next[0]) <= 0.0
            && (curr[1] - prev[1]) * (curr[1] - next[1]) <= 0.0;
        if cross2(prev, curr, next) == 0.0 && between {
            removed_collinear.push(order.remove(index));
        } else {
            index += 1;
        }
    }
    if order.len() < 3 {
        return None;
    }

    let point_in_triangle = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        cross2(a, b, p) > 0.0 && cross2(b, c, p) > 0.0 && cross2(c, a, p) > 0.0
    };
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    while order.len() > 3 {
        guard += 1;
        if guard > n * n + 16 {
            return None;
        }
        let m = order.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = order[(i + m - 1) % m];
            let curr = order[i];
            let next = order[(i + 1) % m];
            let (a, b, c) = (points[prev], points[curr], points[next]);
            if cross2(a, b, c) <= 0.0 {
                continue;
            }
            let contains = order.iter().any(|&other| {
                other != prev
                    && other != curr
                    && other != next
                    && point_in_triangle(points[other], a, b, c)
            });
            if contains {
                continue;
            }
            triangles.push([prev, curr, next]);
            order.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            return None;
        }
    }
    if cross2(points[order[0]], points[order[1]], points[order[2]]) <= 0.0 {
        return None;
    }
    triangles.push([order[0], order[1], order[2]]);

    // Reinsert collinear points by splitting the triangle edge each
    // one lies on. Every removed point lies on a boundary chain of
    // the reduced polygon, hence on exactly one output edge.
    for &point_index in removed_collinear.iter().rev() {
        let p = points[point_index];
        let mut split_done = false;
        for tri_slot in 0..triangles.len() {
            let tri = triangles[tri_slot];
            for edge in 0..3 {
                let (a, b, apex) = (tri[edge], tri[(edge + 1) % 3], tri[(edge + 2) % 3]);
                let (pa, pb) = (points[a], points[b]);
                if cross2(pa, pb, p) != 0.0 {
                    continue;
                }
                let between =
                    (p[0] - pa[0]) * (p[0] - pb[0]) < 0.0 || (p[1] - pa[1]) * (p[1] - pb[1]) < 0.0;
                if !between || p == pa || p == pb {
                    continue;
                }
                triangles[tri_slot] = [a, point_index, apex];
                triangles.push([point_index, b, apex]);
                split_done = true;
                break;
            }
            if split_done {
                break;
            }
        }
        if !split_done {
            return None;
        }
    }

    if flipped {
        for triangle in &mut triangles {
            triangle.swap(1, 2);
        }
    }
    Some(triangles)
}

/// Counts intersecting pairs of triangles that share no vertex.
fn count_self_intersections(nodes: &[Point], triangles: &[[usize; 3]]) -> usize {
    if triangles.len() < 2 {
        return 0;
    }
    let tri_bounds = |triangle: &[usize; 3]| -> ([f64; 3], [f64; 3]) {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &index in triangle {
            let p = nodes[index];
            for (axis, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
        (min, max)
    };
    let bounds_list: Vec<([f64; 3], [f64; 3])> = triangles.iter().map(tri_bounds).collect();
    let cell = bounds_list
        .iter()
        .map(|(min, max)| (0..3).map(|axis| max[axis] - min[axis]).fold(0.0, f64::max))
        .fold(0.0, f64::max);
    if cell <= 0.0 || !cell.is_finite() {
        return 0;
    }
    let (global_min, _global_max) = bounds(nodes);
    let cell_of =
        |value: f64, axis: usize| -> i64 { ((value - global_min[axis]) / cell).floor() as i64 };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (index, (min, max)) in bounds_list.iter().enumerate() {
        for cx in cell_of(min[0], 0)..=cell_of(max[0], 0) {
            for cy in cell_of(min[1], 1)..=cell_of(max[1], 1) {
                for cz in cell_of(min[2], 2)..=cell_of(max[2], 2) {
                    grid.entry((cx, cy, cz)).or_default().push(index);
                }
            }
        }
    }
    let mut pairs: HashSet<(usize, usize)> = HashSet::new();
    for members in grid.values() {
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                let (a, b) = (members[i].min(members[j]), members[i].max(members[j]));
                if a != b {
                    pairs.insert((a, b));
                }
            }
        }
    }
    let mut count = 0usize;
    for (i, j) in pairs {
        let (ta, tb) = (&triangles[i], &triangles[j]);
        if ta.iter().any(|vertex| tb.contains(vertex)) {
            continue;
        }
        let (min_a, max_a) = bounds_list[i];
        let (min_b, max_b) = bounds_list[j];
        if (0..3).any(|axis| max_a[axis] < min_b[axis] || max_b[axis] < min_a[axis]) {
            continue;
        }
        let pa = [nodes[ta[0]], nodes[ta[1]], nodes[ta[2]]];
        let pb = [nodes[tb[0]], nodes[tb[1]], nodes[tb[2]]];
        if triangles_intersect(pa, pb) {
            count += 1;
        }
    }
    count
}

/// Segment-versus-triangle test in both directions (Moeller).
fn triangles_intersect(a: [Point; 3], b: [Point; 3]) -> bool {
    fn segment_hits_triangle(p0: Point, p1: Point, tri: [Point; 3]) -> bool {
        let edge1 = sub(tri[1], tri[0]);
        let edge2 = sub(tri[2], tri[0]);
        let dir = sub(p1, p0);
        let pvec = cross(dir, edge2);
        let det = dot(edge1, pvec);
        if det.abs() < 1.0e-15 {
            return false;
        }
        let inv_det = 1.0 / det;
        let tvec = sub(p0, tri[0]);
        let u = dot(tvec, pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return false;
        }
        let qvec = cross(tvec, edge1);
        let v = dot(dir, qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return false;
        }
        let t = dot(edge2, qvec) * inv_det;
        (1.0e-12..=1.0 - 1.0e-12).contains(&t)
    }
    (0..3).any(|edge| segment_hits_triangle(a[edge], a[(edge + 1) % 3], b))
        || (0..3).any(|edge| segment_hits_triangle(b[edge], b[(edge + 1) % 3], a))
}

/// Controls for [`bisect_to_max_edge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshOptions {
    /// Longest allowed triangle edge after refinement, in metres.
    pub max_edge_length_m: f64,
    /// Hard cap on the refined triangle count; exceeding it is an
    /// error, never a silent truncation.
    pub max_triangles: usize,
}

impl Default for RemeshOptions {
    fn default() -> Self {
        Self {
            max_edge_length_m: 0.0,
            max_triangles: 2_000_000,
        }
    }
}

/// What [`bisect_to_max_edge`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshReport {
    /// Triangles before refinement.
    pub triangles_before: usize,
    /// Triangles after refinement.
    pub triangles_after: usize,
    /// Edge bisections performed.
    pub splits: usize,
    /// Longest edge after refinement, in metres.
    pub max_edge_after_m: f64,
}

/// A re-meshed triangulated surface plus its [`RemeshReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct RemeshedSurface {
    /// Vertex positions in metres (originals first, then midpoints).
    pub nodes: Vec<Point>,
    /// Triangle vertex indices into `nodes`.
    pub triangles: Vec<[usize; 3]>,
    /// Refinement evidence.
    pub report: RemeshReport,
}

/// Returns the longest triangle edge in metres (0 for an empty mesh).
#[must_use]
pub fn max_edge_length(nodes: &[Point], triangles: &[[usize; 3]]) -> f64 {
    let mut longest = 0.0f64;
    for triangle in triangles {
        for edge in 0..3 {
            let d = sub(nodes[triangle[(edge + 1) % 3]], nodes[triangle[edge]]);
            longest = longest.max(norm(d));
        }
    }
    longest
}

/// Refines a surface by conforming longest-edge bisection.
///
/// Every edge longer than `max_edge_length_m` is bisected; the
/// neighbour across a bisected edge is split through the same
/// midpoint in the same step, so the result has no hanging vertices
/// and preserves watertightness and winding. Midpoints lie on the
/// original facets (linear subdivision): curved CAD surfaces keep
/// their faceted approximation, just denser.
///
/// # Errors
///
/// Returns [`CadImportError`] for invalid options, out-of-range
/// indices, or when refinement would exceed `max_triangles`.
pub fn bisect_to_max_edge(
    mut nodes: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    options: &RemeshOptions,
) -> Result<RemeshedSurface, CadImportError> {
    if !options.max_edge_length_m.is_finite() || options.max_edge_length_m <= 0.0 {
        return Err(CadImportError::InvalidRepairOption(format!(
            "max edge length must be finite and positive, got {}",
            options.max_edge_length_m
        )));
    }
    if options.max_triangles == 0 {
        return Err(CadImportError::InvalidRepairOption(
            "max triangles must be positive".to_owned(),
        ));
    }
    if triangles.iter().flatten().any(|&i| i >= nodes.len()) {
        return Err(CadImportError::InvalidGeometry(
            "triangle index out of range".to_owned(),
        ));
    }
    let triangles_before = triangles.len();
    let limit2 = options.max_edge_length_m * options.max_edge_length_m;

    let edge_key = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
    let mut tris: Vec<Option<[usize; 3]>> = triangles.into_iter().map(Some).collect();
    let mut edge_to_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut midpoints: HashMap<(usize, usize), usize> = HashMap::new();
    let register = |edge_to_tris: &mut HashMap<(usize, usize), Vec<usize>>,
                    tri_index: usize,
                    tri: [usize; 3]| {
        for edge in 0..3 {
            edge_to_tris
                .entry(edge_key(tri[edge], tri[(edge + 1) % 3]))
                .or_default()
                .push(tri_index);
        }
    };
    for (index, tri) in tris.iter().enumerate() {
        if let Some(tri) = tri {
            register(&mut edge_to_tris, index, *tri);
        }
    }
    let longest_edge = |nodes: &[Point], tri: &[usize; 3]| -> (usize, usize, f64) {
        let mut best = (tri[0], tri[1], -1.0f64);
        for edge in 0..3 {
            let (a, b) = (tri[edge], tri[(edge + 1) % 3]);
            let len2 = dot(sub(nodes[b], nodes[a]), sub(nodes[b], nodes[a]));
            if len2 > best.2 {
                best = (a, b, len2);
            }
        }
        best
    };

    // Rivara longest-edge propagation: before bisecting a triangle,
    // follow the path of neighbours across longest edges until the
    // terminal edge is the longest edge of both adjacent triangles
    // (or a boundary). Bisecting only terminal edges is what makes
    // longest-edge bisection terminate with bounded element quality;
    // splitting arbitrary shared edges can refine forever along a
    // diagonal. Neighbour lookup validates liveness because the edge
    // map keeps stale entries for split triangles.
    let live_users = |edge_to_tris: &HashMap<(usize, usize), Vec<usize>>,
                      tris: &[Option<[usize; 3]>],
                      key: (usize, usize)|
     -> Vec<usize> {
        edge_to_tris
            .get(&key)
            .map(|users| {
                users
                    .iter()
                    .copied()
                    .filter(|&user| {
                        tris.get(user)
                            .copied()
                            .flatten()
                            .is_some_and(|tri| tri.contains(&key.0) && tri.contains(&key.1))
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut queue: Vec<usize> = (0..tris.len()).collect();
    let mut splits = 0usize;
    let mut live = triangles_before;
    while let Some(start) = queue.pop() {
        // Follow the propagation path to its terminal triangle.
        let mut current = start;
        let terminal = loop {
            let Some(tri) = tris.get(current).copied().flatten() else {
                break None;
            };
            let (a, b, len2) = longest_edge(&nodes, &tri);
            if len2 <= limit2 {
                break None;
            }
            let key = edge_key(a, b);
            let users = live_users(&edge_to_tris, &tris, key);
            let neighbor = users.iter().copied().find(|&user| user != current);
            match neighbor {
                Some(other) => {
                    let Some(other_tri) = tris.get(other).copied().flatten() else {
                        break Some((current, a, b));
                    };
                    let (oa, ob, _) = longest_edge(&nodes, &other_tri);
                    if edge_key(oa, ob) == key {
                        break Some((current, a, b));
                    }
                    current = other;
                }
                None => break Some((current, a, b)),
            }
        };
        let Some((_, a, b)) = terminal else {
            continue;
        };
        if live + 2 > options.max_triangles {
            return Err(CadImportError::InvalidGeometry(format!(
                "remeshing to {} m would exceed the {} triangle cap",
                options.max_edge_length_m, options.max_triangles
            )));
        }
        let key = edge_key(a, b);
        let midpoint = *midpoints.entry(key).or_insert_with(|| {
            let (pa, pb) = (nodes[a], nodes[b]);
            nodes.push(Point {
                x: 0.5 * (pa.x + pb.x),
                y: 0.5 * (pa.y + pb.y),
                z: 0.5 * (pa.z + pb.z),
            });
            nodes.len() - 1
        });
        let users = live_users(&edge_to_tris, &tris, key);
        edge_to_tris.remove(&key);
        let mut children: Vec<[usize; 3]> = Vec::new();
        for user in users {
            let Some(old) = tris.get(user).copied().flatten() else {
                continue;
            };
            let Some(apex) = old.iter().copied().find(|&v| v != a && v != b) else {
                continue;
            };
            let directed = if old[(old.iter().position(|&v| v == a).unwrap_or(0) + 1) % 3] == b {
                [[a, midpoint, apex], [midpoint, b, apex]]
            } else {
                [[b, midpoint, apex], [midpoint, a, apex]]
            };
            tris[user] = None;
            live -= 1;
            children.extend(directed);
        }
        splits += 1;
        for child in children {
            let child_index = tris.len();
            tris.push(Some(child));
            register(&mut edge_to_tris, child_index, child);
            live += 1;
            queue.push(child_index);
        }
        // The propagation path may have left the queued starting
        // triangle still violating; re-queue it when it survived.
        if tris
            .get(start)
            .copied()
            .flatten()
            .is_some_and(|tri| longest_edge(&nodes, &tri).2 > limit2)
        {
            queue.push(start);
        }
    }

    let triangles: Vec<[usize; 3]> = tris.into_iter().flatten().collect();
    let report = RemeshReport {
        triangles_before,
        triangles_after: triangles.len(),
        splits,
        max_edge_after_m: max_edge_length(&nodes, &triangles),
    };
    Ok(RemeshedSurface {
        nodes,
        triangles,
        report,
    })
}

/// Splits triangles along listed edges at caller-supplied new points.
///
/// Each entry is `(a, b, position)` for an existing undirected edge;
/// the point is appended to `nodes` and every triangle using the edge
/// is fanned through the inserted vertices (sorted by projection), so
/// the mesh stays conforming. Entries whose edge no longer exists are
/// skipped. Returns the number of points actually inserted. Used to
/// make baffle triangulation conform to driver disk boundaries.
pub fn split_edges_with_new_points(
    nodes: &mut Vec<Point>,
    triangles: &mut Vec<[usize; 3]>,
    splits: &[(usize, usize, [f64; 3])],
) -> usize {
    let mut by_edge: HashMap<(usize, usize), Vec<(f64, [f64; 3])>> = HashMap::new();
    for &(a, b, position) in splits {
        if a >= nodes.len() || b >= nodes.len() || a == b {
            continue;
        }
        let (pa, pb) = (nodes[a], nodes[b]);
        let ab = sub(pb, pa);
        let len2 = dot(ab, ab);
        if len2 <= 0.0 {
            continue;
        }
        let t = ((position[0] - pa.x) * ab[0]
            + (position[1] - pa.y) * ab[1]
            + (position[2] - pa.z) * ab[2])
            / len2;
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        // Parameterise from the smaller endpoint for stable ordering.
        let t_from_key = if a < b { t } else { 1.0 - t };
        by_edge.entry(key).or_default().push((t_from_key, position));
    }
    let mut keys: Vec<(usize, usize)> = by_edge.keys().copied().collect();
    keys.sort_unstable();
    let mut inserted = 0usize;
    for key in keys {
        let Some(mut points) = by_edge.remove(&key) else {
            continue;
        };
        points.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut chain = vec![key.0];
        for (_, position) in points {
            // Skip duplicates of the previous chain vertex.
            let last = nodes[chain[chain.len() - 1]];
            if (last.x - position[0]).abs() < 1.0e-15
                && (last.y - position[1]).abs() < 1.0e-15
                && (last.z - position[2]).abs() < 1.0e-15
            {
                continue;
            }
            nodes.push(Point {
                x: position[0],
                y: position[1],
                z: position[2],
            });
            chain.push(nodes.len() - 1);
            inserted += 1;
        }
        if chain.len() < 2 {
            continue;
        }
        chain.push(key.1);
        split_edge_chain(triangles, key.0, key.1, &chain);
    }
    inserted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tetra_obj() -> Vec<u8> {
        "v 0 0 0\nv 1000 0 0\nv 0 1000 0\nv 0 0 1000\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
            .as_bytes()
            .to_vec()
    }

    #[test]
    fn obj_import_scales_and_is_watertight() {
        let surface = import_surface(&tetra_obj(), "basket", 0.001, DefeatureOp::Flag, 0.0)
            .expect("tetrahedron imports");
        assert_eq!(surface.report.triangles_kept, 4);
        assert!(surface.report.is_watertight());
        assert!(surface.groups.by_name(2, "basket").is_some());
        assert!((surface.nodes[1].x - 1.0).abs() < 1e-12);
    }

    #[test]
    fn defeature_remove_drops_small_triangles() {
        let bytes =
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 0\nv 0.001 0 0\nv 0 0.001 0\nf 1 2 3\nf 4 5 6\n"
                .as_bytes()
                .to_vec();
        let surface = import_surface(&bytes, "part", 1.0, DefeatureOp::Remove, 0.01)
            .expect("import succeeds");
        assert_eq!(surface.report.triangles_read, 2);
        assert_eq!(surface.report.triangles_kept, 1);
        assert_eq!(surface.report.defeatured.len(), 1);
    }

    #[test]
    fn invalid_scale_fails_closed() {
        assert!(matches!(
            import_surface(&tetra_obj(), "x", 0.0, DefeatureOp::Flag, 0.0),
            Err(CadImportError::InvalidUnitScale(_))
        ));
        assert!(matches!(
            import_surface(b"junk", "x", 1.0, DefeatureOp::Flag, 0.0),
            Err(CadImportError::UnrecognisedFormat)
        ));
    }

    fn binary_stl(triangles: &[[[f32; 3]; 3]]) -> Vec<u8> {
        let mut bytes = vec![0u8; 80];
        bytes.extend_from_slice(&(triangles.len() as u32).to_le_bytes());
        for triangle in triangles {
            bytes.extend_from_slice(&[0u8; 12]);
            for vertex in triangle {
                for coord in vertex {
                    bytes.extend_from_slice(&coord.to_le_bytes());
                }
            }
            bytes.extend_from_slice(&0u16.to_le_bytes());
        }
        bytes
    }

    /// Outward-wound unit tetrahedron as an unshared triangle soup.
    fn tetra_soup() -> Vec<[[f32; 3]; 3]> {
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.0, 0.0, 1.0];
        vec![[a, c, b], [a, b, d], [b, c, d], [c, a, d]]
    }

    #[test]
    fn binary_stl_imports_and_is_watertight() {
        let bytes = binary_stl(&tetra_soup());
        let surface =
            import_surface(&bytes, "tetra", 1.0, DefeatureOp::Flag, 0.0).expect("binary STL");
        assert_eq!(surface.report.triangles_kept, 4);
        assert!(surface.report.is_watertight());
        assert_eq!(surface.nodes.len(), 4);
    }

    #[test]
    fn repair_dedups_and_globally_reorients_inward_surface() {
        let mut soup: Vec<[[f32; 3]; 3]> = tetra_soup()
            .iter()
            .map(|triangle| [triangle[0], triangle[2], triangle[1]])
            .collect();
        soup.push(soup[0]);
        let bytes = binary_stl(&soup);
        let options = RepairOptions {
            require_watertight: true,
            ..RepairOptions::default()
        };
        let surface =
            import_surface_with_repair(&bytes, "tetra", 1.0, &options, DefeatureOp::Flag, 0.0)
                .expect("repaired tetrahedron imports");
        assert_eq!(surface.triangles.len(), 4);
        assert_eq!(surface.nodes.len(), 4);
        assert_eq!(surface.report.repair.duplicates_removed, 1);
        assert!(surface.report.repair.globally_reoriented);
        let volume = surface
            .report
            .repair
            .signed_volume_m3
            .expect("watertight volume");
        assert!((volume - 1.0 / 6.0).abs() < 1e-12, "volume {volume}");
    }

    #[test]
    fn repair_flips_single_inconsistent_face() {
        let mut soup = tetra_soup();
        soup[2] = [soup[2][0], soup[2][2], soup[2][1]];
        let bytes = binary_stl(&soup);
        let options = RepairOptions {
            require_watertight: true,
            ..RepairOptions::default()
        };
        let surface =
            import_surface_with_repair(&bytes, "tetra", 1.0, &options, DefeatureOp::Flag, 0.0)
                .expect("repaired tetrahedron imports");
        assert_eq!(surface.report.repair.triangles_flipped, 1);
        assert!(!surface.report.repair.globally_reoriented);
        let volume = surface
            .report
            .repair
            .signed_volume_m3
            .expect("watertight volume");
        assert!((volume - 1.0 / 6.0).abs() < 1e-12, "volume {volume}");
    }

    #[test]
    fn weld_tolerance_merges_offset_duplicate_vertex() {
        // Two triangles forming a square, but the shared vertex appears
        // twice, offset by 0.4 mm in x.
        let bytes = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0.0004 0 0\nv 1 1 0\nv 0 1 0\n\
                     f 1 2 3\nf 4 5 6\n"
            .as_bytes()
            .to_vec();
        let unwelded = import_surface(&bytes, "quad", 1.0, DefeatureOp::Flag, 0.0)
            .expect("plain import succeeds");
        assert_eq!(unwelded.report.manifold_edges, 0);
        let options = RepairOptions {
            weld_tolerance_m: 1.0e-3,
            ..RepairOptions::default()
        };
        let welded =
            import_surface_with_repair(&bytes, "quad", 1.0, &options, DefeatureOp::Flag, 0.0)
                .expect("repaired import succeeds");
        assert_eq!(welded.report.manifold_edges, 1);
        assert_eq!(welded.report.boundary_edges, 4);
        assert_eq!(welded.nodes.len(), 4);
        assert_eq!(welded.report.repair.vertices_before, 6);
    }

    #[test]
    fn require_watertight_rejects_open_surface() {
        let bytes = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".as_bytes().to_vec();
        let options = RepairOptions {
            require_watertight: true,
            ..RepairOptions::default()
        };
        assert!(matches!(
            import_surface_with_repair(&bytes, "open", 1.0, &options, DefeatureOp::Flag, 0.0),
            Err(CadImportError::NotWatertight {
                boundary_edges: 3,
                nonmanifold_edges: 0
            })
        ));
    }

    #[test]
    fn step_payload_without_geometry_fails_closed() {
        let bytes = b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nENDSEC;";
        assert!(import_surface(bytes, "part", 1.0, DefeatureOp::Flag, 0.0).is_err());
    }

    #[test]
    fn stitch_t_junctions_makes_nonconforming_sheet_manifold() {
        // Left quad shares its full right edge with two right quads
        // meeting at a midpoint vertex the left side does not know.
        let bytes = "v 0 0 0\nv 0.5 0 0\nv 0.5 1 0\nv 0 1 0\n\
                     v 1 0 0\nv 1 0.5 0\nv 0.5 0.5 0\nv 1 1 0\n\
                     f 1 2 3\nf 1 3 4\nf 2 5 6\nf 2 6 7\nf 7 6 8\nf 7 8 3\n"
            .as_bytes()
            .to_vec();
        let plain = import_surface(&bytes, "sheet", 1.0, DefeatureOp::Flag, 0.0)
            .expect("plain import succeeds");
        assert!(
            plain.report.boundary_edges > 6,
            "T-junction edges are boundary before stitching"
        );
        let options = RepairOptions::default();
        let stitched =
            import_surface_with_repair(&bytes, "sheet", 1.0, &options, DefeatureOp::Flag, 0.0)
                .expect("stitched import succeeds");
        assert_eq!(stitched.report.repair.t_junctions_stitched, 1);
        // Perimeter of the combined sheet: 2 bottom + 2 top + 2 right + 1 left segments.
        assert_eq!(stitched.report.boundary_edges, 7);
        assert_eq!(stitched.report.nonmanifold_edges, 0);
    }

    #[test]
    fn hole_filling_closes_missing_tetrahedron_face() {
        let bytes = "v 0 0 0\nv 1000 0 0\nv 0 1000 0\nv 0 0 1000\n\
                     f 1 3 2\nf 1 2 4\nf 2 3 4\n"
            .as_bytes()
            .to_vec();
        let options = RepairOptions {
            fill_holes: true,
            require_watertight: true,
            ..RepairOptions::default()
        };
        let surface =
            import_surface_with_repair(&bytes, "tetra", 0.001, &options, DefeatureOp::Flag, 0.0)
                .expect("filled tetrahedron imports");
        assert_eq!(surface.report.repair.holes_filled, 1);
        assert_eq!(surface.report.repair.hole_triangles_added, 1);
        assert!(surface.report.is_watertight());
        let volume = surface.report.repair.signed_volume_m3.expect("volume");
        assert!((volume - 1.0 / 6.0).abs() < 1e-9, "volume {volume}");
    }

    #[test]
    fn hole_filling_respects_size_cap() {
        let bytes = "v 0 0 0\nv 1000 0 0\nv 0 1000 0\nv 0 0 1000\n\
                     f 1 3 2\nf 1 2 4\nf 2 3 4\n"
            .as_bytes()
            .to_vec();
        let options = RepairOptions {
            fill_holes: true,
            max_hole_edges: 2,
            require_watertight: true,
            ..RepairOptions::default()
        };
        assert!(matches!(
            import_surface_with_repair(&bytes, "tetra", 0.001, &options, DefeatureOp::Flag, 0.0),
            Err(CadImportError::NotWatertight { .. })
        ));
    }

    #[test]
    fn self_intersection_is_counted_and_can_fail_closed() {
        // A vertical triangle piercing a horizontal one.
        let bytes = "v 0 0 0\nv 2 0 0\nv 0 2 0\nv 0.4 0.4 -1\nv 0.4 0.4 1\nv 1.4 -0.6 0\n\
                     f 1 2 3\nf 4 5 6\n"
            .as_bytes()
            .to_vec();
        let counted = import_surface_with_repair(
            &bytes,
            "crossing",
            1.0,
            &RepairOptions::default(),
            DefeatureOp::Flag,
            0.0,
        )
        .expect("counting import succeeds");
        assert_eq!(counted.report.repair.self_intersecting_pairs, 1);
        let strict = RepairOptions {
            fail_on_self_intersection: true,
            ..RepairOptions::default()
        };
        assert!(matches!(
            import_surface_with_repair(&bytes, "crossing", 1.0, &strict, DefeatureOp::Flag, 0.0),
            Err(CadImportError::SelfIntersecting { pairs: 1 })
        ));
    }

    #[test]
    fn remesh_bisects_to_max_edge_and_preserves_area() {
        let nodes = vec![
            Point {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 1.0,
                y: 1.0,
                z: 0.0,
            },
            Point {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let options = RemeshOptions {
            max_edge_length_m: 0.3,
            max_triangles: 10_000,
        };
        let refined = bisect_to_max_edge(nodes, triangles, &options).expect("remesh succeeds");
        assert!(refined.report.max_edge_after_m <= 0.3 * (1.0 + 1e-12));
        assert!(refined.report.triangles_after > refined.report.triangles_before);
        let area: f64 = refined
            .triangles
            .iter()
            .map(|tri| triangle_area(&refined.nodes, tri))
            .sum();
        assert!((area - 1.0).abs() < 1e-12, "area {area}");
        let (_manifold, _boundary, nonmanifold) = edge_counts(&refined.triangles);
        assert_eq!(nonmanifold, 0);
    }

    #[test]
    fn remesh_preserves_watertight_volume() {
        let surface = import_surface(&tetra_obj(), "tetra", 0.001, DefeatureOp::Flag, 0.0)
            .expect("tetra imports");
        let options = RemeshOptions {
            max_edge_length_m: 0.2,
            max_triangles: 100_000,
        };
        let refined =
            bisect_to_max_edge(surface.nodes.clone(), surface.triangles.clone(), &options)
                .expect("remesh succeeds");
        let (_manifold, boundary, nonmanifold) = edge_counts(&refined.triangles);
        assert_eq!((boundary, nonmanifold), (0, 0));
        let volume = signed_volume(&refined.nodes, &refined.triangles);
        assert!((volume - 1.0 / 6.0).abs() < 1e-9, "volume {volume}");
        assert!(refined.report.max_edge_after_m <= 0.2 * (1.0 + 1e-12));
    }

    #[test]
    fn remesh_cap_fails_closed() {
        let nodes = vec![
            Point {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ];
        let options = RemeshOptions {
            max_edge_length_m: 0.001,
            max_triangles: 10,
        };
        assert!(bisect_to_max_edge(nodes, vec![[0, 1, 2]], &options).is_err());
    }

    #[test]
    fn split_edges_with_new_points_stays_conforming() {
        let mut nodes = vec![
            Point {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Point {
                x: 1.0,
                y: 1.0,
                z: 0.0,
            },
            Point {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ];
        let mut triangles = vec![[0, 1, 2], [0, 2, 3]];
        // Split the shared diagonal at its midpoint.
        let inserted =
            split_edges_with_new_points(&mut nodes, &mut triangles, &[(0, 2, [0.5, 0.5, 0.0])]);
        assert_eq!(inserted, 1);
        assert_eq!(triangles.len(), 4);
        let (manifold, boundary, nonmanifold) = edge_counts(&triangles);
        assert_eq!(nonmanifold, 0);
        assert_eq!(boundary, 4);
        assert!(manifold >= 4);
    }

    #[test]
    fn to_mesh_carries_selection_marker_and_validates() {
        let surface = import_surface(&tetra_obj(), "basket", 0.001, DefeatureOp::Flag, 0.0)
            .expect("tetrahedron imports");
        let mesh = surface.to_mesh();
        assert_eq!(mesh.dimension, 2);
        assert_eq!(mesh.cells_with_marker(1).count(), 4);
        assert!(mesh.physical_groups.by_name(2, "basket").is_some());
        mesh.validate_connectivity()
            .expect("converted mesh connectivity is valid");
        mesh.validate_physical_groups()
            .expect("converted mesh groups are valid");
    }
}
