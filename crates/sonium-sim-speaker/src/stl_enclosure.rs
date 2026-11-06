//! Imported CAD enclosure surfaces for the speaker BEM pipeline.
//!
//! This is the geometry-import half of the interchange workflow: a
//! customer CAD surface (STL, OBJ, or single-solid STEP within the
//! supported subset of [`sonium_mesher::mesh::step`]) is unit-scaled,
//! repaired, required to be watertight, re-meshed to the simulation's
//! target edge length, made to conform to the driver disk boundaries,
//! and tagged into a [`SpeakerMesh`] the existing solver consumes
//! unchanged. STEP length units are checked against the explicit
//! caller scale inside the mesher import; no unit is guessed.
//!
//! Frame contract. The solver works in the speaker frame (`x` right,
//! `y` up, `z` forward). CAD authored in another orientation is
//! brought into that frame with an explicit
//! [`StlEnclosureOptions::frame`] rigid transform (see
//! [`EnclosureFrame::from_baffle_axes`]); identity is the default, so
//! an undeclared import is used exactly as authored.
//!
//! Driver apertures. A triangle belongs to a driver when its centroid
//! lies in the baffle plane (within `baffle_tolerance_m` of
//! `baffle_z_m`) and inside that driver's disk. Before tagging, the
//! re-meshed baffle is split along the disk circles, so tagged area
//! tracks the true disk area instead of the tessellation staircase.
//! The piston boundary condition projects velocity onto `+z`, so
//! aperture triangles must face forward within
//! `min_aperture_normal_z`: a baffle that is planar in CAD but tilted
//! is handled by the frame transform; a genuinely non-planar baffle
//! is rejected instead of being solved with the wrong piston model.
//!
//! The mesher path is not bypassed: the repaired/re-meshed surface is
//! converted through
//! [`sonium_mesher::mesh::cad_import::ImportedSurface::to_mesh`] and
//! connectivity-validated as a mesher [`sonium_mesher::mesh::Mesh`]
//! before tagging.

// Rust guideline compliant 2026-02-21

use std::fmt;
use std::path::Path;

use sonium_mesher::mesh::cad_import::{
    CadImportError, DefeatureOp, ImportReport, ImportedSurface, RemeshOptions, RemeshReport,
    RepairOptions, bisect_to_max_edge, import_surface_with_repair, max_edge_length,
    split_edges_with_new_points,
};
use sonium_mesher::mesh::types::Point as MeshPoint;

use crate::mesh_gen::{MeshRegion, SpeakerMesh};
use crate::model::LoudspeakerModel;

/// Default minimum forward component of an aperture triangle normal.
///
/// The piston boundary condition moves along `+z`; a triangle tilted
/// more than about 26 degrees from the baffle plane is not a piston
/// facet under that model.
const DEFAULT_MIN_APERTURE_NORMAL_Z: f64 = 0.9;

/// Rigid transform from CAD coordinates into the speaker frame.
///
/// Row `i` of `rotation_rows` is speaker axis `i` (`x` right, `y` up,
/// `z` forward) expressed in CAD coordinates, so a CAD point `p` maps
/// to `rotation_rows[i] . p + translation_m[i]` per component. The
/// rotation must be orthonormal with determinant `+1` (validated on
/// import); reflections are rejected because they would invert the
/// repaired outward orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnclosureFrame {
    /// Speaker axes expressed in CAD coordinates, by row.
    pub rotation_rows: [[f64; 3]; 3],
    /// Translation applied after rotation, in metres.
    pub translation_m: [f64; 3],
}

impl EnclosureFrame {
    /// The identity transform (CAD already in the speaker frame).
    pub const IDENTITY: Self = Self {
        rotation_rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation_m: [0.0; 3],
    };

    /// Builds the frame whose speaker `z` is the CAD baffle `normal`
    /// and whose speaker `y` is as close as possible to CAD `up`.
    ///
    /// # Errors
    ///
    /// Returns an error string for zero, non-finite, or
    /// (near-)parallel axes.
    pub fn from_baffle_axes(normal: [f64; 3], up: [f64; 3]) -> Result<Self, String> {
        fn normalize(v: [f64; 3], what: &str) -> Result<[f64; 3], String> {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len <= 0.0 || !len.is_finite() {
                return Err(format!("{what} axis must be finite and non-zero"));
            }
            Ok([v[0] / len, v[1] / len, v[2] / len])
        }
        let z = normalize(normal, "baffle normal")?;
        let up = normalize(up, "baffle up")?;
        let proj = up[0] * z[0] + up[1] * z[1] + up[2] * z[2];
        let y = normalize(
            [
                up[0] - proj * z[0],
                up[1] - proj * z[1],
                up[2] - proj * z[2],
            ],
            "baffle up (parallel to the normal?)",
        )?;
        let x = [
            y[1] * z[2] - y[2] * z[1],
            y[2] * z[0] - y[0] * z[2],
            y[0] * z[1] - y[1] * z[0],
        ];
        Ok(Self {
            rotation_rows: [x, y, z],
            translation_m: [0.0; 3],
        })
    }

    fn validate(&self) -> Result<(), String> {
        for row in &self.rotation_rows {
            if row.iter().any(|v| !v.is_finite()) {
                return Err("frame rotation must be finite".to_owned());
            }
        }
        if self.translation_m.iter().any(|v| !v.is_finite()) {
            return Err("frame translation must be finite".to_owned());
        }
        let r = &self.rotation_rows;
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > 1.0e-6 {
                    return Err("frame rotation rows must be orthonormal".to_owned());
                }
            }
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        if (det - 1.0).abs() > 1.0e-6 {
            return Err(format!(
                "frame rotation determinant must be +1 (no reflection), got {det}"
            ));
        }
        Ok(())
    }

    fn apply(&self, point: MeshPoint) -> MeshPoint {
        let p = [point.x, point.y, point.z];
        let mut out = [0.0; 3];
        for (i, value) in out.iter_mut().enumerate() {
            *value = self.rotation_rows[i][0] * p[0]
                + self.rotation_rows[i][1] * p[1]
                + self.rotation_rows[i][2] * p[2]
                + self.translation_m[i];
        }
        MeshPoint {
            x: out[0],
            y: out[1],
            z: out[2],
        }
    }

    fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }
}

impl Default for EnclosureFrame {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// What an extra baffle disk tags its triangles as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaffleDiskKind {
    /// Waveguide mouth surface (material admittance region).
    Waveguide,
    /// Bass-reflex port aperture (piston boundary condition).
    Port,
}

/// An extra named disk on the baffle plane, in speaker-frame metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaffleDisk {
    /// Disk centre in the baffle plane (`x`, `y`).
    pub center_xy_m: [f64; 2],
    /// Disk radius in metres.
    pub radius_m: f64,
    /// Region the disk's triangles are tagged with.
    pub kind: BaffleDiskKind,
}

/// Errors returned by CAD enclosure import.
#[derive(Debug)]
pub enum StlEnclosureError {
    /// The mesher import or repair stage rejected the surface.
    Import(CadImportError),
    /// Reading the enclosure file failed.
    Io(std::io::Error),
    /// An option or model value failed validation.
    InvalidInput(String),
    /// A driver disk tagged too few baffle triangles.
    ApertureTooCoarse {
        /// Stable driver index in [`LoudspeakerModel::drivers`] order.
        driver: usize,
        /// Triangles tagged for the driver.
        triangles: usize,
        /// Minimum required by the caller.
        minimum: usize,
    },
    /// One baffle triangle falls inside two driver disks.
    OverlappingApertures {
        /// Triangle index in the imported ordering.
        triangle: usize,
    },
    /// An aperture triangle does not face forward enough for the
    /// `+z` piston boundary condition.
    ApertureNotForward {
        /// Triangle index in the imported ordering.
        triangle: usize,
        /// The triangle normal's `z` component.
        normal_z: f64,
    },
}

impl fmt::Display for StlEnclosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(error) => write!(f, "CAD enclosure import failed: {error}"),
            Self::Io(error) => write!(f, "reading CAD enclosure failed: {error}"),
            Self::InvalidInput(message) => write!(f, "invalid CAD enclosure input: {message}"),
            Self::ApertureTooCoarse {
                driver,
                triangles,
                minimum,
            } => write!(
                f,
                "driver {driver} disk tagged {triangles} baffle triangles, below the \
                 minimum {minimum}: refine the CAD tessellation around the driver, \
                 tighten remesh_max_edge_m, or lower min_aperture_triangles explicitly"
            ),
            Self::OverlappingApertures { triangle } => write!(
                f,
                "baffle triangle {triangle} lies inside two driver disks; \
                 driver placements overlap on the imported baffle"
            ),
            Self::ApertureNotForward { triangle, normal_z } => write!(
                f,
                "aperture triangle {triangle} has normal z component {normal_z:.3}, below \
                 the configured minimum: the piston model requires a flat front baffle \
                 (declare a frame transform for a tilted planar baffle)"
            ),
        }
    }
}

impl std::error::Error for StlEnclosureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Import(error) => Some(error),
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CadImportError> for StlEnclosureError {
    fn from(error: CadImportError) -> Self {
        Self::Import(error)
    }
}

impl From<std::io::Error> for StlEnclosureError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Controls for [`speaker_mesh_from_cad`].
#[derive(Debug, Clone, PartialEq)]
pub struct StlEnclosureOptions {
    /// Explicit metres-per-source-unit factor (e.g. `0.001` for mm
    /// STL). For STEP this must equal the file's declared length unit.
    pub unit_scale_m: f64,
    /// Vertex welding tolerance in metres after scaling; see
    /// [`RepairOptions::weld_tolerance_m`].
    pub weld_tolerance_m: f64,
    /// Rigid CAD-to-speaker-frame transform applied after repair.
    pub frame: EnclosureFrame,
    /// Baffle plane `z` in metres (speaker frame, after the frame
    /// transform). `None` uses the maximum `z` of the transformed
    /// surface bounds (reported back in the result).
    pub baffle_z_m: Option<f64>,
    /// How close a triangle centroid must be to the baffle plane to be
    /// considered a baffle triangle, in metres.
    pub baffle_tolerance_m: f64,
    /// Minimum aperture triangles required per driver.
    pub min_aperture_triangles: usize,
    /// Re-mesh the repaired surface to this maximum edge length, in
    /// metres, by conforming longest-edge bisection. `None` derives
    /// the target from the model (`simulation.max_element_size()`).
    pub remesh_max_edge_m: Option<f64>,
    /// Hard cap on triangles produced by re-meshing.
    pub remesh_max_triangles: usize,
    /// Split baffle edges where they cross driver/extra disk circles
    /// so tagged area tracks the true disk area.
    pub conform_to_driver_disks: bool,
    /// Fill simple boundary loops during repair (counted in the
    /// repair report; oversized or branching loops stay open and
    /// then fail the watertight gate).
    pub fill_holes: bool,
    /// Reject self-intersecting surfaces instead of solving on them.
    pub fail_on_self_intersection: bool,
    /// Minimum `z` component of an aperture triangle's unit normal
    /// for piston-driven regions (drivers and ports).
    pub min_aperture_normal_z: f64,
    /// Extra waveguide/port disks on the baffle plane.
    pub extra_baffle_disks: Vec<BaffleDisk>,
}

impl Default for StlEnclosureOptions {
    fn default() -> Self {
        Self {
            unit_scale_m: 1.0,
            weld_tolerance_m: 0.0,
            frame: EnclosureFrame::IDENTITY,
            baffle_z_m: None,
            // Only triangles coplanar with the baffle qualify; a stepped
            // baffle must be declared with an explicit tolerance.
            baffle_tolerance_m: 1.0e-6,
            min_aperture_triangles: 3,
            remesh_max_edge_m: None,
            remesh_max_triangles: 2_000_000,
            conform_to_driver_disks: true,
            fill_holes: true,
            fail_on_self_intersection: true,
            min_aperture_normal_z: DEFAULT_MIN_APERTURE_NORMAL_Z,
            extra_baffle_disks: Vec::new(),
        }
    }
}

/// Per-driver aperture evidence from the tagging stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApertureTagging {
    /// Stable driver index in [`LoudspeakerModel::drivers`] order.
    pub driver: usize,
    /// Triangles tagged as this driver's aperture.
    pub triangles: usize,
    /// Summed area of the tagged triangles, in square metres. This is
    /// the radiating area the BEM solve actually sees.
    pub tagged_area_m2: f64,
    /// Nominal disk area `pi * radius^2` from the model, for comparison.
    pub disk_area_m2: f64,
}

/// The result of importing a CAD enclosure.
#[derive(Debug)]
pub struct EnclosureImport {
    /// Tagged surface mesh ready for [`crate::simulation::run_simulation_with_mesh`].
    pub mesh: SpeakerMesh,
    /// Mesher import, manifoldness, and repair evidence (pre-remesh).
    pub report: ImportReport,
    /// Re-meshing evidence, when refinement ran.
    pub remesh: Option<RemeshReport>,
    /// Frame transform applied to the imported surface.
    pub frame: EnclosureFrame,
    /// Vertices inserted on baffle edges to conform to disk circles.
    pub disk_boundary_points: usize,
    /// Baffle plane `z` used for tagging, in metres.
    pub baffle_z_m: f64,
    /// Per-driver aperture tagging evidence, in driver order.
    pub apertures: Vec<ApertureTagging>,
}

impl EnclosureImport {
    /// Acoustic origin on the baffle centre, matching
    /// [`LoudspeakerModel::baffle_center`] for the imported geometry.
    #[must_use]
    pub fn baffle_center(&self) -> [f64; 3] {
        [0.0, 0.0, self.baffle_z_m]
    }
}

/// Reads a CAD file (STL/OBJ/STEP by content) as a speaker enclosure.
///
/// # Errors
///
/// Returns [`StlEnclosureError`] when the file cannot be read or the
/// bytes fail [`speaker_mesh_from_cad`].
pub fn speaker_mesh_from_cad_file(
    path: impl AsRef<Path>,
    model: &LoudspeakerModel,
    options: &StlEnclosureOptions,
) -> Result<EnclosureImport, StlEnclosureError> {
    let bytes = std::fs::read(path)?;
    speaker_mesh_from_cad(&bytes, model, options)
}

/// Reads an STL file and tags it as a speaker enclosure.
///
/// Kept for compatibility; dispatches by content like
/// [`speaker_mesh_from_cad_file`].
///
/// # Errors
///
/// Returns [`StlEnclosureError`] when the file cannot be read or the
/// bytes fail [`speaker_mesh_from_cad`].
pub fn speaker_mesh_from_stl_file(
    path: impl AsRef<Path>,
    model: &LoudspeakerModel,
    options: &StlEnclosureOptions,
) -> Result<EnclosureImport, StlEnclosureError> {
    speaker_mesh_from_cad_file(path, model, options)
}

/// Imports STL bytes (ASCII or binary) as a tagged speaker enclosure.
///
/// Kept for compatibility; dispatches by content like
/// [`speaker_mesh_from_cad`].
///
/// # Errors
///
/// Returns [`StlEnclosureError`] on any import, repair, re-mesh, or
/// tagging failure.
pub fn speaker_mesh_from_stl(
    bytes: &[u8],
    model: &LoudspeakerModel,
    options: &StlEnclosureOptions,
) -> Result<EnclosureImport, StlEnclosureError> {
    speaker_mesh_from_cad(bytes, model, options)
}

/// Imports CAD bytes (STL/OBJ/STEP by content) as a tagged enclosure.
///
/// Pipeline: mesher import + counted repair (watertight, outward,
/// hole filling and self-intersection gating per `options`), frame
/// transform into the speaker frame, conforming re-mesh to the
/// target edge length, driver-disk boundary conformance, conversion
/// through the mesher [`sonium_mesher::mesh::Mesh`] with
/// connectivity validation, then region tagging. Driver disks come
/// from `model`; `model.cabinet` is not consulted for geometry, so
/// set it to the imported bounds when other consumers need dims.
///
/// # Errors
///
/// Returns [`StlEnclosureError`] for unrepairable, non-watertight, or
/// self-intersecting surfaces, invalid options/model values,
/// overlapping disks, non-forward piston triangles, re-mesh cap
/// overflow, or a driver disk tagging fewer than
/// `min_aperture_triangles` triangles.
pub fn speaker_mesh_from_cad(
    bytes: &[u8],
    model: &LoudspeakerModel,
    options: &StlEnclosureOptions,
) -> Result<EnclosureImport, StlEnclosureError> {
    if !options.unit_scale_m.is_finite() || options.unit_scale_m <= 0.0 {
        return Err(StlEnclosureError::InvalidInput(format!(
            "unit scale must be finite and positive, got {}",
            options.unit_scale_m
        )));
    }
    if !options.baffle_tolerance_m.is_finite() || options.baffle_tolerance_m < 0.0 {
        return Err(StlEnclosureError::InvalidInput(format!(
            "baffle tolerance must be finite and non-negative, got {}",
            options.baffle_tolerance_m
        )));
    }
    if let Some(baffle_z) = options.baffle_z_m
        && !baffle_z.is_finite()
    {
        return Err(StlEnclosureError::InvalidInput(format!(
            "baffle z must be finite, got {baffle_z}"
        )));
    }
    options
        .frame
        .validate()
        .map_err(StlEnclosureError::InvalidInput)?;
    if !(0.0..=1.0).contains(&options.min_aperture_normal_z)
        || !options.min_aperture_normal_z.is_finite()
    {
        return Err(StlEnclosureError::InvalidInput(format!(
            "min aperture normal z must lie in [0, 1], got {}",
            options.min_aperture_normal_z
        )));
    }
    if let Some(edge) = options.remesh_max_edge_m
        && (!edge.is_finite() || edge <= 0.0)
    {
        return Err(StlEnclosureError::InvalidInput(format!(
            "remesh max edge must be finite and positive, got {edge}"
        )));
    }
    for (index, disk) in options.extra_baffle_disks.iter().enumerate() {
        if !disk.radius_m.is_finite()
            || disk.radius_m <= 0.0
            || !disk.center_xy_m.iter().all(|v| v.is_finite())
        {
            return Err(StlEnclosureError::InvalidInput(format!(
                "extra baffle disk {index} centre/radius must be finite with positive radius"
            )));
        }
    }
    // Tag against the same lowered geometry the simulation will solve
    // with, so a product design cannot move a driver after tagging.
    let lowered = model.with_product_design_geometry().map_err(|message| {
        StlEnclosureError::InvalidInput(format!("invalid product geometry: {message}"))
    })?;
    let model = &lowered;
    let drivers = model.drivers();
    if drivers.is_empty() {
        return Err(StlEnclosureError::InvalidInput(
            "loudspeaker model has no drivers".to_owned(),
        ));
    }
    for (index, driver) in drivers.iter().enumerate() {
        if !driver.radius.is_finite() || driver.radius <= 0.0 {
            return Err(StlEnclosureError::InvalidInput(format!(
                "driver {index} radius must be finite and positive, got {}",
                driver.radius
            )));
        }
        if !driver.x_offset.is_finite() || !driver.y_offset.is_finite() {
            return Err(StlEnclosureError::InvalidInput(format!(
                "driver {index} offsets must be finite"
            )));
        }
    }

    let repair = RepairOptions {
        weld_tolerance_m: options.weld_tolerance_m,
        require_watertight: true,
        fill_holes: options.fill_holes,
        fail_on_self_intersection: options.fail_on_self_intersection,
        ..RepairOptions::default()
    };
    let surface = import_surface_with_repair(
        bytes,
        "enclosure",
        options.unit_scale_m,
        &repair,
        DefeatureOp::Flag,
        0.0,
    )?;

    // Frame transform into the speaker frame (identity by default).
    let mut points: Vec<MeshPoint> = surface.nodes.clone();
    if !options.frame.is_identity() {
        for point in &mut points {
            *point = options.frame.apply(*point);
        }
    }
    let mut triangles = surface.triangles.clone();

    let (bounds_min, bounds_max) = point_bounds(&points);
    let baffle_z_m = options.baffle_z_m.unwrap_or(bounds_max[2]);
    if let Some(baffle_z) = options.baffle_z_m
        && (baffle_z < bounds_min[2] - options.baffle_tolerance_m
            || baffle_z > bounds_max[2] + options.baffle_tolerance_m)
    {
        return Err(StlEnclosureError::InvalidInput(format!(
            "baffle z {baffle_z} m lies outside the imported z range [{}, {}] m; \
             check CAD units and frame",
            bounds_min[2], bounds_max[2]
        )));
    }

    // Re-mesh to the simulation's target edge length.
    let target_edge_m = options
        .remesh_max_edge_m
        .unwrap_or_else(|| model.simulation.max_element_size());
    let initial_max_edge = max_edge_length(&points, &triangles);
    if initial_max_edge / target_edge_m > 64.0 {
        return Err(StlEnclosureError::InvalidInput(format!(
            "imported surface edges reach {initial_max_edge:.4} m against a re-mesh target              of {target_edge_m:.4} m (ratio {:.0}); this usually means the unit scale is              wrong - refusing to refine a mis-scaled import into millions of triangles",
            initial_max_edge / target_edge_m
        )));
    }
    let remesh = if initial_max_edge > target_edge_m {
        let remeshed = bisect_to_max_edge(
            points,
            triangles,
            &RemeshOptions {
                max_edge_length_m: target_edge_m,
                max_triangles: options.remesh_max_triangles,
            },
        )
        .map_err(StlEnclosureError::Import)?;
        points = remeshed.nodes;
        triangles = remeshed.triangles;
        Some(remeshed.report)
    } else {
        None
    };

    // Disk-boundary conformance on the baffle plane.
    let mut disks: Vec<([f64; 2], f64)> = drivers
        .iter()
        .map(|driver| ([driver.x_offset, driver.y_offset], driver.radius))
        .collect();
    disks.extend(
        options
            .extra_baffle_disks
            .iter()
            .map(|disk| (disk.center_xy_m, disk.radius_m)),
    );
    let disk_boundary_points = if options.conform_to_driver_disks {
        conform_baffle_to_disks(
            &mut points,
            &mut triangles,
            baffle_z_m,
            options.baffle_tolerance_m,
            &disks,
        )
    } else {
        0
    };

    // Route through the mesher Mesh and validate connectivity there.
    let imported_surface = ImportedSurface {
        nodes: points,
        triangles,
        groups: surface.groups.clone(),
        report: surface.report.clone(),
    };
    let mesher_mesh = imported_surface.to_mesh();
    mesher_mesh.validate_connectivity().map_err(|errors| {
        StlEnclosureError::InvalidInput(format!(
            "imported enclosure failed mesher connectivity validation ({} errors)",
            errors.len()
        ))
    })?;
    let nodes: Vec<[f64; 3]> = mesher_mesh
        .nodes
        .iter()
        .map(|point| [point.x, point.y, point.z])
        .collect();
    let mesh_triangles: Vec<[usize; 3]> = mesher_mesh
        .elements
        .iter()
        .map(|element| [element.nodes[0], element.nodes[1], element.nodes[2]])
        .collect();

    let mut region = vec![MeshRegion::CabinetWall; mesh_triangles.len()];
    let mut apertures: Vec<ApertureTagging> = drivers
        .iter()
        .enumerate()
        .map(|(driver, config)| ApertureTagging {
            driver,
            triangles: 0,
            tagged_area_m2: 0.0,
            disk_area_m2: std::f64::consts::PI * config.radius * config.radius,
        })
        .collect();

    for (triangle_index, triangle) in mesh_triangles.iter().enumerate() {
        let tri_points = [nodes[triangle[0]], nodes[triangle[1]], nodes[triangle[2]]];
        let centroid = [
            (tri_points[0][0] + tri_points[1][0] + tri_points[2][0]) / 3.0,
            (tri_points[0][1] + tri_points[1][1] + tri_points[2][1]) / 3.0,
            (tri_points[0][2] + tri_points[1][2] + tri_points[2][2]) / 3.0,
        ];
        if (centroid[2] - baffle_z_m).abs() > options.baffle_tolerance_m {
            continue;
        }
        // Extra disks are claimed first; any second claim is overlap.
        let mut extra_owner: Option<BaffleDiskKind> = None;
        for disk in &options.extra_baffle_disks {
            let dx = centroid[0] - disk.center_xy_m[0];
            let dy = centroid[1] - disk.center_xy_m[1];
            if dx * dx + dy * dy <= disk.radius_m * disk.radius_m {
                if extra_owner.is_some() {
                    return Err(StlEnclosureError::OverlappingApertures {
                        triangle: triangle_index,
                    });
                }
                extra_owner = Some(disk.kind);
            }
        }
        let mut driver_owner: Option<usize> = None;
        for (driver_index, driver) in drivers.iter().enumerate() {
            let dx = centroid[0] - driver.x_offset;
            let dy = centroid[1] - driver.y_offset;
            if dx * dx + dy * dy <= driver.radius * driver.radius {
                if driver_owner.is_some() || extra_owner.is_some() {
                    return Err(StlEnclosureError::OverlappingApertures {
                        triangle: triangle_index,
                    });
                }
                driver_owner = Some(driver_index);
            }
        }
        if extra_owner.is_none() && driver_owner.is_none() {
            continue;
        }
        let (normal_z, area) = unit_normal_z_and_area(tri_points);
        let is_piston = driver_owner.is_some() || extra_owner == Some(BaffleDiskKind::Port);
        if is_piston && normal_z < options.min_aperture_normal_z {
            return Err(StlEnclosureError::ApertureNotForward {
                triangle: triangle_index,
                normal_z,
            });
        }
        if let Some(kind) = extra_owner {
            region[triangle_index] = match kind {
                BaffleDiskKind::Waveguide => MeshRegion::Waveguide,
                BaffleDiskKind::Port => MeshRegion::PortAperture,
            };
        } else if let Some(driver_index) = driver_owner {
            region[triangle_index] = match driver_index {
                0 => MeshRegion::WooferAperture,
                1 => MeshRegion::TweeterAperture,
                index => MeshRegion::DriverAperture(index),
            };
            apertures[driver_index].triangles += 1;
            apertures[driver_index].tagged_area_m2 += area;
        }
    }

    for tagging in &apertures {
        if tagging.triangles < options.min_aperture_triangles {
            return Err(StlEnclosureError::ApertureTooCoarse {
                driver: tagging.driver,
                triangles: tagging.triangles,
                minimum: options.min_aperture_triangles,
            });
        }
    }

    let mesh = SpeakerMesh {
        node_normals: vec![[0.0; 3]; nodes.len()],
        nodes,
        triangles: mesh_triangles,
        region,
    };
    Ok(EnclosureImport {
        mesh,
        report: surface.report.clone(),
        remesh,
        frame: options.frame,
        disk_boundary_points,
        baffle_z_m,
        apertures,
    })
}

fn point_bounds(points: &[MeshPoint]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in points {
        for (axis, value) in [point.x, point.y, point.z].into_iter().enumerate() {
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    if points.is_empty() {
        ([0.0; 3], [0.0; 3])
    } else {
        (min, max)
    }
}

/// Splits baffle-plane edges where they cross disk circles.
///
/// Returns the number of inserted boundary vertices. Only edges with
/// both endpoints on the baffle plane participate, so the rest of the
/// surface is untouched.
fn conform_baffle_to_disks(
    points: &mut Vec<MeshPoint>,
    triangles: &mut Vec<[usize; 3]>,
    baffle_z_m: f64,
    baffle_tolerance_m: f64,
    disks: &[([f64; 2], f64)],
) -> usize {
    use std::collections::HashSet;
    let on_baffle = |index: usize, points: &[MeshPoint]| -> bool {
        (points[index].z - baffle_z_m).abs() <= baffle_tolerance_m
    };
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for triangle in triangles.iter() {
        if !triangle.iter().all(|&index| on_baffle(index, points)) {
            continue;
        }
        for edge in 0..3 {
            let (a, b) = (triangle[edge], triangle[(edge + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) {
                edges.push(key);
            }
        }
    }
    let mut splits: Vec<(usize, usize, [f64; 3])> = Vec::new();
    for (a, b) in edges {
        let pa = points[a];
        let pb = points[b];
        let d = [pb.x - pa.x, pb.y - pa.y];
        let len2 = d[0] * d[0] + d[1] * d[1];
        if len2 <= 0.0 {
            continue;
        }
        for &(center, radius) in disks {
            let f = [pa.x - center[0], pa.y - center[1]];
            // Solve |f + t d|^2 = radius^2 for t in (0, 1).
            let b_coef = 2.0 * (f[0] * d[0] + f[1] * d[1]);
            let c_coef = f[0] * f[0] + f[1] * f[1] - radius * radius;
            let discriminant = b_coef * b_coef - 4.0 * len2 * c_coef;
            if discriminant <= 0.0 {
                continue;
            }
            let root = discriminant.sqrt();
            for t in [
                (-b_coef - root) / (2.0 * len2),
                (-b_coef + root) / (2.0 * len2),
            ] {
                if t > 1.0e-9 && t < 1.0 - 1.0e-9 {
                    splits.push((
                        a,
                        b,
                        [
                            pa.x + (pb.x - pa.x) * t,
                            pa.y + (pb.y - pa.y) * t,
                            pa.z + (pb.z - pa.z) * t,
                        ],
                    ));
                }
            }
        }
    }
    split_edges_with_new_points(points, triangles, &splits)
}

fn unit_normal_z_and_area(points: [[f64; 3]; 3]) -> (f64, f64) {
    let u = [
        points[1][0] - points[0][0],
        points[1][1] - points[0][1],
        points[1][2] - points[0][2],
    ];
    let v = [
        points[2][0] - points[0][0],
        points[2][1] - points[0][1],
        points[2][2] - points[0][2],
    ];
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let length = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if length <= 0.0 {
        (0.0, 0.0)
    } else {
        (cross[2] / length, length / 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::tests::tiny_model;
    use std::collections::HashMap;

    /// Conforming subdivided box matching `tiny_model` cabinet dims,
    /// written as ASCII STL in millimetres. Face windings are not all
    /// outward; the repair stage is expected to unify them.
    fn box_stl_mm(omit_back: bool) -> Vec<u8> {
        box_stl_mm_mapped(omit_back, |p| p)
    }

    fn box_stl_mm_mapped(omit_back: bool, map: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<u8> {
        let (nx, ny, nz) = (11usize, 20usize, 14usize);
        let (x0, y0, z0) = (-0.11f64, -0.20f64, -0.14f64);
        let (dx, dy, dz) = (0.22 / nx as f64, 0.40 / ny as f64, 0.28 / nz as f64);
        let mut index: HashMap<(usize, usize, usize), usize> = HashMap::new();
        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let mut node = |i: usize, j: usize, k: usize, nodes: &mut Vec<[f64; 3]>| {
            *index.entry((i, j, k)).or_insert_with(|| {
                nodes.push(map([
                    x0 + i as f64 * dx,
                    y0 + j as f64 * dy,
                    z0 + k as f64 * dz,
                ]));
                nodes.len() - 1
            })
        };
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        let mut quad = |a: usize, b: usize, c: usize, d: usize| {
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        };
        // Front (+z) and back (-z) faces.
        for i in 0..nx {
            for j in 0..ny {
                let a = node(i, j, nz, &mut nodes);
                let b = node(i + 1, j, nz, &mut nodes);
                let c = node(i + 1, j + 1, nz, &mut nodes);
                let d = node(i, j + 1, nz, &mut nodes);
                quad(a, b, c, d);
                if !omit_back {
                    let a = node(i, j, 0, &mut nodes);
                    let b = node(i + 1, j, 0, &mut nodes);
                    let c = node(i + 1, j + 1, 0, &mut nodes);
                    let d = node(i, j + 1, 0, &mut nodes);
                    quad(a, b, c, d);
                }
            }
        }
        // Left/right (-x/+x) faces.
        for j in 0..ny {
            for k in 0..nz {
                for i in [0, nx] {
                    let a = node(i, j, k, &mut nodes);
                    let b = node(i, j + 1, k, &mut nodes);
                    let c = node(i, j + 1, k + 1, &mut nodes);
                    let d = node(i, j, k + 1, &mut nodes);
                    quad(a, b, c, d);
                }
            }
        }
        // Bottom/top (-y/+y) faces.
        for i in 0..nx {
            for k in 0..nz {
                for j in [0, ny] {
                    let a = node(i, j, k, &mut nodes);
                    let b = node(i + 1, j, k, &mut nodes);
                    let c = node(i + 1, j, k + 1, &mut nodes);
                    let d = node(i, j, k + 1, &mut nodes);
                    quad(a, b, c, d);
                }
            }
        }
        let mut text = String::from("solid enclosure\n");
        for triangle in triangles {
            text.push_str(" facet normal 0 0 0\n  outer loop\n");
            for vertex in triangle {
                let p = nodes[vertex];
                text.push_str(&format!(
                    "   vertex {} {} {}\n",
                    p[0] * 1000.0,
                    p[1] * 1000.0,
                    p[2] * 1000.0
                ));
            }
            text.push_str("  endloop\n endfacet\n");
        }
        text.push_str("endsolid enclosure\n");
        text.into_bytes()
    }

    fn test_options() -> StlEnclosureOptions {
        StlEnclosureOptions {
            unit_scale_m: 0.001,
            min_aperture_triangles: 1,
            ..StlEnclosureOptions::default()
        }
    }

    #[test]
    fn imports_box_and_tags_both_drivers() {
        let model = tiny_model();
        let imported =
            speaker_mesh_from_stl(&box_stl_mm(false), &model, &test_options()).expect("import");
        assert!((imported.baffle_z_m - 0.14).abs() < 1e-9);
        assert_eq!(imported.apertures.len(), 2);
        for tagging in &imported.apertures {
            assert!(tagging.triangles > 0, "driver {} untagged", tagging.driver);
            assert!(tagging.tagged_area_m2 > 0.0);
        }
        // The woofer disk is much larger than the tweeter disk; the
        // tagged areas must preserve that ordering.
        assert!(imported.apertures[0].tagged_area_m2 > imported.apertures[1].tagged_area_m2);
        let volume = imported
            .report
            .repair
            .signed_volume_m3
            .expect("watertight volume");
        assert!(
            (volume - 0.22 * 0.40 * 0.28).abs() < 1e-9,
            "volume {volume}"
        );
        assert_eq!(imported.baffle_center(), [0.0, 0.0, imported.baffle_z_m]);
        assert!(imported.mesh.region.contains(&MeshRegion::WooferAperture));
        assert!(imported.mesh.region.contains(&MeshRegion::TweeterAperture));
    }

    #[test]
    fn open_enclosure_is_rejected() {
        let model = tiny_model();
        // With hole filling disabled the missing back face is fatal.
        let options = StlEnclosureOptions {
            fill_holes: false,
            ..test_options()
        };
        let error = speaker_mesh_from_stl(&box_stl_mm(true), &model, &options)
            .expect_err("open box must fail without hole filling");
        assert!(
            matches!(
                error,
                StlEnclosureError::Import(CadImportError::NotWatertight { .. })
            ),
            "got {error}"
        );
        // With filling enabled (the default) the back face is closed
        // and the fill is counted in the repair report.
        let imported = speaker_mesh_from_stl(&box_stl_mm(true), &model, &test_options())
            .expect("hole-filled box imports");
        assert_eq!(imported.report.repair.holes_filled, 1);
        assert!(imported.report.repair.hole_triangles_added > 0);
    }

    #[test]
    fn frame_transform_recovers_tilted_cad_baffle() {
        // CAD authored with the baffle facing +x: speaker (x, y, z)
        // stored as CAD (z, y, -x).
        let bytes = box_stl_mm_mapped(false, |p| [p[2], p[1], -p[0]]);
        let model = tiny_model();
        let frame = EnclosureFrame::from_baffle_axes([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .expect("frame axes are valid");
        let options = StlEnclosureOptions {
            frame,
            ..test_options()
        };
        let imported = speaker_mesh_from_stl(&bytes, &model, &options).expect("tilted CAD imports");
        assert!((imported.baffle_z_m - 0.14).abs() < 1e-9);
        assert!(imported.apertures.iter().all(|tag| tag.triangles > 0));
        // Without the frame the +z face is a cabinet side (110 mm), so
        // the recovered baffle plane is observably different.
        let unframed =
            speaker_mesh_from_stl(&bytes, &model, &test_options()).expect("unframed import");
        assert!((unframed.baffle_z_m - 0.11).abs() < 1e-9);
    }

    #[test]
    fn remesh_and_disk_conformance_track_disk_area() {
        let mut model = tiny_model();
        model.tweeter.radius = 0.04;
        let bytes = box_stl_mm(false);
        let plain = StlEnclosureOptions {
            conform_to_driver_disks: false,
            remesh_max_edge_m: Some(1.0),
            ..test_options()
        };
        let conforming = StlEnclosureOptions {
            conform_to_driver_disks: true,
            remesh_max_edge_m: Some(0.01),
            ..test_options()
        };
        let plain_import = speaker_mesh_from_stl(&bytes, &model, &plain).expect("plain import");
        let conform_import =
            speaker_mesh_from_stl(&bytes, &model, &conforming).expect("conforming import");
        let ratio = |imported: &EnclosureImport, driver: usize| {
            imported.apertures[driver].tagged_area_m2 / imported.apertures[driver].disk_area_m2
        };
        // The conforming import must be at least as accurate as the
        // raw staircase tagging, and close to the true disk areas.
        for driver in 0..2 {
            let conform_ratio = ratio(&conform_import, driver);
            assert!(
                (0.85..=1.18).contains(&conform_ratio),
                "driver {driver} conforming area ratio {conform_ratio:.3} \
                 (plain {:.3})",
                ratio(&plain_import, driver)
            );
        }
        assert!(conform_import.remesh.is_some());
        assert!(conform_import.disk_boundary_points > 0);
        assert!(
            conform_import.mesh.triangles.len() > plain_import.mesh.triangles.len(),
            "re-meshing must refine the imported surface"
        );
    }

    #[test]
    fn extra_port_disk_is_tagged() {
        let model = tiny_model();
        let options = StlEnclosureOptions {
            extra_baffle_disks: vec![BaffleDisk {
                center_xy_m: [0.0, -0.17],
                radius_m: 0.02,
                kind: BaffleDiskKind::Port,
            }],
            ..test_options()
        };
        let imported = speaker_mesh_from_stl(&box_stl_mm(false), &model, &options).expect("import");
        assert!(imported.mesh.region.contains(&MeshRegion::PortAperture));
    }

    #[test]
    fn step_enclosure_imports_and_tags() {
        let bytes = include_bytes!("../tests/fixtures/enclosure_box.stp");
        let model = tiny_model();
        let options = StlEnclosureOptions {
            unit_scale_m: 0.001,
            min_aperture_triangles: 1,
            // The STEP fixture is unsubdivided analytic geometry; the
            // re-mesh target is what makes it BEM-usable at all.
            remesh_max_edge_m: Some(0.02),
            ..StlEnclosureOptions::default()
        };
        let imported = speaker_mesh_from_cad(bytes, &model, &options).expect("STEP import");
        assert!((imported.baffle_z_m - 0.14).abs() < 1e-9);
        assert!(imported.apertures.iter().all(|tag| tag.triangles > 0));
        assert!(imported.remesh.is_some());
        let volume = imported.report.repair.signed_volume_m3.expect("volume");
        assert!(
            (volume - 0.22 * 0.40 * 0.28).abs() < 1e-9,
            "volume {volume}"
        );
    }

    #[test]
    fn coarse_aperture_gate_fails_closed() {
        let model = tiny_model();
        let options = StlEnclosureOptions {
            min_aperture_triangles: 10_000,
            ..test_options()
        };
        let error = speaker_mesh_from_stl(&box_stl_mm(false), &model, &options)
            .expect_err("impossible aperture minimum must fail");
        assert!(
            matches!(error, StlEnclosureError::ApertureTooCoarse { .. }),
            "got {error}"
        );
    }

    #[test]
    fn wrong_unit_scale_is_caught_before_remeshing() {
        // Interpreting millimetre coordinates as metres makes a 220 m
        // wide cabinet whose 6.5 cm driver disks tag nothing.
        let model = tiny_model();
        let options = StlEnclosureOptions {
            unit_scale_m: 1.0,
            ..test_options()
        };
        let error = speaker_mesh_from_stl(&box_stl_mm(false), &model, &options)
            .expect_err("wrong scale must fail");
        assert!(
            matches!(error, StlEnclosureError::InvalidInput(_)),
            "got {error}"
        );
    }
}
